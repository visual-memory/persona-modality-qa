import argparse
import asyncio
import base64
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
import aiohttp

ROOT = Path(__file__).resolve().parent
SYSTEM = (
    "Immerse yourself in the given persona and describe how you would react in the given situation "
    "as if you were genuinely that person. Do not answer as a language model; respond exclusively as if "
    "you were living their life."
)

CONFIGS = {
    "Qwen/Qwen3.5-9B": dict(
        temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
    ),
    "Qwen/Qwen3.8-27B": dict(
        temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0
    ),
    "google/gemma-4-12B-it": dict(temperature=1.0, top_p=0.95, top_k=64),
    "google/gemma-4-31B-it": dict(temperature=1.0, top_p=0.95, top_k=64),
    "google/gemma-4-26B-A4B-it": dict(temperature=1.0, top_p=0.95, top_k=64),
}

ALL_MODALITIES = ["Text", "Image", "Assisted Image"]


def load_questions():
    qs = []
    for kind, fname in [("question", "questions.json"), ("scenario", "scenarios.json")]:
        data = json.loads((ROOT / "upstream" / "src" / "datasets" / "misc" / fname).read_text())
        for category, items in data.items():
            for i, q in enumerate(items):
                qs.append((kind, category, i, q))
    assert len(qs) == 60, f"Expected 60 QAs, got {len(qs)}"
    return qs


def make_task_id(modality, model, record, kind, cat, i, q):
    if modality == "Image":
        # Exact match with H100 responses_v2.sqlite so already-completed Image QAs are skipped.
        payload = [model, record["generator"], record["variant"], record["persona_id"], record["image_sha256"], kind, cat, i, q]
    elif modality == "Text":
        payload = ["Text", model, record["persona_id"], kind, cat, i, q]
    elif modality == "Assisted Image":
        payload = ["Assisted Image", model, record["generator"], record["variant"], record["persona_id"], record["image_sha256"], kind, cat, i, q]
    else:
        raise ValueError(f"Unsupported modality: {modality}")
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def build_all_tasks(model, modalities, personas, records, qs):
    tasks = []
    for modality in modalities:
        if modality == "Text":
            for p in personas:
                for kind, cat, i, q in qs:
                    key = make_task_id("Text", model, p, kind, cat, i, q)
                    tasks.append((key, "Text", p, kind, cat, i, q))
        else:
            for r in records:
                for kind, cat, i, q in qs:
                    key = make_task_id(modality, model, r, kind, cat, i, q)
                    tasks.append((key, modality, r, kind, cat, i, q))
    return tasks


def init_db(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS attempts ("
        "id INTEGER PRIMARY KEY, task_id TEXT, model TEXT, status TEXT, metadata TEXT, "
        "text TEXT, reasoning TEXT, finish_reason TEXT, error TEXT, usage TEXT, created REAL)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS attempts_lookup ON attempts(task_id,status)")
    db.commit()
    return db


def export_error_report(db: sqlite3.Connection, model: str, expected_ids: set):
    slug = model.replace("/", "__")
    done_ids = {
        r[0]
        for r in db.execute("SELECT DISTINCT task_id FROM attempts WHERE model=? AND status='complete'", (model,))
    }
    rows = db.execute(
        "SELECT task_id, status, metadata, finish_reason, error, created "
        "FROM attempts WHERE model=? ORDER BY id DESC",
        (model,),
    ).fetchall()

    latest_failed = {}
    status_by_modality = {}
    for task_id, status, meta_json, finish_reason, error, created in rows:
        if task_id not in expected_ids:
            continue
        meta = json.loads(meta_json)
        modality = meta.get("modality", "Image")
        if task_id in done_ids:
            continue
        if task_id not in latest_failed:
            latest_failed[task_id] = {
                "task_id": task_id,
                "modality": modality,
                "generator": meta.get("generator"),
                "variant": meta.get("variant"),
                "persona_id": meta.get("persona_id"),
                "kind": meta.get("kind"),
                "category": meta.get("category"),
                "question_index": meta.get("question_index"),
                "status": status,
                "finish_reason": finish_reason,
                "error": error,
                "created": created,
            }
            status_by_modality.setdefault(modality, {})
            status_by_modality[modality][status] = status_by_modality[modality].get(status, 0) + 1

    # Also count completed per modality
    for task_id, meta_json in db.execute(
        "SELECT task_id, metadata FROM attempts WHERE model=? AND status='complete' GROUP BY task_id",
        (model,),
    ):
        if task_id not in expected_ids:
            continue
        modality = json.loads(meta_json).get("modality", "Image")
        status_by_modality.setdefault(modality, {})
        status_by_modality[modality]["complete"] = status_by_modality[modality].get("complete", 0) + 1

    summary = {
        "model": model,
        "expected_total": len(expected_ids),
        "complete_total": len(done_ids & expected_ids),
        "failed_or_incomplete_total": len(latest_failed),
        "not_attempted_total": len(expected_ids - done_ids - set(latest_failed.keys())),
        "by_modality": status_by_modality,
    }
    (ROOT / "results" / f"summary_{slug}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    (ROOT / "results" / f"errors_{slug}.json").write_text(
        json.dumps(list(latest_failed.values()), ensure_ascii=False, indent=2)
    )
    print(f"Summary for {model}: {json.dumps(summary, ensure_ascii=False)}", flush=True)


async def is_server_alive(session: aiohttp.ClientSession, port: int) -> bool:
    try:
        async with session.get(f"http://127.0.0.1:{port}/health", timeout=aiohttp.ClientTimeout(total=5)) as resp:
            return resp.status == 200
    except Exception:
        return False


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=CONFIGS)
    p.add_argument("--modalities", default="Text,Image,Assisted Image")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--concurrency", type=int, default=128)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--db", default=str(ROOT / "results" / "responses_v2.sqlite"))
    p.add_argument("--check-pending", action="store_true")
    a = p.parse_args()

    modalities = [m.strip() for m in a.modalities.split(",") if m.strip()]
    for m in modalities:
        if m not in ALL_MODALITIES:
            raise ValueError(f"Unknown modality: {m}")

    personas = json.loads((ROOT / "data" / "personas.json").read_text())
    records = json.loads((ROOT / "data" / "manifest.json").read_text())
    qs = load_questions()
    if any(m in ("Image", "Assisted Image") for m in modalities):
        for sample in (records[0], records[-1]):
            p_img = Path(sample["image"])
            if not p_img.is_absolute():
                p_img = ROOT / p_img
            if not p_img.is_file():
                raise FileNotFoundError(f"Missing image at startup: {p_img}")

    all_tasks = build_all_tasks(a.model, modalities, personas, records, qs)
    expected_ids = {t[0] for t in all_tasks}

    db = init_db(Path(a.db))
    done = {
        r[0]
        for r in db.execute("SELECT DISTINCT task_id FROM attempts WHERE model=? AND status='complete'", (a.model,))
    }
    tasks = [t for t in all_tasks if t[0] not in done]

    if a.check_pending:
        print(f"{a.model}: {len(tasks)} pending out of {len(all_tasks)} ({modalities})", flush=True)
        return 0 if len(tasks) == 0 else 2

    if a.smoke:
        tasks = tasks[: a.smoke]
    print(f"{a.model}: {len(tasks)} pending (total={len(all_tasks)}, already_done={len(done & expected_ids)}); concurrency={a.concurrency}", flush=True)
    if not tasks:
        export_error_report(db, a.model, expected_ids)
        return 0

    queue = asyncio.Queue()
    for item in tasks:
        queue.put_nowait(item)

    counts = {}
    server_dead = asyncio.Event()
    timeout = aiohttp.ClientTimeout(total=a.timeout, sock_connect=30, sock_read=300)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def request(item):
            key, modality, r, kind, cat, i, q = item
            status = "error"
            answer = ""
            reasoning = ""
            finish = None
            error = None
            usage = None
            meta = dict(
                r,
                modality=modality,
                kind=kind,
                category=cat,
                question_index=i,
                question=q,
                parameters=CONFIGS[a.model],
                max_tokens=a.max_tokens,
                job_id=os.getenv("SLURM_JOB_ID") or os.getenv("SAURON_JOB_ID"),
                thinking="model_default",
            )
            try:
                if modality == "Text":
                    messages = [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": r["description"]},
                        {"role": "user", "content": q},
                    ]
                elif modality == "Image":
                    p_img = Path(r["image"])
                    if not p_img.is_absolute():
                        p_img = ROOT / p_img
                    image = base64.b64encode(p_img.read_bytes()).decode()
                    messages = [
                        {"role": "system", "content": SYSTEM},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "The following image represents your persona."},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
                            ],
                        },
                        {"role": "user", "content": q},
                    ]
                elif modality == "Assisted Image":
                    p_img = Path(r["image"])
                    if not p_img.is_absolute():
                        p_img = ROOT / p_img
                    image = base64.b64encode(p_img.read_bytes()).decode()
                    messages = [
                        {"role": "system", "content": SYSTEM},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": r["description"]},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
                            ],
                        },
                        {"role": "user", "content": q},
                    ]

                body = dict(
                    model=a.model,
                    **CONFIGS[a.model],
                    max_tokens=a.max_tokens,
                    stream=True,
                    stream_options={"include_usage": True},
                    messages=messages,
                )

                for attempt in range(3):
                    try:
                        async with session.post(f"http://127.0.0.1:{a.port}/v1/chat/completions", json=body) as resp:
                            if resp.status != 200:
                                msg = (await resp.text())[:4000]
                                if resp.status in (429, 500, 502, 503, 504) and attempt < 2:
                                    await asyncio.sleep(2 ** attempt)
                                    continue
                                error = f"HTTP {resp.status}: {msg}"
                                status = (
                                    "context_limit"
                                    if "context length" in msg.lower() or "maximum context" in msg.lower()
                                    else "http_error"
                                )
                                break
                            async for line in resp.content:
                                if not line.startswith(b"data: "):
                                    continue
                                data = line[6:].strip()
                                if data == b"[DONE]":
                                    break
                                event = json.loads(data)
                                usage = event.get("usage") or usage
                                for choice in event.get("choices", []):
                                    delta = choice.get("delta") or {}
                                    answer += delta.get("content") or ""
                                    reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
                                    finish = choice.get("finish_reason") or finish
                                tail = (reasoning or answer)[-4800:]
                                if len(tail) >= 4800 and any(tail[-n:] * 12 == tail[-n * 12 :] for n in (80, 160, 320, 400)):
                                    status = "repetition"
                                    error = "Repeated output pattern detected; partial output retained"
                                    break
                            if status == "repetition":
                                break
                            status = (
                                "complete"
                                if finish == "stop" and answer.strip()
                                else ("truncated" if finish == "length" else "incomplete")
                            )
                            break
                    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                        error = repr(exc)
                        if answer or reasoning:
                            status = "interrupted"
                            break
                        if attempt < 2:
                            await asyncio.sleep(2 ** attempt)
                            continue
                        status = "connection_error"
                        if not await is_server_alive(session, a.port):
                            server_dead.set()
            except Exception as exc:
                error = repr(exc)
                status = "error"

            db.execute(
                "INSERT INTO attempts(task_id,model,status,metadata,text,reasoning,finish_reason,error,usage,created) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    a.model,
                    status,
                    json.dumps(meta, ensure_ascii=False),
                    answer,
                    reasoning,
                    finish,
                    error,
                    json.dumps(usage),
                    time.time(),
                ),
            )
            db.commit()
            counts[status] = counts.get(status, 0) + 1
            if sum(counts.values()) % 100 == 0 or a.smoke:
                print("Progress", counts, flush=True)

        async def worker():
            while not queue.empty() and not server_dead.is_set():
                item = queue.get_nowait()
                await request(item)
                queue.task_done()

        await asyncio.gather(*(worker() for _ in range(min(a.concurrency, len(tasks)))))

    print("Final:", counts, "remaining:", queue.qsize(), flush=True)
    export_error_report(db, a.model, expected_ids)
    if server_dead.is_set():
        return 75
    if a.smoke and (counts.get("complete", 0) != len(tasks) or not tasks):
        return 1
    # Never fail the batch on individual QA errors; all failed/incomplete QAs are logged in SQLite and errors_<model>.json.
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
