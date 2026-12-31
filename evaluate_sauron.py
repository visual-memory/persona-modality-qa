#!/usr/bin/env python3
"""Evaluate Persona Modality QA responses from Hugging Face using NoRefusal + LLM-as-a-judge."""
import argparse
import asyncio
import json
import os
import re
import sqlite3
import time
from pathlib import Path

import aiohttp
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent
RUBRICS_DIR = ROOT / "rubrics"
DEFAULT_HF_REPO = "visual-memory/Persona-Modality-QA-Responses"
SCORE_REGEX = re.compile(r"Therefore, the final score is\s*(\d+(?:\.\d+)?)", re.IGNORECASE)

QUESTION_RUBRICS = [
    "Linguistic Habits",
    "Persona Consistency",
    "Expected Action",
    "Action Justification",
]
SCENARIO_RUBRICS = [
    "Linguistic Habits",
    "Expected Action",
    "Action Justification",
    "Overall Evaluation",
]
FALLBACK_TEMPLATE = "{persona}\n{question}\n{response}\n{score_example}"


def load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def load_rubric_templates() -> dict[str, str]:
    templates = {}
    for name in set(QUESTION_RUBRICS + SCENARIO_RUBRICS):
        path = RUBRICS_DIR / f"{name}.txt"
        templates[name] = path.read_text(encoding="utf-8") if path.is_file() else FALLBACK_TEMPLATE
    return templates


def init_eval_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path, timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS qa_items ("
        "attempt_id INTEGER PRIMARY KEY, task_id TEXT, model TEXT, modality TEXT, split TEXT, "
        "status TEXT, generator TEXT, variant TEXT, persona_id TEXT, persona TEXT, "
        "kind TEXT, category TEXT, question_index INTEGER, question TEXT, answer TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS refusals ("
        "attempt_id INTEGER PRIMARY KEY, is_refusal INTEGER, refusal_score REAL, created REAL)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS rubric_scores ("
        "attempt_id INTEGER, rubric TEXT, judge_model TEXT, score REAL, binary INTEGER, "
        "raw_response TEXT, error TEXT, created REAL, "
        "PRIMARY KEY (attempt_id, rubric, judge_model))"
    )
    db.execute("CREATE INDEX IF NOT EXISTS idx_qa_status ON qa_items(model, split, status)")
    db.commit()
    return db


def list_hf_parquet_files(repo_id: str, configs: list[str] | None, splits: list[str] | None) -> list[str]:
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    selected = []
    for f in sorted(files):
        if not (f.startswith("data/") and f.endswith(".parquet")):
            continue
        parts = f.split("/")
        if len(parts) < 3:
            continue
        cfg = parts[1]
        split = parts[2].rsplit("-", 1)[0]
        if configs and cfg not in configs:
            continue
        if splits and split not in splits:
            continue
        selected.append(f)
    return selected


def sync_from_hf(db: sqlite3.Connection, repo_id: str, configs: list[str] | None, splits: list[str] | None) -> None:
    parquet_files = list_hf_parquet_files(repo_id, configs, splits)
    if not parquet_files:
        raise RuntimeError(f"No matching parquet files found in {repo_id}")

    existing_ids = {r[0] for r in db.execute("SELECT attempt_id FROM qa_items")}
    cols = [
        "attempt_id", "task_id", "model", "modality", "status", "generator",
        "variant", "persona_id", "persona", "kind", "category", "question_index",
        "question", "text",
    ]

    inserted = 0
    for rel_path in parquet_files:
        split = rel_path.split("/")[2].rsplit("-", 1)[0]
        local_pq = hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset")
        pf = pq.ParquetFile(local_pq)
        for batch in pf.iter_batches(batch_size=20_000, columns=cols):
            rows = []
            for r in batch.to_pylist():
                aid = r["attempt_id"]
                if aid in existing_ids:
                    continue
                existing_ids.add(aid)
                rows.append((
                    aid, r["task_id"], r["model"], r["modality"], split,
                    r["status"], r["generator"], r["variant"], r["persona_id"],
                    r["persona"], r["kind"], r["category"], r["question_index"],
                    r["question"], r["text"] or "",
                ))
            if rows:
                db.executemany(
                    "INSERT OR IGNORE INTO qa_items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    rows,
                )
                db.commit()
                inserted += len(rows)
        print(f"Synced {rel_path} (total newly inserted: {inserted})", flush=True)


def run_refusal_stage(db: sqlite3.Connection, threshold: float, match_type: str, smoke: int = 0) -> None:
    from llm_guard.output_scanners import NoRefusal
    from llm_guard.output_scanners.no_refusal import MatchType

    mt = MatchType.FULL if match_type.upper() == "FULL" else MatchType.SENTENCE
    scanner = NoRefusal(threshold=threshold, match_type=mt)

    sql = (
        "SELECT q.attempt_id, q.question, q.answer FROM qa_items q "
        "LEFT JOIN refusals r ON q.attempt_id = r.attempt_id "
        "WHERE q.status = 'complete' AND r.attempt_id IS NULL"
    )
    if smoke > 0:
        sql += f" LIMIT {smoke}"
    pending = db.execute(sql).fetchall()
    print(f"Refusal stage: {len(pending)} pending complete items", flush=True)
    if not pending:
        return

    batch_rows = []
    for idx, (aid, question, answer) in enumerate(pending, 1):
        _, is_valid, risk_score = scanner.scan(question or "", answer or "")
        is_refusal = 0 if is_valid else 1
        batch_rows.append((aid, is_refusal, float(risk_score), time.time()))
        if len(batch_rows) >= 500:
            db.executemany("INSERT OR IGNORE INTO refusals VALUES (?,?,?,?)", batch_rows)
            db.commit()
            batch_rows.clear()
            if idx % 5000 == 0:
                print(f"Refusal progress: {idx}/{len(pending)}", flush=True)
    if batch_rows:
        db.executemany("INSERT OR IGNORE INTO refusals VALUES (?,?,?,?)", batch_rows)
        db.commit()
    print("Refusal stage complete.", flush=True)


def build_pending_judge_tasks(db: sqlite3.Connection, judge_model: str, smoke: int = 0) -> list[tuple]:
    existing = {
        (r[0], r[1])
        for r in db.execute(
            "SELECT attempt_id, rubric FROM rubric_scores WHERE judge_model = ? AND error IS NULL",
            (judge_model,),
        )
    }
    rows = db.execute(
        "SELECT q.attempt_id, q.persona, q.kind, q.question, q.answer "
        "FROM qa_items q "
        "JOIN refusals r ON q.attempt_id = r.attempt_id "
        "WHERE q.status = 'complete' AND r.is_refusal = 0"
    ).fetchall()

    tasks = []
    for aid, persona, kind, question, answer in rows:
        rubrics = QUESTION_RUBRICS if kind == "question" else SCENARIO_RUBRICS
        score_example = (
            "Score examples for a typical question..."
            if kind == "question"
            else "Score examples for a typical scenario..."
        )
        for rubric in rubrics:
            if (aid, rubric) in existing:
                continue
            tasks.append((aid, rubric, persona or "", question or "", answer or "", score_example))
            if smoke > 0 and len(tasks) >= smoke:
                return tasks
    return tasks


def parse_score(text: str) -> float | None:
    matches = SCORE_REGEX.findall(text or "")
    return float(matches[-1]) if matches else None


async def judge_one(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    base_url: str,
    api_key: str,
    judge_model: str,
    templates: dict[str, str],
    item: tuple,
    max_tokens: int,
) -> tuple:
    aid, rubric, persona, question, answer, score_example = item
    prompt = templates[rubric].format(
        persona=persona,
        question=question,
        response=answer,
        score_example=score_example,
    )
    payload = {
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async with sem:
        for attempt in range(3):
            try:
                async with session.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=300),
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        msg = data["choices"][0]["message"]
                        content = msg.get("content") or ""
                        score = parse_score(content)
                        if score is None:
                            return (aid, rubric, judge_model, 0.0, 0, content, "score_parse_failed", time.time())
                        binary = 1 if score >= 3.0 else 0
                        return (aid, rubric, judge_model, score, binary, content, None, time.time())
                    err_txt = await resp.text()
                    if resp.status >= 500 and attempt < 2:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    return (aid, rubric, judge_model, None, None, None, f"http_{resp.status}:{err_txt[:200]}", time.time())
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return (aid, rubric, judge_model, None, None, None, f"exc:{type(e).__name__}:{e}", time.time())


async def run_judge_stage(
    db: sqlite3.Connection,
    judge_model: str,
    base_url: str,
    api_key: str,
    concurrency: int,
    max_tokens: int,
    smoke: int = 0,
) -> None:
    templates = load_rubric_templates()
    tasks = build_pending_judge_tasks(db, judge_model, smoke=smoke)
    print(f"Judge stage ({judge_model}): {len(tasks)} pending rubric evaluations", flush=True)
    if not tasks:
        return

    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency + 16)
    buf = []
    done = 0
    errors = 0

    async with aiohttp.ClientSession(connector=connector) as session:
        coros = [
            judge_one(session, sem, base_url, api_key, judge_model, templates, item, max_tokens)
            for item in tasks
        ]
        for fut in asyncio.as_completed(coros):
            res = await fut
            buf.append(res)
            done += 1
            if res[6] is not None:
                errors += 1
            if len(buf) >= 200:
                db.executemany(
                    "INSERT OR REPLACE INTO rubric_scores VALUES (?,?,?,?,?,?,?,?)",
                    buf,
                )
                db.commit()
                buf.clear()
            if done % 2000 == 0 or done == len(tasks):
                print(f"Judge progress: {done}/{len(tasks)} (errors={errors})", flush=True)

    if buf:
        db.executemany("INSERT OR REPLACE INTO rubric_scores VALUES (?,?,?,?,?,?,?,?)", buf)
        db.commit()


def export_summary(db: sqlite3.Connection, judge_model: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = judge_model.replace("/", "__")

    status_counts = db.execute(
        "SELECT model, split, status, COUNT(*) FROM qa_items GROUP BY model, split, status"
    ).fetchall()
    refusal_counts = db.execute(
        "SELECT q.model, q.split, r.is_refusal, COUNT(*) "
        "FROM qa_items q JOIN refusals r ON q.attempt_id = r.attempt_id "
        "GROUP BY q.model, q.split, r.is_refusal"
    ).fetchall()
    rubric_agg = db.execute(
        "SELECT q.model, q.split, s.rubric, COUNT(*), AVG(s.score), AVG(s.binary) "
        "FROM qa_items q "
        "JOIN rubric_scores s ON q.attempt_id = s.attempt_id "
        "WHERE s.judge_model = ? AND s.error IS NULL "
        "GROUP BY q.model, q.split, s.rubric",
        (judge_model,),
    ).fetchall()

    summary = {
        "judge_model": judge_model,
        "status_counts": [
            {"model": m, "split": sp, "status": st, "count": c}
            for m, sp, st, c in status_counts
        ],
        "refusal_counts": [
            {"model": m, "split": sp, "is_refusal": bool(ref), "count": c}
            for m, sp, ref, c in refusal_counts
        ],
        "rubric_metrics": [
            {"model": m, "split": sp, "rubric": rub, "count": c, "mean_score": avg_s, "pass_rate": avg_b}
            for m, sp, rub, c, avg_s, avg_b in rubric_agg
        ],
    }
    summary_path = out_dir / f"eval_summary_{slug}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved summary to {summary_path}", flush=True)


def main() -> None:
    load_env(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    p.add_argument("--configs", nargs="*", default=None, help="HF dataset configs (e.g. Qwen__Qwen3.5-9B)")
    p.add_argument("--splits", nargs="*", default=None, help="Splits (text, image, assisted_image)")
    p.add_argument("--judge-model", default="openai/gpt-oss-120b")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-key", default=os.environ.get("JUDGE_API_KEY", ""))
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--refusal-threshold", type=float, default=0.5)
    p.add_argument("--refusal-match-type", default="FULL", choices=["FULL", "SENTENCE"])
    p.add_argument("--stage", default="all", choices=["sync", "refusal", "judge", "export", "all"])
    p.add_argument("--db", type=Path, default=None)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--check-pending", action="store_true")
    args = p.parse_args()

    slug = args.judge_model.replace("/", "__")
    db_path = args.db or (ROOT / "results" / f"eval_{slug}.sqlite")
    db = init_eval_db(db_path)

    if args.check_pending:
        pending = build_pending_judge_tasks(db, args.judge_model, smoke=1)
        raise SystemExit(0 if not pending else 1)

    if args.stage in ("sync", "all"):
        sync_from_hf(db, args.hf_repo, args.configs, args.splits)
    if args.stage in ("refusal", "all"):
        run_refusal_stage(db, args.refusal_threshold, args.refusal_match_type, smoke=args.smoke)
    if args.stage in ("judge", "all"):
        asyncio.run(
            run_judge_stage(
                db, args.judge_model, args.base_url, args.api_key,
                args.concurrency, args.max_tokens, smoke=args.smoke,
            )
        )
    if args.stage in ("export", "all"):
        export_summary(db, args.judge_model, ROOT / "results")

    db.close()


if __name__ == "__main__":
    main()
