#!/usr/bin/env python3
"""Export persona-modality QA attempts from SQLite to sharded Parquet and upload to Hugging Face."""
import argparse
import json
import os
import shutil
import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "results" / "responses_v2.sqlite"
DEFAULT_OUT = ROOT / "hf_export"
DEFAULT_REPO = "visual-memory/Persona-Modality-QA-Responses"
COLLECTION_SLUG = "visual-memory/persona-modality-generated-images-6afdb2d9f50a4a5f0a0aec12"

MODALITY_TO_SPLIT = {
    "Text": "text",
    "Image": "image",
    "Assisted Image": "assisted_image",
}

SCHEMA = pa.schema([
    ("attempt_id", pa.int64()),
    ("task_id", pa.string()),
    ("model", pa.string()),
    ("status", pa.string()),
    ("finish_reason", pa.string()),
    ("error", pa.string()),
    ("created", pa.float64()),
    ("modality", pa.string()),
    ("generator", pa.string()),
    ("variant", pa.string()),
    ("dataset_config", pa.string()),
    ("persona_id", pa.string()),
    ("persona", pa.string()),
    ("description", pa.string()),
    ("image_path", pa.string()),
    ("image_sha256", pa.string()),
    ("generation_prompt", pa.string()),
    ("snapshot", pa.string()),
    ("seed", pa.int64()),
    ("kind", pa.string()),
    ("category", pa.string()),
    ("question_index", pa.int64()),
    ("question", pa.string()),
    ("text", pa.string()),
    ("reasoning", pa.string()),
    ("prompt_tokens", pa.int64()),
    ("completion_tokens", pa.int64()),
    ("total_tokens", pa.int64()),
    ("max_tokens", pa.int64()),
    ("thinking", pa.string()),
    ("job_id", pa.string()),
    ("parameters_json", pa.string()),
])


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
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def completed_models_from_summaries(results_dir: Path) -> list[str]:
    models = []
    for p in sorted(results_dir.glob("summary_*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if "model" in data:
            models.append(data["model"])
    return models


def flush_shard(rows: list[dict], out_dir: Path, split: str, shard_idx: int) -> None:
    if not rows:
        return
    cols = {field.name: [r[field.name] for r in rows] for field in SCHEMA}
    table = pa.Table.from_pydict(cols, schema=SCHEMA)
    out_path = out_dir / f"{split}-{shard_idx:05d}.parquet"
    pq.write_table(table, out_path, compression="zstd")


def build_readme(exported_models: list[str]) -> str:
    configs = []
    for model in exported_models:
        slug = model.replace("/", "__")
        configs.append(
            f"  - config_name: {slug}\n"
            f"    data_files:\n"
            f"      - split: text\n"
            f"        path: data/{slug}/text-*.parquet\n"
            f"      - split: image\n"
            f"        path: data/{slug}/image-*.parquet\n"
            f"      - split: assisted_image\n"
            f"        path: data/{slug}/assisted_image-*.parquet"
        )
    yaml_block = "---\nconfigs:\n" + "\n".join(configs) + "\n---\n"
    models_list = "\n".join(f"- `{m}` (config `{m.replace('/', '__')}`)" for m in exported_models)
    return (
        f"{yaml_block}\n"
        "# Persona Modality QA Responses\n\n"
        "Multimodal LLM QA responses for the **Persona Modality** experiments, "
        "evaluated across three persona conditioning modalities (`text`, `image`, `assisted_image`) "
        "using the generated persona images from the "
        "[Persona Modality - Generated Images](https://huggingface.co/collections/visual-memory/persona-modality-generated-images) collection.\n\n"
        "## Included Models\n\n"
        f"{models_list}\n\n"
        "## Structure\n\n"
        "- Each model is exposed as a dataset config (`<org>__<model>`), with three splits:\n"
        "  - `text`: Text-only persona baseline\n"
        "  - `image`: Image-only persona conditioning\n"
        "  - `assisted_image`: Image + short text persona conditioning\n"
        "- All recorded attempts are preserved (`complete`, `truncated`, `repetition`, etc.) via the `status` column.\n"
        "- `summaries/` contains the per-model `summary_*.json` and `errors_*.json` reports.\n\n"
        "## Usage\n\n"
        "```python\n"
        "from datasets import load_dataset\n\n"
        f"ds = load_dataset(\"{DEFAULT_REPO}\", \"{exported_models[0].replace('/', '__')}\", split=\"image\")\n"
        "```\n"
    )


def export_models(db_path: Path, out_dir: Path, models: list[str], shard_size: int = 100_000) -> list[str]:
    if not models:
        raise SystemExit("No models specified or found in summary_*.json.")

    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = out_dir / "data"
    summaries_root = out_dir / "summaries"
    data_root.mkdir(parents=True, exist_ok=True)
    summaries_root.mkdir(parents=True, exist_ok=True)

    for pat in ("summary_*.json", "errors_*.json"):
        for f in (ROOT / "results").glob(pat):
            shutil.copy2(f, summaries_root / f.name)

    model_dirs = {}
    buffers = {}
    shard_counts = {}
    row_counts = {}
    for model in models:
        slug = model.replace("/", "__")
        mdir = data_root / slug
        if mdir.exists():
            shutil.rmtree(mdir)
        mdir.mkdir(parents=True, exist_ok=True)
        model_dirs[model] = mdir
        buffers[model] = {"text": [], "image": [], "assisted_image": []}
        shard_counts[model] = {"text": 0, "image": 0, "assisted_image": 0}
        row_counts[model] = 0

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")

    placeholders = ",".join("?" for _ in models)
    cur = conn.execute(
        f"SELECT id, task_id, model, status, metadata, text, reasoning, finish_reason, error, usage, created "
        f"FROM attempts WHERE model IN ({placeholders})",
        tuple(models),
    )

    scanned = 0
    while True:
        batch = cur.fetchmany(10_000)
        if not batch:
            break
        for row_id, task_id, m_name, status, meta_json, text, reasoning, finish_reason, error, usage_json, created in batch:
            meta = (json.loads(meta_json) if meta_json else None) or {}
            usage = (json.loads(usage_json) if usage_json else None) or {}
            modality = meta.get("modality", "Image")
            split = MODALITY_TO_SPLIT.get(modality, "image")
            img_path = meta.get("image")
            if img_path and "/data/" in img_path:
                img_path = "data/" + img_path.split("/data/", 1)[1]

            rec = {
                "attempt_id": row_id,
                "task_id": task_id,
                "model": m_name,
                "status": status,
                "finish_reason": finish_reason,
                "error": error,
                "created": float(created) if created is not None else None,
                "modality": modality,
                "generator": meta.get("generator"),
                "variant": meta.get("variant"),
                "dataset_config": meta.get("dataset_config"),
                "persona_id": str(meta["persona_id"]) if meta.get("persona_id") is not None else None,
                "persona": meta.get("persona"),
                "description": meta.get("description"),
                "image_path": img_path,
                "image_sha256": meta.get("image_sha256"),
                "generation_prompt": meta.get("generation_prompt"),
                "snapshot": meta.get("snapshot"),
                "seed": int(meta["seed"]) if meta.get("seed") is not None else None,
                "kind": meta.get("kind"),
                "category": meta.get("category"),
                "question_index": int(meta["question_index"]) if meta.get("question_index") is not None else None,
                "question": meta.get("question"),
                "text": text,
                "reasoning": reasoning,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "max_tokens": int(meta["max_tokens"]) if meta.get("max_tokens") is not None else None,
                "thinking": str(meta["thinking"]) if meta.get("thinking") is not None else None,
                "job_id": str(meta["job_id"]) if meta.get("job_id") is not None else None,
                "parameters_json": json.dumps(meta.get("parameters"), ensure_ascii=False) if meta.get("parameters") is not None else None,
            }
            buffers[m_name][split].append(rec)
            row_counts[m_name] += 1
            scanned += 1
            if len(buffers[m_name][split]) >= shard_size:
                flush_shard(buffers[m_name][split], model_dirs[m_name], split, shard_counts[m_name][split])
                shard_counts[m_name][split] += 1
                buffers[m_name][split].clear()
        if scanned % 100_000 == 0:
            print(f"Progress: {scanned} rows exported -> {row_counts}", flush=True)

    for model in models:
        for split, buf in buffers[model].items():
            if buf:
                flush_shard(buf, model_dirs[model], split, shard_counts[model][split])
                shard_counts[model][split] += 1
                buf.clear()
        print(f"Exported {model}: {row_counts[model]} rows -> shards {shard_counts[model]}", flush=True)

    conn.close()
    exported = [m for m in models if row_counts[m] > 0]
    (out_dir / "README.md").write_text(build_readme(exported), encoding="utf-8")
    return exported


def upload_to_hf(out_dir: Path, repo_id: str, collection_slug: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        commit_message='Upload Persona Modality QA responses',
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="dataset",
    )
    col = api.get_collection(collection_slug)
    existing = {item.item_id for item in (col.items or [])}
    if repo_id not in existing:
        api.add_collection_item(
            collection_slug=collection_slug,
            item_id=repo_id,
            item_type="dataset",
            note="QA responses across Text, Image, and Assisted Image persona modalities.",
        )
    print(f"Uploaded and linked {repo_id} to {collection_slug}", flush=True)


def main() -> None:
    load_env(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--collection", default=COLLECTION_SLUG)
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--shard-size", type=int, default=100_000)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--upload-only", action="store_true")
    args = p.parse_args()

    if not args.upload_only:
        models = args.models or completed_models_from_summaries(ROOT / "results")
        export_models(args.db, args.out, models, shard_size=args.shard_size)
    if not args.export_only:
        upload_to_hf(args.out, args.repo, args.collection)


if __name__ == "__main__":
    main()