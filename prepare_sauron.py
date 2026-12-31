import argparse
import hashlib
import json
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
PARQUET_ROOT = ROOT / "data" / "parquets"
ERNIE_IMAGES = Path.home() / "workspace" / "ernie-personas" / "generate-images-full-persona-results" / "ernie" / "images"

PARQUET_VARIANTS = [
    "persona",
    "description",
    "enhanced_description",
    "qwen_pe_prompt",
    "flux_pup_prompt",
    "dream_enhanced_description",
]

ALL_VARIANTS = PARQUET_VARIANTS + ["ernie_enhanced_description"]


def read_rows(folder: Path):
    paths = sorted(folder.glob("*.parquet"))
    if not paths:
        raise RuntimeError(f"Missing parquet files in {folder}")
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            yield from batch.to_pylist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=200)
    args = p.parse_args()

    all_ids = sorted(
        {str(row["persona-id"]) for row in read_rows(PARQUET_ROOT / "qwen21" / "persona")},
        key=int,
    )
    if args.limit < 1 or args.limit > len(all_ids):
        raise ValueError(f"Invalid limit {args.limit}; found {len(all_ids)} IDs")
    selected = set(all_ids[: args.limit])

    records = []
    persona_meta = {}

    for generator in ("qwen21", "flux"):
        for variant in PARQUET_VARIANTS:
            folder = PARQUET_ROOT / generator / variant
            seen = set()
            for row in read_rows(folder):
                ident = str(row["persona-id"])
                if ident not in selected:
                    continue
                if ident in seen:
                    raise RuntimeError(f"Duplicate {generator}/{variant}/{ident}")
                seen.add(ident)

                p_orig = row.get("persona_original")
                p_desc = row.get("persona_revised")
                if ident in persona_meta:
                    if persona_meta[ident]["persona"] != p_orig:
                        raise RuntimeError(f"persona_original mismatch for {ident}")
                    if persona_meta[ident]["description"] != p_desc:
                        raise RuntimeError(f"persona_revised mismatch for {ident}")
                else:
                    persona_meta[ident] = {
                        "persona_id": ident,
                        "persona": p_orig,
                        "description": p_desc,
                    }

                raw = row["persona-image"]["bytes"]
                if not raw:
                    raise RuntimeError(f"Empty image bytes for {generator}/{variant}/{ident}")
                digest = hashlib.sha256(raw).hexdigest()
                out = ROOT / "data" / "images" / generator / variant / f"{ident}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists() or hashlib.sha256(out.read_bytes()).hexdigest() != digest:
                    out.write_bytes(raw)

                records.append(
                    {
                        "generator": generator,
                        "variant": variant,
                        "dataset_config": variant,
                        "persona_id": ident,
                        "persona": p_orig,
                        "description": p_desc,
                        "image": str(out),
                        "image_sha256": digest,
                        "generation_prompt": row.get("prompt"),
                        "snapshot": row.get("snapshot"),
                        "seed": row.get("seed"),
                    }
                )
            if seen != selected:
                raise RuntimeError(f"{generator}/{variant}: missing {sorted(selected - seen)}")
            print(f"{generator} {variant}: {len(seen)}", flush=True)

    for generator, src_gen, variants in [
        ("qwen21", "qwen", ["ernie_enhanced_description"]),
        ("flux", "flux", ["ernie_enhanced_description"]),
        ("ernie", "ernie", ALL_VARIANTS),
    ]:
        for variant in variants:
            for ident in sorted(selected, key=int):
                file = ERNIE_IMAGES / src_gen / variant / f"{ident}.png"
                if not file.is_file():
                    raise RuntimeError(f"Missing image {file}")
                raw = file.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                ref = persona_meta[ident]
                meta = {
                    "generator": generator,
                    "variant": variant,
                    "dataset_config": variant,
                    "persona_id": ident,
                    "persona": ref["persona"],
                    "description": ref["description"],
                    "image": str(file),
                    "image_sha256": digest,
                    "generation_prompt": None,
                    "snapshot": None,
                    "seed": None,
                    "source": "sauron-ernie",
                }
                sidecar = file.with_suffix(".json")
                if sidecar.is_file():
                    extra = json.loads(sidecar.read_text())
                    meta.update(
                        generation_prompt=extra.get("prompt"),
                        snapshot=extra.get("snapshot"),
                        seed=extra.get("seed"),
                    )
                records.append(meta)
            print(f"{generator} {variant}: {len(selected)}", flush=True)

    personas_list = [persona_meta[ident] for ident in sorted(selected, key=int)]
    (ROOT / "data" / "personas.json").write_text(
        json.dumps(personas_list, ensure_ascii=False, indent=2)
    )
    (ROOT / "data" / "manifest.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2)
    )
    print(f"Prepared {len(personas_list)} personas and {len(records)} images", flush=True)


if __name__ == "__main__":
    main()
