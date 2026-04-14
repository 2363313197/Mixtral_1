import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser(description="Build Week1 public workload from Dolly + CNN/DailyMail")
    p.add_argument("--project-root", default="/hy-tmp/mixtral-offloading")
    p.add_argument("--state-path", default="/hy-tmp/Mixtral-8x7B-Instruct-v0.1-offloading-demo")
    p.add_argument("--model-name", default="mistralai/Mixtral-8x7B-Instruct-v0.1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-short", type=int, default=100)
    p.add_argument("--num-mid", type=int, default=100)
    p.add_argument("--num-long", type=int, default=100)
    p.add_argument("--short-max", type=int, default=32)
    p.add_argument("--mid-min", type=int, default=64)
    p.add_argument("--mid-max", type=int, default=160)
    p.add_argument("--long-min", type=int, default=256)
    p.add_argument("--long-max", type=int, default=512)
    p.add_argument("--long-pool-multiplier", type=int, default=5, help="collect this many times num-long then stop scanning")
    return p.parse_args()


def load_tokenizer(state_path: Path, fallback_model_name: str):
    try:
        return AutoTokenizer.from_pretrained(str(state_path), use_fast=False, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(fallback_model_name, use_fast=False)


def token_len(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def dump_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    root = Path(args.project_root)
    dataset_root = root / "data" / "public_datasets"
    workload_root = root / "data" / "workloads" / "public_week1"
    cache_dir = dataset_root / "hf_cache"

    dolly_dir = dataset_root / "databricks_dolly_15k"
    cnn_dir = dataset_root / "ccdv_cnn_dailymail"
    for d in [dolly_dir, cnn_dir, workload_root, cache_dir]:
        d.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(Path(args.state_path), args.model_name)

    print("Loading dataset: databricks/databricks-dolly-15k ...")
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train", cache_dir=str(cache_dir))

    short_pool = []
    mid_pool = []

    for i, ex in enumerate(dolly):
        instruction = (ex.get("instruction") or "").strip()
        context = (ex.get("context") or "").strip()
        category = ex.get("category")

        if not instruction:
            continue

        short_text = instruction
        short_len = token_len(tokenizer, short_text)
        if short_len <= args.short_max:
            short_pool.append(
                {
                    "source": "databricks/databricks-dolly-15k",
                    "source_id": f"dolly_train_{i}",
                    "category": category,
                    "text": short_text,
                    "token_len": short_len,
                }
            )

        if context:
            mid_text = f"{instruction}\n\nContext:\n{context}\n\nPlease answer based on the context."
        else:
            mid_text = f"{instruction}\n\nPlease give a detailed answer with reasoning."
        mid_len = token_len(tokenizer, mid_text)
        if args.mid_min <= mid_len <= args.mid_max:
            mid_pool.append(
                {
                    "source": "databricks/databricks-dolly-15k",
                    "source_id": f"dolly_train_{i}",
                    "category": category,
                    "text": mid_text,
                    "token_len": mid_len,
                }
            )

    print(f"Dolly pools: short={len(short_pool)}, mid={len(mid_pool)}")

    print("Loading dataset: ccdv/cnn_dailymail (3.0.0) ...")
    cnn = load_dataset("ccdv/cnn_dailymail", "3.0.0", split="train", cache_dir=str(cache_dir), trust_remote_code=True)

    target_long_pool = max(args.num_long * args.long_pool_multiplier, args.num_long)
    long_pool = []

    for i, ex in enumerate(cnn):
        article = (ex.get("article") or "").strip()
        if not article:
            continue
        long_text = (
            "Read the following news article and provide a concise but complete summary. "
            "Focus on key events, actors, and outcomes.\n\n"
            f"Article:\n{article}\n\nSummary:"
        )
        l = token_len(tokenizer, long_text)
        if args.long_min <= l <= args.long_max:
            long_pool.append(
                {
                    "source": "ccdv/cnn_dailymail",
                    "source_id": f"cnn_train_{i}",
                    "text": long_text,
                    "token_len": l,
                }
            )
            if len(long_pool) >= target_long_pool:
                break

    print(f"CNN/DM long pool={len(long_pool)} (target pool={target_long_pool})")

    if len(short_pool) < args.num_short:
        raise RuntimeError(f"short pool not enough: {len(short_pool)} < {args.num_short}")
    if len(mid_pool) < args.num_mid:
        raise RuntimeError(f"mid pool not enough: {len(mid_pool)} < {args.num_mid}")
    if len(long_pool) < args.num_long:
        raise RuntimeError(f"long pool not enough: {len(long_pool)} < {args.num_long}")

    short_rows = rng.sample(short_pool, args.num_short)
    mid_rows = rng.sample(mid_pool, args.num_mid)
    long_rows = rng.sample(long_pool, args.num_long)

    for idx, row in enumerate(short_rows):
        row["prompt_id"] = f"short_{idx:03d}"
        row["split"] = "short"
    for idx, row in enumerate(mid_rows):
        row["prompt_id"] = f"mid_{idx:03d}"
        row["split"] = "mid"
    for idx, row in enumerate(long_rows):
        row["prompt_id"] = f"long_{idx:03d}"
        row["split"] = "long"

    dump_jsonl(workload_root / "prompts_short.jsonl", short_rows)
    dump_jsonl(workload_root / "prompts_mid.jsonl", mid_rows)
    dump_jsonl(workload_root / "prompts_long.jsonl", long_rows)

    dump_jsonl(dolly_dir / "selected_short_source.jsonl", short_rows)
    dump_jsonl(dolly_dir / "selected_mid_source.jsonl", mid_rows)
    dump_jsonl(cnn_dir / "selected_long_source.jsonl", long_rows)

    (dataset_root / "README.txt").write_text(
        "Public datasets used for Week1 baseline\n"
        "- databricks/databricks-dolly-15k -> short/mid\n"
        "- ccdv/cnn_dailymail (3.0.0) -> long\n"
        "Generated workload files are in data/workloads/public_week1\n",
        encoding="utf-8",
    )

    print("Done.")
    print(f"Workload files written to: {workload_root}")


if __name__ == "__main__":
    main()
