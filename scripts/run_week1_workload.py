import argparse
import sys
import json
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from types import SimpleNamespace

from run_local import generate_reply, load_model_and_tokenizer


def parse_args():
    p = argparse.ArgumentParser(description="Run Week1 workload JSONL with one model load.")
    p.add_argument("--input-jsonl", required=True, help="Path to prompts_*.jsonl")
    p.add_argument("--output-jsonl", required=True, help="Path to write model outputs")
    p.add_argument("--limit", type=int, default=None, help="Run only first N prompts")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--state-path", default="/hy-tmp/Mixtral-8x7B-Instruct-v0.1-offloading-demo")
    p.add_argument("--model-name", default="mistralai/Mixtral-8x7B-Instruct-v0.1")
    p.add_argument("--offload-per-layer", type=int, default=4)
    p.add_argument("--prefetch-policy", choices=("none", "prev_active", "hotk"), default="none")
    p.add_argument("--prefetch-budget", type=int, default=2)
    p.add_argument("--prefetch-layers", default=None)
    p.add_argument("--prefetch-eviction-aware", action="store_true")
    p.add_argument("--moe-log-path", default=None)
    p.add_argument("--moe-max-tokens-per-layer-log", type=int, default=100000)
    p.add_argument("--moe-routing-event-mode", choices=("expanded", "nested"), default="expanded")
    p.add_argument("--overwrite", action="store_true", help="Overwrite output if exists")
    return p.parse_args()


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main():
    args = parse_args()
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)

    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists, pass --overwrite to replace: {output_path}")

    prompts = read_jsonl(input_path)
    if args.limit is not None:
        prompts = prompts[: args.limit]
    if not prompts:
        raise RuntimeError("No prompts to run.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Reuse run_local loading/generation path so logging fields remain consistent.
    model_args = SimpleNamespace(
        state_path=args.state_path,
        model_name=args.model_name,
        prompt=None,
        chat=False,
        offload_per_layer=args.offload_per_layer,
        prefetch_policy=args.prefetch_policy,
        prefetch_budget=args.prefetch_budget,
        prefetch_layers=args.prefetch_layers,
        prefetch_eviction_aware=args.prefetch_eviction_aware,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        moe_log_path=args.moe_log_path,
        moe_max_tokens_per_layer_log=args.moe_max_tokens_per_layer_log,
        moe_routing_event_mode=args.moe_routing_event_mode,
    )

    model, tokenizer, device, moe_logger = load_model_and_tokenizer(model_args)
    try:
        with output_path.open("w", encoding="utf-8") as fout:
            total = len(prompts)
            print(f"Running {total} prompts from {input_path}")
            for idx, row in enumerate(prompts):
                prompt_text = row.get("text", "")
                start = time.perf_counter()
                reply = generate_reply(
                    model,
                    tokenizer,
                    device,
                    [{"role": "user", "content": prompt_text}],
                    model_args,
                    moe_logger=moe_logger,
                )
                latency = time.perf_counter() - start

                rec = {
                    "run_index": idx,
                    "prompt_id": row.get("prompt_id"),
                    "split": row.get("split"),
                    "source": row.get("source"),
                    "source_id": row.get("source_id"),
                    "input_token_len": row.get("token_len"),
                    "prompt_text": prompt_text,
                    "reply_text": reply,
                    "latency_sec": latency,
                    "max_new_tokens": args.max_new_tokens,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[{idx + 1}/{total}] prompt_id={rec['prompt_id']} latency={latency:.3f}s")
    finally:
        if moe_logger is not None:
            moe_logger.close()

    print(f"Done. Outputs: {output_path}")
    if args.moe_log_path:
        print(f"MoE logs: {args.moe_log_path}")


if __name__ == "__main__":
    main()
