import argparse
import json
from collections import defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Pretty viewer for MoE trace JSONL")
    p.add_argument("--log", required=True, help="Path to moe trace jsonl")
    p.add_argument("--max-requests", type=int, default=20, help="Max request groups to print")
    p.add_argument("--max-tokens", type=int, default=16, help="Max routing_token lines per request to print")
    p.add_argument("--max-decode-rounds", type=int, default=200, help="Max decode rounds to print in output timeline")
    return p.parse_args()


def infer_phase(summary: dict) -> str:
    phase = summary.get("phase")
    if phase in {"prefill", "decode"}:
        return phase
    return "prefill" if int(summary.get("num_tokens", 0)) > 1 else "decode"


def main():
    args = parse_args()
    log_path = Path(args.log)
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    groups = defaultdict(lambda: {"summary": None, "tokens": [], "cache": []})
    generation_context = None
    generation_tokens = []

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            et = ev.get("event")

            if et == "generation_context":
                generation_context = ev
                continue
            if et == "generation_token":
                generation_tokens.append(ev)
                continue

            key = (ev.get("request_id"), ev.get("layer_id"))
            if et in {"routing", "routing_summary"}:
                groups[key]["summary"] = ev
            elif et == "routing_token":
                groups[key]["tokens"].append(ev)
            elif et == "cache":
                groups[key]["cache"].append(ev)

    if generation_context is not None:
        print("[generation_input]")
        print(f"  input_token_count={generation_context.get('input_token_count')} max_new_tokens={generation_context.get('max_new_tokens')}")
        print("  input_text:")
        for ln in str(generation_context.get("input_text", "")).splitlines():
            print(f"    {ln}")

    if generation_tokens:
        print("[generation_round_output]")
        by_round = defaultdict(list)
        for ev in generation_tokens:
            by_round[int(ev.get("decode_round", -1))].append(ev)
        for round_id in sorted(by_round.keys())[: args.max_decode_rounds]:
            toks = sorted(by_round[round_id], key=lambda x: int(x.get("token_index", 0)))
            token_text = "".join(t.get("token_text", "") for t in toks)
            token_ids = [int(t.get("token_id", -1)) for t in toks]
            print(f"  round={round_id} token_ids={token_ids} text={repr(token_text)}")

    if generation_context is not None or generation_tokens:
        print()

    ordered_keys = sorted(groups.keys(), key=lambda x: ((x[0] is None), x[0], x[1]))

    summary_layers = [
        groups[k]["summary"].get("layer_id")
        for k in ordered_keys
        if groups[k]["summary"] is not None and groups[k]["summary"].get("layer_id") is not None
    ]
    total_layers = (max(summary_layers) + 1) if summary_layers else 0

    round_by_key = {}
    round_idx = 0
    prev_layer_id = None
    for k in ordered_keys:
        s = groups[k]["summary"]
        if s is None:
            continue
        layer_id = int(s.get("layer_id"))
        if prev_layer_id is None or layer_id <= prev_layer_id:
            round_idx += 1
        round_by_key[k] = round_idx
        prev_layer_id = layer_id

    printed = 0
    for request_id, layer_id in ordered_keys:
        if printed >= args.max_requests:
            break
        g = groups[(request_id, layer_id)]
        s = g["summary"]
        if s is None:
            continue

        phase = infer_phase(s)
        round_id = round_by_key.get((request_id, layer_id))
        layer_1based = int(layer_id) + 1

        print(
            f"[request={request_id} round={round_id} phase={phase} layer={layer_1based}/{total_layers}] "
            f"tokens={s.get('num_tokens')} top_k={s.get('top_k')} "
            f"active={s.get('active_experts')} "
            f"jaccard_prev={s.get('active_set_jaccard_with_prev')}"
        )

        if s.get("event") == "routing":
            token_rows = s.get("token_routes", [])
            for row in token_rows[: args.max_tokens]:
                print(
                    f"  token@{row['position_in_sequence']}: experts={row['experts']} weights={row['weights']}"
                )
        else:
            for row in sorted(g["tokens"], key=lambda x: x["token_index_flat"])[: args.max_tokens]:
                print(
                    f"  token@{row['position_in_sequence']}: experts={row['experts']} weights={row['weights']}"
                )

        if g["cache"]:
            hit = sum(1 for x in g["cache"] if x.get("cache_hit"))
            miss = sum(1 for x in g["cache"] if x.get("cache_miss"))
            load = sum(1 for x in g["cache"] if x.get("did_load"))
            evict = [x.get("evicted_expert_idx") for x in g["cache"] if x.get("evicted_expert_idx") is not None]
            print(f"  cache: hit={hit} miss={miss} load={load} evictions={evict[:8]}")

        printed += 1


if __name__ == "__main__":
    main()
