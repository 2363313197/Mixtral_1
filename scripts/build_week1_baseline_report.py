import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def quantile(values, q):
    if not values:
        return None
    xs = sorted(values)
    idx = int(round((len(xs) - 1) * q))
    return xs[idx]


def safe_mean(values):
    return mean(values) if values else None


def parse_outputs(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def parse_moe_log(path):
    generations = []
    current = None

    layer_stats = defaultdict(lambda: {
        "active_counts": [],
        "jaccard": [],
        "hit": 0,
        "miss": 0,
        "load": 0,
        "evict": 0,
    })

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev = e.get("event")

            if ev == "generation_context":
                current = {
                    "generation_id": e.get("generation_id"),
                    "decode_token_count": 0,
                    "decode_deltas_ms": [],
                    "_prev_ts": None,
                    "cache_hit": 0,
                    "cache_miss": 0,
                    "cache_load": 0,
                    "cache_evict": 0,
                }
                generations.append(current)
                continue

            if current is None:
                continue

            if ev == "generation_token":
                ts = e.get("ts_unix")
                if ts is not None:
                    if current["_prev_ts"] is not None and ts >= current["_prev_ts"]:
                        current["decode_deltas_ms"].append((ts - current["_prev_ts"]) * 1000.0)
                    current["_prev_ts"] = ts
                current["decode_token_count"] += 1
                continue

            if ev == "cache":
                layer = e.get("layer_id")
                if e.get("cache_hit"):
                    current["cache_hit"] += 1
                    if layer is not None:
                        layer_stats[layer]["hit"] += 1
                if e.get("cache_miss"):
                    current["cache_miss"] += 1
                    if layer is not None:
                        layer_stats[layer]["miss"] += 1
                if e.get("did_load"):
                    current["cache_load"] += 1
                    if layer is not None:
                        layer_stats[layer]["load"] += 1
                if e.get("evicted_expert_idx") is not None:
                    current["cache_evict"] += 1
                    if layer is not None:
                        layer_stats[layer]["evict"] += 1
                continue

            if ev == "routing_summary":
                layer = e.get("layer_id")
                if layer is None:
                    continue
                a = e.get("active_expert_count")
                j = e.get("active_set_jaccard_with_prev")
                if a is not None:
                    layer_stats[layer]["active_counts"].append(float(a))
                if j is not None:
                    layer_stats[layer]["jaccard"].append(float(j))
                continue

    for g in generations:
        g.pop("_prev_ts", None)
    return generations, layer_stats


def aggregate_workload(workload, outputs_path, moe_path):
    outputs = parse_outputs(outputs_path)
    gens, layer_stats = parse_moe_log(moe_path)

    n = min(len(outputs), len(gens))
    if n == 0:
        return [], layer_stats

    prompt_rows = []
    for i in range(n):
        o = outputs[i]
        g = gens[i]
        d = g["decode_deltas_ms"]
        decode_token_count = g["decode_token_count"]
        total_cache = g["cache_hit"] + g["cache_miss"]

        prompt_rows.append({
            "workload": workload,
            "prompt_id": o.get("prompt_id"),
            "latency_sec": o.get("latency_sec"),
            "decode_token_count": decode_token_count,
            "token_latency_mean_ms": safe_mean(d),
            "token_latency_p50_ms": quantile(d, 0.50),
            "token_latency_p95_ms": quantile(d, 0.95),
            "cache_hit": g["cache_hit"],
            "cache_miss": g["cache_miss"],
            "cache_load": g["cache_load"],
            "cache_evict": g["cache_evict"],
            "cache_hit_rate": (g["cache_hit"] / total_cache) if total_cache else None,
            "load_per_token": (g["cache_load"] / decode_token_count) if decode_token_count else None,
        })

    return prompt_rows, layer_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default="/hy-tmp/mixtral-offloading/data/experiments/week1/run_50x3")
    ap.add_argument("--out-dir", default="/hy-tmp/mixtral-offloading/results")
    args = ap.parse_args()

    exp = Path(args.exp_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    specs = [
        ("short", exp / "outputs_short_50_realtime.jsonl", exp / "moe_short_50_realtime.jsonl"),
        ("mid", exp / "outputs_mid_50_realtime.jsonl", exp / "moe_mid_50_realtime.jsonl"),
        ("long", exp / "outputs_long_50_realtime.jsonl", exp / "moe_long_50_realtime.jsonl"),
    ]

    all_prompt_rows = []
    layer_rows = []

    for workload, out_path, moe_path in specs:
        if not out_path.exists() or not moe_path.exists():
            print(f"[WARN] missing files for {workload}, skip")
            continue

        prompt_rows, layer_stats = aggregate_workload(workload, out_path, moe_path)
        all_prompt_rows.extend(prompt_rows)

        for layer in sorted(layer_stats.keys()):
            s = layer_stats[layer]
            h, m, l, e = s["hit"], s["miss"], s["load"], s["evict"]
            total_cache = h + m
            layer_rows.append({
                "workload": workload,
                "layer_id": layer,
                "active_expert_count_mean": safe_mean(s["active_counts"]),
                "jaccard_prev_mean": safe_mean(s["jaccard"]),
                "cache_hit": h,
                "cache_miss": m,
                "cache_load": l,
                "cache_evict": e,
                "cache_hit_rate": (h / total_cache) if total_cache else None,
            })

    baseline_csv = out / "week1_baseline.csv"
    layer_csv = out / "week1_layer_stats.csv"
    summary_md = out / "week1_summary.md"

    if all_prompt_rows:
        with open(baseline_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_prompt_rows[0].keys()))
            w.writeheader()
            w.writerows(all_prompt_rows)

    if layer_rows:
        with open(layer_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
            w.writeheader()
            w.writerows(layer_rows)

    def summarize(rows):
        dmean = [r["token_latency_mean_ms"] for r in rows if r["token_latency_mean_ms"] is not None]
        hit = [r["cache_hit_rate"] for r in rows if r["cache_hit_rate"] is not None]
        lpt = [r["load_per_token"] for r in rows if r["load_per_token"] is not None]
        return {
            "n": len(rows),
            "token_latency_mean_ms": safe_mean(dmean),
            "token_latency_p50_of_prompt_mean_ms": quantile(dmean, 0.50) if dmean else None,
            "token_latency_p95_of_prompt_mean_ms": quantile(dmean, 0.95) if dmean else None,
            "cache_hit_rate_mean": safe_mean(hit),
            "load_per_token_mean": safe_mean(lpt),
        }

    by_workload = defaultdict(list)
    for r in all_prompt_rows:
        by_workload[r["workload"]].append(r)

    global_summary = summarize(all_prompt_rows)
    wk = {k: summarize(v) for k, v in by_workload.items()}

    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("# Week1 Baseline Summary\n\n")
        f.write("## Global (150 prompts)\n")
        f.write(f"- prompts: {global_summary['n']}\n")
        f.write(f"- avg token latency (ms): {global_summary['token_latency_mean_ms']:.2f}\n" if global_summary['token_latency_mean_ms'] is not None else "- avg token latency (ms): NA\n")
        f.write(f"- median(prompt mean token latency, ms): {global_summary['token_latency_p50_of_prompt_mean_ms']:.2f}\n" if global_summary['token_latency_p50_of_prompt_mean_ms'] is not None else "- median(prompt mean token latency, ms): NA\n")
        f.write(f"- p95(prompt mean token latency, ms): {global_summary['token_latency_p95_of_prompt_mean_ms']:.2f}\n" if global_summary['token_latency_p95_of_prompt_mean_ms'] is not None else "- p95(prompt mean token latency, ms): NA\n")
        f.write(f"- avg cache hit rate: {global_summary['cache_hit_rate_mean']:.4f}\n" if global_summary['cache_hit_rate_mean'] is not None else "- avg cache hit rate: NA\n")
        f.write(f"- avg load/token: {global_summary['load_per_token_mean']:.4f}\n\n" if global_summary['load_per_token_mean'] is not None else "- avg load/token: NA\n\n")

        f.write("## By Workload\n")
        for name in ["short", "mid", "long"]:
            s = wk.get(name)
            if not s:
                f.write(f"### {name}\n- no data\n")
                continue
            f.write(f"### {name}\n")
            f.write(f"- prompts: {s['n']}\n")
            f.write(f"- avg token latency (ms): {s['token_latency_mean_ms']:.2f}\n" if s['token_latency_mean_ms'] is not None else "- avg token latency (ms): NA\n")
            f.write(f"- avg cache hit rate: {s['cache_hit_rate_mean']:.4f}\n" if s['cache_hit_rate_mean'] is not None else "- avg cache hit rate: NA\n")
            f.write(f"- avg load/token: {s['load_per_token_mean']:.4f}\n\n" if s['load_per_token_mean'] is not None else "- avg load/token: NA\n\n")

    print(f"written: {baseline_csv}")
    print(f"written: {layer_csv}")
    print(f"written: {summary_md}")
    print(f"prompt_rows: {len(all_prompt_rows)}")
    print(f"layer_rows: {len(layer_rows)}")


if __name__ == "__main__":
    main()
