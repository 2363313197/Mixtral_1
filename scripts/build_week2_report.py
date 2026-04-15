import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def q(values, p):
    if not values:
        return None
    xs = sorted(values)
    i = int(round((len(xs) - 1) * p))
    return xs[i]


def parse_output_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_moe(path):
    gens = []
    cur = None

    layer_stats = defaultdict(lambda: {
        "hit": 0,
        "miss": 0,
        "load": 0,
        "evict": 0,
        "active": [],
        "jaccard": [],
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
                cur = {
                    "decode_deltas_ms": [],
                    "prev_ts": None,
                    "decode_tokens": 0,
                    "cache_hit": 0,
                    "cache_miss": 0,
                    "cache_load": 0,
                    "cache_evict": 0,
                    "prefetch_useful": 0,
                    "prefetch_wasted": 0,
                    "prefetch_issued": 0,
                    "prefetch_loaded": 0,
                    "decode_active_total": 0,
                }
                gens.append(cur)
                continue

            if cur is None:
                continue

            if ev == "generation_token":
                ts = e.get("ts_unix")
                if ts is not None:
                    if cur["prev_ts"] is not None and ts >= cur["prev_ts"]:
                        cur["decode_deltas_ms"].append((ts - cur["prev_ts"]) * 1000.0)
                    cur["prev_ts"] = ts
                cur["decode_tokens"] += 1
                continue

            if ev == "cache":
                layer = e.get("layer_id")
                if e.get("cache_hit"):
                    cur["cache_hit"] += 1
                    if layer is not None:
                        layer_stats[layer]["hit"] += 1
                if e.get("cache_miss"):
                    cur["cache_miss"] += 1
                    if layer is not None:
                        layer_stats[layer]["miss"] += 1
                if e.get("did_load"):
                    cur["cache_load"] += 1
                    if layer is not None:
                        layer_stats[layer]["load"] += 1
                if e.get("evicted_expert_idx") is not None:
                    cur["cache_evict"] += 1
                    if layer is not None:
                        layer_stats[layer]["evict"] += 1
                continue

            if ev == "routing_summary":
                layer = e.get("layer_id")
                if layer is not None:
                    if e.get("active_expert_count") is not None:
                        layer_stats[layer]["active"].append(float(e["active_expert_count"]))
                    if e.get("active_set_jaccard_with_prev") is not None:
                        layer_stats[layer]["jaccard"].append(float(e["active_set_jaccard_with_prev"]))
                if e.get("phase") == "decode" and e.get("active_expert_count") is not None:
                    cur["decode_active_total"] += int(e["active_expert_count"])
                continue

            if ev == "prefetch":
                cur["prefetch_issued"] += int(e.get("prefetch_issued") or 0)
                cur["prefetch_loaded"] += int(e.get("prefetch_loaded") or 0)
                if e.get("prefetch_useful") is not None:
                    cur["prefetch_useful"] += int(e.get("prefetch_useful") or 0)
                if e.get("prefetch_wasted") is not None:
                    cur["prefetch_wasted"] += int(e.get("prefetch_wasted") or 0)
                continue

    for g in gens:
        g.pop("prev_ts", None)
    return gens, layer_stats


def summarize_prompt(policy, workload, out_path, moe_path):
    outs = parse_output_rows(out_path)
    gens, layer_stats = parse_moe(moe_path)
    n = min(len(outs), len(gens))
    rows = []
    for i in range(n):
        o = outs[i]
        g = gens[i]
        deltas = g["decode_deltas_ms"]
        hit = g["cache_hit"]
        miss = g["cache_miss"]
        load = g["cache_load"]
        useful = g["prefetch_useful"]
        wasted = g["prefetch_wasted"]
        issued = g["prefetch_issued"]
        active_total = g["decode_active_total"]

        rows.append({
            "policy": policy,
            "workload": workload,
            "prompt_id": o.get("prompt_id"),
            "latency_sec": o.get("latency_sec"),
            "decode_tokens": g["decode_tokens"],
            "token_latency_mean_ms": mean(deltas) if deltas else None,
            "token_latency_p50_ms": q(deltas, 0.50),
            "token_latency_p95_ms": q(deltas, 0.95),
            "cache_hit_rate": (hit / (hit + miss)) if (hit + miss) else None,
            "load_per_token": (load / g["decode_tokens"]) if g["decode_tokens"] else None,
            "prefetch_precision": (useful / (useful + wasted)) if (useful + wasted) else None,
            "prefetch_recall": (useful / active_total) if active_total else None,
            "prefetch_issued": issued,
            "prefetch_useful": useful,
            "prefetch_wasted": wasted,
        })
    return rows, layer_stats


def m(vs):
    vals = [v for v in vs if v is not None]
    return mean(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week1-none-dir", default="/hy-tmp/mixtral-offloading/data/experiments/week1/run_50x3")
    ap.add_argument("--week2-dir", default="/hy-tmp/mixtral-offloading/data/experiments/week2")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--out-dir", default="/hy-tmp/mixtral-offloading/results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = []
    lim = args.limit

    none_dir = Path(args.week1_none_dir)
    for w in ["short", "mid", "long"]:
        specs.append(("none", w, none_dir / f"outputs_{w}_{lim}_realtime.jsonl", none_dir / f"moe_{w}_{lim}_realtime.jsonl"))

    for policy in ["prev_active", "hotk"]:
        pdir = Path(args.week2_dir) / f"run_{lim}x3_{policy}"
        for w in ["short", "mid", "long"]:
            specs.append((policy, w, pdir / f"outputs_{w}_{lim}_{policy}.jsonl", pdir / f"moe_{w}_{lim}_{policy}.jsonl"))

    prompt_rows = []
    layer_rows = []

    for policy, workload, op, mp in specs:
        if not op.exists() or not mp.exists():
            print(f"[WARN] missing: {policy} {workload} -> {op} or {mp}")
            continue
        rows, lstat = summarize_prompt(policy, workload, op, mp)
        prompt_rows.extend(rows)

        for layer in sorted(lstat.keys()):
            s = lstat[layer]
            h, m_, l, e = s["hit"], s["miss"], s["load"], s["evict"]
            layer_rows.append({
                "policy": policy,
                "workload": workload,
                "layer_id": layer,
                "hit_rate": (h / (h + m_)) if (h + m_) else None,
                "load": l,
                "eviction": e,
                "jaccard_prev_mean": mean(s["jaccard"]) if s["jaccard"] else None,
            })

    policy_agg = []
    by_policy = defaultdict(list)
    for r in prompt_rows:
        by_policy[r["policy"]].append(r)

    for p in ["none", "prev_active", "hotk"]:
        rows = by_policy.get(p, [])
        if not rows:
            continue
        policy_agg.append({
            "policy": p,
            "token_latency_mean_ms": m([r["token_latency_mean_ms"] for r in rows]),
            "cache_hit_rate": m([r["cache_hit_rate"] for r in rows]),
            "load_per_token": m([r["load_per_token"] for r in rows]),
            "prefetch_precision": m([r["prefetch_precision"] for r in rows]),
            "prefetch_recall": m([r["prefetch_recall"] for r in rows]),
        })

    cmp_csv = out_dir / "week2_policy_compare.csv"
    lyr_csv = out_dir / "week2_layer_compare.csv"
    sum_md = out_dir / "week2_summary.md"

    if policy_agg:
        with open(cmp_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(policy_agg[0].keys()))
            w.writeheader()
            w.writerows(policy_agg)

    if layer_rows:
        with open(lyr_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
            w.writeheader()
            w.writerows(layer_rows)

    with open(sum_md, "w", encoding="utf-8") as f:
        f.write("# Week2 Summary\n\n")
        f.write("## Policy Compare\n")
        for r in policy_agg:
            prec = "NA" if r["prefetch_precision"] is None else f"{r['prefetch_precision']:.4f}"
            rec = "NA" if r["prefetch_recall"] is None else f"{r['prefetch_recall']:.4f}"
            f.write(
                f"- {r['policy']}: token_latency_mean_ms={r['token_latency_mean_ms']:.2f}, "
                f"cache_hit_rate={r['cache_hit_rate']:.4f}, load_per_token={r['load_per_token']:.4f}, "
                f"prefetch_precision={prec}, prefetch_recall={rec}\n"
            )

        # quick winner heuristics
        if policy_agg:
            best_latency = min(policy_agg, key=lambda x: x["token_latency_mean_ms"] if x["token_latency_mean_ms"] is not None else 1e18)
            best_hit = max(policy_agg, key=lambda x: x["cache_hit_rate"] if x["cache_hit_rate"] is not None else -1)
            f.write("\n## Quick Conclusion\n")
            f.write(f"- Best latency policy: {best_latency['policy']}\n")
            f.write(f"- Best cache hit policy: {best_hit['policy']}\n")

    print(f"written: {cmp_csv}")
    print(f"written: {lyr_csv}")
    print(f"written: {sum_md}")
    print(f"prompt_rows={len(prompt_rows)}, layer_rows={len(layer_rows)}")


if __name__ == "__main__":
    main()
