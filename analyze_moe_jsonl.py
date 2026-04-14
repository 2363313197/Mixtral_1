import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def parse_args():
    p = argparse.ArgumentParser(description="Analyze MoE JSONL trace")
    p.add_argument("--log", required=True, help="Path to moe_*.jsonl")
    p.add_argument("--simple", action="store_true", help="Print only compact baseline metrics")
    return p.parse_args()


def pct(a, b):
    return (a / b * 100.0) if b else 0.0


def quantile(values, q):
    if not values:
        return None
    xs = sorted(values)
    pos = int(round((len(xs) - 1) * q))
    return xs[pos]


def summarize_lat(values):
    if not values:
        return "None"
    p50 = quantile(values, 0.50)
    p95 = quantile(values, 0.95)
    return f"min/avg/p50/p95/max(ms)={min(values):.2f}/{mean(values):.2f}/{p50:.2f}/{p95:.2f}/{max(values):.2f}"


def main():
    args = parse_args()
    path = Path(args.log)
    if not path.exists():
        raise FileNotFoundError(path)

    layer_active_counts = defaultdict(list)
    layer_jaccard = defaultdict(list)
    layer_cache = defaultdict(lambda: {"hit": 0, "miss": 0, "load": 0, "evict": 0})
    expert_freq = Counter()
    token_groups = defaultdict(list)  # key=(req,layer,phase)
    summaries_by_layer_phase = defaultdict(list)  # (layer,phase)->[(req_id, active_set)]
    evicted_by_key = defaultdict(set)  # (req,layer,phase)->{expert}

    sample_idx = -1
    sample_token_ts = defaultdict(list)
    event_counter = Counter()

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue

            event = e.get("event")
            event_counter[event] += 1

            if event == "generation_context":
                sample_idx += 1
                continue

            if event == "generation_token":
                if sample_idx >= 0 and e.get("ts_unix") is not None and e.get("token_index") is not None:
                    sample_token_ts[sample_idx].append((int(e["token_index"]), float(e["ts_unix"])))
                continue

            if event in ("routing_summary", "routing"):
                req = e.get("request_id")
                layer = e.get("layer_id")
                phase = e.get("phase")
                if req is None or layer is None:
                    continue

                if e.get("active_expert_count") is not None:
                    layer_active_counts[layer].append(e["active_expert_count"])
                if e.get("active_set_jaccard_with_prev") is not None:
                    layer_jaccard[layer].append(e["active_set_jaccard_with_prev"])

                summaries_by_layer_phase[(layer, phase)].append((req, set(e.get("active_experts") or [])))

                if event == "routing":
                    routes = e.get("token_routes") or []
                    key = (req, layer, phase)
                    for tr in routes:
                        experts = tr.get("experts") or []
                        token_groups[key].append(set(experts))
                        for ex in experts:
                            expert_freq[ex] += 1
                continue

            if event == "routing_token":
                req = e.get("request_id")
                layer = e.get("layer_id")
                phase = e.get("phase")
                if req is None or layer is None:
                    continue
                experts = e.get("experts") or []
                token_groups[(req, layer, phase)].append(set(experts))
                for ex in experts:
                    expert_freq[ex] += 1
                continue

            if event == "cache":
                req = e.get("request_id")
                layer = e.get("layer_id")
                phase = e.get("phase")
                if layer is None:
                    continue
                if e.get("cache_hit"):
                    layer_cache[layer]["hit"] += 1
                if e.get("cache_miss"):
                    layer_cache[layer]["miss"] += 1
                if e.get("did_load"):
                    layer_cache[layer]["load"] += 1
                ev = e.get("evicted_expert_idx")
                if ev is not None:
                    layer_cache[layer]["evict"] += 1
                    if req is not None:
                        evicted_by_key[(req, layer, phase)].add(ev)
                continue

    # token reuse
    overlap_pairs = 0
    total_pairs = 0
    for sets in token_groups.values():
        n = len(sets)
        for i in range(n):
            for j in range(i + 1, n):
                total_pairs += 1
                if sets[i] & sets[j]:
                    overlap_pairs += 1

    # decode token latency
    all_decode_deltas_ms = []
    for idx in sorted(sample_token_ts.keys()):
        arr = sorted(sample_token_ts[idx], key=lambda x: x[0])
        ts = [t for _, t in arr]
        deltas = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts)) if ts[i] >= ts[i - 1]]
        all_decode_deltas_ms.extend(deltas)

    # eviction reuse in next routing step, same layer+phase
    ev_total = 0
    ev_reuse = 0
    for (layer, phase), seq in summaries_by_layer_phase.items():
        seq = sorted(seq, key=lambda x: x[0])
        for i in range(len(seq) - 1):
            req, _active = seq[i]
            _next_req, next_active = seq[i + 1]
            evicted = evicted_by_key.get((req, layer, phase), set())
            for ex in evicted:
                ev_total += 1
                if ex in next_active:
                    ev_reuse += 1

    total_hit = sum(v["hit"] for v in layer_cache.values())
    total_miss = sum(v["miss"] for v in layer_cache.values())
    total_load = sum(v["load"] for v in layer_cache.values())
    total_evict = sum(v["evict"] for v in layer_cache.values())

    # stability ranking
    layer_jaccard_mean = {}
    for layer, vals in layer_jaccard.items():
        if vals:
            layer_jaccard_mean[layer] = mean(vals)

    top_hot = expert_freq.most_common(3)
    total_assign = sum(expert_freq.values())

    if args.simple:
        print(f"log={path}")
        print(f"samples={event_counter.get('generation_context', 0)}")
        print(
            f"cache_hit_rate={pct(total_hit, total_hit + total_miss):.2f}% "
            f"(hit={total_hit}, miss={total_miss}, load={total_load}, evict={total_evict})"
        )
        print(
            f"token_reuse_overlap={pct(overlap_pairs, total_pairs):.2f}% "
            f"({overlap_pairs}/{total_pairs})"
        )
        print(f"decode_latency_{summarize_lat(all_decode_deltas_ms)}")
        if top_hot:
            hot_str = ", ".join([f"E{e}:{pct(c,total_assign):.2f}%" for e, c in top_hot])
            print(f"hot_experts_top3={hot_str}")
        else:
            print("hot_experts_top3=None")

        if layer_jaccard_mean:
            best = sorted(layer_jaccard_mean.items(), key=lambda x: x[1], reverse=True)[:3]
            worst = sorted(layer_jaccard_mean.items(), key=lambda x: x[1])[:3]
            print("stable_layers_top3=" + ", ".join([f"L{k}:{v:.3f}" for k, v in best]))
            print("unstable_layers_top3=" + ", ".join([f"L{k}:{v:.3f}" for k, v in worst]))
        else:
            print("stable_layers_top3=None")
            print("unstable_layers_top3=None")

        print(
            f"evict_reuse_next_step={pct(ev_reuse, ev_total):.2f}% "
            f"({ev_reuse}/{ev_total})"
        )
        return

    print(f"log: {path}")
    print(f"event_counts: {dict(event_counter)}")
    print(f"samples(generation_context): {event_counter.get('generation_context', 0)}")

    print("\n[Cache Summary]")
    print(
        f"hit={total_hit} miss={total_miss} load={total_load} evict={total_evict} "
        f"hit_rate={pct(total_hit, total_hit + total_miss):.2f}%"
    )

    print("\n[Per-layer Stability]")
    for layer in sorted(set(layer_active_counts.keys()) | set(layer_jaccard.keys())):
        ac = layer_active_counts.get(layer, [])
        jv = layer_jaccard.get(layer, [])
        ac_mean = mean(ac) if ac else 0.0
        j_mean = mean(jv) if jv else None
        if j_mean is None:
            print(f"L{layer}: active_mean={ac_mean:.2f}, jaccard_prev_mean=None")
        else:
            print(f"L{layer}: active_mean={ac_mean:.2f}, jaccard_prev_mean={j_mean:.4f}")

    print("\n[Expert Frequency Top-8]")
    for ex, c in expert_freq.most_common(8):
        print(f"E{ex}: {c} ({pct(c, total_assign):.2f}%)")

    print("\n[Token Reuse]")
    print(
        f"token-pair overlap rate (share >=1 expert): "
        f"{pct(overlap_pairs, total_pairs):.2f}% ({overlap_pairs}/{total_pairs})"
    )

    print("\n[Decode Token Latency Estimate (from generation_token.ts_unix)]")
    print(summarize_lat(all_decode_deltas_ms))

    print("\n[LRU Mis-eviction Proxy]")
    print(
        f"evicted expert reused in next routing step (same layer+phase): "
        f"{ev_reuse}/{ev_total} ({pct(ev_reuse, ev_total):.2f}%)"
    )


if __name__ == "__main__":
    main()
