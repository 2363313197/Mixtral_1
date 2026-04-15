import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


POLICIES = ("none", "prev_active", "hotk")
WORKLOADS = ("short", "mid", "long")


def safe_mean(values):
    xs = [x for x in values if x is not None]
    return mean(xs) if xs else None


def fmt(value, digits=4):
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def parse_moe(path: Path):
    stats = {
        "cache_hit": 0,
        "cache_miss": 0,
        "cache_load": 0,
        "prefetch_eval_events": 0,
        "prefetch_useful": 0,
        "prefetch_wasted": 0,
        "prefetch_issue_events": 0,
        "prefetch_issued": 0,
        "prefetch_loaded": 0,
        "prefetch_evicted": 0,
        "prefetch_time_ms": [],
        "decode_rounds": 0,
    }
    layer_stats = defaultdict(lambda: {
        "prefetch_eval_events": 0,
        "prefetch_useful": 0,
        "prefetch_wasted": 0,
        "prefetch_issue_events": 0,
        "prefetch_loaded": 0,
        "prefetch_evicted": 0,
        "prefetch_time_ms": [],
        "decode_steps": 0,
        "evicted": 0,
        "evicted_reused_next": 0,
    })
    decode_active_by_layer = defaultdict(list)
    pending_evictions = defaultdict(list)

    with path.open('r', encoding='utf-8') as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue

            kind = event.get('event')
            phase = event.get('phase')
            layer = event.get('layer_id')

            if kind == 'cache' and phase == 'decode':
                if event.get('cache_hit'):
                    stats['cache_hit'] += 1
                if event.get('cache_miss'):
                    stats['cache_miss'] += 1
                if event.get('did_load'):
                    stats['cache_load'] += 1
                ev = event.get('evicted_expert_idx')
                if layer is not None and ev is not None:
                    pending_evictions[layer].append(int(ev))
                    layer_stats[layer]['evicted'] += 1
                continue

            if kind == 'routing_summary' and phase == 'decode' and layer is not None:
                active = set(int(x) for x in event.get('active_experts', []))
                decode_active_by_layer[layer].append(active)
                layer_stats[layer]['decode_steps'] += 1
                if pending_evictions[layer]:
                    for ev in pending_evictions[layer]:
                        if ev in active:
                            layer_stats[layer]['evicted_reused_next'] += 1
                    pending_evictions[layer].clear()
                continue

            if kind == 'prefetch' and phase == 'decode' and layer is not None:
                useful = event.get('prefetch_useful')
                wasted = event.get('prefetch_wasted')
                if useful is not None or wasted is not None:
                    stats['prefetch_eval_events'] += 1
                    stats['prefetch_useful'] += int(useful or 0)
                    stats['prefetch_wasted'] += int(wasted or 0)
                    layer_stats[layer]['prefetch_eval_events'] += 1
                    layer_stats[layer]['prefetch_useful'] += int(useful or 0)
                    layer_stats[layer]['prefetch_wasted'] += int(wasted or 0)
                issued = int(event.get('prefetch_issued') or 0)
                loaded = int(event.get('prefetch_loaded') or 0)
                evicted = int(event.get('prefetch_evicted') or 0)
                t_ms = event.get('prefetch_time_ms')
                if issued or loaded or evicted or t_ms is not None:
                    stats['prefetch_issue_events'] += 1
                    stats['prefetch_issued'] += issued
                    stats['prefetch_loaded'] += loaded
                    stats['prefetch_evicted'] += evicted
                    layer_stats[layer]['prefetch_issue_events'] += 1
                    layer_stats[layer]['prefetch_loaded'] += loaded
                    layer_stats[layer]['prefetch_evicted'] += evicted
                    if t_ms is not None:
                        stats['prefetch_time_ms'].append(float(t_ms))
                        layer_stats[layer]['prefetch_time_ms'].append(float(t_ms))
                continue

    return stats, layer_stats


def summarize_policy(base_dir: Path, policy: str, limit: int):
    policy_stats = []
    layer_rollup = defaultdict(lambda: defaultdict(list))
    for workload in WORKLOADS:
        if policy == 'none':
            path = base_dir / 'week1' / 'run_50x3' / f'moe_{workload}_{limit}_realtime.jsonl'
        else:
            path = base_dir / 'week2' / f'run_{limit}x3_{policy}' / f'moe_{workload}_{limit}_{policy}.jsonl'
        if not path.exists():
            continue
        stats, layer_stats = parse_moe(path)
        stats['workload'] = workload
        policy_stats.append(stats)
        for layer, row in layer_stats.items():
            for k, v in row.items():
                if isinstance(v, list):
                    layer_rollup[layer][k].extend(v)
                else:
                    layer_rollup[layer][k].append(v)
    return policy_stats, layer_rollup


def aggregate_policy_rows(rows):
    out = {}
    hit = sum(r['cache_hit'] for r in rows)
    miss = sum(r['cache_miss'] for r in rows)
    useful = sum(r['prefetch_useful'] for r in rows)
    wasted = sum(r['prefetch_wasted'] for r in rows)
    loaded = sum(r['prefetch_loaded'] for r in rows)
    evicted = sum(r['prefetch_evicted'] for r in rows)
    out['cache_hit_rate'] = (hit / (hit + miss)) if (hit + miss) else None
    out['prefetch_precision'] = (useful / (useful + wasted)) if (useful + wasted) else None
    out['prefetch_useful_per_loaded'] = (useful / loaded) if loaded else None
    issue_events = sum(r['prefetch_issue_events'] for r in rows)
    out['prefetch_loaded_per_event'] = (loaded / issue_events) if issue_events else None
    out['prefetch_evicted_per_event'] = (evicted / issue_events) if issue_events else None
    out['prefetch_time_ms_mean'] = safe_mean([t for r in rows for t in r['prefetch_time_ms']])
    out['prefetch_time_ms_p95_proxy'] = None
    all_times = sorted(t for r in rows for t in r['prefetch_time_ms'])
    if all_times:
        idx = int(round((len(all_times) - 1) * 0.95))
        out['prefetch_time_ms_p95_proxy'] = all_times[idx]
    return out


def main():
    ap = argparse.ArgumentParser(description='Analyze week2 prefetch behavior from MoeTrace logs')
    ap.add_argument('--base-dir', default='/hy-tmp/mixtral-offloading/data/experiments')
    ap.add_argument('--limit', type=int, default=50)
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    print('=== Week2 Prefetch Diagnostics ===')
    print("Note: old logs do not contain prefetch_time_ms; that field will appear after re-running with the new logger patch.\n")

    for policy in POLICIES:
        rows, layer_rollup = summarize_policy(base_dir, policy, args.limit)
        if not rows:
            continue
        agg = aggregate_policy_rows(rows)
        print(f'[{policy}]')
        print(
            'cache_hit_rate=' + fmt(agg['cache_hit_rate']) +
            ' prefetch_precision=' + fmt(agg['prefetch_precision']) +
            ' useful_per_loaded=' + fmt(agg['prefetch_useful_per_loaded']) +
            ' loaded_per_event=' + fmt(agg['prefetch_loaded_per_event']) +
            ' evicted_per_event=' + fmt(agg['prefetch_evicted_per_event']) +
            ' prefetch_time_ms_mean=' + fmt(agg['prefetch_time_ms_mean'])
        )
        for row in rows:
            useful = row['prefetch_useful']
            wasted = row['prefetch_wasted']
            precision = (useful / (useful + wasted)) if (useful + wasted) else None
            print(
                f"  {row['workload']}: useful={useful} wasted={wasted} "
                f"loaded={row['prefetch_loaded']} evicted={row['prefetch_evicted']} "
                f"precision={fmt(precision)}"
            )

        scored_layers = []
        for layer, values in layer_rollup.items():
            useful = sum(values['prefetch_useful'])
            wasted = sum(values['prefetch_wasted'])
            evicted = sum(values['evicted'])
            reused = sum(values['evicted_reused_next'])
            precision = (useful / (useful + wasted)) if (useful + wasted) else None
            reuse_rate = (reused / evicted) if evicted else None
            scored_layers.append((layer, precision, reuse_rate, useful, wasted, evicted, reused))

        if policy != 'none' and scored_layers:
            best_layers = sorted(scored_layers, key=lambda x: (-1 if x[1] is None else -x[1], x[0]))[:6]
            risky_layers = sorted(scored_layers, key=lambda x: (-1 if x[2] is None else -x[2], x[0]))[:6]
            print('  best precision layers: ' + ', '.join(
                f"L{layer}:prec={fmt(prec)} useful={useful} wasted={wasted}"
                for layer, prec, _rr, useful, wasted, _ev, _re in best_layers
            ))
            print('  highest eviction->next reuse layers: ' + ', '.join(
                f"L{layer}:reuse={fmt(rr)} ev={ev} reused={re}"
                for layer, _prec, rr, _u, _w, ev, re in risky_layers
            ))
        print()


if __name__ == '__main__':
    main()
