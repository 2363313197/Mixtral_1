import argparse
import ast
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

HEADER_RE = re.compile(
    r"^\[request=(?P<request>\d+) round=(?P<round>\d+) phase=(?P<phase>\w+) layer=(?P<layer>\d+)/(?:\d+)\] "
    r"tokens=(?P<tokens>\d+) top_k=(?P<top_k>\d+) active=(?P<active>\[[^\]]*\]) jaccard_prev=(?P<jaccard>[^\s]+)$"
)
TOKEN_RE = re.compile(
    r"^\s+token@(?P<pos>\d+): experts=(?P<experts>\[[^\]]*\]) weights=(?P<weights>\[[^\]]*\])$"
)
CACHE_RE = re.compile(
    r"^\s+cache: hit=(?P<hit>\d+) miss=(?P<miss>\d+) load=(?P<load>\d+) evictions=(?P<evictions>\[[^\]]*\])$"
)


@dataclass
class Block:
    request_id: int
    round_id: int
    phase: str
    layer_1based: int
    tokens: int
    top_k: int
    active: List[int]
    jaccard_prev: Optional[float]
    token_experts: List[List[int]] = field(default_factory=list)
    cache_hit: int = 0
    cache_miss: int = 0
    cache_load: int = 0
    evictions: List[int] = field(default_factory=list)



def parse_args():
    p = argparse.ArgumentParser(description="Analyze expert usage patterns from moe_view.txt")
    p.add_argument("--input", default="./moe_view.txt", help="Path to moe_view.txt")
    p.add_argument("--topk-per-layer", type=int, default=3, help="Top-k hot experts to show per layer")
    return p.parse_args()



def parse_file(path: Path) -> List[Block]:
    blocks: List[Block] = []
    current: Optional[Block] = None

    for raw in path.read_text(encoding="utf-8").splitlines():
        m = HEADER_RE.match(raw)
        if m:
            if current is not None:
                blocks.append(current)
            j = m.group("jaccard")
            current = Block(
                request_id=int(m.group("request")),
                round_id=int(m.group("round")),
                phase=m.group("phase"),
                layer_1based=int(m.group("layer")),
                tokens=int(m.group("tokens")),
                top_k=int(m.group("top_k")),
                active=ast.literal_eval(m.group("active")),
                jaccard_prev=None if j == "None" else float(j),
            )
            continue

        if current is None:
            continue

        tm = TOKEN_RE.match(raw)
        if tm:
            current.token_experts.append(ast.literal_eval(tm.group("experts")))
            continue

        cm = CACHE_RE.match(raw)
        if cm:
            current.cache_hit = int(cm.group("hit"))
            current.cache_miss = int(cm.group("miss"))
            current.cache_load = int(cm.group("load"))
            current.evictions = ast.literal_eval(cm.group("evictions"))
            continue

    if current is not None:
        blocks.append(current)

    return blocks



def main():
    args = parse_args()
    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")

    blocks = parse_file(path)
    if not blocks:
        print("No routing blocks found.")
        return

    usage_global = Counter()
    usage_by_layer: Dict[int, Counter] = defaultdict(Counter)
    total_assignments = 0

    token_pairs_with_overlap = 0
    token_pairs_total = 0

    total_hit = total_miss = total_load = 0

    jaccard_by_layer: Dict[int, List[float]] = defaultdict(list)
    active_by_layer_round: Dict[Tuple[int, int], Set[int]] = {}

    evicted_reused_next_round = 0
    evicted_total = 0
    eviction_stats_by_layer: Dict[int, Dict[str, int]] = defaultdict(lambda: {"evicted": 0, "reused_next": 0})

    for b in blocks:
        for expert_list in b.token_experts:
            total_assignments += len(expert_list)
            for e in expert_list:
                usage_global[e] += 1
                usage_by_layer[b.layer_1based][e] += 1

        token_sets = [set(x) for x in b.token_experts]
        for i in range(len(token_sets)):
            for j in range(i + 1, len(token_sets)):
                token_pairs_total += 1
                if token_sets[i] & token_sets[j]:
                    token_pairs_with_overlap += 1

        total_hit += b.cache_hit
        total_miss += b.cache_miss
        total_load += b.cache_load

        if b.jaccard_prev is not None:
            jaccard_by_layer[b.layer_1based].append(b.jaccard_prev)

        active_by_layer_round[(b.layer_1based, b.round_id)] = set(b.active)

    for b in blocks:
        next_active = active_by_layer_round.get((b.layer_1based, b.round_id + 1))
        if next_active is None:
            continue
        for e in b.evictions:
            evicted_total += 1
            eviction_stats_by_layer[b.layer_1based]["evicted"] += 1
            if e in next_active:
                evicted_reused_next_round += 1
                eviction_stats_by_layer[b.layer_1based]["reused_next"] += 1

    print("=== Expert Frequency (Global) ===")
    for e, c in usage_global.most_common():
        pct = (c / total_assignments * 100.0) if total_assignments else 0.0
        print(f"expert {e}: {c} ({pct:.2f}%)")

    print("\n=== Per-Layer Hot Experts ===")
    for layer in sorted(usage_by_layer.keys()):
        layer_counter = usage_by_layer[layer]
        total_layer_assignments = sum(layer_counter.values())
        hot = layer_counter.most_common(args.topk_per_layer)
        hot_str = ", ".join(
            f"E{e}:{c}({(c / total_layer_assignments * 100.0 if total_layer_assignments else 0.0):.1f}%)"
            for e, c in hot
        )
        print(f"L{layer}: {hot_str}")

    print("\n=== Token Reuse Pattern ===")
    overlap_rate = (token_pairs_with_overlap / token_pairs_total * 100.0) if token_pairs_total else 0.0
    print(
        f"token-pair overlap rate (share >=1 expert): {overlap_rate:.2f}% "
        f"({token_pairs_with_overlap}/{token_pairs_total})"
    )

    print("\n=== Cache Summary (Approx) ===")
    hit_rate = (total_hit / (total_hit + total_miss) * 100.0) if (total_hit + total_miss) else 0.0
    print(f"cache hits={total_hit}, misses={total_miss}, loads={total_load}, hit_rate={hit_rate:.2f}%")

    print("\n=== Layer Stability (Jaccard Prev Mean) ===")
    layer_stability = []
    for layer, values in sorted(jaccard_by_layer.items()):
        if not values:
            continue
        mean_val = sum(values) / len(values)
        layer_stability.append((layer, mean_val, len(values)))
        print(f"layer {layer}: mean_jaccard_prev={mean_val:.4f} (n={len(values)})")

    if layer_stability:
        top_stable = sorted(layer_stability, key=lambda x: x[1], reverse=True)[:5]
        least_stable = sorted(layer_stability, key=lambda x: x[1])[:5]
        print("\nmost stable layers (top5): " + ", ".join(f"L{l}:{m:.3f}" for l, m, _ in top_stable))
        print("least stable layers (top5): " + ", ".join(f"L{l}:{m:.3f}" for l, m, _ in least_stable))

    print("\n=== LRU Hot-Expert Eviction Proxy ===")
    reuse_rate = (evicted_reused_next_round / evicted_total * 100.0) if evicted_total else 0.0
    print(
        f"evicted experts reused in next round same layer: "
        f"{evicted_reused_next_round}/{evicted_total} ({reuse_rate:.2f}%)"
    )

    print("\n=== Per-Layer Eviction->Reuse ===")
    for layer in sorted(eviction_stats_by_layer.keys()):
        ev = eviction_stats_by_layer[layer]["evicted"]
        rn = eviction_stats_by_layer[layer]["reused_next"]
        rr = (rn / ev * 100.0) if ev else 0.0
        print(f"L{layer}: evicted={ev}, reused_next={rn}, reused_rate={rr:.2f}%")


if __name__ == "__main__":
    main()
