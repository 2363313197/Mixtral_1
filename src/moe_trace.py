import json
import time
from pathlib import Path
from threading import Lock
from typing import Dict, Optional, Sequence, Set

import torch


class MoeTraceLogger:
    def __init__(
        self,
        path: str,
        max_tokens_per_layer: int = 64,
        routing_event_mode: str = "expanded",
    ):
        if routing_event_mode not in {"nested", "expanded"}:
            raise ValueError(
                f"routing_event_mode must be 'nested' or 'expanded', got {routing_event_mode}"
            )

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("a", encoding="utf-8")
        self._lock = Lock()
        self._request_id = 0
        self._generation_id = 0
        self.max_tokens_per_layer = max_tokens_per_layer
        self.routing_event_mode = routing_event_mode
        self._prev_active_by_layer: Dict[int, Set[int]] = {}

    def close(self) -> None:
        with self._lock:
            if not self._fp.closed:
                self._fp.flush()
                self._fp.close()

    def _next_request_id(self) -> int:
        with self._lock:
            self._request_id += 1
            return self._request_id

    def _next_generation_id(self) -> int:
        with self._lock:
            self._generation_id += 1
            return self._generation_id

    def _write_event(self, event: dict) -> None:
        with self._lock:
            self._fp.write(json.dumps(event, ensure_ascii=True) + "\n")
            self._fp.flush()

    def log_generation_context(
        self,
        input_text: str,
        input_token_count: int,
        max_new_tokens: int,
    ) -> int:
        generation_id = self._next_generation_id()
        self._write_event(
            {
                "event": "generation_context",
                "ts_unix": time.time(),
                "generation_id": generation_id,
                "input_text": input_text,
                "input_token_count": int(input_token_count),
                "max_new_tokens": int(max_new_tokens),
            }
        )
        return generation_id

    def log_generation_token(
        self,
        decode_round: int,
        token_index: int,
        token_id: int,
        token_text: str,
        generation_id: Optional[int] = None,
    ) -> None:
        self._write_event(
            {
                "event": "generation_token",
                "ts_unix": time.time(),
                "generation_id": generation_id,
                "phase": "decode",
                "decode_round": int(decode_round),
                "token_index": int(token_index),
                "token_id": int(token_id),
                "token_text": token_text,
            }
        )

    def log_prefetch(
        self,
        request_id: Optional[int],
        layer_id: int,
        phase: str,
        policy: str,
        budget: int,
        predicted_experts: Sequence[int],
        issued_experts: Sequence[int],
        loaded_experts: Sequence[int],
        evicted_experts: Sequence[int],
        useful_count: Optional[int] = None,
        wasted_count: Optional[int] = None,
        prefetch_time_ms: Optional[float] = None,
    ) -> None:
        self._write_event(
            {
                "event": "prefetch",
                "ts_unix": time.time(),
                "request_id": request_id,
                "layer_id": int(layer_id),
                "phase": phase,
                "policy": policy,
                "budget": int(budget),
                "predicted_experts": [int(x) for x in predicted_experts],
                "prefetch_issued": len(issued_experts),
                "prefetch_loaded": len(loaded_experts),
                "prefetch_evicted": len(evicted_experts),
                "issued_experts": [int(x) for x in issued_experts],
                "loaded_experts": [int(x) for x in loaded_experts],
                "evicted_experts": [int(x) for x in evicted_experts],
                "prefetch_useful": useful_count,
                "prefetch_wasted": wasted_count,
                "prefetch_time_ms": prefetch_time_ms,
            }
        )

    @staticmethod
    def _jaccard(a: Set[int], b: Set[int]) -> float:
        union = a | b
        if not union:
            return 1.0
        return len(a & b) / len(union)

    def log_routing(
        self,
        layer_id: int,
        batch_size: int,
        sequence_length: int,
        selected_experts: torch.Tensor,
        routing_weights: torch.Tensor,
        active_experts: Sequence[int],
        phase: Optional[str] = None,
    ) -> int:
        request_id = self._next_request_id()

        selected_cpu = selected_experts.detach().to("cpu")
        weights_cpu = routing_weights.detach().to("cpu")
        num_tokens = int(selected_cpu.shape[0])
        max_rows = min(num_tokens, self.max_tokens_per_layer)
        phase_value = phase if phase is not None else ("prefill" if sequence_length > 1 else "decode")

        token_routes = []
        for token_idx in range(max_rows):
            token_routes.append(
                {
                    "token_index_flat": token_idx,
                    "batch_index": token_idx // sequence_length,
                    "position_in_sequence": token_idx % sequence_length,
                    "experts": [int(x) for x in selected_cpu[token_idx].tolist()],
                    "weights": [float(x) for x in weights_cpu[token_idx].tolist()],
                }
            )

        current_active = set(int(x) for x in active_experts)
        prev_active = self._prev_active_by_layer.get(layer_id)
        jaccard_with_prev = None
        retention_from_prev = None
        if prev_active is not None:
            jaccard_with_prev = self._jaccard(prev_active, current_active)
            retention_from_prev = (
                1.0
                if len(prev_active) == 0
                else len(prev_active & current_active) / len(prev_active)
            )
        self._prev_active_by_layer[layer_id] = current_active

        summary_event = {
            "event": "routing" if self.routing_event_mode == "nested" else "routing_summary",
            "ts_unix": time.time(),
            "request_id": request_id,
            "phase": phase_value,
            "layer_id": int(layer_id),
            "batch_size": int(batch_size),
            "sequence_length": int(sequence_length),
            "num_tokens": num_tokens,
            "top_k": int(selected_cpu.shape[-1]),
            "active_experts": sorted(current_active),
            "active_expert_count": len(current_active),
            "active_set_jaccard_with_prev": jaccard_with_prev,
            "active_set_retention_from_prev": retention_from_prev,
            "logged_token_rows": max_rows,
            "truncated_tokens": max(0, num_tokens - max_rows),
        }

        if self.routing_event_mode == "nested":
            summary_event["token_routes"] = token_routes
            self._write_event(summary_event)
            return request_id

        self._write_event(summary_event)

        ts = time.time()
        for row in token_routes:
            self._write_event(
                {
                    "event": "routing_token",
                    "ts_unix": ts,
                    "request_id": request_id,
                    "phase": phase_value,
                    "layer_id": int(layer_id),
                    **row,
                }
            )
        return request_id

    def log_cache(
        self,
        request_id: Optional[int],
        layer_id: int,
        expert_idx: int,
        cache_hit: bool,
        did_load: bool,
        evicted_expert_idx: Optional[int],
        phase: Optional[str] = None,
    ) -> None:
        event = {
            "event": "cache",
            "ts_unix": time.time(),
            "request_id": request_id,
            "phase": phase,
            "layer_id": int(layer_id),
            "expert_idx": int(expert_idx),
            "cache_hit": bool(cache_hit),
            "cache_miss": not bool(cache_hit),
            "did_load": bool(did_load),
            "evicted_expert_idx": (
                None if evicted_expert_idx is None else int(evicted_expert_idx)
            ),
        }
        self._write_event(event)
