import argparse
from pathlib import Path

import torch
from hqq.core.quantize import BaseQuantizeConfig
from transformers import AutoConfig, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

from src.build_model import OffloadConfig, PrefetchConfig, QuantConfig, build_model
from src.moe_trace import MoeTraceLogger


class MoeTokenTraceStreamer(BaseStreamer):
    """Logs generated tokens in real time during model.generate()."""

    def __init__(self, tokenizer, moe_logger: MoeTraceLogger, generation_id: int):
        self.tokenizer = tokenizer
        self.moe_logger = moe_logger
        self.generation_id = generation_id
        self.generated_count = 0
        self._skip_first_prompt_chunk = True

    def put(self, value):
        if value is None:
            return

        if isinstance(value, torch.Tensor):
            ids = value.detach().to("cpu")
        else:
            ids = torch.tensor(value)

        # First put() can be the full prompt chunk; ignore it.
        if self._skip_first_prompt_chunk:
            if ids.ndim == 2 and ids.shape[-1] > 1:
                self._skip_first_prompt_chunk = False
                return
            if ids.ndim == 1 and ids.numel() > 1:
                self._skip_first_prompt_chunk = False
                return
            self._skip_first_prompt_chunk = False

        if ids.ndim == 2:
            token_id = int(ids[0, -1].item())
        elif ids.ndim == 1:
            token_id = int(ids[-1].item())
        else:
            return

        token_index = self.generated_count
        self.generated_count += 1
        self.moe_logger.log_generation_token(
            decode_round=token_index + 2,
            token_index=token_index,
            token_id=token_id,
            token_text=self.tokenizer.decode([token_id], skip_special_tokens=False),
            generation_id=self.generation_id,
        )

    def end(self):
        return


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Mixtral offloading locally without the notebook."
    )
    parser.add_argument(
        "--state-path",
        default="/hy-tmp/Mixtral-8x7B-Instruct-v0.1-offloading-demo",
        help="Directory containing the quantized offloading weights.",
    )
    parser.add_argument(
        "--model-name",
        default="mistralai/Mixtral-8x7B-Instruct-v0.1",
        help="Tokenizer/model id used for prompt formatting when local tokenizer files are unavailable.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Prompt to send to the model in one-shot mode.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive chat session and keep the model loaded.",
    )
    parser.add_argument(
        "--offload-per-layer",
        type=int,
        default=4,
        help="Experts per layer to keep offloaded to CPU. Higher uses less VRAM.",
    )
    parser.add_argument(
        "--prefetch-policy",
        choices=("none", "prev_active", "hotk"),
        default="none",
        help="MoE prefetch policy for offloaded experts.",
    )
    parser.add_argument(
        "--prefetch-budget",
        type=int,
        default=2,
        help="Max experts to prefetch per layer per decode round.",
    )
    parser.add_argument(
        "--prefetch-layers",
        default=None,
        help="Optional comma-separated 0-based layer ids that are allowed to prefetch. Example: 7,8,9,12,16,18",
    )
    parser.add_argument(
        "--prefetch-eviction-aware",
        action="store_true",
        help="Protect prefetched experts from eviction until they are used or replaced by the next prefetch round.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.9,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p sampling parameter.",
    )
    parser.add_argument(
        "--moe-log-path",
        default=None,
        help="Optional JSONL path to log per-layer MoE routing and cache events.",
    )
    parser.add_argument(
        "--moe-max-tokens-per-layer-log",
        type=int,
        default=64,
        help="Max number of token routes to log for each layer forward call.",
    )
    parser.add_argument(
        "--moe-routing-event-mode",
        choices=("expanded", "nested"),
        default="expanded",
        help="Routing log mode: expanded writes summary + one line per token; nested writes one large routing JSON record.",
    )
    return parser.parse_args()


def make_quant_config():
    attn_config = BaseQuantizeConfig(
        nbits=4,
        group_size=64,
        quant_zero=True,
        quant_scale=True,
    )
    attn_config["scale_quant_params"]["group_size"] = 256

    ffn_config = BaseQuantizeConfig(
        nbits=2,
        group_size=16,
        quant_zero=True,
        quant_scale=True,
    )
    return QuantConfig(ffn_config=ffn_config, attn_config=attn_config)


def load_tokenizer(state_path: Path, fallback_model_name: str):
    try:
        return AutoTokenizer.from_pretrained(
            str(state_path),
            use_fast=False,
            local_files_only=True,
        )
    except Exception:
        return AutoTokenizer.from_pretrained(
            fallback_model_name,
            use_fast=False,
        )


def parse_prefetch_layers(raw_value: str | None):
    if raw_value is None:
        return None
    raw_value = raw_value.strip()
    if not raw_value:
        return None
    parts = [p.strip() for p in raw_value.split(",") if p.strip()]
    if not parts:
        return None
    layers = tuple(sorted({int(p) for p in parts}))
    if any(layer < 0 for layer in layers):
        raise ValueError(f"prefetch layer ids must be non-negative, got: {raw_value}")
    return layers


def load_model_and_tokenizer(args):
    state_path = Path(args.state_path)
    if not state_path.exists():
        raise FileNotFoundError(f"Quantized state directory not found: {state_path}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this script.")

    device = torch.device("cuda:0")
    quant_config = make_quant_config()
    config = AutoConfig.from_pretrained(str(state_path))
    tokenizer = load_tokenizer(state_path, args.model_name)

    if not 0 <= args.offload_per_layer <= config.num_local_experts:
        raise ValueError(
            f"offload_per_layer must be between 0 and {config.num_local_experts}, "
            f"got {args.offload_per_layer}"
        )

    offload_config = OffloadConfig(
        main_size=config.num_hidden_layers
        * (config.num_local_experts - args.offload_per_layer),
        offload_size=config.num_hidden_layers * args.offload_per_layer,
        buffer_size=4,
        offload_per_layer=args.offload_per_layer,
    )

    prefetch_config = PrefetchConfig(
        policy=args.prefetch_policy,
        budget=args.prefetch_budget,
        enabled_layers=parse_prefetch_layers(args.prefetch_layers),
        eviction_aware=args.prefetch_eviction_aware,
    )

    moe_logger = None
    if args.moe_log_path:
        moe_logger = MoeTraceLogger(
            path=args.moe_log_path,
            max_tokens_per_layer=args.moe_max_tokens_per_layer_log,
            routing_event_mode=args.moe_routing_event_mode,
        )
        print(f"MoE trace logging enabled: {args.moe_log_path}")

    print("Building offloaded Mixtral model...")
    model = build_model(
        device=device,
        quant_config=quant_config,
        offload_config=offload_config,
        state_path=str(state_path),
        moe_logger=moe_logger,
        prefetch_config=prefetch_config,
    )
    model.eval()
    return model, tokenizer, device, moe_logger


def _format_input_text(messages):
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def generate_reply(model, tokenizer, device, messages, args, moe_logger=None):
    input_ids = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(device)

    generation_id = None
    streamer = None
    if moe_logger is not None:
        generation_id = moe_logger.log_generation_context(
            input_text=_format_input_text(messages),
            input_token_count=int(input_ids.shape[-1]),
            max_new_tokens=args.max_new_tokens,
        )
        streamer = MoeTokenTraceStreamer(
            tokenizer=tokenizer,
            moe_logger=moe_logger,
            generation_id=generation_id,
        )

    with torch.no_grad():
        result = model.generate(
            input_ids=input_ids,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )

    new_tokens = result[0][input_ids.shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def run_chat(model, tokenizer, device, args, moe_logger=None):
    messages = []
    print("Interactive chat started. Type /exit to quit.")
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            return

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            print("Exiting chat.")
            return

        messages.append({"role": "user", "content": user_input})
        print("Mixtral> ", end="", flush=True)
        reply = generate_reply(model, tokenizer, device, messages, args, moe_logger=moe_logger)
        print(reply)
        messages.append({"role": "assistant", "content": reply})


def main():
    args = parse_args()
    if not args.chat and not args.prompt:
        args.prompt = "Explain what a Mixture of Experts model is."

    moe_logger = None
    try:
        model, tokenizer, device, moe_logger = load_model_and_tokenizer(args)

        if args.chat:
            run_chat(model, tokenizer, device, args, moe_logger=moe_logger)
            return

        print("Generating...")
        reply = generate_reply(
            model,
            tokenizer,
            device,
            [{"role": "user", "content": args.prompt}],
            args,
            moe_logger=moe_logger,
        )
        print(reply)
    finally:
        if moe_logger is not None:
            moe_logger.close()


if __name__ == "__main__":
    main()
