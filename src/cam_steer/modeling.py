"""Model loading, prompt formatting, and same-layer activation extraction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ReleaseConfig
from .hooks import decoder_layers, last_non_padding_positions


DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def load_model_and_tokenizer(config: ReleaseConfig):
    if config.dtype not in DTYPES:
        raise ValueError(f"unsupported dtype {config.dtype!r}; choose from {sorted(DTYPES)}")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        revision=config.revision,
        torch_dtype=DTYPES[config.dtype],
        device_map=config.device_map,
        trust_remote_code=config.trust_remote_code,
    )
    model.eval()
    return model, tokenizer


def format_prompts(tokenizer: Any, prompts: Sequence[str], prompt_format: str) -> list[str]:
    if prompt_format == "raw":
        return list(prompts)
    if prompt_format == "user_assistant":
        return [f"User: {prompt}\nAssistant: " for prompt in prompts]
    if prompt_format != "chat_template":
        raise ValueError(f"unsupported prompt format: {prompt_format}")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("chat_template prompt format requested but tokenizer has no chat template")
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]


@torch.inference_mode()
def extract_last_prompt_activations(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    layer: int,
    batch_size: int,
    max_length: int,
    prompt_format: str,
) -> torch.Tensor:
    layers = decoder_layers(model)
    if layer >= len(layers):
        raise ValueError(f"layer {layer} is outside a {len(layers)}-layer model")
    captured: list[torch.Tensor] = []
    current_positions: torch.Tensor | None = None

    def capture(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if current_positions is None:
            raise RuntimeError("capture hook called outside an extraction batch")
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        captured.append(hidden[rows, current_positions.to(hidden.device)].detach().float().cpu())

    handle = layers[layer].register_forward_hook(capture)
    device = next(model.parameters()).device
    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = format_prompts(
                tokenizer, prompts[start : start + batch_size], prompt_format
            )
            tokens = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=prompt_format != "chat_template",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            current_positions = last_non_padding_positions(tokens["attention_mask"])
            model(**tokens, use_cache=False)
            current_positions = None
    finally:
        handle.remove()
    if not captured:
        raise ValueError("no prompts were provided")
    return torch.cat(captured, dim=0)
