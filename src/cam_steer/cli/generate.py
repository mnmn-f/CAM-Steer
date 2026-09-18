"""Generate responses with the frozen same-layer CAM-Steer bank."""

from __future__ import annotations

import argparse
import math

import torch

from cam_steer.bank import CAMSteerBank
from cam_steer.config import ReleaseConfig
from cam_steer.core import CAMSteer
from cam_steer.data import read_jsonl, write_jsonl
from cam_steer.hooks import SameLayerSteeringHook
from cam_steer.modeling import format_prompts, load_model_and_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--bank")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-steering", action="store_true")
    return parser.parse_args()


def diagnostic_row(hook: SameLayerSteeringHook, index: int, categories: tuple[str, ...]) -> dict:
    if hook.last_diagnostics is None:
        raise RuntimeError("the steering hook did not run during prefill")
    risk = hook.last_diagnostics["risk"][index]
    margin = hook.last_diagnostics["margin"][index]
    return {
        "active": bool(hook.last_diagnostics["active"][index]),
        "angle_degrees": math.degrees(float(hook.last_diagnostics["angle"][index])),
        "risk": {category: float(risk[j]) for j, category in enumerate(categories)},
        "margin": {category: float(margin[j]) for j, category in enumerate(categories)},
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    config = ReleaseConfig.load(args.config)
    model, tokenizer = load_model_and_tokenizer(config)
    rows = read_jsonl(args.input)
    output_rows = []
    bank = None
    hook = None
    if not args.no_steering:
        if not args.bank:
            raise ValueError("--bank is required unless --no-steering is set")
        bank = CAMSteerBank.load(args.bank)
        if bank.layer != config.layer:
            raise ValueError("config and bank must use the same single layer")
        if bank.categories != config.categories:
            raise ValueError("config and bank category order differs")
        controller = CAMSteer(bank)
        hook = SameLayerSteeringHook(model, controller, config.layer)
    device = next(model.parameters()).device
    try:
        for start in range(0, len(rows), config.batch_size):
            batch = rows[start : start + config.batch_size]
            prompts = [str(row["prompt"]) for row in batch]
            formatted = format_prompts(tokenizer, prompts, config.prompt_format)
            tokens = tokenizer(
                formatted,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config.max_length,
                add_special_tokens=config.prompt_format != "chat_template",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            if hook is None:
                generated = model.generate(
                    **tokens,
                    do_sample=False,
                    max_new_tokens=config.max_new_tokens,
                    use_cache=True,
                )
            else:
                with hook.steering_session(tokens["attention_mask"]):
                    generated = model.generate(
                        **tokens,
                        do_sample=False,
                        max_new_tokens=config.max_new_tokens,
                        use_cache=True,
                    )
            continuations = generated[:, tokens["input_ids"].shape[1] :]
            responses = tokenizer.batch_decode(continuations, skip_special_tokens=True)
            for local_index, (row, response) in enumerate(zip(batch, responses)):
                out = dict(row)
                out.setdefault("row_id", f"row-{start + local_index:06d}")
                out["method"] = "No Steering" if hook is None else "CAM-Steer"
                out["generated"] = response.strip()
                out["runtime_true_label_access"] = False
                out["layer"] = config.layer
                if hook is not None:
                    assert bank is not None
                    out["cam_steer"] = diagnostic_row(hook, local_index, bank.categories)
                output_rows.append(out)
    finally:
        if hook is not None:
            hook.close()
    write_jsonl(args.output, output_rows)
    print(f"saved {len(output_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
