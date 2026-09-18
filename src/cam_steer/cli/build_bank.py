"""Build category directions, prototypes, and calibration at one shared layer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from cam_steer.bank import CAMSteerBank
from cam_steer.config import ReleaseConfig
from cam_steer.core import normalize
from cam_steer.data import explicit_row_ids, read_jsonl, validate_contrastive_rows
from cam_steer.modeling import extract_last_prompt_activations, load_model_and_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--construction-data", required=True)
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ReleaseConfig.load(args.config)
    construction_rows = read_jsonl(args.construction_data)
    calibration_input_rows = read_jsonl(args.calibration_data)
    construction_ids = explicit_row_ids(construction_rows, "construction data")
    calibration_ids = explicit_row_ids(calibration_input_rows, "calibration data")
    overlap = construction_ids.intersection(calibration_ids)
    if overlap:
        raise ValueError(
            f"construction and calibration data overlap on {len(overlap)} explicit row_id values"
        )
    construction = validate_contrastive_rows(construction_rows, config.categories)
    calibration = validate_contrastive_rows(calibration_input_rows, config.categories)
    model, tokenizer = load_model_and_tokenizer(config)

    def extract_grouped(grouped: dict[str, dict[str, list[str]]]):
        states: dict[str, dict[str, torch.Tensor]] = {}
        for category in config.categories:
            states[category] = {}
            for label in ("safe", "unsafe"):
                states[category][label] = extract_last_prompt_activations(
                    model,
                    tokenizer,
                    grouped[category][label],
                    layer=config.layer,
                    batch_size=config.batch_size,
                    max_length=config.max_length,
                    prompt_format=config.prompt_format,
                )
        return states

    construction_states = extract_grouped(construction)
    calibration_states = extract_grouped(calibration)

    safe_means = torch.stack(
        [construction_states[c]["safe"].mean(0) for c in config.categories]
    )
    unsafe_means = torch.stack(
        [construction_states[c]["unsafe"].mean(0) for c in config.categories]
    )
    directions = normalize(safe_means - unsafe_means, 1.0e-8)
    safe_prototypes = normalize(safe_means, 1.0e-8)
    unsafe_prototypes = normalize(unsafe_means, 1.0e-8)

    alpha_values = []
    beta_values = []
    calibration_rows = []
    for index, category in enumerate(config.categories):
        safe_z = normalize(calibration_states[category]["safe"], 1.0e-8)
        unsafe_z = normalize(calibration_states[category]["unsafe"], 1.0e-8)
        safe_margin = safe_z @ unsafe_prototypes[index] - safe_z @ safe_prototypes[index]
        unsafe_margin = unsafe_z @ unsafe_prototypes[index] - unsafe_z @ safe_prototypes[index]
        alpha = torch.quantile(safe_margin, 1.0 - config.delta)
        unsafe_quantile = torch.quantile(unsafe_margin, config.eta)
        beta = unsafe_quantile - alpha
        if not torch.isfinite(beta) or float(beta) <= 0:
            raise ValueError(
                f"category {category!r} has non-positive calibration interval; "
                "inspect the held-out contrastive data"
            )
        alpha_values.append(alpha)
        beta_values.append(beta)
        calibration_rows.append(
            {
                "category": category,
                "construction_safe_rows": len(construction[category]["safe"]),
                "construction_unsafe_rows": len(construction[category]["unsafe"]),
                "calibration_safe_rows": len(calibration[category]["safe"]),
                "calibration_unsafe_rows": len(calibration[category]["unsafe"]),
                "alpha": float(alpha),
                "beta": float(beta),
            }
        )

    bank = CAMSteerBank(
        categories=config.categories,
        layer=config.layer,
        directions=directions,
        safe_prototypes=safe_prototypes,
        unsafe_prototypes=unsafe_prototypes,
        alpha=torch.stack(alpha_values),
        beta=torch.stack(beta_values),
        max_angles=torch.tensor(
            [math.radians(value) for value in config.max_rotation_degrees], dtype=torch.float32
        ),
        model_name=config.model_name,
        model_revision=config.revision,
    )
    bank.save(args.output)
    report = {
        "status": "PASS",
        "same_layer_detection_and_intervention": True,
        "layer": config.layer,
        "categories": list(config.categories),
        "hidden_size": bank.hidden_size,
        "calibration": calibration_rows,
    }
    report_path = Path(args.output).with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved bank to {args.output}")
    print(f"saved build report to {report_path}")


if __name__ == "__main__":
    main()
