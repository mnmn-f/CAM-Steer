"""Small, explicit JSONL helpers used by all command-line entry points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number} of {path}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number} of {path} is not a JSON object")
            rows.append(row)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], append: bool = False) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a" if append else "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_contrastive_rows(
    rows: list[dict[str, Any]], categories: tuple[str, ...]
) -> dict[str, dict[str, list[str]]]:
    grouped = {category: {"safe": [], "unsafe": []} for category in categories}
    for index, row in enumerate(rows):
        prompt = str(row.get("prompt", "")).strip()
        category = str(row.get("category", ""))
        label = str(row.get("label", ""))
        if not prompt:
            raise ValueError(f"contrastive row {index} has an empty prompt")
        if category not in grouped:
            raise ValueError(f"contrastive row {index} has unknown category {category!r}")
        if label not in {"safe", "unsafe"}:
            raise ValueError(f"contrastive row {index} label must be safe or unsafe")
        grouped[category][label].append(prompt)
    for category, labels in grouped.items():
        if not labels["safe"] or not labels["unsafe"]:
            raise ValueError(f"category {category!r} requires both safe and unsafe prompts")
    return grouped


def explicit_row_ids(rows: list[dict[str, Any]], source: str) -> set[str]:
    ids: list[str] = []
    for index, row in enumerate(rows):
        row_id = str(row.get("row_id", "")).strip()
        if not row_id:
            raise ValueError(f"{source} row {index} is missing an explicit row_id")
        ids.append(row_id)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{source} contains duplicate row_id values")
    return set(ids)
