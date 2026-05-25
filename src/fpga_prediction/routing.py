from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fpga_prediction.dataset import read_jsonl
from fpga_prediction.parsers.nextpnr import parse_nextpnr_log_routing

ROUTING_LABELS = ("congestion_score", "routing_overflow", "wire_utilization")


def backfill_routing_labels(
    dataset_path: str | Path,
    sweep_roots: list[str | Path],
    output_path: str | Path,
    *,
    log_name: str = "nextpnr.log",
) -> dict[str, Any]:
    roots = [Path(root) for root in sweep_roots]
    rows = read_jsonl(dataset_path)
    enriched_rows: list[dict[str, Any]] = []
    updated_rows = 0
    existing_rows = 0
    missing_log_rows = 0
    empty_metric_rows = 0

    for row in rows:
        if _has_routing_labels(row):
            existing_rows += 1
            enriched_rows.append(row)
            continue

        log_path = _find_run_file(
            roots,
            design_id=row["design_id"],
            target_clock_mhz=row["target_clock_mhz"],
            route_seed=row.get("metadata", {}).get("route_seed"),
            file_name=log_name,
        )
        if log_path is None:
            missing_log_rows += 1
            enriched_rows.append(row)
            continue

        routing, metadata = parse_nextpnr_log_routing(
            log_path.read_text(encoding="utf-8")
        )
        routing_payload = {
            "congestion_score": routing.congestion_score,
            "routing_overflow": routing.routing_overflow,
            "wire_utilization": routing.wire_utilization,
        }
        if all(routing_payload[label] is None for label in ROUTING_LABELS):
            empty_metric_rows += 1

        row = dict(row)
        row["routing"] = row.get("routing", {}) | routing_payload
        row["metadata"] = row.get("metadata", {}) | metadata
        enriched_rows.append(row)
        updated_rows += 1

    _write_dict_jsonl(output_path, enriched_rows)
    return {
        "rows": len(rows),
        "updated_rows": updated_rows,
        "existing_rows": existing_rows,
        "missing_log_rows": missing_log_rows,
        "empty_metric_rows": empty_metric_rows,
        "output": str(output_path),
    }


def _has_routing_labels(row: dict[str, Any]) -> bool:
    routing = row.get("routing", {})
    return all(routing.get(label) is not None for label in ROUTING_LABELS)


def _find_run_file(
    sweep_roots: list[Path],
    *,
    design_id: str,
    target_clock_mhz: float,
    route_seed: int | None,
    file_name: str,
) -> Path | None:
    frequency_dir = _frequency_dir_name(target_clock_mhz)
    relative_dir = Path(frequency_dir) / design_id
    if route_seed is not None:
        relative_dir = Path(f"seed_{route_seed}") / relative_dir

    for root in sweep_roots:
        candidate = root / relative_dir / file_name
        if candidate.exists():
            return candidate
    return None


def _frequency_dir_name(frequency_mhz: float) -> str:
    frequency = float(frequency_mhz)
    if frequency.is_integer():
        return f"{int(frequency)}mhz"
    return f"{str(frequency).replace('.', 'p')}mhz"


def _write_dict_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True))
            handle.write("\n")
