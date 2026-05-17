from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def audit_dataset(
    dataset_path: str | Path,
    *,
    graph_dir: str | Path | None = None,
) -> dict[str, Any]:
    rows = _read_jsonl(dataset_path)
    duplicate_counter = Counter(
        (row["design_id"], row["target_clock_mhz"]) for row in rows
    )
    duplicate_samples = sum(count - 1 for count in duplicate_counter.values() if count > 1)
    missing_timing_rows = sum(
        row["timing"]["wns_ns"] is None or row["timing"]["timing_met"] is None
        for row in rows
    )
    missing_design_metadata = sum(
        "design" not in row.get("metadata", {}) for row in rows
    )
    label_balance = Counter(str(row["timing"]["timing_met"]) for row in rows)

    frequency_rows: dict[float, dict[str, int]] = defaultdict(
        lambda: {"rows": 0, "pass": 0, "fail": 0}
    )
    family_rows: dict[str, dict[str, int]] = defaultdict(
        lambda: {"rows": 0, "designs": 0}
    )
    designs_by_family: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        frequency = frequency_rows[row["target_clock_mhz"]]
        frequency["rows"] += 1
        if row["timing"]["timing_met"] is True:
            frequency["pass"] += 1
        elif row["timing"]["timing_met"] is False:
            frequency["fail"] += 1

        family = row.get("metadata", {}).get("design", {}).get("family")
        if family:
            family_rows[family]["rows"] += 1
            designs_by_family[family].add(row["design_id"])

    for family, design_ids in designs_by_family.items():
        family_rows[family]["designs"] = len(design_ids)

    design_ids = sorted({row["design_id"] for row in rows})
    graph_coverage = None
    if graph_dir is not None:
        available_graphs = {path.stem for path in Path(graph_dir).glob("*.json")}
        missing_graphs = sorted(set(design_ids) - available_graphs)
        graph_coverage = {
            "available": len(available_graphs & set(design_ids)),
            "missing": missing_graphs,
        }

    issues = []
    if duplicate_samples:
        issues.append("duplicate_samples")
    if missing_timing_rows:
        issues.append("missing_timing_labels")
    if missing_design_metadata:
        issues.append("missing_design_metadata")
    if graph_coverage and graph_coverage["missing"]:
        issues.append("missing_graphs")

    return {
        "rows": len(rows),
        "designs": len(design_ids),
        "duplicate_samples": duplicate_samples,
        "missing_timing_rows": missing_timing_rows,
        "missing_design_metadata_rows": missing_design_metadata,
        "label_balance": dict(sorted(label_balance.items())),
        "frequency_rows": {
            str(freq): counts for freq, counts in sorted(frequency_rows.items())
        },
        "family_rows": dict(sorted(family_rows.items())),
        "graph_coverage": graph_coverage,
        "issues": issues,
        "ready_for_graph_training": not issues,
    }


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
