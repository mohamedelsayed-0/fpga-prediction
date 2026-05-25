from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .dataset import read_jsonl
from .graph import GRAPH_SUMMARY_FEATURE_NAMES, summarize_graph
from .identifiers import route_seed

ROUTING_LABELS = ("congestion_score", "routing_overflow", "wire_utilization")


def audit_dataset(
    dataset_path: str | Path,
    *,
    graph_dir: str | Path | None = None,
    required_routing_labels: list[str] | None = None,
) -> dict[str, Any]:
    _validate_routing_labels(required_routing_labels or [])
    rows = read_jsonl(dataset_path)
    duplicate_counter = Counter(
        (
            row["design_id"],
            row["target_clock_mhz"],
            route_seed(row),
        )
        for row in rows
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
    route_seed_rows = Counter(str(route_seed(row)) for row in rows)
    seed_variation = _seed_variation(rows)
    routing_label_rows = _routing_label_rows(
        row.get("routing", {})
        for row in rows
    )
    missing_required_routing_label_rows = {
        label: sum(row.get("routing", {}).get(label) is None for row in rows)
        for label in required_routing_labels or []
    }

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
    for label, missing_rows in missing_required_routing_label_rows.items():
        if missing_rows:
            issues.append(f"missing_required_routing_label:{label}")

    return {
        "rows": len(rows),
        "designs": len(design_ids),
        "duplicate_samples": duplicate_samples,
        "missing_timing_rows": missing_timing_rows,
        "missing_design_metadata_rows": missing_design_metadata,
        "label_balance": dict(sorted(label_balance.items())),
        "route_seed_rows": dict(sorted(route_seed_rows.items())),
        "seed_variation": seed_variation,
        "routing_label_rows": routing_label_rows,
        "missing_required_routing_label_rows": missing_required_routing_label_rows,
        "frequency_rows": {
            str(freq): counts for freq, counts in sorted(frequency_rows.items())
        },
        "family_rows": dict(sorted(family_rows.items())),
        "graph_coverage": graph_coverage,
        "issues": issues,
        "ready_for_graph_training": not issues,
    }


def audit_graph_samples(
    sample_manifest_path: str | Path,
    *,
    required_labels: list[str] | None = None,
) -> dict[str, Any]:
    rows = read_jsonl(sample_manifest_path)
    split_rows = Counter(row["split"] for row in rows)
    splits_by_design: dict[str, set[str]] = defaultdict(set)
    splits_by_frequency: dict[float, set[str]] = defaultdict(set)
    splits_by_family: dict[str, set[str]] = defaultdict(set)
    mapped_critical_path_cells = 0
    unmapped_critical_path_cells = 0
    routing_label_rows = _routing_label_rows(row["labels"] for row in rows)

    for row in rows:
        splits_by_design[row["design_id"]].add(row["split"])
        splits_by_frequency[float(row["target_clock_mhz"])].add(row["split"])
        splits_by_family[row["family"]].add(row["split"])
        labels = row["labels"]
        mapped_critical_path_cells += len(labels.get("critical_path_cells", []))
        unmapped_critical_path_cells += len(
            labels.get("critical_path_unmapped_cells", [])
        )

    leaking_designs = sorted(
        design_id for design_id, splits in splits_by_design.items() if len(splits) > 1
    )
    leaking_frequencies = sorted(
        frequency for frequency, splits in splits_by_frequency.items() if len(splits) > 1
    )
    leaking_families = sorted(
        family for family, splits in splits_by_family.items() if len(splits) > 1
    )
    total_critical_path_cells = mapped_critical_path_cells + unmapped_critical_path_cells
    mapping_ratio = (
        mapped_critical_path_cells / total_critical_path_cells
        if total_critical_path_cells
        else None
    )
    split_strategy = _single_or_mixed(row.get("split_strategy", "legacy") for row in rows)
    graph_stage = _single_or_mixed(row.get("graph_stage", "legacy") for row in rows)
    graph_paths = Counter(row["graph_path"] for row in rows)
    missing_required_label_rows = {
        label: sum(row["labels"].get(label) is None for row in rows)
        for label in required_labels or []
    }
    issues = []
    if split_strategy in {"grouped-design", "design-frequency-holdout"} and leaking_designs:
        issues.append("design_split_leakage")
    if split_strategy in {"frequency-holdout", "design-frequency-holdout"} and leaking_frequencies:
        issues.append("frequency_split_leakage")
    if split_strategy == "family-holdout" and leaking_families:
        issues.append("family_split_leakage")
    for label, missing_rows in missing_required_label_rows.items():
        if missing_rows:
            issues.append(f"missing_required_label:{label}")

    return {
        "rows": len(rows),
        "designs": len(splits_by_design),
        "families": len(splits_by_family),
        "frequencies_mhz": sorted(splits_by_frequency),
        "split_strategy": split_strategy,
        "graph_stage": graph_stage,
        "split_rows": dict(sorted(split_rows.items())),
        "leaking_designs": leaking_designs,
        "leaking_frequencies_mhz": leaking_frequencies,
        "leaking_families": leaking_families,
        "graph_paths": {
            "unique": len(graph_paths),
            "reused": sum(count > 1 for count in graph_paths.values()),
            "max_rows_per_graph": max(graph_paths.values(), default=0),
        },
        "critical_path_cells": {
            "mapped": mapped_critical_path_cells,
            "unmapped": unmapped_critical_path_cells,
            "mapping_ratio": mapping_ratio,
        },
        "routing_label_rows": routing_label_rows,
        "missing_required_label_rows": missing_required_label_rows,
        "issues": issues,
        "ready_for_training": not issues,
    }


def audit_graph_summary_features(sample_manifest_path: str | Path) -> dict[str, Any]:
    manifest_path = Path(sample_manifest_path)
    rows = read_jsonl(manifest_path)
    graphs = [_graph_for_row(row, manifest_path=manifest_path) for row in rows]
    summaries = [
        _graph_summary_features(row, graph=graph)
        for row, graph in zip(rows, graphs, strict=True)
    ]
    split_summaries: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row, summary in zip(rows, summaries, strict=True):
        split_summaries[row["split"]].append(summary)

    return {
        "rows": len(rows),
        "split_strategy": _single_or_mixed(row.get("split_strategy", "legacy") for row in rows),
        "graph_stage": _single_or_mixed(row.get("graph_stage", "legacy") for row in rows),
        "summary_schema": {
            "embedded_name_rows": sum("node_feature_names" in graph for graph in graphs),
            "legacy_positional_rows": sum("node_feature_names" not in graph for graph in graphs),
        },
        "features": {
            feature: {
                "nonzero_rows": sum(summary[feature] != 0 for summary in summaries),
                "unique_values": len({summary[feature] for summary in summaries}),
                "mean": mean(summary[feature] for summary in summaries) if summaries else None,
            }
            for feature in GRAPH_SUMMARY_FEATURE_NAMES
        },
        "split_means": {
            split: {
                feature: mean(summary[feature] for summary in split_rows)
                for feature in GRAPH_SUMMARY_FEATURE_NAMES
            }
            for split, split_rows in sorted(split_summaries.items())
        },
    }

def _routing_label_rows(rows: Any) -> dict[str, int]:
    counters = {label: 0 for label in ROUTING_LABELS}
    for row in rows:
        for label in ROUTING_LABELS:
            if row.get(label) is not None:
                counters[label] += 1
    return counters


def _validate_routing_labels(labels: list[str]) -> None:
    unsupported = sorted(set(labels) - set(ROUTING_LABELS))
    if unsupported:
        expected = ", ".join(ROUTING_LABELS)
        actual = ", ".join(unsupported)
        raise ValueError(f"Unsupported routing label(s): {actual}. Expected: {expected}.")


def _graph_summary_features(
    row: dict[str, Any],
    *,
    graph: dict[str, Any],
) -> dict[str, float]:
    if "graph_summary_features" in row:
        return {
            feature: float(row["graph_summary_features"].get(feature, 0.0))
            for feature in GRAPH_SUMMARY_FEATURE_NAMES
        }
    return summarize_graph(graph)


def _graph_for_row(row: dict[str, Any], *, manifest_path: Path) -> dict[str, Any]:
    import json

    return json.loads((manifest_path.parent / row["graph_path"]).read_text(encoding="utf-8"))


def _single_or_mixed(values: Any) -> Any:
    unique_values = sorted(set(values))
    if len(unique_values) == 1:
        return unique_values[0]
    return "mixed"


def _seed_variation(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    wns_by_design_and_clock: dict[tuple[str, float], list[float]] = defaultdict(list)
    seeds_by_design_and_clock: dict[tuple[str, float], set[int | None]] = defaultdict(set)
    for row in rows:
        key = row["design_id"], row["target_clock_mhz"]
        wns = row["timing"]["wns_ns"]
        if wns is not None:
            wns_by_design_and_clock[key].append(float(wns))
        seeds_by_design_and_clock[key].add(route_seed(row))

    ranges = [
        max(wns_values) - min(wns_values)
        for key, wns_values in wns_by_design_and_clock.items()
        if len(seeds_by_design_and_clock[key]) > 1 and len(wns_values) > 1
    ]
    return {
        "groups_with_multiple_seeds": len(ranges),
        "mean_wns_range_ns": mean(ranges) if ranges else None,
        "max_wns_range_ns": max(ranges) if ranges else None,
    }
