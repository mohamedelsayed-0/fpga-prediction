from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from .dataset import read_jsonl
from .graph import summarize_graph


def write_graph_sample_manifest(
    dataset_path: str | Path,
    graph_dir: str | Path,
    output_path: str | Path,
    *,
    seed: int = 0,
    split_strategy: str = "grouped-design",
    graph_stage: str = "unspecified",
    val_frequencies_mhz: list[float] | None = None,
    test_frequencies_mhz: list[float] | None = None,
    val_families: list[str] | None = None,
    test_families: list[str] | None = None,
) -> Path:
    rows = read_jsonl(dataset_path)
    graph_root = Path(graph_dir).resolve()
    graphs = {path.stem: path for path in graph_root.glob("*.json")}
    design_metadata = _design_metadata(rows)
    design_splits = _assign_grouped_splits(design_metadata, seed=seed)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output_parent = output.parent.resolve()

    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            design_id = row["design_id"]
            route_seed = _route_seed(row)
            sample_id = _sample_id(design_id, row["target_clock_mhz"], route_seed)
            graph_path = _graph_path_for_row(graphs, design_id, sample_id)
            if graph_path is None:
                raise ValueError(f"Missing graph for sample '{sample_id}'.")
            timing = row["timing"]
            if timing["wns_ns"] is None or timing["timing_met"] is None:
                raise ValueError(f"Missing timing labels for design '{design_id}'.")

            relative_graph_path = os.path.relpath(graph_path.resolve(), output_parent)
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
            graph_node_ids = _graph_node_ids(graph)
            critical_path_cells = row.get("metadata", {}).get("critical_path", {}).get(
                "cells", []
            )
            mapped_critical_path_cells = [
                cell for cell in critical_path_cells if cell in graph_node_ids
            ]
            unmapped_critical_path_cells = [
                cell for cell in critical_path_cells if cell not in graph_node_ids
            ]
            split = _sample_split(
                row,
                design_metadata=design_metadata,
                design_splits=design_splits,
                split_strategy=split_strategy,
                val_frequencies_mhz=val_frequencies_mhz,
                test_frequencies_mhz=test_frequencies_mhz,
                val_families=val_families,
                test_families=test_families,
            )
            if split is None:
                continue
            routing = row.get("routing", {})
            sample = {
                "sample_id": sample_id,
                "design_id": design_id,
                "family": design_metadata[design_id]["family"],
                "split": split,
                "split_strategy": split_strategy,
                "graph_stage": graph_stage,
                "graph_path": relative_graph_path,
                "route_seed": route_seed,
                "target_clock_mhz": row["target_clock_mhz"],
                "labels": {
                    "wns_ns": timing["wns_ns"],
                    "critical_path_delay_ns": timing.get("critical_path_delay_ns"),
                    "timing_met": timing["timing_met"],
                    "congestion_score": routing.get("congestion_score"),
                    "routing_overflow": routing.get("routing_overflow"),
                    "wire_utilization": routing.get("wire_utilization"),
                    "critical_path_cells": mapped_critical_path_cells,
                    "critical_path_unmapped_cells": unmapped_critical_path_cells,
                },
                "global_features": {
                    "lut_count": row["utilization"]["lut_count"],
                    "ff_count": row["utilization"]["ff_count"],
                    "bram_count": row["utilization"]["bram_count"],
                    "dsp_count": row["utilization"]["dsp_count"],
                },
                "graph_summary_features": summarize_graph(graph),
            }
            handle.write(json.dumps(sample, sort_keys=True))
            handle.write("\n")

    return output


def _assign_grouped_splits(
    design_metadata: dict[str, dict[str, Any]],
    *,
    seed: int,
) -> dict[str, str]:
    by_family: dict[str, list[str]] = defaultdict(list)
    for design_id, metadata in design_metadata.items():
        by_family[metadata["family"]].append(design_id)

    assignments: dict[str, str] = {}
    for family, design_ids in by_family.items():
        ranked = sorted(
            design_ids,
            key=lambda design_id: _stable_rank(seed, family, design_id),
        )
        count = len(ranked)
        test_count = 1 if count >= 3 else 0
        val_count = 1 if count >= 3 else 0
        train_cutoff = count - val_count - test_count

        for design_id in ranked[:train_cutoff]:
            assignments[design_id] = "train"
        for design_id in ranked[train_cutoff : count - test_count]:
            assignments[design_id] = "val"
        for design_id in ranked[count - test_count :]:
            assignments[design_id] = "test"

    return assignments


def _sample_split(
    row: dict[str, Any],
    *,
    design_metadata: dict[str, dict[str, Any]],
    design_splits: dict[str, str],
    split_strategy: str,
    val_frequencies_mhz: list[float] | None,
    test_frequencies_mhz: list[float] | None,
    val_families: list[str] | None,
    test_families: list[str] | None,
) -> str | None:
    if split_strategy == "grouped-design":
        return design_splits[row["design_id"]]

    if split_strategy == "frequency-holdout":
        return _frequency_split(
            float(row["target_clock_mhz"]),
            val_frequencies_mhz=val_frequencies_mhz,
            test_frequencies_mhz=test_frequencies_mhz,
        )

    family = design_metadata[row["design_id"]]["family"]
    if split_strategy == "family-holdout":
        return _family_split(
            family,
            val_families=val_families,
            test_families=test_families,
        )

    if split_strategy == "design-frequency-holdout":
        frequency_split = _frequency_split(
            float(row["target_clock_mhz"]),
            val_frequencies_mhz=val_frequencies_mhz,
            test_frequencies_mhz=test_frequencies_mhz,
        )
        design_split = design_splits[row["design_id"]]
        if design_split == frequency_split:
            return design_split
        return None

    raise ValueError(f"Unsupported split strategy: {split_strategy}")


def _frequency_split(
    target_clock_mhz: float,
    *,
    val_frequencies_mhz: list[float] | None,
    test_frequencies_mhz: list[float] | None,
) -> str:
    if not test_frequencies_mhz:
        raise ValueError("frequency-based splits require test_frequencies_mhz.")
    if target_clock_mhz in test_frequencies_mhz:
        return "test"
    if val_frequencies_mhz and target_clock_mhz in val_frequencies_mhz:
        return "val"
    return "train"


def _family_split(
    family: str,
    *,
    val_families: list[str] | None,
    test_families: list[str] | None,
) -> str:
    if not test_families:
        raise ValueError("family-holdout requires test_families.")
    if family in test_families:
        return "test"
    if val_families and family in val_families:
        return "val"
    return "train"


def _design_metadata(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for row in rows:
        design = row.get("metadata", {}).get("design")
        if not design or "family" not in design:
            raise ValueError(
                "Run rows must include metadata.design.family before preparing graph samples."
            )
        metadata[row["design_id"]] = design
    return metadata

def _stable_rank(seed: int, family: str, design_id: str) -> str:
    return hashlib.sha256(f"{seed}:{family}:{design_id}".encode()).hexdigest()


def _sample_id(
    design_id: str,
    target_clock_mhz: float,
    route_seed: int | None = None,
) -> str:
    suffix = str(target_clock_mhz).replace(".", "p")
    sample_id = f"{design_id}@{suffix}mhz"
    if route_seed is not None:
        sample_id += f"@seed{route_seed}"
    return sample_id


def _graph_node_ids(graph: dict[str, Any]) -> set[str]:
    if "node_ids" in graph:
        return set(graph["node_ids"])
    return {node["id"] for node in graph.get("nodes", [])}


def _graph_path_for_row(
    graphs: dict[str, Path],
    design_id: str,
    sample_id: str,
) -> Path | None:
    return graphs.get(sample_id) or graphs.get(design_id)


def _route_seed(row: dict[str, Any]) -> int | None:
    return row.get("metadata", {}).get("route_seed")
