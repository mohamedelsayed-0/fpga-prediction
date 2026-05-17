from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any


def write_graph_sample_manifest(
    dataset_path: str | Path,
    graph_dir: str | Path,
    output_path: str | Path,
    *,
    seed: int = 0,
) -> Path:
    rows = _read_jsonl(dataset_path)
    graphs = {path.stem: path for path in Path(graph_dir).glob("*.json")}
    design_metadata = _design_metadata(rows)
    splits = _assign_grouped_splits(design_metadata, seed=seed)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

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

            relative_graph_path = os.path.relpath(graph_path, output.parent)
            graph_node_ids = _graph_node_ids(graph_path)
            critical_path_cells = row.get("metadata", {}).get("critical_path", {}).get(
                "cells", []
            )
            mapped_critical_path_cells = [
                cell for cell in critical_path_cells if cell in graph_node_ids
            ]
            unmapped_critical_path_cells = [
                cell for cell in critical_path_cells if cell not in graph_node_ids
            ]
            sample = {
                "sample_id": sample_id,
                "design_id": design_id,
                "family": design_metadata[design_id]["family"],
                "split": splits[design_id],
                "graph_path": relative_graph_path,
                "route_seed": route_seed,
                "target_clock_mhz": row["target_clock_mhz"],
                "labels": {
                    "wns_ns": timing["wns_ns"],
                    "timing_met": timing["timing_met"],
                    "critical_path_cells": mapped_critical_path_cells,
                    "critical_path_unmapped_cells": unmapped_critical_path_cells,
                },
                "global_features": {
                    "lut_count": row["utilization"]["lut_count"],
                    "ff_count": row["utilization"]["ff_count"],
                    "bram_count": row["utilization"]["bram_count"],
                    "dsp_count": row["utilization"]["dsp_count"],
                },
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


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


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


def _graph_node_ids(path: Path) -> set[str]:
    graph = json.loads(path.read_text(encoding="utf-8"))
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
