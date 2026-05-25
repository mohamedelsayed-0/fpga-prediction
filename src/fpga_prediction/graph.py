from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

BASE_NODE_FEATURE_NAMES = [
    "fanin",
    "fanout",
    "input_ports",
    "output_ports",
    "bel_x",
    "bel_y",
    "is_ff",
    "has_carry",
]
EDGE_FEATURE_NAMES = ["width", "manhattan_distance"]
GRAPH_SUMMARY_FEATURE_NAMES = [
    "node_count",
    "edge_count",
    "mean_fanin",
    "mean_fanout",
    "lut_nodes",
    "ff_nodes",
    "carry_nodes",
    "mean_edge_distance",
    "max_edge_distance",
    "placement_span_x",
    "placement_span_y",
]


def build_cell_graph(
    netlist_text: str,
    *,
    top_module: str,
    design_id: str | None = None,
) -> dict[str, Any]:
    netlist = json.loads(netlist_text)
    module = netlist["modules"][top_module]
    cells = module["cells"]

    sources_by_bit: dict[int | str, list[str]] = defaultdict(list)
    sinks_by_bit: dict[int | str, list[str]] = defaultdict(list)

    for cell_name, cell in cells.items():
        for port_name, bits in cell["connections"].items():
            direction = cell["port_directions"][port_name]
            target = sources_by_bit if direction == "output" else sinks_by_bit
            for bit in bits:
                target[bit].append(cell_name)

    edge_widths: dict[tuple[str, str], int] = defaultdict(int)
    for bit, sources in sources_by_bit.items():
        for source in sources:
            for sink in sinks_by_bit.get(bit, []):
                if source != sink:
                    edge_widths[(source, sink)] += 1

    fanin: dict[str, int] = defaultdict(int)
    fanout: dict[str, int] = defaultdict(int)
    edges = []
    for (source, target), width in sorted(edge_widths.items()):
        fanout[source] += 1
        fanin[target] += 1
        edges.append({"source": source, "target": target, "width": width})

    nodes = []
    for cell_name, cell in sorted(cells.items()):
        input_ports = sum(
            1 for direction in cell["port_directions"].values() if direction == "input"
        )
        output_ports = sum(
            1 for direction in cell["port_directions"].values() if direction == "output"
        )
        nodes.append(
            {
                "id": cell_name,
                "cell_type": cell["type"],
                "fanin": fanin[cell_name],
                "fanout": fanout[cell_name],
                "input_ports": input_ports,
                "output_ports": output_ports,
                "bel_x": _bel_coordinate(cell, axis="x"),
                "bel_y": _bel_coordinate(cell, axis="y"),
                "is_ff": _is_ff_cell(cell),
                "has_carry": _has_carry(cell),
            }
        )

    node_by_id = {node["id"]: node for node in nodes}
    for edge in edges:
        source = node_by_id[edge["source"]]
        target = node_by_id[edge["target"]]
        edge["manhattan_distance"] = _manhattan_distance(source, target)

    return {
        "design_id": design_id or top_module,
        "nodes": nodes,
        "edges": edges,
    }


def write_graphs_from_corpus(
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    netlist_name: str = "design.json",
    top_module: str | None = None,
) -> list[Path]:
    corpus_root = Path(corpus_dir)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []

    for line in (corpus_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        design_dir = corpus_root / Path(entry["rtl_path"]).parent
        graph = build_cell_graph(
            (design_dir / netlist_name).read_text(encoding="utf-8"),
            top_module=top_module or entry["design_id"],
            design_id=entry["design_id"],
        )
        output_path = output_root / f"{entry['design_id']}.json"
        output_path.write_text(
            json.dumps(graph, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written_paths.append(output_path)

    return written_paths


def write_graphs_from_runs(
    dataset_path: str | Path,
    sweep_roots: list[str | Path],
    output_dir: str | Path,
    *,
    netlist_name: str = "routed.json",
    top_module: str = "top",
) -> list[Path]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    roots = [Path(root) for root in sweep_roots]
    written_paths: list[Path] = []

    for line in Path(dataset_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = _sample_id_for_row(row)
        netlist_path = _find_run_netlist(
            roots,
            design_id=row["design_id"],
            target_clock_mhz=row["target_clock_mhz"],
            route_seed=row.get("metadata", {}).get("route_seed"),
            netlist_name=netlist_name,
        )
        graph = build_cell_graph(
            netlist_path.read_text(encoding="utf-8"),
            top_module=top_module,
            design_id=row["design_id"],
        )
        output_path = output_root / f"{sample_id}.json"
        output_path.write_text(
            json.dumps(graph, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written_paths.append(output_path)

    return written_paths


def build_graph_feature_schema(graph_dir: str | Path) -> dict[str, list[str]]:
    cell_types = sorted(
        {
            node["cell_type"]
            for graph_path in Path(graph_dir).glob("*.json")
            for node in json.loads(graph_path.read_text(encoding="utf-8"))["nodes"]
        }
    )
    return {
        "cell_types": cell_types,
        "node_feature_names": BASE_NODE_FEATURE_NAMES
        + [f"cell_type={cell_type}" for cell_type in cell_types],
        "edge_feature_names": EDGE_FEATURE_NAMES,
    }


def vectorize_graph(graph: dict[str, Any], schema: dict[str, list[str]]) -> dict[str, Any]:
    node_index = {node["id"]: index for index, node in enumerate(graph["nodes"])}
    cell_types = schema["cell_types"]
    node_features = []
    for node in graph["nodes"]:
        base_features = [node.get(name, 0.0) for name in BASE_NODE_FEATURE_NAMES]
        one_hot = [int(node["cell_type"] == cell_type) for cell_type in cell_types]
        node_features.append(base_features + one_hot)

    edge_sources = [node_index[edge["source"]] for edge in graph["edges"]]
    edge_targets = [node_index[edge["target"]] for edge in graph["edges"]]
    edge_features = [
        [edge.get(name, 0.0) for name in EDGE_FEATURE_NAMES]
        for edge in graph["edges"]
    ]

    return {
        "design_id": graph["design_id"],
        "node_ids": [node["id"] for node in graph["nodes"]],
        "node_feature_names": schema["node_feature_names"],
        "node_features": node_features,
        "edge_index": [edge_sources, edge_targets],
        "edge_feature_names": schema["edge_feature_names"],
        "edge_features": edge_features,
    }


def summarize_graph(graph: dict[str, Any]) -> dict[str, float]:
    if "node_features" in graph:
        return _summarize_vectorized_graph(graph)
    return _summarize_raw_graph(graph)


def write_vectorized_graphs(
    graph_dir: str | Path,
    output_dir: str | Path,
    *,
    schema_path: str | Path | None = None,
) -> tuple[dict[str, list[str]], list[Path]]:
    input_root = Path(graph_dir)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    schema = build_graph_feature_schema(input_root)
    written_paths: list[Path] = []

    for graph_path in sorted(input_root.glob("*.json")):
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        output_path = output_root / graph_path.name
        output_path.write_text(
            json.dumps(vectorize_graph(graph, schema), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written_paths.append(output_path)

    if schema_path is not None:
        schema_output = Path(schema_path)
        schema_output.parent.mkdir(parents=True, exist_ok=True)
        schema_output.write_text(
            json.dumps(schema, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return schema, written_paths


def _summarize_raw_graph(graph: dict[str, Any]) -> dict[str, float]:
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    return _summary_payload(
        node_count=len(nodes),
        edge_count=len(edges),
        fanin=[float(node.get("fanin", 0.0)) for node in nodes],
        fanout=[float(node.get("fanout", 0.0)) for node in nodes],
        lut_nodes=sum(float(_is_lut_node(node)) for node in nodes),
        ff_nodes=sum(float(bool(node.get("is_ff", 0.0))) for node in nodes),
        carry_nodes=sum(float(bool(node.get("has_carry", 0.0))) for node in nodes),
        distances=[float(edge.get("manhattan_distance", 0.0)) for edge in edges],
        x_coords=[float(node.get("bel_x", 0.0)) for node in nodes],
        y_coords=[float(node.get("bel_y", 0.0)) for node in nodes],
    )


def _summarize_vectorized_graph(graph: dict[str, Any]) -> dict[str, float]:
    node_features = graph.get("node_features", [])
    edge_features = graph.get("edge_features", [])
    node_names = graph.get("node_feature_names")
    edge_names = graph.get("edge_feature_names")
    return _summary_payload(
        node_count=len(node_features),
        edge_count=len(edge_features),
        fanin=[_named_feature(features, node_names, "fanin", 0) for features in node_features],
        fanout=[
            _named_feature(features, node_names, "fanout", 1)
            for features in node_features
        ],
        lut_nodes=sum(
            _named_feature_or_zero(features, node_names, "cell_type=SB_LUT4")
            + _named_feature_or_zero(features, node_names, "cell_type=ICESTORM_LC")
            for features in node_features
        ),
        ff_nodes=sum(
            _named_feature(features, node_names, "is_ff", 6)
            for features in node_features
        ),
        carry_nodes=sum(
            _named_feature(features, node_names, "has_carry", 7)
            for features in node_features
        ),
        distances=[
            _named_feature(features, edge_names, "manhattan_distance", 1)
            for features in edge_features
        ],
        x_coords=[
            _named_feature(features, node_names, "bel_x", 4)
            for features in node_features
        ],
        y_coords=[
            _named_feature(features, node_names, "bel_y", 5)
            for features in node_features
        ],
    )


def _summary_payload(
    *,
    node_count: int,
    edge_count: int,
    fanin: list[float],
    fanout: list[float],
    lut_nodes: float,
    ff_nodes: float,
    carry_nodes: float,
    distances: list[float],
    x_coords: list[float],
    y_coords: list[float],
) -> dict[str, float]:
    return {
        "node_count": float(node_count),
        "edge_count": float(edge_count),
        "mean_fanin": sum(fanin) / node_count if node_count else 0.0,
        "mean_fanout": sum(fanout) / node_count if node_count else 0.0,
        "lut_nodes": float(lut_nodes),
        "ff_nodes": float(ff_nodes),
        "carry_nodes": float(carry_nodes),
        "mean_edge_distance": sum(distances) / edge_count if edge_count else 0.0,
        "max_edge_distance": max(distances, default=0.0),
        "placement_span_x": max(x_coords) - min(x_coords) if x_coords else 0.0,
        "placement_span_y": max(y_coords) - min(y_coords) if y_coords else 0.0,
    }


def _feature(features: list[Any], index: int) -> float:
    if index >= len(features):
        return 0.0
    return float(features[index])


def _named_feature(
    features: list[Any],
    feature_names: list[str] | None,
    feature_name: str,
    fallback_index: int,
) -> float:
    if feature_names and feature_name in feature_names:
        return _feature(features, feature_names.index(feature_name))
    return _feature(features, fallback_index)


def _named_feature_or_zero(
    features: list[Any],
    feature_names: list[str] | None,
    feature_name: str,
) -> float:
    if feature_names and feature_name in feature_names:
        return _feature(features, feature_names.index(feature_name))
    return 0.0


def _is_lut_node(node: dict[str, Any]) -> bool:
    return node.get("cell_type") in {"SB_LUT4", "ICESTORM_LC"}


def _sample_id_for_row(row: dict[str, Any]) -> str:
    suffix = str(row["target_clock_mhz"]).replace(".", "p")
    sample_id = f"{row['design_id']}@{suffix}mhz"
    route_seed = row.get("metadata", {}).get("route_seed")
    if route_seed is not None:
        sample_id += f"@seed{route_seed}"
    return sample_id


def _find_run_netlist(
    sweep_roots: list[Path],
    *,
    design_id: str,
    target_clock_mhz: float,
    route_seed: int | None,
    netlist_name: str,
) -> Path:
    frequency_dir = _frequency_dir_name(target_clock_mhz)
    relative_dir = Path(frequency_dir) / design_id
    if route_seed is not None:
        relative_dir = Path(f"seed_{route_seed}") / relative_dir

    for root in sweep_roots:
        candidate = root / relative_dir / netlist_name
        if candidate.exists():
            return candidate

    sample_id = f"{design_id}@{frequency_dir}"
    if route_seed is not None:
        sample_id += f"@seed{route_seed}"
    raise FileNotFoundError(f"Missing '{netlist_name}' for sample '{sample_id}'.")


def _frequency_dir_name(frequency_mhz: float) -> str:
    frequency = float(frequency_mhz)
    if frequency.is_integer():
        return f"{int(frequency)}mhz"
    return f"{str(frequency).replace('.', 'p')}mhz"


def _bel_coordinate(cell: dict[str, Any], *, axis: str) -> int:
    bel = cell.get("attributes", {}).get("NEXTPNR_BEL", "")
    if not bel:
        return 0
    parts = bel.split("/")
    prefix = "X" if axis == "x" else "Y"
    for part in parts:
        if part.startswith(prefix) and part[1:].isdigit():
            return int(part[1:])
    return 0


def _is_ff_cell(cell: dict[str, Any]) -> int:
    cell_type = cell["type"]
    if cell_type.startswith("SB_DFF"):
        return 1
    return int(cell.get("parameters", {}).get("DFF_ENABLE") == "1")


def _has_carry(cell: dict[str, Any]) -> int:
    if cell["type"] == "SB_CARRY":
        return 1
    return int(cell.get("parameters", {}).get("CARRY_ENABLE") == "1")


def _manhattan_distance(source: dict[str, Any], target: dict[str, Any]) -> int:
    return abs(int(source.get("bel_x", 0)) - int(target.get("bel_x", 0))) + abs(
        int(source.get("bel_y", 0)) - int(target.get("bel_y", 0))
    )
