from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

BASE_NODE_FEATURE_NAMES = ["fanin", "fanout", "input_ports", "output_ports"]
EDGE_FEATURE_NAMES = ["width"]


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
            }
        )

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
        base_features = [node[name] for name in BASE_NODE_FEATURE_NAMES]
        one_hot = [int(node["cell_type"] == cell_type) for cell_type in cell_types]
        node_features.append(base_features + one_hot)

    edge_sources = [node_index[edge["source"]] for edge in graph["edges"]]
    edge_targets = [node_index[edge["target"]] for edge in graph["edges"]]
    edge_features = [[edge["width"]] for edge in graph["edges"]]

    return {
        "design_id": graph["design_id"],
        "node_ids": [node["id"] for node in graph["nodes"]],
        "node_features": node_features,
        "edge_index": [edge_sources, edge_targets],
        "edge_features": edge_features,
    }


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
