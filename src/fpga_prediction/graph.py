from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def build_cell_graph(netlist_text: str, *, top_module: str) -> dict[str, Any]:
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
        "design_id": top_module,
        "nodes": nodes,
        "edges": edges,
    }


def write_graphs_from_corpus(corpus_dir: str | Path, output_dir: str | Path) -> list[Path]:
    corpus_root = Path(corpus_dir)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []

    for line in (corpus_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        design_dir = corpus_root / Path(entry["rtl_path"]).parent
        graph = build_cell_graph(
            (design_dir / "design.json").read_text(encoding="utf-8"),
            top_module=entry["design_id"],
        )
        output_path = output_root / f"{entry['design_id']}.json"
        output_path.write_text(
            json.dumps(graph, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written_paths.append(output_path)

    return written_paths
