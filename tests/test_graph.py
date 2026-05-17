import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.graph import build_cell_graph, write_graphs_from_corpus


class GraphTests(unittest.TestCase):
    def test_build_cell_graph_aggregates_edges(self) -> None:
        netlist = json.dumps(
            {
                "modules": {
                    "top": {
                        "cells": {
                            "src": {
                                "type": "SB_DFF",
                                "port_directions": {"Q": "output"},
                                "connections": {"Q": [1, 2]},
                            },
                            "sink": {
                                "type": "SB_LUT4",
                                "port_directions": {"I0": "input", "I1": "input", "O": "output"},
                                "connections": {"I0": [1], "I1": [2], "O": [3]},
                            },
                            "sink_2": {
                                "type": "SB_DFF",
                                "port_directions": {"D": "input"},
                                "connections": {"D": [3]},
                            },
                        }
                    }
                }
            }
        )

        graph = build_cell_graph(netlist, top_module="top")

        self.assertEqual(
            graph["edges"],
            [
                {"source": "sink", "target": "sink_2", "width": 1},
                {"source": "src", "target": "sink", "width": 2},
            ],
        )
        node_by_id = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(node_by_id["src"]["fanout"], 1)
        self.assertEqual(node_by_id["sink"]["fanin"], 1)

    def test_write_graphs_from_corpus_reads_manifest_netlists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            design_dir = root / "corpus" / "demo"
            design_dir.mkdir(parents=True)
            (root / "corpus" / "manifest.jsonl").write_text(
                json.dumps({"design_id": "demo", "rtl_path": "demo/design.v"}) + "\n",
                encoding="utf-8",
            )
            (design_dir / "design.json").write_text(
                '{"modules":{"demo":{"cells":{}}}}',
                encoding="utf-8",
            )

            written = write_graphs_from_corpus(root / "corpus", root / "graphs")

        self.assertEqual(len(written), 1)
        self.assertEqual(written[0].name, "demo.json")


if __name__ == "__main__":
    unittest.main()
