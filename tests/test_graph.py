import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.graph import (
    build_cell_graph,
    summarize_graph,
    vectorize_graph,
    write_graphs_from_corpus,
    write_graphs_from_runs,
    write_vectorized_graphs,
)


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
                {
                    "source": "sink",
                    "target": "sink_2",
                    "width": 1,
                    "manhattan_distance": 0,
                },
                {
                    "source": "src",
                    "target": "sink",
                    "width": 2,
                    "manhattan_distance": 0,
                },
            ],
        )
        node_by_id = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(node_by_id["src"]["fanout"], 1)
        self.assertEqual(node_by_id["sink"]["fanin"], 1)
        self.assertEqual(node_by_id["src"]["bel_x"], 0)
        self.assertEqual(graph["edges"][0]["manhattan_distance"], 0)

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

    def test_write_graphs_from_corpus_can_read_routed_netlists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            design_dir = root / "corpus" / "demo"
            design_dir.mkdir(parents=True)
            (root / "corpus" / "manifest.jsonl").write_text(
                json.dumps({"design_id": "demo", "rtl_path": "demo/design.v"}) + "\n",
                encoding="utf-8",
            )
            (design_dir / "routed.json").write_text(
                '{"modules":{"top":{"cells":{}}}}',
                encoding="utf-8",
            )

            written = write_graphs_from_corpus(
                root / "corpus",
                root / "routed_graphs",
                netlist_name="routed.json",
                top_module="top",
            )
            graph = json.loads(written[0].read_text(encoding="utf-8"))

        self.assertEqual(graph["design_id"], "demo")

    def test_write_graphs_from_runs_uses_sample_specific_routed_netlists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            dataset_path.write_text(
                json.dumps(
                    {
                        "design_id": "demo",
                        "target_clock_mhz": 100.0,
                        "metadata": {"route_seed": 7},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            design_dir = root / "sweep" / "seed_7" / "100mhz" / "demo"
            design_dir.mkdir(parents=True)
            (design_dir / "routed.json").write_text(
                '{"modules":{"top":{"cells":{}}}}',
                encoding="utf-8",
            )

            written = write_graphs_from_runs(
                dataset_path,
                [root / "sweep"],
                root / "graphs",
            )

        self.assertEqual(len(written), 1)
        self.assertEqual(written[0].name, "demo@100p0mhz@seed7.json")

    def test_vectorize_graph_uses_frozen_schema(self) -> None:
        graph = {
            "design_id": "demo",
            "nodes": [
                {
                    "id": "a",
                    "cell_type": "SB_DFF",
                    "fanin": 0,
                    "fanout": 1,
                    "input_ports": 1,
                    "output_ports": 1,
                },
                {
                    "id": "b",
                    "cell_type": "SB_LUT4",
                    "fanin": 1,
                    "fanout": 0,
                    "input_ports": 1,
                    "output_ports": 1,
                },
            ],
            "edges": [{"source": "a", "target": "b", "width": 2}],
        }
        schema = {
            "cell_types": ["SB_DFF", "SB_LUT4"],
            "node_feature_names": [],
            "edge_feature_names": [],
        }

        vectorized = vectorize_graph(graph, schema)

        self.assertEqual(
            vectorized["node_features"],
            [
                [0, 1, 1, 1, 0.0, 0.0, 0.0, 0.0, 1, 0],
                [1, 0, 1, 1, 0.0, 0.0, 0.0, 0.0, 0, 1],
            ],
        )
        self.assertEqual(vectorized["edge_index"], [[0], [1]])
        self.assertEqual(vectorized["edge_features"], [[2, 0.0]])

    def test_write_vectorized_graphs_writes_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            (raw_dir / "demo.json").write_text(
                json.dumps(
                    {
                        "design_id": "demo",
                        "nodes": [
                            {
                                "id": "a",
                                "cell_type": "SB_DFF",
                                "fanin": 0,
                                "fanout": 0,
                                "input_ports": 1,
                                "output_ports": 1,
                            }
                        ],
                        "edges": [],
                    }
                ),
                encoding="utf-8",
            )

            schema, written = write_vectorized_graphs(
                raw_dir,
                root / "vectorized",
                schema_path=root / "schema.json",
            )

            self.assertEqual(schema["cell_types"], ["SB_DFF"])
            self.assertEqual(len(written), 1)
            self.assertTrue((root / "schema.json").exists())

    def test_summarize_graph_matches_raw_and_vectorized_inputs(self) -> None:
        graph = {
            "design_id": "demo",
            "nodes": [
                {
                    "id": "a",
                    "cell_type": "ICESTORM_LC",
                    "fanin": 0,
                    "fanout": 1,
                    "input_ports": 1,
                    "output_ports": 1,
                    "bel_x": 2,
                    "bel_y": 3,
                    "is_ff": 1,
                    "has_carry": 0,
                },
                {
                    "id": "b",
                    "cell_type": "ICESTORM_LC",
                    "fanin": 1,
                    "fanout": 0,
                    "input_ports": 1,
                    "output_ports": 1,
                    "bel_x": 7,
                    "bel_y": 9,
                    "is_ff": 0,
                    "has_carry": 1,
                },
            ],
            "edges": [
                {
                    "source": "a",
                    "target": "b",
                    "width": 1,
                    "manhattan_distance": 11,
                }
            ],
        }
        schema = {
            "cell_types": ["ICESTORM_LC"],
            "node_feature_names": [
                "fanin",
                "fanout",
                "input_ports",
                "output_ports",
                "bel_x",
                "bel_y",
                "is_ff",
                "has_carry",
                "cell_type=ICESTORM_LC",
            ],
            "edge_feature_names": ["width", "manhattan_distance"],
        }

        raw_summary = summarize_graph(graph)
        vectorized_summary = summarize_graph(vectorize_graph(graph, schema))

        self.assertEqual(raw_summary, vectorized_summary)
        self.assertEqual(raw_summary["lut_nodes"], 2.0)
        self.assertEqual(raw_summary["ff_nodes"], 1.0)
        self.assertEqual(raw_summary["carry_nodes"], 1.0)
        self.assertEqual(raw_summary["placement_span_x"], 5.0)
        self.assertEqual(raw_summary["max_edge_distance"], 11.0)

    def test_build_cell_graph_extracts_routed_placement_features(self) -> None:
        netlist = json.dumps(
            {
                "modules": {
                    "top": {
                        "cells": {
                            "src": {
                                "type": "ICESTORM_LC",
                                "attributes": {"NEXTPNR_BEL": "X3/Y4/lc0"},
                                "parameters": {
                                    "DFF_ENABLE": "1",
                                    "CARRY_ENABLE": "0",
                                },
                                "port_directions": {"O": "output"},
                                "connections": {"O": [1]},
                            },
                            "sink": {
                                "type": "ICESTORM_LC",
                                "attributes": {"NEXTPNR_BEL": "X8/Y10/lc0"},
                                "parameters": {
                                    "DFF_ENABLE": "0",
                                    "CARRY_ENABLE": "1",
                                },
                                "port_directions": {"I0": "input"},
                                "connections": {"I0": [1]},
                            },
                        }
                    }
                }
            }
        )

        graph = build_cell_graph(netlist, top_module="top")
        node_by_id = {node["id"]: node for node in graph["nodes"]}

        self.assertEqual(node_by_id["src"]["bel_x"], 3)
        self.assertEqual(node_by_id["src"]["bel_y"], 4)
        self.assertEqual(node_by_id["src"]["is_ff"], 1)
        self.assertEqual(node_by_id["sink"]["has_carry"], 1)
        self.assertEqual(graph["edges"][0]["manhattan_distance"], 11)


if __name__ == "__main__":
    unittest.main()
