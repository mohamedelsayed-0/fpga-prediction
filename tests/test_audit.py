import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.audit import (
    audit_dataset,
    audit_graph_samples,
    audit_graph_summary_features,
)


class AuditTests(unittest.TestCase):
    def test_audit_dataset_reports_training_readiness(self) -> None:
        row = {
            "design_id": "pipe_w8_s4",
            "target_clock_mhz": 200.0,
            "metadata": {"design": {"family": "pipeline_chain"}},
            "timing": {"wns_ns": 1.0, "timing_met": True},
            "routing": {
                "congestion_score": 0.25,
                "routing_overflow": 0.0,
                "wire_utilization": None,
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            dataset_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            (graph_dir / "pipe_w8_s4.json").write_text("{}", encoding="utf-8")

            audit = audit_dataset(dataset_path, graph_dir=graph_dir)

        self.assertTrue(audit["ready_for_graph_training"])
        self.assertEqual(audit["family_rows"]["pipeline_chain"]["designs"], 1)
        self.assertEqual(audit["graph_coverage"]["available"], 1)
        self.assertEqual(audit["routing_label_rows"]["congestion_score"], 1)
        self.assertEqual(audit["routing_label_rows"]["wire_utilization"], 0)

    def test_audit_dataset_can_require_routing_labels(self) -> None:
        rows = [
            {
                "design_id": "a",
                "target_clock_mhz": 100.0,
                "metadata": {"design": {"family": "demo"}},
                "timing": {"wns_ns": 1.0, "timing_met": True},
                "routing": {"congestion_score": 0.1},
            },
            {
                "design_id": "b",
                "target_clock_mhz": 100.0,
                "metadata": {"design": {"family": "demo"}},
                "timing": {"wns_ns": -1.0, "timing_met": False},
                "routing": {"congestion_score": None},
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runs.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            audit = audit_dataset(
                path,
                required_routing_labels=["congestion_score"],
            )

        self.assertFalse(audit["ready_for_graph_training"])
        self.assertEqual(
            audit["missing_required_routing_label_rows"],
            {"congestion_score": 1},
        )
        self.assertIn(
            "missing_required_routing_label:congestion_score",
            audit["issues"],
        )

    def test_audit_dataset_rejects_unknown_required_routing_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runs.jsonl"
            path.write_text("", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Unsupported routing label"):
                audit_dataset(path, required_routing_labels=["typo_label"])

    def test_audit_graph_samples_reports_mapping_and_split_safety(self) -> None:
        rows = [
            {
                "design_id": "a",
                "family": "demo",
                "split": "train",
                "target_clock_mhz": 100.0,
                "graph_path": "a.json",
                "split_strategy": "grouped-design",
                "graph_stage": "pre-route",
                "labels": {
                    "critical_path_cells": ["n1"],
                    "critical_path_unmapped_cells": ["n2"],
                    "congestion_score": 0.1,
                    "routing_overflow": 0.0,
                },
            },
            {
                "design_id": "b",
                "family": "demo",
                "split": "test",
                "target_clock_mhz": 200.0,
                "graph_path": "b.json",
                "split_strategy": "grouped-design",
                "graph_stage": "pre-route",
                "labels": {
                    "critical_path_cells": ["n3"],
                    "critical_path_unmapped_cells": [],
                    "congestion_score": None,
                    "routing_overflow": 2.0,
                },
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            audit = audit_graph_samples(path)

        self.assertTrue(audit["ready_for_training"])
        self.assertEqual(audit["split_strategy"], "grouped-design")
        self.assertEqual(audit["graph_stage"], "pre-route")
        self.assertEqual(audit["critical_path_cells"]["mapped"], 2)
        self.assertEqual(audit["critical_path_cells"]["mapping_ratio"], 2 / 3)
        self.assertEqual(audit["routing_label_rows"]["congestion_score"], 1)
        self.assertEqual(audit["routing_label_rows"]["routing_overflow"], 2)

    def test_audit_graph_samples_can_require_specific_labels(self) -> None:
        rows = [
            {
                "design_id": "a",
                "family": "demo",
                "split": "train",
                "target_clock_mhz": 100.0,
                "graph_path": "a.json",
                "split_strategy": "grouped-design",
                "labels": {
                    "critical_path_cells": [],
                    "critical_path_unmapped_cells": [],
                    "congestion_score": 0.1,
                },
            },
            {
                "design_id": "b",
                "family": "demo",
                "split": "test",
                "target_clock_mhz": 100.0,
                "graph_path": "b.json",
                "split_strategy": "grouped-design",
                "labels": {
                    "critical_path_cells": [],
                    "critical_path_unmapped_cells": [],
                    "congestion_score": None,
                },
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            audit = audit_graph_samples(
                path,
                required_labels=["congestion_score"],
            )

        self.assertFalse(audit["ready_for_training"])
        self.assertEqual(
            audit["missing_required_label_rows"],
            {"congestion_score": 1},
        )
        self.assertIn("missing_required_label:congestion_score", audit["issues"])

    def test_audit_graph_samples_allows_frequency_holdout_design_overlap(self) -> None:
        rows = [
            {
                "design_id": "a",
                "family": "demo",
                "split": split,
                "target_clock_mhz": frequency,
                "graph_path": "a.json",
                "split_strategy": "frequency-holdout",
                "graph_stage": "pre-route",
                "labels": {
                    "critical_path_cells": [],
                    "critical_path_unmapped_cells": [],
                },
            }
            for split, frequency in [("train", 100.0), ("test", 200.0)]
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            audit = audit_graph_samples(path)

        self.assertTrue(audit["ready_for_training"])
        self.assertEqual(audit["leaking_designs"], ["a"])
        self.assertEqual(audit["issues"], [])

    def test_audit_graph_samples_rejects_grouped_design_leakage(self) -> None:
        rows = [
            {
                "design_id": "a",
                "family": "demo",
                "split": split,
                "target_clock_mhz": frequency,
                "graph_path": "a.json",
                "split_strategy": "grouped-design",
                "graph_stage": "pre-route",
                "labels": {
                    "critical_path_cells": [],
                    "critical_path_unmapped_cells": [],
                },
            }
            for split, frequency in [("train", 100.0), ("test", 200.0)]
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            audit = audit_graph_samples(path)

        self.assertFalse(audit["ready_for_training"])
        self.assertEqual(audit["issues"], ["design_split_leakage"])

    def test_audit_dataset_treats_route_seeds_as_distinct_samples(self) -> None:
        rows = [
            {
                "design_id": "pipe_w8_s4",
                "target_clock_mhz": 200.0,
                "metadata": {
                    "design": {"family": "pipeline_chain"},
                    "route_seed": seed,
                },
                "timing": {"wns_ns": 1.0, "timing_met": True},
            }
            for seed in [1, 2]
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "runs.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            audit = audit_dataset(path)

        self.assertEqual(audit["duplicate_samples"], 0)
        self.assertEqual(audit["route_seed_rows"], {"1": 1, "2": 1})
        self.assertEqual(audit["seed_variation"]["groups_with_multiple_seeds"], 1)
        self.assertEqual(audit["seed_variation"]["max_wns_range_ns"], 0.0)

    def test_audit_graph_summary_features_reports_nonzero_coverage(self) -> None:
        row = {
            "design_id": "a",
            "family": "demo",
            "split": "train",
            "target_clock_mhz": 100.0,
            "graph_path": "a.json",
            "split_strategy": "grouped-design",
            "graph_stage": "routed",
            "labels": {"critical_path_cells": [], "critical_path_unmapped_cells": []},
            "graph_summary_features": {
                "node_count": 2,
                "edge_count": 1,
                "mean_fanin": 0.5,
                "mean_fanout": 0.5,
                "ff_nodes": 1,
                "carry_nodes": 1,
                "mean_edge_distance": 3,
                "max_edge_distance": 3,
                "placement_span_x": 2,
                "placement_span_y": 4,
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = root / "samples.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            (root / "a.json").write_text(
                json.dumps(
                    {
                        "node_feature_names": ["fanin"],
                        "node_features": [[0]],
                        "edge_feature_names": ["width"],
                        "edge_features": [],
                    }
                ),
                encoding="utf-8",
            )

            audit = audit_graph_summary_features(path)

        self.assertEqual(audit["graph_stage"], "routed")
        self.assertEqual(audit["summary_schema"]["embedded_name_rows"], 1)
        self.assertEqual(audit["features"]["placement_span_x"]["nonzero_rows"], 1)
        self.assertEqual(audit["split_means"]["train"]["ff_nodes"], 1)
