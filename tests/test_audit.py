import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.audit import audit_dataset, audit_graph_samples


class AuditTests(unittest.TestCase):
    def test_audit_dataset_reports_training_readiness(self) -> None:
        row = {
            "design_id": "pipe_w8_s4",
            "target_clock_mhz": 200.0,
            "metadata": {"design": {"family": "pipeline_chain"}},
            "timing": {"wns_ns": 1.0, "timing_met": True},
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

    def test_audit_graph_samples_reports_mapping_and_split_safety(self) -> None:
        rows = [
            {
                "design_id": "a",
                "split": "train",
                "labels": {
                    "critical_path_cells": ["n1"],
                    "critical_path_unmapped_cells": ["n2"],
                },
            },
            {
                "design_id": "b",
                "split": "test",
                "labels": {
                    "critical_path_cells": ["n3"],
                    "critical_path_unmapped_cells": [],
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
        self.assertEqual(audit["critical_path_cells"]["mapped"], 2)
        self.assertEqual(audit["critical_path_cells"]["mapping_ratio"], 2 / 3)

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
