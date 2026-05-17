import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.audit import audit_dataset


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
