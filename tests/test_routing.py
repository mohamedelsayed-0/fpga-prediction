import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.routing import backfill_routing_labels


class RoutingBackfillTests(unittest.TestCase):
    def test_backfill_routing_labels_updates_rows_from_nextpnr_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            dataset_path.write_text(
                json.dumps(
                    {
                        "design_id": "demo",
                        "target_clock_mhz": 100.0,
                        "metadata": {"route_seed": 7},
                        "routing": {
                            "congestion_score": None,
                            "routing_overflow": None,
                            "wire_utilization": None,
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            run_dir = root / "sweep" / "seed_7" / "100mhz" / "demo"
            run_dir.mkdir(parents=True)
            (run_dir / "nextpnr.log").write_text(
                "\n".join(
                    [
                        "Info: Routing 100 arcs.",
                        "Info:        1 |       10         90 |   10    90 |         5|       0.01       0.01|",
                        "Info:        2 |       20         80 |   10    10 |         0|       0.01       0.02|",
                    ]
                ),
                encoding="utf-8",
            )

            summary = backfill_routing_labels(
                dataset_path,
                [root / "sweep"],
                root / "enriched.jsonl",
            )
            row = json.loads((root / "enriched.jsonl").read_text(encoding="utf-8"))

        self.assertEqual(summary["updated_rows"], 1)
        self.assertEqual(summary["missing_log_rows"], 0)
        self.assertEqual(row["routing"]["congestion_score"], 0.05)
        self.assertEqual(row["routing"]["routing_overflow"], 0.0)
        self.assertEqual(row["routing"]["wire_utilization"], 0.2)
        self.assertEqual(row["metadata"]["nextpnr_routing"]["routed_arcs"], 100)

    def test_backfill_routing_labels_preserves_rows_without_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            dataset_path.write_text(
                json.dumps(
                    {
                        "design_id": "demo",
                        "target_clock_mhz": 100.0,
                        "routing": {"congestion_score": None},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            summary = backfill_routing_labels(
                dataset_path,
                [root / "sweep"],
                root / "enriched.jsonl",
            )
            row = json.loads((root / "enriched.jsonl").read_text(encoding="utf-8"))

        self.assertEqual(summary["updated_rows"], 0)
        self.assertEqual(summary["missing_log_rows"], 1)
        self.assertIsNone(row["routing"]["congestion_score"])

    def test_backfill_routing_labels_can_overwrite_existing_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            dataset_path.write_text(
                json.dumps(
                    {
                        "design_id": "demo",
                        "target_clock_mhz": 100.0,
                        "routing": {
                            "congestion_score": 999.0,
                            "routing_overflow": 999.0,
                            "wire_utilization": 999.0,
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            run_dir = root / "sweep" / "100mhz" / "demo"
            run_dir.mkdir(parents=True)
            (run_dir / "nextpnr.log").write_text(
                "\n".join(
                    [
                        "Info: Routing 100 arcs.",
                        "Info:        1 |       10         90 |   10    90 |         0|       0.01       0.01|",
                    ]
                ),
                encoding="utf-8",
            )

            summary = backfill_routing_labels(
                dataset_path,
                [root / "sweep"],
                root / "enriched.jsonl",
                overwrite=True,
            )
            row = json.loads((root / "enriched.jsonl").read_text(encoding="utf-8"))

        self.assertEqual(summary["updated_rows"], 1)
        self.assertEqual(summary["existing_rows"], 0)
        self.assertEqual(row["routing"]["congestion_score"], 0.0)
        self.assertEqual(row["routing"]["wire_utilization"], 0.1)


if __name__ == "__main__":
    unittest.main()
