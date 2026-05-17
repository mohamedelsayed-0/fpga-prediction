import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fpga_prediction.baseline import evaluate_baseline, load_feature_frame


def make_row(design_id: str, target_clock_mhz: float, wns_ns: float) -> dict:
    return {
        "design_id": design_id,
        "target_clock_mhz": target_clock_mhz,
        "timing": {
            "wns_ns": wns_ns,
            "timing_met": wns_ns >= 0,
        },
        "utilization": {
            "lut_count": 10,
            "ff_count": 20,
            "bram_count": 0,
        },
    }


class BaselineTests(unittest.TestCase):
    def test_load_feature_frame_flattens_jsonl_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "runs.jsonl"
            dataset_path.write_text(
                json.dumps(make_row("a", 100.0, 1.0)) + "\n",
                encoding="utf-8",
            )

            frame = load_feature_frame(dataset_path)

        self.assertEqual(list(frame["design_id"]), ["a"])
        self.assertEqual(frame.iloc[0]["lut_count"], 10)
        self.assertTrue(frame.iloc[0]["timing_met"])

    def test_evaluate_baseline_returns_grouped_metrics(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "wns_ns": wns,
                    "timing_met": wns >= 0,
                }
                for design_id, lut, ff in [("a", 10, 20), ("b", 30, 40), ("c", 50, 60)]
                for freq, wns in [(100.0, 1.0), (200.0, -1.0)]
            ]
        )

        metrics = evaluate_baseline(frame)

        self.assertEqual(metrics["rows"], 6)
        self.assertEqual(metrics["designs"], 3)
        self.assertIn("mae", metrics["regression"])
        self.assertIn("accuracy", metrics["classification"])


if __name__ == "__main__":
    unittest.main()
