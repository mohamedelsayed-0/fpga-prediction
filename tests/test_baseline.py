import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fpga_prediction.baseline import (
    GRAPH_FEATURE_COLUMNS,
    attach_graph_features,
    evaluate_baseline,
    evaluate_cross_family,
    evaluate_cross_family_matrix,
    load_feature_frame,
)


def make_row(
    design_id: str,
    target_clock_mhz: float,
    wns_ns: float,
    *,
    family: str | None = None,
) -> dict:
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
        "metadata": {"design": {"family": family}} if family else {},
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
        self.assertTrue(frame["family"].isna().all())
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

    def test_evaluate_cross_family_trains_and_tests_on_distinct_families(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "family": family,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "wns_ns": wns,
                    "timing_met": wns >= 0,
                }
                for family, design_id, lut, ff in [
                    ("adder_tree", "a1", 10, 20),
                    ("adder_tree", "a2", 12, 24),
                    ("fir_filter", "f1", 30, 40),
                    ("fir_filter", "f2", 32, 44),
                ]
                for freq, wns in [(100.0, 1.0), (200.0, -1.0)]
            ]
        )

        metrics = evaluate_cross_family(
            frame,
            train_family="adder_tree",
            test_family="fir_filter",
        )

        self.assertEqual(metrics["train_family"], "adder_tree")
        self.assertEqual(metrics["test_family"], "fir_filter")
        self.assertEqual(metrics["train_designs"], 2)
        self.assertEqual(metrics["test_designs"], 2)
        self.assertIn("mae", metrics["regression"])

    def test_evaluate_cross_family_handles_single_class_training_family(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "family": family,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "wns_ns": wns,
                    "timing_met": wns >= 0,
                }
                for family, design_id, lut, ff, rows in [
                    ("adder_tree", "a1", 10, 20, [(100.0, 1.0), (125.0, 0.5)]),
                    ("adder_tree", "a2", 12, 24, [(100.0, 1.2), (125.0, 0.4)]),
                    ("fir_filter", "f1", 30, 40, [(100.0, 0.5), (200.0, -0.5)]),
                ]
                for freq, wns in rows
            ]
        )

        metrics = evaluate_cross_family(
            frame,
            train_family="adder_tree",
            test_family="fir_filter",
        )

        self.assertEqual(metrics["classification"]["roc_auc"], 0.5)

    def test_evaluate_cross_family_matrix_runs_every_direction(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "family": family,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "wns_ns": wns,
                    "timing_met": wns >= 0,
                }
                for family, design_id, lut, ff in [
                    ("adder_tree", "a1", 10, 20),
                    ("fir_filter", "f1", 30, 40),
                    ("pipeline_chain", "p1", 50, 60),
                ]
                for freq, wns in [(100.0, 1.0), (200.0, -1.0)]
            ]
        )

        metrics = evaluate_cross_family_matrix(frame)

        self.assertEqual(
            metrics["families"],
            ["adder_tree", "fir_filter", "pipeline_chain"],
        )
        self.assertEqual(len(metrics["pairs"]), 6)

    def test_attach_graph_features_merges_graph_summaries(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": "demo",
                    "target_clock_mhz": 100.0,
                    "lut_count": 1,
                    "ff_count": 1,
                    "bram_count": 0,
                    "wns_ns": 1.0,
                    "timing_met": True,
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "demo.json").write_text(
                json.dumps(
                    {
                        "design_id": "demo",
                        "nodes": [
                            {
                                "cell_type": "SB_LUT4",
                                "fanin": 1,
                                "fanout": 1,
                            },
                            {
                                "cell_type": "SB_DFF",
                                "fanin": 1,
                                "fanout": 0,
                            },
                        ],
                        "edges": [{"source": "a", "target": "b", "width": 1}],
                    }
                ),
                encoding="utf-8",
            )

            merged = attach_graph_features(frame, tmpdir)

        self.assertEqual(merged.iloc[0]["node_count"], 2)
        self.assertEqual(merged.iloc[0]["edge_count"], 1)
        self.assertTrue(set(GRAPH_FEATURE_COLUMNS).issubset(merged.columns))


if __name__ == "__main__":
    unittest.main()
