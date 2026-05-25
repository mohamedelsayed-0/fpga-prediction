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
    evaluate_cross_frequency,
    evaluate_cross_frequency_matrix,
    evaluate_delay_aware_baseline,
    evaluate_delay_aware_cross_frequency,
    evaluate_delay_aware_split_baseline,
    evaluate_routing_baseline,
    evaluate_routing_split_baseline,
    load_feature_frame,
    load_sample_feature_frame,
    predict_delay_baseline,
    predict_routing_baseline,
    predict_timing_baseline,
    train_delay_baseline_model,
    train_routing_baseline_model,
    train_timing_baseline_model,
)


def make_row(
    design_id: str,
    target_clock_mhz: float,
    wns_ns: float,
    *,
    family: str | None = None,
) -> dict:
    row = {
        "design_id": design_id,
        "target_clock_mhz": target_clock_mhz,
        "timing": {
            "wns_ns": wns_ns,
            "critical_path_delay_ns": (1000.0 / target_clock_mhz) - wns_ns,
            "timing_met": wns_ns >= 0,
        },
        "utilization": {
            "lut_count": 10,
            "ff_count": 20,
            "bram_count": 0,
        },
        "metadata": {"design": {"family": family}} if family else {},
    }
    row["routing"] = {
        "congestion_score": 0.01 * abs(wns_ns),
        "routing_overflow": max(0.0, -wns_ns),
        "wire_utilization": 0.1 + (target_clock_mhz / 1000.0),
    }
    return row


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
        self.assertEqual(frame.iloc[0]["congestion_score"], 0.01)
        self.assertTrue(frame.iloc[0]["timing_met"])

    def test_load_feature_frame_drops_rows_with_missing_feature_values(self) -> None:
        complete = make_row("complete", 100.0, 1.0)
        incomplete = make_row("incomplete", 100.0, 1.0)
        incomplete["utilization"]["lut_count"] = None

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "runs.jsonl"
            dataset_path.write_text(
                "\n".join(json.dumps(row) for row in [complete, incomplete]) + "\n",
                encoding="utf-8",
            )

            frame = load_feature_frame(dataset_path)

        self.assertEqual(list(frame["design_id"]), ["complete"])

    def test_load_sample_feature_frame_flattens_prepared_manifests(self) -> None:
        row = {
            "sample_id": "a@100p0mhz",
            "design_id": "a",
            "family": "demo",
            "split": "train",
            "target_clock_mhz": 100.0,
            "labels": {
                "wns_ns": 1.0,
                "critical_path_delay_ns": 9.0,
                "timing_met": True,
                "congestion_score": 0.25,
                "routing_overflow": 0.0,
                "wire_utilization": 0.5,
            },
            "global_features": {
                "lut_count": 10,
                "ff_count": 20,
                "bram_count": 0,
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            frame = load_sample_feature_frame(path)

        self.assertEqual(list(frame["sample_id"]), ["a@100p0mhz"])
        self.assertEqual(list(frame["split"]), ["train"])
        self.assertEqual(frame.iloc[0]["congestion_score"], 0.25)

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
                    "critical_path_delay_ns": (1000.0 / freq) - wns,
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
                    "critical_path_delay_ns": (1000.0 / freq) - wns,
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
                    "critical_path_delay_ns": (1000.0 / freq) - wns,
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
                    "critical_path_delay_ns": (1000.0 / freq) - wns,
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

    def test_evaluate_cross_frequency_trains_and_tests_on_distinct_clocks(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "wns_ns": wns,
                    "critical_path_delay_ns": (1000.0 / freq) - wns,
                    "timing_met": wns >= 0,
                }
                for design_id, lut, ff in [("a", 10, 20), ("b", 30, 40)]
                for freq, wns in [(100.0, 1.0), (200.0, -1.0)]
            ]
        )

        metrics = evaluate_cross_frequency(
            frame,
            train_frequencies_mhz=[100.0],
            test_frequencies_mhz=[200.0],
        )

        self.assertEqual(metrics["train_frequencies_mhz"], [100.0])
        self.assertEqual(metrics["test_frequencies_mhz"], [200.0])
        self.assertEqual(metrics["train_rows"], 2)
        self.assertEqual(metrics["test_rows"], 2)

    def test_evaluate_cross_frequency_matrix_runs_every_direction(self) -> None:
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
                for design_id, lut, ff in [("a", 10, 20), ("b", 30, 40)]
                for freq, wns in [(100.0, 1.0), (200.0, -1.0), (300.0, -2.0)]
            ]
        )

        metrics = evaluate_cross_frequency_matrix(frame)

        self.assertEqual(metrics["frequencies_mhz"], [100.0, 200.0, 300.0])
        self.assertEqual(len(metrics["pairs"]), 6)

    def test_evaluate_delay_aware_baseline_derives_wns_from_predicted_delay(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "wns_ns": wns,
                    "critical_path_delay_ns": (1000.0 / freq) - wns,
                    "timing_met": wns >= 0,
                }
                for design_id, lut, ff in [("a", 10, 20), ("b", 30, 40)]
                for freq, wns in [(100.0, 1.0), (200.0, -1.0)]
            ]
        )

        metrics = evaluate_delay_aware_baseline(frame, n_splits=2)

        self.assertEqual(metrics["regression_target"], "critical_path_delay_ns")
        self.assertIn("mae", metrics["regression"])

    def test_train_timing_baseline_model_saves_predictable_bundle(self) -> None:
        rows = [
            make_row("a", 100.0, 1.0),
            make_row("a", 200.0, -1.0),
            make_row("b", 100.0, 0.5),
            make_row("b", 200.0, -0.5),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "runs.jsonl"
            model_path = Path(tmpdir) / "timing-baseline.pkl"
            dataset_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            training = train_timing_baseline_model(
                dataset_path,
                model_output_path=model_path,
            )
            prediction = predict_timing_baseline(
                model_path,
                target_clock_mhz=150.0,
                lut_count=10,
                ff_count=20,
            )
            model_exists = model_path.exists()

        self.assertTrue(model_exists)
        self.assertEqual(training["regression_target"], "wns_ns")
        self.assertEqual(prediction["model_kind"], "timing-random-forest")
        self.assertIn("timing_probability", prediction)

    def test_evaluate_delay_aware_cross_frequency_uses_path_delay_target(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "wns_ns": wns,
                    "critical_path_delay_ns": (1000.0 / freq) - wns,
                    "timing_met": wns >= 0,
                }
                for design_id, lut, ff in [("a", 10, 20), ("b", 30, 40)]
                for freq, wns in [(100.0, 1.0), (200.0, -1.0)]
            ]
        )

        metrics = evaluate_delay_aware_cross_frequency(
            frame,
            train_frequencies_mhz=[100.0],
            test_frequencies_mhz=[200.0],
        )

        self.assertEqual(metrics["regression_target"], "critical_path_delay_ns")

    def test_evaluate_delay_aware_split_baseline_uses_manifest_splits(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "split": split,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "wns_ns": wns,
                    "critical_path_delay_ns": (1000.0 / freq) - wns,
                    "timing_met": wns >= 0,
                }
                for design_id, split, lut, ff, rows in [
                    ("a", "train", 10, 20, [(100.0, 1.0), (200.0, -1.0)]),
                    ("b", "val", 30, 40, [(100.0, 0.5)]),
                    ("c", "test", 50, 60, [(200.0, -0.5)]),
                ]
                for freq, wns in rows
            ]
        )

        metrics = evaluate_delay_aware_split_baseline(frame)

        self.assertEqual(metrics["regression_target"], "critical_path_delay_ns")
        self.assertEqual(metrics["splits"]["train"]["rows"], 2)
        self.assertEqual(metrics["splits"]["val"]["rows"], 1)
        self.assertEqual(metrics["splits"]["test"]["rows"], 1)

    def test_train_delay_baseline_model_saves_predictable_bundle(self) -> None:
        rows = [
            make_row("a", 100.0, 1.0),
            make_row("a", 200.0, -1.0),
            make_row("b", 100.0, 0.5),
            make_row("b", 200.0, -0.5),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "runs.jsonl"
            model_path = Path(tmpdir) / "delay-baseline.pkl"
            dataset_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            training = train_delay_baseline_model(
                dataset_path,
                model_output_path=model_path,
            )
            prediction = predict_delay_baseline(
                model_path,
                target_clock_mhz=150.0,
                lut_count=10,
                ff_count=20,
            )
            model_exists = model_path.exists()

        self.assertTrue(model_exists)
        self.assertEqual(training["regression_target"], "critical_path_delay_ns")
        self.assertEqual(prediction["model_kind"], "delay-aware-random-forest")
        self.assertIn("predicted_wns_ns", prediction)

    def test_saved_delay_baseline_accepts_vectorized_graph_features(self) -> None:
        rows = [
            make_row("a", 100.0, 1.0),
            make_row("b", 200.0, -1.0),
        ]
        graph = {
            "design_id": "a",
            "node_feature_names": [
                "fanin",
                "fanout",
                "input_ports",
                "output_ports",
                "bel_x",
                "bel_y",
                "is_ff",
                "has_carry",
                "cell_type=SB_LUT4",
            ],
            "node_features": [[0, 1, 1, 1, 2, 3, 0, 0, 1]],
            "edge_index": [[], []],
            "edge_feature_names": ["width", "manhattan_distance"],
            "edge_features": [],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            model_path = root / "delay-baseline.pkl"
            dataset_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            for design_id in ("a", "b"):
                graph_path = graph_dir / f"{design_id}.json"
                graph_path.write_text(
                    json.dumps(graph | {"design_id": design_id}),
                    encoding="utf-8",
                )

            training = train_delay_baseline_model(
                dataset_path,
                graph_dir=graph_dir,
                model_output_path=model_path,
            )
            prediction = predict_delay_baseline(
                model_path,
                target_clock_mhz=150.0,
                lut_count=10,
                ff_count=20,
                graph_path=graph_dir / "a.json",
            )

        self.assertIn("lut_nodes", training["features"])
        self.assertEqual(prediction["model_kind"], "delay-aware-random-forest")

    def test_evaluate_routing_baseline_predicts_routing_pressure(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "wns_ns": 1.0,
                    "timing_met": True,
                    "congestion_score": congestion,
                    "routing_overflow": congestion * 10,
                    "wire_utilization": 0.1 + congestion,
                }
                for design_id, lut, ff, congestion in [
                    ("a", 10, 20, 0.01),
                    ("b", 30, 40, 0.02),
                    ("c", 50, 60, 0.03),
                ]
                for freq in [100.0, 200.0]
            ]
        )

        metrics = evaluate_routing_baseline(frame, target="routing_overflow")

        self.assertEqual(metrics["regression_target"], "routing_overflow")
        self.assertEqual(metrics["rows"], 6)
        self.assertIn("mae", metrics["regression"])

    def test_evaluate_routing_split_baseline_uses_manifest_splits(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "design_id": design_id,
                    "split": split,
                    "target_clock_mhz": freq,
                    "lut_count": lut,
                    "ff_count": ff,
                    "bram_count": 0,
                    "congestion_score": congestion,
                    "routing_overflow": congestion * 10,
                    "wire_utilization": 0.1 + congestion,
                }
                for design_id, split, lut, ff, congestion, frequencies in [
                    ("a", "train", 10, 20, 0.01, [100.0, 200.0]),
                    ("b", "val", 30, 40, 0.02, [100.0]),
                    ("c", "test", 50, 60, 0.03, [200.0]),
                ]
                for freq in frequencies
            ]
        )

        metrics = evaluate_routing_split_baseline(frame, target="wire_utilization")

        self.assertEqual(metrics["regression_target"], "wire_utilization")
        self.assertEqual(metrics["splits"]["train"]["rows"], 2)
        self.assertEqual(metrics["splits"]["val"]["rows"], 1)
        self.assertEqual(metrics["splits"]["test"]["rows"], 1)

    def test_train_routing_baseline_model_saves_predictable_bundle(self) -> None:
        rows = [
            make_row("a", 100.0, 1.0),
            make_row("a", 200.0, -1.0),
            make_row("b", 100.0, 0.5),
            make_row("b", 200.0, -0.5),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "runs.jsonl"
            model_path = Path(tmpdir) / "routing-baseline.pkl"
            dataset_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            training = train_routing_baseline_model(
                dataset_path,
                target="wire_utilization",
                model_output_path=model_path,
            )
            prediction = predict_routing_baseline(
                model_path,
                target_clock_mhz=150.0,
                lut_count=10,
                ff_count=20,
            )
            model_exists = model_path.exists()

        self.assertTrue(model_exists)
        self.assertEqual(training["regression_target"], "wire_utilization")
        self.assertEqual(prediction["model_kind"], "routing-pressure-random-forest")
        self.assertEqual(prediction["routing_target"], "wire_utilization")
        self.assertIn("predicted_wire_utilization", prediction)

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

    def test_attach_graph_features_uses_sample_ids_for_routed_graphs(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "sample_id": "demo@100p0mhz@seed1",
                    "design_id": "demo",
                    "target_clock_mhz": 100.0,
                    "lut_count": 1,
                    "ff_count": 1,
                    "bram_count": 0,
                    "wns_ns": 1.0,
                    "timing_met": True,
                },
                {
                    "sample_id": "demo@200p0mhz@seed1",
                    "design_id": "demo",
                    "target_clock_mhz": 200.0,
                    "lut_count": 1,
                    "ff_count": 1,
                    "bram_count": 0,
                    "wns_ns": -1.0,
                    "timing_met": False,
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "demo@100p0mhz@seed1.json").write_text(
                json.dumps(
                    {
                        "design_id": "demo",
                        "nodes": [{"cell_type": "ICESTORM_LC", "fanin": 0, "fanout": 0}],
                        "edges": [],
                    }
                ),
                encoding="utf-8",
            )
            merged = attach_graph_features(frame, tmpdir)

        self.assertEqual(list(merged["sample_id"]), ["demo@100p0mhz@seed1"])


if __name__ == "__main__":
    unittest.main()
