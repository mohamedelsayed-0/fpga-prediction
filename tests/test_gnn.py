import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.gnn import (
    GraphTimingNet,
    _fit_training_stats,
    load_graph_samples,
    predict_gnn,
    predict_gnn_graph,
    train_and_evaluate_gnn,
    train_and_evaluate_gnn_ablation,
    train_and_evaluate_gnn_cross_frequency,
    train_and_evaluate_gnn_multiseed_ablation,
)


SCHEMA_NODE_FEATURE_NAMES = [
    "fanin",
    "fanout",
    "input_ports",
    "output_ports",
    "bel_x",
    "bel_y",
    "is_ff",
    "has_carry",
    "cell_type=SB_DFF",
    "cell_type=SB_LUT4",
]
SCHEMA_EDGE_FEATURE_NAMES = ["width", "manhattan_distance"]


class GnnTests(unittest.TestCase):
    def test_graph_model_emits_regression_and_classification_outputs(self) -> None:
        model = GraphTimingNet(
            node_feature_count=2,
            edge_feature_count=1,
            global_feature_count=5,
            hidden_dim=4,
            message_passing_steps=1,
        )

        import torch

        wns_pred, timing_logit, critical_path_logits = model(
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([[0], [1]]),
            torch.tensor([[1.0]]),
            torch.tensor([100.0, 1.0, 2.0, 0.0, 0.0]),
        )

        self.assertEqual(wns_pred.ndim, 0)
        self.assertEqual(timing_logit.ndim, 0)
        self.assertEqual(tuple(critical_path_logits.shape), (2,))

    def test_residual_hybrid_model_emits_outputs(self) -> None:
        model = GraphTimingNet(
            node_feature_count=2,
            edge_feature_count=1,
            global_feature_count=5,
            summary_feature_count=10,
            hidden_dim=4,
            message_passing_steps=1,
            model_variant="residual-hybrid",
        )

        import torch

        wns_pred, timing_logit, critical_path_logits = model(
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([[0], [1]]),
            torch.tensor([[1.0]]),
            torch.tensor([100.0, 1.0, 2.0, 0.0, 0.0]),
            torch.arange(10, dtype=torch.float32),
        )

        self.assertEqual(wns_pred.ndim, 0)
        self.assertEqual(timing_logit.ndim, 0)
        self.assertEqual(tuple(critical_path_logits.shape), (2,))

    def test_train_and_evaluate_gnn_reads_manifest_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            for design_id in ("a", "b", "c"):
                (graph_dir / f"{design_id}.json").write_text(
                    json.dumps(
                        {
                            "design_id": design_id,
                            "node_features": [[1, 0], [0, 1]],
                            "edge_index": [[0], [1]],
                            "edge_features": [[1]],
                            "node_ids": ["n0", "n1"],
                        }
                    ),
                    encoding="utf-8",
                )

            rows = [
                _sample_row("a", "train", 100.0, 1.0),
                _sample_row("a", "train", 200.0, -1.0),
                _sample_row("b", "val", 100.0, 0.5),
                _sample_row("c", "test", 200.0, -0.5),
            ]
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            loaded = load_graph_samples(manifest_path)
            metrics = train_and_evaluate_gnn(
                manifest_path,
                hidden_dim=4,
                message_passing_steps=1,
                epochs=1,
            )

        self.assertEqual(len(loaded), 4)
        self.assertEqual(loaded[0].critical_path_mask.tolist(), [0.0, 0.0])
        self.assertEqual(loaded[0].target_clock_mhz, 100.0)
        self.assertEqual(len(loaded[0].graph_summary_features), 11)
        self.assertEqual(metrics["rows"], 4)
        self.assertEqual(metrics["splits"]["train"]["rows"], 2)
        self.assertIn("rmse", metrics["splits"]["train"])
        self.assertIn("r2", metrics["splits"]["train"])
        self.assertEqual(metrics["splits"]["val"]["rows"], 1)
        self.assertEqual(metrics["splits"]["test"]["rows"], 1)

    def test_train_and_evaluate_gnn_can_save_and_reload_for_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            for design_id in ("a", "b", "c"):
                (graph_dir / f"{design_id}.json").write_text(
                    json.dumps(
                        {
                            "design_id": design_id,
                            "node_features": [[1, 0], [0, 1]],
                            "edge_index": [[0], [1]],
                            "edge_features": [[1]],
                            "node_ids": ["n0", "n1"],
                        }
                    ),
                    encoding="utf-8",
                )
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        _sample_row("a", "train", 100.0, 1.0),
                        _sample_row("b", "val", 100.0, 0.5),
                        _sample_row("c", "test", 200.0, -0.5),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            model_path = root / "model.pt"

            train_and_evaluate_gnn(
                manifest_path,
                hidden_dim=4,
                message_passing_steps=1,
                epochs=1,
                regression_target="delay",
                model_output_path=model_path,
            )
            predictions = predict_gnn(model_path, manifest_path)
            graph_prediction = predict_gnn_graph(
                model_path,
                graph_dir / "c.json",
                target_clock_mhz=200.0,
                lut_count=1,
                ff_count=2,
                sample_id="c-new",
            )

            self.assertTrue(model_path.exists())
            self.assertEqual(predictions["rows"], 3)
            self.assertEqual(predictions["model"]["regression_target"], "delay")
            self.assertEqual(predictions["predictions"][0]["sample_id"], "a@100.0")
            self.assertIn("predicted_wns_ns", predictions["predictions"][0])
            self.assertIn("timing_probability", predictions["predictions"][0])
            self.assertEqual(graph_prediction["prediction"]["sample_id"], "c-new")
            self.assertNotIn("actual", graph_prediction["prediction"])

    def test_train_and_evaluate_gnn_supports_routing_regression_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            for design_id in ("a", "b", "c"):
                (graph_dir / f"{design_id}.json").write_text(
                    json.dumps(
                        {
                            "design_id": design_id,
                            "node_features": [[1, 0], [0, 1]],
                            "edge_index": [[0], [1]],
                            "edge_features": [[1]],
                            "node_ids": ["n0", "n1"],
                        }
                    ),
                    encoding="utf-8",
                )
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        _sample_row(
                            "a",
                            "train",
                            100.0,
                            1.0,
                            congestion_score=0.1,
                        ),
                        _sample_row(
                            "a",
                            "train",
                            200.0,
                            -1.0,
                            congestion_score=0.2,
                        ),
                        _sample_row(
                            "b",
                            "val",
                            100.0,
                            0.5,
                            congestion_score=0.3,
                        ),
                        _sample_row(
                            "c",
                            "test",
                            200.0,
                            -0.5,
                            congestion_score=0.4,
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            model_path = root / "routing.pt"

            metrics = train_and_evaluate_gnn(
                manifest_path,
                hidden_dim=4,
                message_passing_steps=1,
                epochs=1,
                regression_target="congestion_score",
                model_output_path=model_path,
            )
            predictions = predict_gnn(model_path, manifest_path)
            graph_prediction = predict_gnn_graph(
                model_path,
                graph_dir / "c.json",
                target_clock_mhz=200.0,
                lut_count=1,
                ff_count=2,
                sample_id="c-routing",
            )

        self.assertEqual(metrics["regression_target"], "congestion_score")
        self.assertIn("mae", metrics["splits"]["test"])
        self.assertIn("rmse", metrics["splits"]["test"])
        self.assertIn("r2", metrics["splits"]["test"])
        self.assertEqual(predictions["model"]["regression_target"], "congestion_score")
        self.assertIn("predicted_congestion_score", predictions["predictions"][0])
        self.assertEqual(
            predictions["predictions"][0]["actual"]["regression_target"],
            "congestion_score",
        )
        self.assertAlmostEqual(
            predictions["predictions"][0]["actual"]["regression_value"],
            0.1,
        )
        self.assertIn("congestion_score", predictions["predictions"][0]["actual"])
        self.assertEqual(graph_prediction["model"]["regression_target"], "congestion_score")
        self.assertEqual(graph_prediction["prediction"]["sample_id"], "c-routing")
        self.assertIn(
            "predicted_congestion_score",
            graph_prediction["prediction"],
        )
        self.assertNotIn("predicted_wns_ns", graph_prediction["prediction"])
        self.assertNotIn("actual", graph_prediction["prediction"])

    def test_predict_gnn_graph_rejects_incompatible_feature_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            for design_id in ("a", "b", "c"):
                (graph_dir / f"{design_id}.json").write_text(
                    json.dumps(
                        {
                            "design_id": design_id,
                            "node_features": [[1, 0], [0, 1]],
                            "edge_index": [[0], [1]],
                            "edge_features": [[1]],
                            "node_ids": ["n0", "n1"],
                        }
                    ),
                    encoding="utf-8",
                )
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        _sample_row("a", "train", 100.0, 1.0),
                        _sample_row("b", "val", 100.0, 0.5),
                        _sample_row("c", "test", 200.0, -0.5),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            model_path = root / "model.pt"
            bad_graph_path = graph_dir / "bad.json"
            bad_graph_path.write_text(
                json.dumps(
                    {
                        "design_id": "bad",
                        "node_features": [[1, 0, 0]],
                        "edge_index": [[], []],
                        "edge_features": [],
                        "node_ids": ["n0"],
                    }
                ),
                encoding="utf-8",
            )

            train_and_evaluate_gnn(
                manifest_path,
                hidden_dim=4,
                message_passing_steps=1,
                epochs=1,
                model_output_path=model_path,
            )

            with self.assertRaisesRegex(ValueError, "node feature width"):
                predict_gnn_graph(
                    model_path,
                    bad_graph_path,
                    target_clock_mhz=100.0,
                )

    def test_predict_gnn_graph_accepts_raw_graph_when_bundle_has_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            for design_id in ("a", "b", "c"):
                (graph_dir / f"{design_id}.json").write_text(
                    json.dumps(_vectorized_schema_graph(design_id)),
                    encoding="utf-8",
                )
            raw_graph_path = graph_dir / "raw.json"
            raw_graph_path.write_text(
                json.dumps(
                    {
                        "design_id": "raw",
                        "nodes": [
                            {
                                "id": "n0",
                                "cell_type": "SB_LUT4",
                                "fanin": 0,
                                "fanout": 1,
                                "input_ports": 1,
                                "output_ports": 1,
                            },
                            {
                                "id": "n1",
                                "cell_type": "SB_DFF",
                                "fanin": 1,
                                "fanout": 0,
                                "input_ports": 1,
                                "output_ports": 1,
                                "is_ff": 1,
                            },
                        ],
                        "edges": [
                            {
                                "source": "n0",
                                "target": "n1",
                                "width": 1,
                                "manhattan_distance": 0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        _sample_row("a", "train", 100.0, 1.0),
                        _sample_row("b", "val", 100.0, 0.5),
                        _sample_row("c", "test", 200.0, -0.5),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            model_path = root / "model.pt"

            train_and_evaluate_gnn(
                manifest_path,
                hidden_dim=4,
                message_passing_steps=1,
                epochs=1,
                model_output_path=model_path,
            )
            prediction = predict_gnn_graph(
                model_path,
                raw_graph_path,
                target_clock_mhz=100.0,
                sample_id="raw-sample",
            )

        self.assertEqual(prediction["prediction"]["sample_id"], "raw-sample")
        self.assertEqual(prediction["prediction"]["design_id"], "raw")

    def test_predict_gnn_graph_rejects_raw_graph_with_unknown_cell_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            for design_id in ("a", "b", "c"):
                (graph_dir / f"{design_id}.json").write_text(
                    json.dumps(_vectorized_schema_graph(design_id)),
                    encoding="utf-8",
                )
            bad_graph_path = graph_dir / "raw.json"
            bad_graph_path.write_text(
                json.dumps(
                    {
                        "design_id": "raw",
                        "nodes": [
                            {
                                "id": "n0",
                                "cell_type": "UNKNOWN_CELL",
                                "fanin": 0,
                                "fanout": 0,
                            }
                        ],
                        "edges": [],
                    }
                ),
                encoding="utf-8",
            )
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        _sample_row("a", "train", 100.0, 1.0),
                        _sample_row("b", "val", 100.0, 0.5),
                        _sample_row("c", "test", 200.0, -0.5),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            model_path = root / "model.pt"

            train_and_evaluate_gnn(
                manifest_path,
                hidden_dim=4,
                message_passing_steps=1,
                epochs=1,
                model_output_path=model_path,
            )

            with self.assertRaisesRegex(ValueError, "cell types"):
                predict_gnn_graph(
                    model_path,
                    bad_graph_path,
                    target_clock_mhz=100.0,
                )

    def test_training_stats_handle_constant_features(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            (graph_dir / "a.json").write_text(
                json.dumps(
                    {
                        "design_id": "a",
                        "node_features": [[1, 0]],
                        "edge_index": [[], []],
                        "edge_features": [],
                        "node_ids": ["n0"],
                    }
                ),
                encoding="utf-8",
            )
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                json.dumps(_sample_row("a", "train", 100.0, 1.0)) + "\n",
                encoding="utf-8",
            )
            samples = load_graph_samples(manifest_path)

        stats = _fit_training_stats(samples)

        self.assertTrue((stats.global_std > 0).all())
        self.assertGreater(float(stats.target_std), 0.0)

    def test_train_and_evaluate_gnn_cross_frequency_uses_requested_clocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            (graph_dir / "a.json").write_text(
                json.dumps(
                    {
                        "design_id": "a",
                        "node_features": [[1, 0]],
                        "edge_index": [[], []],
                        "edge_features": [],
                        "node_ids": ["n0"],
                    }
                ),
                encoding="utf-8",
            )
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        _sample_row("a", "train", 100.0, 1.0),
                        _sample_row("a", "train", 200.0, -1.0),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            metrics = train_and_evaluate_gnn_cross_frequency(
                manifest_path,
                train_frequencies_mhz=[100.0],
                test_frequencies_mhz=[200.0],
                hidden_dim=4,
                message_passing_steps=1,
                epochs=1,
            )

        self.assertEqual(metrics["train"]["rows"], 1)
        self.assertEqual(metrics["test"]["rows"], 1)

    def test_train_and_evaluate_gnn_ablation_runs_requested_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            for design_id in ("a", "b", "c"):
                (graph_dir / f"{design_id}.json").write_text(
                    json.dumps(
                        {
                            "design_id": design_id,
                            "node_features": [[1, 0, 0, 0, 0, 0, 1, 0]],
                            "edge_index": [[], []],
                            "edge_features": [],
                            "node_ids": ["n0"],
                        }
                    ),
                    encoding="utf-8",
                )
            rows = [
                _sample_row("a", "train", 100.0, 1.0),
                _sample_row("b", "val", 100.0, 0.5),
                _sample_row("c", "test", 200.0, -0.5),
            ]
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            metrics = train_and_evaluate_gnn_ablation(
                manifest_path,
                variants=["summary-only", "hybrid", "residual-hybrid"],
                hidden_dim=4,
                message_passing_steps=1,
                epochs=1,
            )

        self.assertEqual(
            set(metrics["variants"]),
            {"summary-only", "hybrid", "residual-hybrid"},
        )
        self.assertEqual(metrics["variants"]["hybrid"]["model_variant"], "hybrid")

    def test_train_and_evaluate_gnn_multiseed_ablation_summarizes_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            for design_id in ("a", "b", "c"):
                (graph_dir / f"{design_id}.json").write_text(
                    json.dumps(
                        {
                            "design_id": design_id,
                            "node_features": [[1, 0, 0, 0, 0, 0, 1, 0]],
                            "edge_index": [[], []],
                            "edge_features": [],
                            "node_ids": ["n0"],
                        }
                    ),
                    encoding="utf-8",
                )
            rows = [
                _sample_row("a", "train", 100.0, 1.0),
                _sample_row("b", "val", 100.0, 0.5),
                _sample_row("c", "test", 200.0, -0.5),
            ]
            manifest_path = root / "samples.jsonl"
            manifest_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )

            metrics = train_and_evaluate_gnn_multiseed_ablation(
                manifest_path,
                variants=["summary-only"],
                seeds=[0, 1],
                hidden_dim=4,
                message_passing_steps=1,
                epochs=1,
            )

        variant = metrics["variants"]["summary-only"]
        self.assertEqual(metrics["seeds"], [0, 1])
        self.assertEqual(set(variant["runs"]), {"0", "1"})
        self.assertEqual(variant["summary"]["splits"]["test"]["rows"], 1)
        self.assertIn("mean", variant["summary"]["splits"]["test"]["mae"])
        self.assertIn("mean", variant["summary"]["splits"]["test"]["rmse"])
        self.assertIn("mean", variant["summary"]["splits"]["test"]["r2"])

    def test_train_and_evaluate_gnn_multiseed_ablation_rejects_empty_seeds(self) -> None:
        with self.assertRaisesRegex(ValueError, "Need at least one seed"):
            train_and_evaluate_gnn_multiseed_ablation("samples.jsonl", seeds=[])


def _sample_row(
    design_id: str,
    split: str,
    target_clock_mhz: float,
    wns_ns: float,
    *,
    congestion_score: float | None = None,
) -> dict:
    routing_score = congestion_score if congestion_score is not None else abs(wns_ns) / 10.0
    return {
        "sample_id": f"{design_id}@{target_clock_mhz}",
        "design_id": design_id,
        "family": "demo",
        "split": split,
        "graph_path": f"graphs/{design_id}.json",
        "target_clock_mhz": target_clock_mhz,
        "labels": {
            "wns_ns": wns_ns,
            "critical_path_delay_ns": (1000.0 / target_clock_mhz) - wns_ns,
            "timing_met": wns_ns >= 0,
            "congestion_score": routing_score,
            "routing_overflow": max(0.0, -wns_ns),
            "wire_utilization": routing_score * 2.0,
            "critical_path_cells": [],
            "critical_path_unmapped_cells": [],
        },
        "global_features": {
            "lut_count": 1,
            "ff_count": 2,
            "bram_count": 0,
            "dsp_count": 0,
        },
    }


def _vectorized_schema_graph(design_id: str) -> dict:
    return {
        "design_id": design_id,
        "node_feature_names": SCHEMA_NODE_FEATURE_NAMES,
        "node_features": [
            [0, 1, 1, 1, 0, 0, 0, 0, 0, 1],
            [1, 0, 1, 1, 0, 0, 1, 0, 1, 0],
        ],
        "edge_index": [[0], [1]],
        "edge_feature_names": SCHEMA_EDGE_FEATURE_NAMES,
        "edge_features": [[1, 0]],
        "node_ids": ["n0", "n1"],
    }


if __name__ == "__main__":
    unittest.main()
