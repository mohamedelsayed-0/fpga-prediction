import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.gnn import (
    GraphTimingNet,
    _fit_training_stats,
    load_graph_samples,
    train_and_evaluate_gnn,
)


class GnnTests(unittest.TestCase):
    def test_graph_model_emits_regression_and_classification_outputs(self) -> None:
        model = GraphTimingNet(
            node_feature_count=2,
            global_feature_count=5,
            hidden_dim=4,
            message_passing_steps=1,
        )

        import torch

        wns_pred, timing_logit = model(
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([[0], [1]]),
            torch.tensor([100.0, 1.0, 2.0, 0.0, 0.0]),
        )

        self.assertEqual(wns_pred.ndim, 0)
        self.assertEqual(timing_logit.ndim, 0)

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
        self.assertEqual(metrics["rows"], 4)
        self.assertEqual(metrics["splits"]["train"]["rows"], 2)
        self.assertEqual(metrics["splits"]["val"]["rows"], 1)
        self.assertEqual(metrics["splits"]["test"]["rows"], 1)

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
        self.assertGreater(float(stats.wns_std), 0.0)


def _sample_row(design_id: str, split: str, target_clock_mhz: float, wns_ns: float) -> dict:
    return {
        "sample_id": f"{design_id}@{target_clock_mhz}",
        "design_id": design_id,
        "family": "demo",
        "split": split,
        "graph_path": f"graphs/{design_id}.json",
        "target_clock_mhz": target_clock_mhz,
        "labels": {
            "wns_ns": wns_ns,
            "timing_met": wns_ns >= 0,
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


if __name__ == "__main__":
    unittest.main()
