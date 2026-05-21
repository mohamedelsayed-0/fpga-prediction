import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpga_prediction.cli import main


class CliTests(unittest.TestCase):
    def test_generate_corpus_command_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "generate-corpus",
                    "--output-dir",
                    tmpdir,
                    "--target-clock-mhz",
                    "200",
                ],
            ):
                main()

            manifest_path = Path(tmpdir) / "manifest.jsonl"

            self.assertTrue(manifest_path.exists())
            self.assertEqual(len(manifest_path.read_text().splitlines()), 64)

    def test_prepare_vivado_jobs_command_writes_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "generate-corpus",
                    "--output-dir",
                    tmpdir,
                    "--target-clock-mhz",
                    "200",
                ],
            ):
                main()

            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "prepare-vivado-jobs",
                    "--corpus-dir",
                    tmpdir,
                    "--part",
                    "xc7a35tcpg236-1",
                ],
            ):
                main()

            scripts = sorted(Path(tmpdir).glob("*/run_vivado.tcl"))

        self.assertEqual(len(scripts), 64)

    def test_extract_graphs_command_writes_graph_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus_dir = Path(tmpdir) / "corpus"
            design_dir = corpus_dir / "demo"
            design_dir.mkdir(parents=True)
            (corpus_dir / "manifest.jsonl").write_text(
                '{"design_id":"demo","rtl_path":"demo/design.v"}\n',
                encoding="utf-8",
            )
            (design_dir / "design.json").write_text(
                '{"modules":{"demo":{"cells":{}}}}',
                encoding="utf-8",
            )

            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "extract-graphs",
                    "--corpus-dir",
                    str(corpus_dir),
                    "--output-dir",
                    str(Path(tmpdir) / "graphs"),
                ],
            ):
                main()

            graph_path = Path(tmpdir) / "graphs" / "demo.json"
            self.assertTrue(graph_path.exists())

    def test_extract_sample_graphs_command_writes_sample_graph_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            dataset_path.write_text(
                '{"design_id":"demo","target_clock_mhz":100.0,"metadata":{"route_seed":7}}\n',
                encoding="utf-8",
            )
            design_dir = root / "sweep" / "seed_7" / "100mhz" / "demo"
            design_dir.mkdir(parents=True)
            (design_dir / "routed.json").write_text(
                '{"modules":{"top":{"cells":{}}}}',
                encoding="utf-8",
            )

            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "extract-sample-graphs",
                    "--dataset",
                    str(dataset_path),
                    "--sweep-roots",
                    str(root / "sweep"),
                    "--output-dir",
                    str(root / "graphs"),
                ],
            ):
                main()
            graph_exists = (root / "graphs" / "demo@100p0mhz@seed7.json").exists()

        self.assertTrue(graph_exists)

    def test_evaluate_delay_split_baseline_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "evaluate-delay-split-baseline",
                "--samples",
                "samples.jsonl",
                "--graphs-dir",
                "graphs",
            ],
        ), patch(
            "fpga_prediction.cli.train_and_evaluate_delay_aware_split_manifest",
            return_value={},
        ) as evaluate:
            main()

        evaluate.assert_called_once_with(Path("samples.jsonl"), graph_dir=Path("graphs"))

    def test_evaluate_gnn_ablation_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "evaluate-gnn-ablation",
                "--samples",
                "samples.jsonl",
                "--variants",
                "summary-only",
                "hybrid",
                "residual-hybrid",
            ],
        ), patch(
            "fpga_prediction.cli.train_and_evaluate_gnn_ablation",
            return_value={},
        ) as evaluate:
            main()

        evaluate.assert_called_once_with(
            Path("samples.jsonl"),
            variants=["summary-only", "hybrid", "residual-hybrid"],
            hidden_dim=32,
            message_passing_steps=2,
            epochs=20,
            learning_rate=1e-3,
            critical_path_loss_weight=0.1,
            regression_target="wns",
            patience=None,
            seed=0,
        )

    def test_evaluate_gnn_multiseed_ablation_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "evaluate-gnn-multiseed-ablation",
                "--samples",
                "samples.jsonl",
                "--variants",
                "hybrid",
                "residual-hybrid",
                "--seeds",
                "0",
                "1",
                "--regression-target",
                "delay",
            ],
        ), patch(
            "fpga_prediction.cli.train_and_evaluate_gnn_multiseed_ablation",
            return_value={},
        ) as evaluate:
            main()

        evaluate.assert_called_once_with(
            Path("samples.jsonl"),
            variants=["hybrid", "residual-hybrid"],
            seeds=[0, 1],
            hidden_dim=32,
            message_passing_steps=2,
            epochs=20,
            learning_rate=1e-3,
            critical_path_loss_weight=0.1,
            regression_target="delay",
            patience=None,
        )


if __name__ == "__main__":
    unittest.main()
