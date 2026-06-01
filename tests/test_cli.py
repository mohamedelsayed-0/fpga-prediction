import json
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

    def test_generate_ice40_demo_command_writes_board_demo(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "generate-ice40-demo",
                    "--output-dir",
                    tmpdir,
                    "--design-id",
                    "pipe_w8_s4",
                    "--target-clock-mhz",
                    "25",
                ],
            ):
                main()

            manifest_path = Path(tmpdir) / "manifest.jsonl"
            rtl_path = Path(tmpdir) / "top" / "design.v"
            rtl = rtl_path.read_text(encoding="utf-8")

            self.assertTrue(manifest_path.exists())
        self.assertIn("module top", rtl)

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

    def test_run_openflow_corpus_command_accepts_bitstream_options(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "run-openflow-corpus",
                "--corpus-dir",
                "corpus",
                "--output",
                "runs.jsonl",
                "--pcf",
                "board.pcf",
                "--pack-bitstream",
                "--program-device",
            ],
        ), patch("fpga_prediction.cli.run_openflow_corpus") as run:
            main()

        run.assert_called_once_with(
            Path("corpus"),
            output_path=Path("runs.jsonl"),
            device="hx8k",
            package="ct256",
            route_seed=None,
            pcf_path=Path("board.pcf"),
            pack_bitstream=True,
            program_device=True,
            continue_on_error=False,
            failure_output_path=None,
        )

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

    def test_train_baseline_command_accepts_model_output(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "train-baseline",
                "--dataset",
                "runs.jsonl",
                "--graphs-dir",
                "graphs",
                "--model-output",
                "timing.pkl",
            ],
        ), patch(
            "fpga_prediction.cli.train_timing_baseline_model",
            return_value={},
        ) as train:
            main()

        train.assert_called_once_with(
            Path("runs.jsonl"),
            graph_dir=Path("graphs"),
            model_output_path=Path("timing.pkl"),
        )

    def test_predict_timing_baseline_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "predict-timing-baseline",
                "--model",
                "timing.pkl",
                "--target-clock-mhz",
                "200",
                "--lut-count",
                "10",
                "--ff-count",
                "20",
            ],
        ), patch(
            "fpga_prediction.cli.predict_timing_baseline",
            return_value={},
        ) as predict:
            main()

        predict.assert_called_once_with(
            Path("timing.pkl"),
            target_clock_mhz=200.0,
            lut_count=10.0,
            ff_count=20.0,
            bram_count=0.0,
            graph_path=None,
        )

    def test_train_delay_baseline_command_accepts_model_output(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "train-delay-baseline",
                "--dataset",
                "runs.jsonl",
                "--graphs-dir",
                "graphs",
                "--model-output",
                "delay.pkl",
            ],
        ), patch(
            "fpga_prediction.cli.train_delay_baseline_model",
            return_value={},
        ) as train:
            main()

        train.assert_called_once_with(
            Path("runs.jsonl"),
            graph_dir=Path("graphs"),
            model_output_path=Path("delay.pkl"),
        )

    def test_predict_delay_baseline_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "predict-delay-baseline",
                "--model",
                "delay.pkl",
                "--target-clock-mhz",
                "200",
                "--lut-count",
                "10",
                "--ff-count",
                "20",
                "--bram-count",
                "1",
            ],
        ), patch(
            "fpga_prediction.cli.predict_delay_baseline",
            return_value={},
        ) as predict:
            main()

        predict.assert_called_once_with(
            Path("delay.pkl"),
            target_clock_mhz=200.0,
            lut_count=10.0,
            ff_count=20.0,
            bram_count=1.0,
            graph_path=None,
        )

    def test_train_routing_baseline_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "train-routing-baseline",
                "--dataset",
                "runs.jsonl",
                "--graphs-dir",
                "graphs",
                "--target",
                "wire_utilization",
            ],
        ), patch(
            "fpga_prediction.cli.train_and_evaluate_routing_pressure",
            return_value={},
        ) as evaluate:
            main()

        evaluate.assert_called_once_with(
            Path("runs.jsonl"),
            graph_dir=Path("graphs"),
            target="wire_utilization",
        )

    def test_train_routing_baseline_command_accepts_model_output(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "train-routing-baseline",
                "--dataset",
                "runs.jsonl",
                "--target",
                "routing_overflow",
                "--model-output",
                "routing.pkl",
            ],
        ), patch(
            "fpga_prediction.cli.train_routing_baseline_model",
            return_value={},
        ) as train:
            main()

        train.assert_called_once_with(
            Path("runs.jsonl"),
            graph_dir=None,
            target="routing_overflow",
            model_output_path=Path("routing.pkl"),
        )

    def test_predict_routing_baseline_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "predict-routing-baseline",
                "--model",
                "routing.pkl",
                "--target-clock-mhz",
                "200",
                "--lut-count",
                "10",
                "--ff-count",
                "20",
            ],
        ), patch(
            "fpga_prediction.cli.predict_routing_baseline",
            return_value={},
        ) as predict:
            main()

        predict.assert_called_once_with(
            Path("routing.pkl"),
            target_clock_mhz=200.0,
            lut_count=10.0,
            ff_count=20.0,
            bram_count=0.0,
            graph_path=None,
        )

    def test_evaluate_routing_split_baseline_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "evaluate-routing-split-baseline",
                "--samples",
                "samples.jsonl",
                "--target",
                "routing_overflow",
            ],
        ), patch(
            "fpga_prediction.cli.train_and_evaluate_routing_pressure_split_manifest",
            return_value={},
        ) as evaluate:
            main()

        evaluate.assert_called_once_with(
            Path("samples.jsonl"),
            graph_dir=None,
            target="routing_overflow",
        )

    def test_backfill_routing_labels_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "backfill-routing-labels",
                "--dataset",
                "runs.jsonl",
                "--sweep-roots",
                "sweep_a",
                "sweep_b",
                "--output",
                "enriched.jsonl",
                "--log-name",
                "router.log",
                "--overwrite",
            ],
        ), patch(
            "fpga_prediction.cli.backfill_routing_labels",
            return_value={},
        ) as backfill:
            main()

        backfill.assert_called_once_with(
            Path("runs.jsonl"),
            [Path("sweep_a"), Path("sweep_b")],
            Path("enriched.jsonl"),
            log_name="router.log",
            overwrite=True,
        )

    def test_audit_dataset_command_accepts_required_routing_labels(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "audit-dataset",
                "--dataset",
                "runs.jsonl",
                "--graphs-dir",
                "graphs",
                "--required-routing-labels",
                "congestion_score",
            ],
        ), patch(
            "fpga_prediction.cli.audit_dataset",
            return_value={},
        ) as audit:
            main()

        audit.assert_called_once_with(
            Path("runs.jsonl"),
            graph_dir=Path("graphs"),
            required_routing_labels=["congestion_score"],
        )

    def test_audit_samples_command_accepts_required_labels(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "audit-samples",
                "--samples",
                "samples.jsonl",
                "--required-labels",
                "congestion_score",
                "wire_utilization",
            ],
        ), patch(
            "fpga_prediction.cli.audit_graph_samples",
            return_value={},
        ) as audit:
            main()

        audit.assert_called_once_with(
            Path("samples.jsonl"),
            required_labels=["congestion_score", "wire_utilization"],
        )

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

    def test_train_gnn_command_accepts_model_output(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "train-gnn",
                "--samples",
                "samples.jsonl",
                "--model-output",
                "model.pt",
            ],
        ), patch(
            "fpga_prediction.cli.train_and_evaluate_gnn",
            return_value={},
        ) as train:
            main()

        train.assert_called_once_with(
            Path("samples.jsonl"),
            hidden_dim=32,
            message_passing_steps=2,
            epochs=20,
            learning_rate=1e-3,
            critical_path_loss_weight=0.1,
            regression_target="wns",
            model_variant="gnn",
            patience=None,
            seed=0,
            model_output_path=Path("model.pt"),
        )

    def test_train_gnn_command_accepts_routing_regression_target(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "train-gnn",
                "--samples",
                "samples.jsonl",
                "--regression-target",
                "congestion_score",
            ],
        ), patch(
            "fpga_prediction.cli.train_and_evaluate_gnn",
            return_value={},
        ) as train:
            main()

        self.assertEqual(train.call_args.kwargs["regression_target"], "congestion_score")

    def test_predict_gnn_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "predict-gnn",
                "--model",
                "model.pt",
                "--samples",
                "samples.jsonl",
            ],
        ), patch("fpga_prediction.cli.predict_gnn", return_value={}) as predict:
            main()

        predict.assert_called_once_with(Path("model.pt"), Path("samples.jsonl"))

    def test_predict_gnn_graph_command_dispatches(self) -> None:
        with patch(
            "sys.argv",
            [
                "fpga-prediction",
                "predict-gnn-graph",
                "--model",
                "model.pt",
                "--graph",
                "graph.json",
                "--target-clock-mhz",
                "200",
                "--lut-count",
                "10",
                "--ff-count",
                "20",
                "--sample-id",
                "demo-sample",
            ],
        ), patch("fpga_prediction.cli.predict_gnn_graph", return_value={}) as predict:
            main()

        predict.assert_called_once_with(
            Path("model.pt"),
            Path("graph.json"),
            target_clock_mhz=200.0,
            lut_count=10.0,
            ff_count=20.0,
            bram_count=0.0,
            dsp_count=0.0,
            sample_id="demo-sample",
            design_id=None,
        )

    def test_summarize_predictions_command_dispatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            predictions_path = Path(tmpdir) / "predictions.json"
            predictions_path.write_text(json.dumps({"predictions": []}), encoding="utf-8")

            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "summarize-predictions",
                    "--predictions",
                    str(predictions_path),
                    "--top-n",
                    "3",
                ],
            ), patch(
                "fpga_prediction.cli.summarize_prediction_payload",
                return_value={"rows": 0},
            ) as summarize:
                main()

        summarize.assert_called_once_with({"predictions": []}, top_n=3)

    def test_render_prediction_report_command_writes_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            predictions_path = root / "predictions.json"
            output_path = root / "reports" / "risk.html"
            predictions_path.write_text(
                json.dumps(
                    {
                        "model": {"regression_target": "wns"},
                        "prediction": {
                            "sample_id": "one",
                            "predicted_wns_ns": -0.1,
                            "predicted_timing_met": False,
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "render-prediction-report",
                    "--predictions",
                    str(predictions_path),
                    "--output",
                    str(output_path),
                    "--top-n",
                    "1",
                ],
            ):
                main()

            html = output_path.read_text(encoding="utf-8")

        self.assertIn("FPGA Prediction Risk Report", html)
        self.assertIn("one", html)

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
