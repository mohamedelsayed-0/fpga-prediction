from __future__ import annotations

import argparse
import json
from pathlib import Path

from fpga_prediction.audit import (
    audit_dataset,
    audit_graph_samples,
    audit_graph_summary_features,
)
from fpga_prediction.baseline import (
    predict_delay_baseline,
    predict_routing_baseline,
    predict_timing_baseline,
    train_and_evaluate,
    train_and_evaluate_cross_family,
    train_and_evaluate_cross_family_matrix,
    train_and_evaluate_cross_frequency,
    train_and_evaluate_cross_frequency_matrix,
    train_and_evaluate_delay_aware,
    train_and_evaluate_delay_aware_cross_frequency,
    train_and_evaluate_delay_aware_split_manifest,
    train_and_evaluate_routing_pressure,
    train_and_evaluate_routing_pressure_split_manifest,
    train_delay_baseline_model,
    train_routing_baseline_model,
    train_timing_baseline_model,
)
from fpga_prediction.board import write_ice40_led_demo
from fpga_prediction.corpus import (
    DEFAULT_SWEEP_FREQUENCIES_MHZ,
    default_design_specs,
    write_corpus,
)
from fpga_prediction.dataset import append_jsonl
from fpga_prediction.flows import write_vivado_jobs
from fpga_prediction.graph import (
    write_graphs_from_corpus,
    write_graphs_from_runs,
    write_vectorized_graphs,
)
from fpga_prediction.gnn import (
    REGRESSION_TARGETS,
    predict_gnn,
    predict_gnn_graph,
    train_and_evaluate_gnn,
    train_and_evaluate_gnn_ablation,
    train_and_evaluate_gnn_cross_frequency,
    train_and_evaluate_gnn_multiseed_ablation,
)
from fpga_prediction.ingest import build_run_record
from fpga_prediction.runner import (
    run_openflow_corpus,
    run_openflow_sweep,
    run_vivado_corpus,
)
from fpga_prediction.reporting import (
    render_prediction_report_html,
    summarize_prediction_payload,
)
from fpga_prediction.routing import backfill_routing_labels
from fpga_prediction.samples import write_graph_sample_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fpga-prediction")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest-run",
        help="Parse one FPGA run into the dataset JSONL format.",
    )
    ingest_parser.add_argument("--design-id", required=True)
    ingest_parser.add_argument("--tool", required=True, choices=["quartus", "vivado"])
    ingest_parser.add_argument("--timing-report", required=True, type=Path)
    ingest_parser.add_argument("--utilization-report", required=True, type=Path)
    ingest_parser.add_argument("--output", required=True, type=Path)
    ingest_parser.add_argument("--device")
    ingest_parser.add_argument("--target-clock-mhz", type=float)

    corpus_parser = subparsers.add_parser(
        "generate-corpus",
        help="Write a starter corpus of parameterized RTL designs.",
    )
    corpus_parser.add_argument("--output-dir", required=True, type=Path)
    corpus_parser.add_argument("--target-clock-mhz", required=True, type=float)

    board_demo_parser = subparsers.add_parser(
        "generate-ice40-demo",
        help="Write a board-friendly iCE40 LED demo wrapping one benchmark design.",
    )
    board_demo_parser.add_argument("--output-dir", required=True, type=Path)
    board_demo_parser.add_argument("--design-id", default="pipe_w8_s4")
    board_demo_parser.add_argument("--target-clock-mhz", required=True, type=float)
    board_demo_parser.add_argument("--top-module", default="top")
    board_demo_parser.add_argument("--led-width", type=int, default=8)

    vivado_parser = subparsers.add_parser(
        "prepare-vivado-jobs",
        help="Write a batch Vivado Tcl script into every design folder in a corpus.",
    )
    vivado_parser.add_argument("--corpus-dir", required=True, type=Path)
    vivado_parser.add_argument("--part", required=True)

    run_vivado_parser = subparsers.add_parser(
        "run-vivado-corpus",
        help="Run every Vivado job in a corpus and append parsed rows to a dataset.",
    )
    run_vivado_parser.add_argument("--corpus-dir", required=True, type=Path)
    run_vivado_parser.add_argument("--output", required=True, type=Path)

    run_openflow_parser = subparsers.add_parser(
        "run-openflow-corpus",
        help="Run Yosys + nextpnr-ice40 on every design in a corpus.",
    )
    run_openflow_parser.add_argument("--corpus-dir", required=True, type=Path)
    run_openflow_parser.add_argument("--output", required=True, type=Path)
    run_openflow_parser.add_argument("--device", default="hx8k")
    run_openflow_parser.add_argument("--package", default="ct256")
    run_openflow_parser.add_argument("--route-seed", type=int)
    run_openflow_parser.add_argument("--pcf", type=Path)
    run_openflow_parser.add_argument("--pack-bitstream", action="store_true")
    run_openflow_parser.add_argument("--program-device", action="store_true")
    run_openflow_parser.add_argument("--continue-on-error", action="store_true")
    run_openflow_parser.add_argument("--failures", type=Path)

    sweep_parser = subparsers.add_parser(
        "run-openflow-sweep",
        help="Generate and run a repeatable open-flow clock sweep.",
    )
    sweep_parser.add_argument("--output-root", required=True, type=Path)
    sweep_parser.add_argument("--output", required=True, type=Path)
    sweep_parser.add_argument(
        "--frequencies-mhz",
        nargs="+",
        type=float,
        default=list(DEFAULT_SWEEP_FREQUENCIES_MHZ),
    )
    sweep_parser.add_argument("--failures", type=Path)
    sweep_parser.add_argument("--device", default="hx8k")
    sweep_parser.add_argument("--package", default="ct256")
    sweep_parser.add_argument("--route-seeds", nargs="+", type=int)
    sweep_parser.add_argument("--pcf", type=Path)
    sweep_parser.add_argument("--pack-bitstream", action="store_true")
    sweep_parser.add_argument("--program-device", action="store_true")
    sweep_parser.add_argument("--resume", action="store_true")

    baseline_parser = subparsers.add_parser(
        "train-baseline",
        help="Evaluate the first global-feature timing baseline on a JSONL dataset.",
    )
    baseline_parser.add_argument("--dataset", required=True, type=Path)
    baseline_parser.add_argument("--graphs-dir", type=Path)
    baseline_parser.add_argument("--model-output", type=Path)

    predict_timing_baseline_parser = subparsers.add_parser(
        "predict-timing-baseline",
        help="Load a saved timing baseline and predict WNS/pass risk.",
    )
    predict_timing_baseline_parser.add_argument("--model", required=True, type=Path)
    predict_timing_baseline_parser.add_argument(
        "--target-clock-mhz",
        required=True,
        type=float,
    )
    predict_timing_baseline_parser.add_argument("--lut-count", required=True, type=float)
    predict_timing_baseline_parser.add_argument("--ff-count", required=True, type=float)
    predict_timing_baseline_parser.add_argument("--bram-count", type=float, default=0.0)
    predict_timing_baseline_parser.add_argument("--graph", type=Path)

    delay_baseline_parser = subparsers.add_parser(
        "train-delay-baseline",
        help="Predict path delay and derive WNS from the target period.",
    )
    delay_baseline_parser.add_argument("--dataset", required=True, type=Path)
    delay_baseline_parser.add_argument("--graphs-dir", type=Path)
    delay_baseline_parser.add_argument("--model-output", type=Path)

    predict_delay_baseline_parser = subparsers.add_parser(
        "predict-delay-baseline",
        help="Load a saved delay baseline and predict one design point.",
    )
    predict_delay_baseline_parser.add_argument("--model", required=True, type=Path)
    predict_delay_baseline_parser.add_argument(
        "--target-clock-mhz",
        required=True,
        type=float,
    )
    predict_delay_baseline_parser.add_argument("--lut-count", required=True, type=float)
    predict_delay_baseline_parser.add_argument("--ff-count", required=True, type=float)
    predict_delay_baseline_parser.add_argument("--bram-count", type=float, default=0.0)
    predict_delay_baseline_parser.add_argument("--graph", type=Path)

    delay_split_baseline_parser = subparsers.add_parser(
        "evaluate-delay-split-baseline",
        help="Evaluate the delay-aware forest on prepared train/val/test sample splits.",
    )
    delay_split_baseline_parser.add_argument("--samples", required=True, type=Path)
    delay_split_baseline_parser.add_argument("--graphs-dir", type=Path)

    routing_baseline_parser = subparsers.add_parser(
        "train-routing-baseline",
        help="Evaluate a routing-pressure baseline from parsed nextpnr routing metrics.",
    )
    routing_baseline_parser.add_argument("--dataset", required=True, type=Path)
    routing_baseline_parser.add_argument("--graphs-dir", type=Path)
    routing_baseline_parser.add_argument(
        "--target",
        choices=["congestion_score", "routing_overflow", "wire_utilization"],
        default="congestion_score",
    )
    routing_baseline_parser.add_argument("--model-output", type=Path)

    predict_routing_baseline_parser = subparsers.add_parser(
        "predict-routing-baseline",
        help="Load a saved routing-pressure baseline and predict one design point.",
    )
    predict_routing_baseline_parser.add_argument("--model", required=True, type=Path)
    predict_routing_baseline_parser.add_argument(
        "--target-clock-mhz",
        required=True,
        type=float,
    )
    predict_routing_baseline_parser.add_argument("--lut-count", required=True, type=float)
    predict_routing_baseline_parser.add_argument("--ff-count", required=True, type=float)
    predict_routing_baseline_parser.add_argument("--bram-count", type=float, default=0.0)
    predict_routing_baseline_parser.add_argument("--graph", type=Path)

    routing_split_baseline_parser = subparsers.add_parser(
        "evaluate-routing-split-baseline",
        help="Evaluate routing-pressure prediction on prepared graph sample splits.",
    )
    routing_split_baseline_parser.add_argument("--samples", required=True, type=Path)
    routing_split_baseline_parser.add_argument("--graphs-dir", type=Path)
    routing_split_baseline_parser.add_argument(
        "--target",
        choices=["congestion_score", "routing_overflow", "wire_utilization"],
        default="congestion_score",
    )

    routing_backfill_parser = subparsers.add_parser(
        "backfill-routing-labels",
        help="Enrich an existing run dataset with routing labels parsed from nextpnr logs.",
    )
    routing_backfill_parser.add_argument("--dataset", required=True, type=Path)
    routing_backfill_parser.add_argument(
        "--sweep-roots",
        nargs="+",
        required=True,
        type=Path,
    )
    routing_backfill_parser.add_argument("--output", required=True, type=Path)
    routing_backfill_parser.add_argument("--log-name", default="nextpnr.log")
    routing_backfill_parser.add_argument("--overwrite", action="store_true")

    cross_family_parser = subparsers.add_parser(
        "evaluate-cross-family",
        help="Train on one RTL family and evaluate on another.",
    )
    cross_family_parser.add_argument("--dataset", required=True, type=Path)
    cross_family_parser.add_argument("--train-family", required=True)
    cross_family_parser.add_argument("--test-family", required=True)
    cross_family_parser.add_argument("--graphs-dir", type=Path)

    cross_family_matrix_parser = subparsers.add_parser(
        "evaluate-cross-family-matrix",
        help="Evaluate every train-family to test-family transfer pair.",
    )
    cross_family_matrix_parser.add_argument("--dataset", required=True, type=Path)
    cross_family_matrix_parser.add_argument("--graphs-dir", type=Path)

    cross_frequency_parser = subparsers.add_parser(
        "evaluate-cross-frequency",
        help="Train on one set of target clocks and evaluate on another.",
    )
    cross_frequency_parser.add_argument("--dataset", required=True, type=Path)
    cross_frequency_parser.add_argument(
        "--train-frequencies-mhz",
        nargs="+",
        required=True,
        type=float,
    )
    cross_frequency_parser.add_argument(
        "--test-frequencies-mhz",
        nargs="+",
        required=True,
        type=float,
    )
    cross_frequency_parser.add_argument("--graphs-dir", type=Path)

    delay_cross_frequency_parser = subparsers.add_parser(
        "evaluate-delay-cross-frequency",
        help="Evaluate cross-frequency transfer by predicting path delay first.",
    )
    delay_cross_frequency_parser.add_argument("--dataset", required=True, type=Path)
    delay_cross_frequency_parser.add_argument(
        "--train-frequencies-mhz",
        nargs="+",
        required=True,
        type=float,
    )
    delay_cross_frequency_parser.add_argument(
        "--test-frequencies-mhz",
        nargs="+",
        required=True,
        type=float,
    )
    delay_cross_frequency_parser.add_argument("--graphs-dir", type=Path)

    cross_frequency_matrix_parser = subparsers.add_parser(
        "evaluate-cross-frequency-matrix",
        help="Evaluate every single-frequency transfer pair.",
    )
    cross_frequency_matrix_parser.add_argument("--dataset", required=True, type=Path)
    cross_frequency_matrix_parser.add_argument("--graphs-dir", type=Path)

    graph_parser = subparsers.add_parser(
        "extract-graphs",
        help="Extract cell-level graph JSON files from synthesized corpus netlists.",
    )
    graph_parser.add_argument("--corpus-dir", required=True, type=Path)
    graph_parser.add_argument("--output-dir", required=True, type=Path)
    graph_parser.add_argument("--netlist-name", default="design.json")
    graph_parser.add_argument("--top-module")

    sample_graph_parser = subparsers.add_parser(
        "extract-sample-graphs",
        help="Extract one graph per dataset row from routed sweep artifacts.",
    )
    sample_graph_parser.add_argument("--dataset", required=True, type=Path)
    sample_graph_parser.add_argument(
        "--sweep-roots",
        nargs="+",
        required=True,
        type=Path,
    )
    sample_graph_parser.add_argument("--output-dir", required=True, type=Path)
    sample_graph_parser.add_argument("--netlist-name", default="routed.json")
    sample_graph_parser.add_argument("--top-module", default="top")

    vectorize_parser = subparsers.add_parser(
        "vectorize-graphs",
        help="Freeze a graph feature schema and write numeric graph JSON files.",
    )
    vectorize_parser.add_argument("--graphs-dir", required=True, type=Path)
    vectorize_parser.add_argument("--output-dir", required=True, type=Path)
    vectorize_parser.add_argument("--schema-output", required=True, type=Path)

    sample_parser = subparsers.add_parser(
        "prepare-graph-samples",
        help="Join timing labels and graph paths into a leakage-safe sample manifest.",
    )
    sample_parser.add_argument("--dataset", required=True, type=Path)
    sample_parser.add_argument("--graphs-dir", required=True, type=Path)
    sample_parser.add_argument("--output", required=True, type=Path)
    sample_parser.add_argument("--seed", type=int, default=0)
    sample_parser.add_argument(
        "--split-strategy",
        choices=[
            "grouped-design",
            "frequency-holdout",
            "family-holdout",
            "design-frequency-holdout",
        ],
        default="grouped-design",
    )
    sample_parser.add_argument(
        "--graph-stage",
        choices=["unspecified", "pre-route", "routed"],
        default="unspecified",
    )
    sample_parser.add_argument("--val-frequencies-mhz", nargs="+", type=float)
    sample_parser.add_argument("--test-frequencies-mhz", nargs="+", type=float)
    sample_parser.add_argument("--val-families", nargs="+")
    sample_parser.add_argument("--test-families", nargs="+")

    audit_parser = subparsers.add_parser(
        "audit-dataset",
        help="Summarize dataset completeness before model training.",
    )
    audit_parser.add_argument("--dataset", required=True, type=Path)
    audit_parser.add_argument("--graphs-dir", type=Path)
    audit_parser.add_argument(
        "--required-routing-labels",
        nargs="+",
        choices=["congestion_score", "routing_overflow", "wire_utilization"],
    )

    sample_audit_parser = subparsers.add_parser(
        "audit-samples",
        help="Summarize split safety and critical-path mapping for graph samples.",
    )
    sample_audit_parser.add_argument("--samples", required=True, type=Path)
    sample_audit_parser.add_argument("--required-labels", nargs="+")

    feature_audit_parser = subparsers.add_parser(
        "audit-sample-features",
        help="Summarize graph-summary feature availability across prepared samples.",
    )
    feature_audit_parser.add_argument("--samples", required=True, type=Path)

    gnn_parser = subparsers.add_parser(
        "train-gnn",
        help="Train a first graph timing model from prepared graph samples.",
    )
    gnn_parser.add_argument("--samples", required=True, type=Path)
    gnn_parser.add_argument("--epochs", type=int, default=20)
    gnn_parser.add_argument("--hidden-dim", type=int, default=32)
    gnn_parser.add_argument("--message-passing-steps", type=int, default=2)
    gnn_parser.add_argument("--learning-rate", type=float, default=1e-3)
    gnn_parser.add_argument("--critical-path-loss-weight", type=float, default=0.1)
    gnn_parser.add_argument(
        "--regression-target",
        choices=list(REGRESSION_TARGETS),
        default="wns",
    )
    gnn_parser.add_argument(
        "--model-variant",
        choices=["gnn", "summary-only", "hybrid", "residual-hybrid"],
        default="gnn",
    )
    gnn_parser.add_argument("--patience", type=int)
    gnn_parser.add_argument("--seed", type=int, default=0)
    gnn_parser.add_argument("--model-output", type=Path)

    predict_gnn_parser = subparsers.add_parser(
        "predict-gnn",
        help="Load a saved GNN bundle and predict timing for prepared graph samples.",
    )
    predict_gnn_parser.add_argument("--model", required=True, type=Path)
    predict_gnn_parser.add_argument("--samples", required=True, type=Path)

    predict_graph_parser = subparsers.add_parser(
        "predict-gnn-graph",
        help="Predict timing for one raw or vectorized graph without ground-truth labels.",
    )
    predict_graph_parser.add_argument("--model", required=True, type=Path)
    predict_graph_parser.add_argument("--graph", required=True, type=Path)
    predict_graph_parser.add_argument("--target-clock-mhz", required=True, type=float)
    predict_graph_parser.add_argument("--lut-count", type=float, default=0.0)
    predict_graph_parser.add_argument("--ff-count", type=float, default=0.0)
    predict_graph_parser.add_argument("--bram-count", type=float, default=0.0)
    predict_graph_parser.add_argument("--dsp-count", type=float, default=0.0)
    predict_graph_parser.add_argument("--sample-id")
    predict_graph_parser.add_argument("--design-id")

    prediction_summary_parser = subparsers.add_parser(
        "summarize-predictions",
        help="Summarize model prediction JSON into ranked timing and congestion risks.",
    )
    prediction_summary_parser.add_argument("--predictions", required=True, type=Path)
    prediction_summary_parser.add_argument("--top-n", type=int, default=10)

    prediction_report_parser = subparsers.add_parser(
        "render-prediction-report",
        help="Render model prediction JSON into a self-contained HTML risk report.",
    )
    prediction_report_parser.add_argument("--predictions", required=True, type=Path)
    prediction_report_parser.add_argument("--output", required=True, type=Path)
    prediction_report_parser.add_argument("--top-n", type=int, default=10)

    gnn_ablation_parser = subparsers.add_parser(
        "evaluate-gnn-ablation",
        help="Compare the graph, summary-only, and hybrid GNN readout variants.",
    )
    gnn_ablation_parser.add_argument("--samples", required=True, type=Path)
    gnn_ablation_parser.add_argument(
        "--variants",
        nargs="+",
        choices=["gnn", "summary-only", "hybrid", "residual-hybrid"],
    )
    gnn_ablation_parser.add_argument("--epochs", type=int, default=20)
    gnn_ablation_parser.add_argument("--hidden-dim", type=int, default=32)
    gnn_ablation_parser.add_argument("--message-passing-steps", type=int, default=2)
    gnn_ablation_parser.add_argument("--learning-rate", type=float, default=1e-3)
    gnn_ablation_parser.add_argument("--critical-path-loss-weight", type=float, default=0.1)
    gnn_ablation_parser.add_argument(
        "--regression-target",
        choices=list(REGRESSION_TARGETS),
        default="wns",
    )
    gnn_ablation_parser.add_argument("--patience", type=int)
    gnn_ablation_parser.add_argument("--seed", type=int, default=0)

    gnn_multiseed_parser = subparsers.add_parser(
        "evaluate-gnn-multiseed-ablation",
        help="Compare GNN readout variants across multiple random seeds.",
    )
    gnn_multiseed_parser.add_argument("--samples", required=True, type=Path)
    gnn_multiseed_parser.add_argument(
        "--variants",
        nargs="+",
        choices=["gnn", "summary-only", "hybrid", "residual-hybrid"],
    )
    gnn_multiseed_parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    gnn_multiseed_parser.add_argument("--epochs", type=int, default=20)
    gnn_multiseed_parser.add_argument("--hidden-dim", type=int, default=32)
    gnn_multiseed_parser.add_argument("--message-passing-steps", type=int, default=2)
    gnn_multiseed_parser.add_argument("--learning-rate", type=float, default=1e-3)
    gnn_multiseed_parser.add_argument("--critical-path-loss-weight", type=float, default=0.1)
    gnn_multiseed_parser.add_argument(
        "--regression-target",
        choices=list(REGRESSION_TARGETS),
        default="wns",
    )
    gnn_multiseed_parser.add_argument("--patience", type=int)

    gnn_cross_frequency_parser = subparsers.add_parser(
        "evaluate-gnn-cross-frequency",
        help="Train the GNN on one set of clocks and evaluate on another.",
    )
    gnn_cross_frequency_parser.add_argument("--samples", required=True, type=Path)
    gnn_cross_frequency_parser.add_argument(
        "--train-frequencies-mhz",
        nargs="+",
        required=True,
        type=float,
    )
    gnn_cross_frequency_parser.add_argument(
        "--test-frequencies-mhz",
        nargs="+",
        required=True,
        type=float,
    )
    gnn_cross_frequency_parser.add_argument("--epochs", type=int, default=20)
    gnn_cross_frequency_parser.add_argument("--hidden-dim", type=int, default=32)
    gnn_cross_frequency_parser.add_argument(
        "--message-passing-steps",
        type=int,
        default=2,
    )
    gnn_cross_frequency_parser.add_argument("--learning-rate", type=float, default=1e-3)
    gnn_cross_frequency_parser.add_argument(
        "--critical-path-loss-weight",
        type=float,
        default=0.1,
    )
    gnn_cross_frequency_parser.add_argument(
        "--regression-target",
        choices=list(REGRESSION_TARGETS),
        default="wns",
    )
    gnn_cross_frequency_parser.add_argument(
        "--model-variant",
        choices=["gnn", "summary-only", "hybrid", "residual-hybrid"],
        default="gnn",
    )
    gnn_cross_frequency_parser.add_argument("--patience", type=int)
    gnn_cross_frequency_parser.add_argument("--seed", type=int, default=0)

    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "ingest-run":
        record = build_run_record(
            design_id=args.design_id,
            tool=args.tool,
            device=args.device,
            target_clock_mhz=args.target_clock_mhz,
            timing_report=args.timing_report.read_text(encoding="utf-8"),
            utilization_report=args.utilization_report.read_text(encoding="utf-8"),
        )
        append_jsonl(args.output, record)
    elif args.command == "generate-corpus":
        write_corpus(
            args.output_dir,
            default_design_specs(),
            target_clock_mhz=args.target_clock_mhz,
        )
    elif args.command == "generate-ice40-demo":
        write_ice40_led_demo(
            args.output_dir,
            _default_design_spec(args.design_id),
            target_clock_mhz=args.target_clock_mhz,
            top_module=args.top_module,
            led_width=args.led_width,
        )
    elif args.command == "prepare-vivado-jobs":
        write_vivado_jobs(args.corpus_dir, part=args.part)
    elif args.command == "run-vivado-corpus":
        run_vivado_corpus(args.corpus_dir, output_path=args.output)
    elif args.command == "run-openflow-corpus":
        run_openflow_corpus(
            args.corpus_dir,
            output_path=args.output,
            device=args.device,
            package=args.package,
            route_seed=args.route_seed,
            pcf_path=args.pcf,
            pack_bitstream=args.pack_bitstream,
            program_device=args.program_device,
            continue_on_error=args.continue_on_error,
            failure_output_path=args.failures,
        )
    elif args.command == "run-openflow-sweep":
        run_openflow_sweep(
            args.output_root,
            frequencies_mhz=args.frequencies_mhz,
            dataset_path=args.output,
            failure_output_path=args.failures,
            device=args.device,
            package=args.package,
            route_seeds=args.route_seeds,
            pcf_path=args.pcf,
            pack_bitstream=args.pack_bitstream,
            program_device=args.program_device,
            resume=args.resume,
        )
    elif args.command == "train-baseline":
        if args.model_output is not None:
            print(
                json.dumps(
                    train_timing_baseline_model(
                        args.dataset,
                        graph_dir=args.graphs_dir,
                        model_output_path=args.model_output,
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return
        print(
            json.dumps(
                train_and_evaluate(args.dataset, graph_dir=args.graphs_dir),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "predict-timing-baseline":
        print(
            json.dumps(
                predict_timing_baseline(
                    args.model,
                    target_clock_mhz=args.target_clock_mhz,
                    lut_count=args.lut_count,
                    ff_count=args.ff_count,
                    bram_count=args.bram_count,
                    graph_path=args.graph,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "train-delay-baseline":
        if args.model_output is not None:
            print(
                json.dumps(
                    train_delay_baseline_model(
                        args.dataset,
                        graph_dir=args.graphs_dir,
                        model_output_path=args.model_output,
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return
        print(
            json.dumps(
                train_and_evaluate_delay_aware(
                    args.dataset,
                    graph_dir=args.graphs_dir,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "predict-delay-baseline":
        print(
            json.dumps(
                predict_delay_baseline(
                    args.model,
                    target_clock_mhz=args.target_clock_mhz,
                    lut_count=args.lut_count,
                    ff_count=args.ff_count,
                    bram_count=args.bram_count,
                    graph_path=args.graph,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "evaluate-delay-split-baseline":
        print(
            json.dumps(
                train_and_evaluate_delay_aware_split_manifest(
                    args.samples,
                    graph_dir=args.graphs_dir,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "train-routing-baseline":
        if args.model_output is not None:
            print(
                json.dumps(
                    train_routing_baseline_model(
                        args.dataset,
                        graph_dir=args.graphs_dir,
                        target=args.target,
                        model_output_path=args.model_output,
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return
        print(
            json.dumps(
                train_and_evaluate_routing_pressure(
                    args.dataset,
                    graph_dir=args.graphs_dir,
                    target=args.target,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "predict-routing-baseline":
        print(
            json.dumps(
                predict_routing_baseline(
                    args.model,
                    target_clock_mhz=args.target_clock_mhz,
                    lut_count=args.lut_count,
                    ff_count=args.ff_count,
                    bram_count=args.bram_count,
                    graph_path=args.graph,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "evaluate-routing-split-baseline":
        print(
            json.dumps(
                train_and_evaluate_routing_pressure_split_manifest(
                    args.samples,
                    graph_dir=args.graphs_dir,
                    target=args.target,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "backfill-routing-labels":
        print(
            json.dumps(
                backfill_routing_labels(
                    args.dataset,
                    args.sweep_roots,
                    args.output,
                    log_name=args.log_name,
                    overwrite=args.overwrite,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "evaluate-cross-family":
        print(
            json.dumps(
                train_and_evaluate_cross_family(
                    args.dataset,
                    train_family=args.train_family,
                    test_family=args.test_family,
                    graph_dir=args.graphs_dir,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "evaluate-cross-family-matrix":
        print(
            json.dumps(
                train_and_evaluate_cross_family_matrix(
                    args.dataset,
                    graph_dir=args.graphs_dir,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "evaluate-cross-frequency":
        print(
            json.dumps(
                train_and_evaluate_cross_frequency(
                    args.dataset,
                    train_frequencies_mhz=args.train_frequencies_mhz,
                    test_frequencies_mhz=args.test_frequencies_mhz,
                    graph_dir=args.graphs_dir,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "evaluate-delay-cross-frequency":
        print(
            json.dumps(
                train_and_evaluate_delay_aware_cross_frequency(
                    args.dataset,
                    train_frequencies_mhz=args.train_frequencies_mhz,
                    test_frequencies_mhz=args.test_frequencies_mhz,
                    graph_dir=args.graphs_dir,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "evaluate-cross-frequency-matrix":
        print(
            json.dumps(
                train_and_evaluate_cross_frequency_matrix(
                    args.dataset,
                    graph_dir=args.graphs_dir,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "extract-graphs":
        write_graphs_from_corpus(
            args.corpus_dir,
            args.output_dir,
            netlist_name=args.netlist_name,
            top_module=args.top_module,
        )
    elif args.command == "extract-sample-graphs":
        write_graphs_from_runs(
            args.dataset,
            args.sweep_roots,
            args.output_dir,
            netlist_name=args.netlist_name,
            top_module=args.top_module,
        )
    elif args.command == "vectorize-graphs":
        write_vectorized_graphs(
            args.graphs_dir,
            args.output_dir,
            schema_path=args.schema_output,
        )
    elif args.command == "prepare-graph-samples":
        write_graph_sample_manifest(
            args.dataset,
            args.graphs_dir,
            args.output,
            seed=args.seed,
            split_strategy=args.split_strategy,
            graph_stage=args.graph_stage,
            val_frequencies_mhz=args.val_frequencies_mhz,
            test_frequencies_mhz=args.test_frequencies_mhz,
            val_families=args.val_families,
            test_families=args.test_families,
        )
    elif args.command == "audit-dataset":
        print(
            json.dumps(
                audit_dataset(
                    args.dataset,
                    graph_dir=args.graphs_dir,
                    required_routing_labels=args.required_routing_labels,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "audit-samples":
        print(
            json.dumps(
                audit_graph_samples(
                    args.samples,
                    required_labels=args.required_labels,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "audit-sample-features":
        print(
            json.dumps(
                audit_graph_summary_features(args.samples),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "train-gnn":
        print(
            json.dumps(
                train_and_evaluate_gnn(
                    args.samples,
                    hidden_dim=args.hidden_dim,
                    message_passing_steps=args.message_passing_steps,
                    epochs=args.epochs,
                    learning_rate=args.learning_rate,
                    critical_path_loss_weight=args.critical_path_loss_weight,
                    regression_target=args.regression_target,
                    model_variant=args.model_variant,
                    patience=args.patience,
                    seed=args.seed,
                    model_output_path=args.model_output,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "predict-gnn":
        print(
            json.dumps(
                predict_gnn(args.model, args.samples),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "predict-gnn-graph":
        print(
            json.dumps(
                predict_gnn_graph(
                    args.model,
                    args.graph,
                    target_clock_mhz=args.target_clock_mhz,
                    lut_count=args.lut_count,
                    ff_count=args.ff_count,
                    bram_count=args.bram_count,
                    dsp_count=args.dsp_count,
                    sample_id=args.sample_id,
                    design_id=args.design_id,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "summarize-predictions":
        print(
            json.dumps(
                summarize_prediction_payload(
                    json.loads(args.predictions.read_text(encoding="utf-8")),
                    top_n=args.top_n,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "render-prediction-report":
        summary = summarize_prediction_payload(
            json.loads(args.predictions.read_text(encoding="utf-8")),
            top_n=args.top_n,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_prediction_report_html(summary), encoding="utf-8")
    elif args.command == "evaluate-gnn-ablation":
        print(
            json.dumps(
                train_and_evaluate_gnn_ablation(
                    args.samples,
                    variants=args.variants,
                    hidden_dim=args.hidden_dim,
                    message_passing_steps=args.message_passing_steps,
                    epochs=args.epochs,
                    learning_rate=args.learning_rate,
                    critical_path_loss_weight=args.critical_path_loss_weight,
                    regression_target=args.regression_target,
                    patience=args.patience,
                    seed=args.seed,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "evaluate-gnn-multiseed-ablation":
        print(
            json.dumps(
                train_and_evaluate_gnn_multiseed_ablation(
                    args.samples,
                    variants=args.variants,
                    seeds=args.seeds,
                    hidden_dim=args.hidden_dim,
                    message_passing_steps=args.message_passing_steps,
                    epochs=args.epochs,
                    learning_rate=args.learning_rate,
                    critical_path_loss_weight=args.critical_path_loss_weight,
                    regression_target=args.regression_target,
                    patience=args.patience,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    elif args.command == "evaluate-gnn-cross-frequency":
        print(
            json.dumps(
                train_and_evaluate_gnn_cross_frequency(
                    args.samples,
                    train_frequencies_mhz=args.train_frequencies_mhz,
                    test_frequencies_mhz=args.test_frequencies_mhz,
                    hidden_dim=args.hidden_dim,
                    message_passing_steps=args.message_passing_steps,
                    epochs=args.epochs,
                    learning_rate=args.learning_rate,
                    critical_path_loss_weight=args.critical_path_loss_weight,
                    regression_target=args.regression_target,
                    model_variant=args.model_variant,
                    patience=args.patience,
                    seed=args.seed,
                ),
                indent=2,
                sort_keys=True,
            )
        )
    else:
        raise AssertionError(f"Unhandled command: {args.command}")


def _default_design_spec(design_id: str):
    for spec in default_design_specs():
        if spec.design_id == design_id:
            return spec
    supported = ", ".join(spec.design_id for spec in default_design_specs())
    raise SystemExit(f"Unknown design-id '{design_id}'. Expected one of: {supported}")


if __name__ == "__main__":
    main()
