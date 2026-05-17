from __future__ import annotations

import argparse
from pathlib import Path

from fpga_prediction.dataset import append_jsonl
from fpga_prediction.ingest import build_run_record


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


if __name__ == "__main__":
    main()
