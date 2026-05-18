import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.dataset import append_jsonl, read_jsonl, write_jsonl
from fpga_prediction.models import FpgaRunRecord, TimingMetrics, UtilizationMetrics


def make_record(design_id: str, wns_ns: float) -> FpgaRunRecord:
    return FpgaRunRecord(
        design_id=design_id,
        tool="quartus",
        device="agilex",
        target_clock_mhz=250.0,
        timing=TimingMetrics(wns_ns=wns_ns),
        utilization=UtilizationMetrics(lut_count=100, ff_count=80),
    )


class DatasetTests(unittest.TestCase):
    def test_write_jsonl_writes_one_record_per_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "dataset" / "runs.jsonl"
            write_jsonl(output_path, [make_record("a", 0.1), make_record("b", -0.2)])

            rows = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual([row["design_id"] for row in rows], ["a", "b"])
        self.assertEqual(
            [row["timing"]["timing_met"] for row in rows],
            [True, False],
        )

    def test_append_jsonl_preserves_existing_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "runs.jsonl"
            write_jsonl(output_path, [make_record("a", 0.1)])
            append_jsonl(output_path, make_record("b", -0.2))

            lines = output_path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(lines), 2)

    def test_read_jsonl_skips_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "runs.jsonl"
            output_path.write_text('{"design_id":"a"}\n\n{"design_id":"b"}\n', encoding="utf-8")

            rows = read_jsonl(output_path)

        self.assertEqual([row["design_id"] for row in rows], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
