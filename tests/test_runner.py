import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.corpus import write_corpus
from fpga_prediction.designs import DesignFamily, DesignSpec
from fpga_prediction.flows import write_vivado_jobs
from fpga_prediction.runner import run_vivado_corpus


class RunnerTests(unittest.TestCase):
    def test_run_vivado_corpus_executes_jobs_and_appends_dataset_rows(self) -> None:
        spec = DesignSpec(
            design_id="pipe_w8_s4",
            family=DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            write_corpus(root / "corpus", [spec], target_clock_mhz=200.0)
            write_vivado_jobs(root / "corpus", part="xc7a35tcpg236-1")

            def fake_runner(command, *, cwd, check):
                self.assertEqual(command, ["vivado", "-mode", "batch", "-source", "run_vivado.tcl"])
                self.assertTrue(check)
                reports_dir = Path(cwd) / "reports"
                reports_dir.mkdir()
                (reports_dir / "timing_summary.rpt").write_text(
                    "WNS(ns)    TNS(ns)\n-------    -------\n-0.100     -0.500\n",
                    encoding="utf-8",
                )
                (reports_dir / "utilization.rpt").write_text(
                    "| Slice LUTs | 1,024 |\n| Slice Registers | 768 |\n",
                    encoding="utf-8",
                )
                return None

            dataset_path = root / "runs.jsonl"
            records = run_vivado_corpus(
                root / "corpus",
                output_path=dataset_path,
                runner=fake_runner,
            )
            row = json.loads(dataset_path.read_text(encoding="utf-8").strip())

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].design_id, "pipe_w8_s4")
        self.assertEqual(row["timing"]["wns_ns"], -0.1)
        self.assertEqual(row["utilization"]["lut_count"], 1024)


if __name__ == "__main__":
    unittest.main()
