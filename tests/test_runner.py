import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.corpus import write_corpus
from fpga_prediction.designs import DesignFamily, DesignSpec
from fpga_prediction.flows import write_vivado_jobs
from fpga_prediction.runner import (
    run_openflow_corpus,
    run_openflow_sweep,
    run_vivado_corpus,
)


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
                self.assertEqual(command[:3], ["vivado", "-mode", "batch"])
                self.assertEqual(command[3], "-source")
                self.assertEqual(Path(command[4]).name, "run_vivado.tcl")
                self.assertTrue(Path(command[4]).is_absolute())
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

    def test_run_openflow_corpus_executes_yosys_and_nextpnr(self) -> None:
        spec = DesignSpec(
            design_id="pipe_w8_s4",
            family=DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            write_corpus(root / "corpus", [spec], target_clock_mhz=200.0)
            seen_commands = []

            def fake_runner(command, *, cwd, check, **kwargs):
                seen_commands.append(command[0])
                self.assertTrue(check)
                design_dir = Path(cwd)
                if command[0] == "yosys":
                    (design_dir / "design.json").write_text(
                        '{"modules":{"pipe_w8_s4":{"cells":{"a":{"type":"SB_LUT4"},"b":{"type":"SB_DFF"}}}}}',
                        encoding="utf-8",
                    )
                else:
                    (design_dir / "nextpnr_report.json").write_text(
                        '{"fmax":{"clk":{"achieved":250.0,"constraint":200.0}},"utilization":{"ICESTORM_LC":{"used":42,"available":7680},"ICESTORM_RAM":{"used":0,"available":32}}}',
                        encoding="utf-8",
                    )
                return None

            dataset_path = root / "runs.jsonl"
            records = run_openflow_corpus(
                root / "corpus",
                output_path=dataset_path,
                route_seed=9,
                runner=fake_runner,
            )
            row = json.loads(dataset_path.read_text(encoding="utf-8").strip())

        self.assertEqual(seen_commands, ["yosys", "nextpnr-ice40"])
        self.assertEqual(len(records), 1)
        self.assertEqual(row["tool"], "nextpnr-ice40")
        self.assertEqual(row["utilization"]["ff_count"], 1)
        self.assertEqual(row["metadata"]["design"]["family"], "pipeline_chain")
        self.assertEqual(row["metadata"]["route_seed"], 9)

    def test_run_openflow_corpus_can_pack_bitstream(self) -> None:
        spec = DesignSpec(
            design_id="pipe_w8_s4",
            family=DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            write_corpus(root / "corpus", [spec], target_clock_mhz=200.0)
            seen_commands = []

            def fake_runner(command, *, cwd, check, **kwargs):
                seen_commands.append(command[0])
                design_dir = Path(cwd)
                if command[0] == "yosys":
                    (design_dir / "design.json").write_text(
                        '{"modules":{"pipe_w8_s4":{"cells":{}}}}',
                        encoding="utf-8",
                    )
                elif command[0] == "nextpnr-ice40":
                    self.assertIn("--pcf", command)
                    self.assertIn("board.pcf", command)
                    (design_dir / "nextpnr_report.json").write_text(
                        '{"fmax":{"clk":{"achieved":250.0,"constraint":200.0}},"utilization":{}}',
                        encoding="utf-8",
                    )
                elif command[0] == "icepack":
                    self.assertEqual(command, ["icepack", "design.asc", "design.bin"])
                    (design_dir / "design.bin").write_text("bitstream", encoding="utf-8")
                return None

            run_openflow_corpus(
                root / "corpus",
                output_path=root / "runs.jsonl",
                pcf_path="board.pcf",
                pack_bitstream=True,
                runner=fake_runner,
            )
            row = json.loads((root / "runs.jsonl").read_text(encoding="utf-8").strip())

        self.assertEqual(seen_commands, ["yosys", "nextpnr-ice40", "icepack"])
        self.assertEqual(row["metadata"]["bitstream_path"], "design.bin")
        self.assertEqual(row["metadata"]["pcf_path"], "board.pcf")

    def test_run_openflow_corpus_rejects_programming_without_pcf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            with self.assertRaisesRegex(ValueError, "requires a board-specific PCF"):
                run_openflow_corpus(
                    root / "corpus",
                    output_path=root / "runs.jsonl",
                    program_device=True,
                )

    def test_run_openflow_corpus_rejects_manifest_rows_without_target_clock(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            corpus_dir = root / "corpus"
            design_dir = corpus_dir / "pipe_w8_s4"
            design_dir.mkdir(parents=True)
            (corpus_dir / "manifest.jsonl").write_text(
                json.dumps(
                    {
                        "design_id": "pipe_w8_s4",
                        "rtl_path": "pipe_w8_s4/pipe_w8_s4.sv",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "Manifest entry for design 'pipe_w8_s4' is missing target_clock_mhz",
            ):
                run_openflow_corpus(corpus_dir, output_path=root / "runs.jsonl")

    def test_run_openflow_corpus_records_failures_and_continues(self) -> None:
        specs = [
            DesignSpec("pipe_a", DesignFamily.PIPELINE_CHAIN, width=8, stages=4),
            DesignSpec("pipe_b", DesignFamily.PIPELINE_CHAIN, width=8, stages=8),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            write_corpus(root / "corpus", specs, target_clock_mhz=200.0)

            def fake_runner(command, *, cwd, check, **kwargs):
                design_dir = Path(cwd)
                if command[0] == "yosys":
                    design_id = design_dir.name
                    (design_dir / "design.json").write_text(
                        json.dumps({"modules": {design_id: {"cells": {}}}}),
                        encoding="utf-8",
                    )
                    return None
                if design_dir.name == "pipe_a":
                    raise subprocess.CalledProcessError(255, command)
                (design_dir / "nextpnr_report.json").write_text(
                    '{"fmax":{"clk":{"achieved":250.0,"constraint":200.0}},"utilization":{"ICESTORM_LC":{"used":42,"available":7680},"ICESTORM_RAM":{"used":0,"available":32}}}',
                    encoding="utf-8",
                )
                return None

            records = run_openflow_corpus(
                root / "corpus",
                output_path=root / "runs.jsonl",
                failure_output_path=root / "failures.jsonl",
                continue_on_error=True,
                runner=fake_runner,
            )
            failure = json.loads((root / "failures.jsonl").read_text().strip())

        self.assertEqual([record.design_id for record in records], ["pipe_b"])
        self.assertEqual(failure["design_id"], "pipe_a")
        self.assertEqual(failure["stage"], "nextpnr")

    def test_run_openflow_sweep_creates_frequency_directories(self) -> None:
        spec = DesignSpec(
            design_id="pipe_w8_s4",
            family=DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            def fake_runner(command, *, cwd, check, **kwargs):
                design_dir = Path(cwd)
                if command[0] == "yosys":
                    (design_dir / "design.json").write_text(
                        '{"modules":{"pipe_w8_s4":{"cells":{}}}}',
                        encoding="utf-8",
                    )
                else:
                    (design_dir / "nextpnr_report.json").write_text(
                        '{"fmax":{"clk":{"achieved":250.0,"constraint":200.0}},"utilization":{"ICESTORM_LC":{"used":0,"available":7680},"ICESTORM_RAM":{"used":0,"available":32}}}',
                        encoding="utf-8",
                    )
                return None

            records = run_openflow_sweep(
                root / "sweep",
                frequencies_mhz=[100.0, 200.0],
                dataset_path=root / "runs.jsonl",
                specs=[spec],
                runner=fake_runner,
            )

            dirs = sorted(path.name for path in (root / "sweep").iterdir())

        self.assertEqual(dirs, ["100mhz", "200mhz"])
        self.assertEqual(len(records), 2)

    def test_run_openflow_sweep_creates_seeded_frequency_directories(self) -> None:
        spec = DesignSpec(
            design_id="pipe_w8_s4",
            family=DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            def fake_runner(command, *, cwd, check, **kwargs):
                design_dir = Path(cwd)
                if command[0] == "yosys":
                    (design_dir / "design.json").write_text(
                        '{"modules":{"pipe_w8_s4":{"cells":{}}}}',
                        encoding="utf-8",
                    )
                else:
                    self.assertEqual(command[-2:], ["--seed", "11"])
                    (design_dir / "nextpnr_report.json").write_text(
                        '{"fmax":{"clk":{"achieved":250.0,"constraint":200.0}},"utilization":{"ICESTORM_LC":{"used":0,"available":7680},"ICESTORM_RAM":{"used":0,"available":32}}}',
                        encoding="utf-8",
                    )
                return None

            records = run_openflow_sweep(
                root / "sweep",
                frequencies_mhz=[100.0],
                route_seeds=[11],
                dataset_path=root / "runs.jsonl",
                specs=[spec],
                runner=fake_runner,
            )
            seeded_dir_exists = (root / "sweep" / "seed_11" / "100mhz").exists()

        self.assertEqual(len(records), 1)
        self.assertTrue(seeded_dir_exists)

    def test_run_openflow_sweep_resume_skips_existing_runs(self) -> None:
        spec = DesignSpec(
            design_id="pipe_w8_s4",
            family=DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            dataset_path.write_text(
                json.dumps(
                    {
                        "design_id": "pipe_w8_s4",
                        "target_clock_mhz": 100.0,
                        "metadata": {"route_seed": 5},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            def fake_runner(*args, **kwargs):
                raise AssertionError("resume should skip completed runs")

            records = run_openflow_sweep(
                root / "sweep",
                frequencies_mhz=[100.0],
                route_seeds=[5],
                dataset_path=dataset_path,
                specs=[spec],
                resume=True,
                runner=fake_runner,
            )

        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
