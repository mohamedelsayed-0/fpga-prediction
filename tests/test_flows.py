import tempfile
import unittest
from pathlib import Path

from fpga_prediction.corpus import write_corpus
from fpga_prediction.designs import DesignFamily, DesignSpec
from fpga_prediction.flows import (
    icepack_command,
    iceprog_command,
    nextpnr_ice40_command,
    render_vivado_tcl,
    vivado_batch_command,
    write_vivado_jobs,
    yosys_ice40_command,
)


class FlowTests(unittest.TestCase):
    def test_render_vivado_tcl_includes_compile_and_report_steps(self) -> None:
        tcl = render_vivado_tcl(top_module="pipe_w8_s4", part="xc7a35tcpg236-1")

        self.assertIn("synth_design -top pipe_w8_s4 -part xc7a35tcpg236-1", tcl)
        self.assertIn("place_design", tcl)
        self.assertIn("route_design", tcl)
        self.assertIn("report_timing_summary -file reports/timing_summary.rpt", tcl)
        self.assertIn("report_utilization -file reports/utilization.rpt", tcl)

    def test_write_vivado_jobs_adds_script_to_each_design(self) -> None:
        spec = DesignSpec(
            design_id="pipe_w8_s4",
            family=DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            write_corpus(tmpdir, [spec], target_clock_mhz=200.0)
            scripts = write_vivado_jobs(tmpdir, part="xc7a35tcpg236-1")
            script_text = scripts[0].read_text(encoding="utf-8")

        self.assertEqual(len(scripts), 1)
        self.assertTrue(scripts[0].name == "run_vivado.tcl")
        self.assertIn("read_verilog design.v", script_text)

    def test_vivado_batch_command(self) -> None:
        self.assertEqual(
            vivado_batch_command(Path("run_vivado.tcl")),
            ["vivado", "-mode", "batch", "-source", "run_vivado.tcl"],
        )

    def test_yosys_ice40_command(self) -> None:
        self.assertEqual(
            yosys_ice40_command(top_module="pipe_w8_s4"),
            [
                "yosys",
                "-p",
                "read_verilog design.v; synth_ice40 -top pipe_w8_s4 -json design.json",
            ],
        )

    def test_nextpnr_ice40_command(self) -> None:
        self.assertEqual(
            nextpnr_ice40_command(target_clock_mhz=200.0),
            [
                "nextpnr-ice40",
                "--hx8k",
                "--package",
                "ct256",
                "--json",
                "design.json",
                "--asc",
                "design.asc",
                "--freq",
                "200.0",
                "--timing-allow-fail",
                "--pcf-allow-unconstrained",
                "--report",
                "nextpnr_report.json",
                "--write",
                "routed.json",
                "--log",
                "nextpnr.log",
            ],
        )

    def test_nextpnr_ice40_command_accepts_seed(self) -> None:
        command = nextpnr_ice40_command(target_clock_mhz=200.0, seed=7)

        self.assertEqual(command[-2:], ["--seed", "7"])

    def test_nextpnr_ice40_command_accepts_pcf(self) -> None:
        command = nextpnr_ice40_command(
            target_clock_mhz=200.0,
            pcf_path="board.pcf",
        )

        self.assertIn("--pcf", command)
        self.assertIn("board.pcf", command)
        self.assertNotIn("--pcf-allow-unconstrained", command)

    def test_icepack_and_iceprog_commands(self) -> None:
        self.assertEqual(
            icepack_command(),
            ["icepack", "design.asc", "design.bin"],
        )
        self.assertEqual(iceprog_command(), ["iceprog", "design.bin"])


if __name__ == "__main__":
    unittest.main()
