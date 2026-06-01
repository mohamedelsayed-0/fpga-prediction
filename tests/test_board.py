import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.board import render_ice40_led_demo, write_ice40_led_demo
from fpga_prediction.designs import DesignFamily, DesignSpec


class BoardDemoTests(unittest.TestCase):
    def test_render_ice40_led_demo_wraps_pipeline_for_led_output(self) -> None:
        spec = DesignSpec(
            "pipe_w8_s4",
            DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        rtl = render_ice40_led_demo(spec, top_module="top", led_width=8)

        self.assertIn("module pipe_w8_s4", rtl)
        self.assertIn("module top", rtl)
        self.assertIn("output wire [7:0] led", rtl)
        self.assertIn("pipe_w8_s4 dut", rtl)
        self.assertIn(".data_in(stimulus)", rtl)
        self.assertIn("assign led = observed", rtl)

    def test_write_ice40_led_demo_writes_single_design_manifest(self) -> None:
        spec = DesignSpec(
            "pipe_w8_s4",
            DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = write_ice40_led_demo(
                root,
                spec,
                target_clock_mhz=25.0,
                top_module="top",
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            rtl = (root / manifest["rtl_path"]).read_text(encoding="utf-8")

        self.assertEqual(manifest["design_id"], "top")
        self.assertEqual(manifest["wrapped_design_id"], "pipe_w8_s4")
        self.assertEqual(manifest["board_demo"], "ice40_led")
        self.assertIn("module top", rtl)


if __name__ == "__main__":
    unittest.main()
