import unittest

from fpga_prediction.designs import DesignFamily, DesignSpec, render_verilog


class DesignRenderingTests(unittest.TestCase):
    def test_render_adder_tree(self) -> None:
        rtl = render_verilog(
            DesignSpec(
                design_id="adder_tree_w8_s3",
                family=DesignFamily.ADDER_TREE,
                width=8,
                stages=3,
            )
        )

        self.assertIn("module adder_tree_w8_s3", rtl)
        self.assertIn("input  wire [63:0] data_in", rtl)
        self.assertIn("output reg  [10:0] data_out", rtl)
        self.assertIn("input_stage[input_reg_idx] <= data_in", rtl)
        self.assertIn("level_3", rtl)

    def test_render_fir_filter(self) -> None:
        rtl = render_verilog(
            DesignSpec(
                design_id="fir_w8_t4",
                family=DesignFamily.FIR_FILTER,
                width=8,
                stages=1,
                taps=4,
            )
        )

        self.assertIn("module fir_w8_t4", rtl)
        self.assertIn("delay_line [0:3]", rtl)
        self.assertIn("tap_idx < 4", rtl)

    def test_render_pipeline_chain(self) -> None:
        rtl = render_verilog(
            DesignSpec(
                design_id="pipe_w16_s6",
                family=DesignFamily.PIPELINE_CHAIN,
                width=16,
                stages=6,
            )
        )

        self.assertIn("module pipe_w16_s6", rtl)
        self.assertIn("stage [0:5]", rtl)
        self.assertIn("data_out <= stage[5]", rtl)

    def test_render_fsm_controller(self) -> None:
        rtl = render_verilog(
            DesignSpec(
                design_id="fsm_w8_s4",
                family=DesignFamily.FSM_CONTROLLER,
                width=8,
                stages=4,
            )
        )

        self.assertIn("module fsm_w8_s4", rtl)
        self.assertIn("case (state)", rtl)
        self.assertIn("condition_reg", rtl)

    def test_render_multiplier_chain(self) -> None:
        rtl = render_verilog(
            DesignSpec(
                design_id="mul_w8_s4",
                family=DesignFamily.MULTIPLIER_CHAIN,
                width=8,
                stages=4,
            )
        )

        self.assertIn("module mul_w8_s4", rtl)
        self.assertIn("a_reg * b_reg", rtl)
        self.assertIn("stage [0:3]", rtl)

    def test_render_fifo_buffer(self) -> None:
        rtl = render_verilog(
            DesignSpec(
                design_id="fifo_w16_d8",
                family=DesignFamily.FIFO_BUFFER,
                width=16,
                stages=8,
            )
        )

        self.assertIn("module fifo_w16_d8", rtl)
        self.assertIn("mem [0:7]", rtl)
        self.assertIn("assign full", rtl)

    def test_render_mux_fabric(self) -> None:
        rtl = render_verilog(
            DesignSpec(
                design_id="mux_w16_s3",
                family=DesignFamily.MUX_FABRIC,
                width=16,
                stages=3,
            )
        )

        self.assertIn("module mux_w16_s3", rtl)
        self.assertIn("input_stage [0:7]", rtl)
        self.assertIn("data_out <= input_stage[select_reg]", rtl)

    def test_render_stream_pipeline(self) -> None:
        rtl = render_verilog(
            DesignSpec(
                design_id="stream_w16_s4",
                family=DesignFamily.STREAM_PIPELINE,
                width=16,
                stages=4,
            )
        )

        self.assertIn("module stream_w16_s4", rtl)
        self.assertIn("ready_stage[ready_idx + 1]", rtl)
        self.assertIn("assign in_ready = ready_stage[0]", rtl)


if __name__ == "__main__":
    unittest.main()
