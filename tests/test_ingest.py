import unittest

from fpga_prediction.ingest import build_nextpnr_run_record, build_run_record


class IngestTests(unittest.TestCase):
    def test_build_run_record_uses_selected_vendor_parsers(self) -> None:
        record = build_run_record(
            design_id="fft_001",
            tool="vivado",
            device="xc7a35t",
            target_clock_mhz=200.0,
            timing_report="""
            WNS(ns)    TNS(ns)
            -------    -------
            -0.100     -0.500
            """,
            utilization_report="""
            | Slice LUTs      | 1,024 |
            | Slice Registers | 768   |
            """,
        )

        self.assertEqual(record.design_id, "fft_001")
        self.assertEqual(record.tool, "vivado")
        self.assertEqual(record.timing.wns_ns, -0.1)
        self.assertEqual(record.utilization.lut_count, 1024)

    def test_build_run_record_rejects_unknown_tool(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported tool"):
            build_run_record(
                design_id="fft_001",
                tool="unknown",
                timing_report="",
                utilization_report="",
            )

    def test_build_nextpnr_run_record_merges_report_and_netlist_metrics(self) -> None:
        record = build_nextpnr_run_record(
            design_id="pipe_w8_s4",
            device="ice40-hx8k-ct256",
            target_clock_mhz=200.0,
            nextpnr_report='{"fmax":{"clk":{"achieved":250.0,"constraint":200.0}},"utilization":{"ICESTORM_LC":{"used":42,"available":7680},"ICESTORM_RAM":{"used":0,"available":32}}}',
            yosys_netlist='{"modules":{"pipe_w8_s4":{"cells":{"a":{"type":"SB_LUT4"},"b":{"type":"SB_DFF"}}}}}',
            nextpnr_log="""
            Info: Routing 100 arcs.
            Info:       1000 |       10         95 |   10    95 |         5|       0.01       0.01|
            Info:       1001 |       10        100 |    0     5 |         0|       0.00       0.01|
            """,
            design_metadata={"family": "pipeline_chain", "width": 8},
        )

        self.assertEqual(record.tool, "nextpnr-ice40")
        self.assertAlmostEqual(record.timing.wns_ns, 1.0)
        self.assertEqual(record.utilization.lut_count, 1)
        self.assertEqual(record.utilization.ff_count, 1)
        self.assertEqual(record.routing.routing_overflow, 0.0)
        self.assertEqual(record.metadata["nextpnr_routing"]["max_remaining_arcs"], 5)
        self.assertEqual(record.metadata["design"]["family"], "pipeline_chain")

    def test_build_nextpnr_run_record_preserves_route_seed(self) -> None:
        record = build_nextpnr_run_record(
            design_id="demo",
            device="ice40-hx8k-ct256",
            target_clock_mhz=100.0,
            nextpnr_report='{"fmax":{},"utilization":{}}',
            yosys_netlist='{"modules":{"demo":{"cells":{}}}}',
            route_seed=3,
        )

        self.assertEqual(record.metadata["route_seed"], 3)


if __name__ == "__main__":
    unittest.main()
