import unittest

from fpga_prediction.ingest import build_run_record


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


if __name__ == "__main__":
    unittest.main()
