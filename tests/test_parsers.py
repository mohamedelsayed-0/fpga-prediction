import unittest

from fpga_prediction.parsers.quartus import (
    parse_timing_report as parse_quartus_timing_report,
)
from fpga_prediction.parsers.quartus import (
    parse_utilization_report as parse_quartus_utilization_report,
)
from fpga_prediction.parsers.vivado import (
    parse_timing_report as parse_vivado_timing_report,
)
from fpga_prediction.parsers.vivado import (
    parse_utilization_report as parse_vivado_utilization_report,
)


class VivadoParserTests(unittest.TestCase):
    def test_parse_timing_summary_table(self) -> None:
        report = """
        Design Timing Summary
        WNS(ns)    TNS(ns)    TNS Failing Endpoints
        -------    -------    ---------------------
        -0.123     -1.456     12

        Data Path Delay: 5.678ns
        Maximum Frequency: 176.12 MHz
        """

        timing = parse_vivado_timing_report(report)

        self.assertEqual(timing.wns_ns, -0.123)
        self.assertEqual(timing.tns_ns, -1.456)
        self.assertEqual(timing.critical_path_delay_ns, 5.678)
        self.assertEqual(timing.fmax_mhz, 176.12)

    def test_parse_utilization_table(self) -> None:
        report = """
        | Site Type       | Used  |
        | Slice LUTs      | 1,200 |
        | Slice Registers | 900   |
        | Block RAM Tile  | 2.5   |
        | DSPs            | 4     |
        """

        utilization = parse_vivado_utilization_report(report)

        self.assertEqual(utilization.lut_count, 1200)
        self.assertEqual(utilization.ff_count, 900)
        self.assertEqual(utilization.bram_count, 2.5)
        self.assertEqual(utilization.dsp_count, 4)


class QuartusParserTests(unittest.TestCase):
    def test_parse_timing_summary_lines(self) -> None:
        report = """
        Slack : -0.250 ns
        Total Negative Slack : -2.000 ns
        Data Delay : 6.125 ns
        Fmax : 163.20 MHz
        """

        timing = parse_quartus_timing_report(report)

        self.assertEqual(timing.wns_ns, -0.25)
        self.assertEqual(timing.tns_ns, -2.0)
        self.assertEqual(timing.critical_path_delay_ns, 6.125)
        self.assertEqual(timing.fmax_mhz, 163.2)

    def test_parse_utilization_lines(self) -> None:
        report = """
        Combinational ALUTs : 1,024 / 10,000
        Total registers : 768
        M20K blocks : 3 / 50
        DSP blocks : 8 / 100
        """

        utilization = parse_quartus_utilization_report(report)

        self.assertEqual(utilization.lut_count, 1024)
        self.assertEqual(utilization.ff_count, 768)
        self.assertEqual(utilization.bram_count, 3.0)
        self.assertEqual(utilization.dsp_count, 8)


if __name__ == "__main__":
    unittest.main()
