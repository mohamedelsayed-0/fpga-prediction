import json
import unittest

from fpga_prediction.parsers.nextpnr import parse_nextpnr_report, parse_yosys_netlist


class NextpnrParserTests(unittest.TestCase):
    def test_parse_nextpnr_report(self) -> None:
        report = json.dumps(
            {
                "fmax": {"clk": {"achieved": 250.0, "constraint": 200.0}},
                "utilization": {
                    "ICESTORM_LC": {"used": 42, "available": 7680},
                    "ICESTORM_RAM": {"used": 1, "available": 32},
                },
            }
        )

        timing, utilization, metadata = parse_nextpnr_report(report)

        self.assertAlmostEqual(timing.wns_ns, 1.0)
        self.assertEqual(timing.critical_path_delay_ns, 4.0)
        self.assertEqual(timing.fmax_mhz, 250.0)
        self.assertEqual(utilization.lut_count, 42)
        self.assertEqual(utilization.bram_count, 1)
        self.assertIn("nextpnr_fmax", metadata)

    def test_parse_yosys_netlist_counts_cells(self) -> None:
        netlist = json.dumps(
            {
                "modules": {
                    "top": {
                        "cells": {
                            "a": {"type": "SB_LUT4"},
                            "b": {"type": "SB_DFF"},
                            "c": {"type": "SB_DFFR"},
                            "d": {"type": "SB_CARRY"},
                        }
                    }
                }
            }
        )

        counts = parse_yosys_netlist(netlist, top_module="top")

        self.assertEqual(counts, {"lut_count": 1, "ff_count": 2, "carry_count": 1})
