import unittest

from fpga_prediction.identifiers import (
    frequency_dir_name,
    route_seed,
    run_directory,
    run_key,
    sample_id,
    sample_id_for_row,
)


class IdentifierTests(unittest.TestCase):
    def test_sample_id_includes_clock_and_optional_route_seed(self) -> None:
        self.assertEqual(sample_id("demo", 100.0), "demo@100p0mhz")
        self.assertEqual(sample_id("demo", 100.0, route_seed=7), "demo@100p0mhz@seed7")

    def test_sample_id_for_row_reads_metadata_route_seed(self) -> None:
        row = {
            "design_id": "demo",
            "target_clock_mhz": 125.5,
            "metadata": {"route_seed": 3},
        }

        self.assertEqual(sample_id_for_row(row), "demo@125p5mhz@seed3")
        self.assertEqual(route_seed(row), 3)

    def test_frequency_and_run_directory_match_sweep_layout(self) -> None:
        self.assertEqual(frequency_dir_name(100.0), "100mhz")
        self.assertEqual(frequency_dir_name(12.5), "12p5mhz")
        self.assertEqual(
            run_directory(
                "sweep",
                design_id="demo",
                target_clock_mhz=100.0,
                route_seed=None,
            ).as_posix(),
            "sweep/100mhz/demo",
        )
        self.assertEqual(
            run_directory(
                "sweep",
                design_id="demo",
                target_clock_mhz=100.0,
                route_seed=7,
            ).as_posix(),
            "sweep/seed_7/100mhz/demo",
        )

    def test_run_key_normalizes_frequency_to_float(self) -> None:
        self.assertEqual(run_key("demo", 100, route_seed=None), ("demo", 100.0, None))


if __name__ == "__main__":
    unittest.main()
