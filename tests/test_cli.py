import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fpga_prediction.cli import main


class CliTests(unittest.TestCase):
    def test_generate_corpus_command_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "generate-corpus",
                    "--output-dir",
                    tmpdir,
                    "--target-clock-mhz",
                    "200",
                ],
            ):
                main()

            manifest_path = Path(tmpdir) / "manifest.jsonl"

            self.assertTrue(manifest_path.exists())
            self.assertEqual(len(manifest_path.read_text().splitlines()), 9)

    def test_prepare_vivado_jobs_command_writes_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "generate-corpus",
                    "--output-dir",
                    tmpdir,
                    "--target-clock-mhz",
                    "200",
                ],
            ):
                main()

            with patch(
                "sys.argv",
                [
                    "fpga-prediction",
                    "prepare-vivado-jobs",
                    "--corpus-dir",
                    tmpdir,
                    "--part",
                    "xc7a35tcpg236-1",
                ],
            ):
                main()

            scripts = sorted(Path(tmpdir).glob("*/run_vivado.tcl"))

        self.assertEqual(len(scripts), 9)


if __name__ == "__main__":
    unittest.main()
