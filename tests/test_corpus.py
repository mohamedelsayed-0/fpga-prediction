import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.corpus import (
    default_design_specs,
    render_clock_constraint,
    write_corpus,
)
from fpga_prediction.designs import DesignFamily, DesignSpec


class CorpusTests(unittest.TestCase):
    def test_default_design_specs_cover_multiple_families(self) -> None:
        families = {spec.family for spec in default_design_specs()}

        self.assertEqual(
            families,
            {
                DesignFamily.ADDER_TREE,
                DesignFamily.FIR_FILTER,
                DesignFamily.PIPELINE_CHAIN,
            },
        )

    def test_render_clock_constraint_uses_target_frequency(self) -> None:
        self.assertEqual(
            render_clock_constraint(200.0),
            "create_clock -name clk -period 5.000 [get_ports clk]\n",
        )

    def test_write_corpus_creates_design_assets_and_manifest(self) -> None:
        spec = DesignSpec(
            design_id="pipe_w8_s4",
            family=DesignFamily.PIPELINE_CHAIN,
            width=8,
            stages=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = write_corpus(tmpdir, [spec], target_clock_mhz=250.0)
            root = Path(tmpdir)

            design_dir = root / "pipe_w8_s4"
            manifest_row = json.loads(
                manifest_path.read_text(encoding="utf-8").strip()
            )
            metadata = json.loads(
                (design_dir / "metadata.json").read_text(encoding="utf-8")
            )

            self.assertTrue((design_dir / "design.v").exists())
            self.assertTrue((design_dir / "constraints.xdc").exists())
            self.assertTrue((design_dir / "constraints.sdc").exists())
            self.assertEqual(metadata["target_clock_mhz"], 250.0)
            self.assertEqual(manifest_row["rtl_path"], "pipe_w8_s4/design.v")
            self.assertEqual(manifest_row["family"], "pipeline_chain")


if __name__ == "__main__":
    unittest.main()
