from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum


class DesignFamily(StrEnum):
    ADDER_TREE = "adder_tree"
    FIR_FILTER = "fir_filter"
    PIPELINE_CHAIN = "pipeline_chain"


@dataclass(frozen=True)
class DesignSpec:
    design_id: str
    family: DesignFamily
    width: int
    stages: int
    taps: int | None = None

    def metadata(self) -> dict[str, int | str | None]:
        data = asdict(self)
        data["family"] = self.family.value
        return data


def render_verilog(spec: DesignSpec) -> str:
    if spec.family is DesignFamily.ADDER_TREE:
        return _render_adder_tree(spec)
    if spec.family is DesignFamily.FIR_FILTER:
        return _render_fir_filter(spec)
    if spec.family is DesignFamily.PIPELINE_CHAIN:
        return _render_pipeline_chain(spec)
    raise ValueError(f"Unsupported design family: {spec.family}")


def _render_adder_tree(spec: DesignSpec) -> str:
    if spec.stages < 1:
        raise ValueError("adder_tree requires at least one stage")

    input_count = 2**spec.stages
    output_width = spec.width + spec.stages
    layer_lines = [
        f"    reg  [{spec.width - 1}:0] input_stage [0:{input_count - 1}];",
        f"    wire [{spec.width - 1}:0] level_0 [0:{input_count - 1}];",
        "",
        "    genvar input_idx;",
        "    generate",
        f"        for (input_idx = 0; input_idx < {input_count}; input_idx = input_idx + 1) begin : unpack_inputs",
        "            assign level_0[input_idx] = input_stage[input_idx];",
        "        end",
        "    endgenerate",
        "",
    ]

    previous_count = input_count
    for level in range(1, spec.stages + 1):
        count = previous_count // 2
        prev_width = spec.width + level - 1
        next_width = spec.width + level
        layer_lines.extend(
            [
                f"    wire [{next_width - 1}:0] level_{level} [0:{count - 1}];",
                f"    genvar level_{level}_idx;",
                "    generate",
                f"        for (level_{level}_idx = 0; level_{level}_idx < {count}; level_{level}_idx = level_{level}_idx + 1) begin : level_{level}_sum",
                f"            assign level_{level}[level_{level}_idx] =",
                f"                {{1'b0, level_{level - 1}[2*level_{level}_idx]}} +",
                f"                {{1'b0, level_{level - 1}[2*level_{level}_idx + 1]}};",
                "        end",
                "    endgenerate",
                "",
            ]
        )
        previous_count = count

    return "\n".join(
        [
            f"module {spec.design_id} (",
            "    input  wire clk,",
            f"    input  wire [{input_count * spec.width - 1}:0] data_in,",
            f"    output reg  [{output_width - 1}:0] data_out",
            ");",
            "",
            *layer_lines,
            "    integer input_reg_idx;",
            "    always @(posedge clk) begin",
            f"        for (input_reg_idx = 0; input_reg_idx < {input_count}; input_reg_idx = input_reg_idx + 1) begin",
            f"            input_stage[input_reg_idx] <= data_in[input_reg_idx*{spec.width} +: {spec.width}];",
            "        end",
            f"        data_out <= level_{spec.stages}[0];",
            "    end",
            "endmodule",
            "",
        ]
    )


def _render_fir_filter(spec: DesignSpec) -> str:
    taps = spec.taps
    if taps is None or taps < 2:
        raise ValueError("fir_filter requires at least two taps")
    if spec.stages < 1:
        raise ValueError("fir_filter requires at least one stage")

    accumulator_width = (2 * spec.width) + taps.bit_length()
    delay_lines = [
        f"    reg [{spec.width - 1}:0] delay_line [0:{taps - 1}];",
        f"    reg [{accumulator_width - 1}:0] accumulator;",
        "    integer tap_idx;",
        "",
        "    always @(posedge clk) begin",
        "        delay_line[0] <= sample_in;",
        f"        for (tap_idx = 1; tap_idx < {taps}; tap_idx = tap_idx + 1) begin",
        "            delay_line[tap_idx] <= delay_line[tap_idx - 1];",
        "        end",
        "",
        "        accumulator = 0;",
        f"        for (tap_idx = 0; tap_idx < {taps}; tap_idx = tap_idx + 1) begin",
        "            accumulator = accumulator + delay_line[tap_idx] * (tap_idx + 1);",
        "        end",
        "        sample_out <= accumulator;",
        "    end",
    ]

    return "\n".join(
        [
            f"module {spec.design_id} (",
            "    input  wire clk,",
            f"    input  wire [{spec.width - 1}:0] sample_in,",
            f"    output reg  [{accumulator_width - 1}:0] sample_out",
            ");",
            "",
            *delay_lines,
            "endmodule",
            "",
        ]
    )


def _render_pipeline_chain(spec: DesignSpec) -> str:
    if spec.stages < 1:
        raise ValueError("pipeline_chain requires at least one stage")

    stage_lines = [
        f"    reg [{spec.width - 1}:0] stage [0:{spec.stages - 1}];",
        "    integer stage_idx;",
        "",
        "    always @(posedge clk) begin",
        "        stage[0] <= data_in + 1'b1;",
        f"        for (stage_idx = 1; stage_idx < {spec.stages}; stage_idx = stage_idx + 1) begin",
        "            stage[stage_idx] <= (stage[stage_idx - 1] << 1) ^ stage[stage_idx - 1];",
        "        end",
        f"        data_out <= stage[{spec.stages - 1}];",
        "    end",
    ]

    return "\n".join(
        [
            f"module {spec.design_id} (",
            "    input  wire clk,",
            f"    input  wire [{spec.width - 1}:0] data_in,",
            f"    output reg  [{spec.width - 1}:0] data_out",
            ");",
            "",
            *stage_lines,
            "endmodule",
            "",
        ]
    )
