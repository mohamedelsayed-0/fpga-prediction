from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum


class DesignFamily(StrEnum):
    ADDER_TREE = "adder_tree"
    FIR_FILTER = "fir_filter"
    PIPELINE_CHAIN = "pipeline_chain"
    FSM_CONTROLLER = "fsm_controller"
    MULTIPLIER_CHAIN = "multiplier_chain"
    FIFO_BUFFER = "fifo_buffer"
    MUX_FABRIC = "mux_fabric"
    STREAM_PIPELINE = "stream_pipeline"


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
    if spec.family is DesignFamily.FSM_CONTROLLER:
        return _render_fsm_controller(spec)
    if spec.family is DesignFamily.MULTIPLIER_CHAIN:
        return _render_multiplier_chain(spec)
    if spec.family is DesignFamily.FIFO_BUFFER:
        return _render_fifo_buffer(spec)
    if spec.family is DesignFamily.MUX_FABRIC:
        return _render_mux_fabric(spec)
    if spec.family is DesignFamily.STREAM_PIPELINE:
        return _render_stream_pipeline(spec)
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


def _render_fsm_controller(spec: DesignSpec) -> str:
    if spec.stages < 2:
        raise ValueError("fsm_controller requires at least two states")

    state_width = max(1, (spec.stages - 1).bit_length())
    case_lines = []
    for state in range(spec.stages):
        next_state = (state + 1) % spec.stages
        fallback_state = (state + 2) % spec.stages
        case_lines.extend(
            [
                f"            {state_width}'d{state}: begin",
                f"                if (condition_reg[{state % spec.width}])",
                f"                    next_state = {state_width}'d{next_state};",
                "                else",
                f"                    next_state = {state_width}'d{fallback_state};",
                "            end",
            ]
        )

    return "\n".join(
        [
            f"module {spec.design_id} (",
            "    input  wire clk,",
            f"    input  wire [{spec.width - 1}:0] condition_in,",
            f"    output reg  [{spec.width - 1}:0] data_out",
            ");",
            "",
            f"    reg [{spec.width - 1}:0] condition_reg;",
            f"    reg [{state_width - 1}:0] state;",
            f"    reg [{state_width - 1}:0] next_state;",
            f"    reg [{spec.width - 1}:0] accumulator;",
            "",
            "    always @* begin",
            "        next_state = state;",
            "        case (state)",
            *case_lines,
            "            default: next_state = 0;",
            "        endcase",
            "    end",
            "",
            "    always @(posedge clk) begin",
            "        condition_reg <= condition_in;",
            "        state <= next_state;",
            "        accumulator <= (accumulator << 1) ^ condition_reg ^ state;",
            "        data_out <= accumulator;",
            "    end",
            "endmodule",
            "",
        ]
    )


def _render_multiplier_chain(spec: DesignSpec) -> str:
    if spec.stages < 1:
        raise ValueError("multiplier_chain requires at least one stage")

    product_width = 2 * spec.width
    return "\n".join(
        [
            f"module {spec.design_id} (",
            "    input  wire clk,",
            f"    input  wire [{spec.width - 1}:0] a_in,",
            f"    input  wire [{spec.width - 1}:0] b_in,",
            f"    output reg  [{product_width - 1}:0] data_out",
            ");",
            "",
            f"    reg [{spec.width - 1}:0] a_reg;",
            f"    reg [{spec.width - 1}:0] b_reg;",
            f"    reg [{product_width - 1}:0] stage [0:{spec.stages - 1}];",
            "    integer stage_idx;",
            "",
            "    always @(posedge clk) begin",
            "        a_reg <= a_in;",
            "        b_reg <= b_in;",
            "        stage[0] <= a_reg * b_reg;",
            f"        for (stage_idx = 1; stage_idx < {spec.stages}; stage_idx = stage_idx + 1) begin",
            f"            stage[stage_idx] <= stage[stage_idx - 1] + (a_reg * (stage_idx + {spec.width}'d1));",
            "        end",
            f"        data_out <= stage[{spec.stages - 1}];",
            "    end",
            "endmodule",
            "",
        ]
    )


def _render_fifo_buffer(spec: DesignSpec) -> str:
    depth = spec.stages
    if depth < 2:
        raise ValueError("fifo_buffer requires depth of at least two")

    ptr_width = max(1, (depth - 1).bit_length())
    count_width = max(1, depth.bit_length())
    return "\n".join(
        [
            f"module {spec.design_id} (",
            "    input  wire clk,",
            "    input  wire write_en,",
            "    input  wire read_en,",
            f"    input  wire [{spec.width - 1}:0] data_in,",
            f"    output reg  [{spec.width - 1}:0] data_out,",
            "    output wire full,",
            "    output wire empty",
            ");",
            "",
            f"    reg [{spec.width - 1}:0] mem [0:{depth - 1}];",
            f"    reg [{ptr_width - 1}:0] write_ptr;",
            f"    reg [{ptr_width - 1}:0] read_ptr;",
            f"    reg [{count_width - 1}:0] count;",
            f"    assign full = (count == {count_width}'d{depth});",
            "    assign empty = (count == 0);",
            "",
            "    always @(posedge clk) begin",
            "        if (write_en && !full) begin",
            "            mem[write_ptr] <= data_in;",
            "            write_ptr <= write_ptr + 1'b1;",
            "        end",
            "        if (read_en && !empty) begin",
            "            data_out <= mem[read_ptr];",
            "            read_ptr <= read_ptr + 1'b1;",
            "        end",
            "        case ({write_en && !full, read_en && !empty})",
            "            2'b10: count <= count + 1'b1;",
            "            2'b01: count <= count - 1'b1;",
            "            default: count <= count;",
            "        endcase",
            "    end",
            "endmodule",
            "",
        ]
    )


def _render_mux_fabric(spec: DesignSpec) -> str:
    if spec.stages < 1:
        raise ValueError("mux_fabric requires at least one stage")

    input_count = 2**spec.stages
    return "\n".join(
        [
            f"module {spec.design_id} (",
            "    input  wire clk,",
            f"    input  wire [{input_count * spec.width - 1}:0] data_in,",
            f"    input  wire [{spec.stages - 1}:0] select_in,",
            f"    output reg  [{spec.width - 1}:0] data_out",
            ");",
            "",
            f"    reg [{spec.width - 1}:0] input_stage [0:{input_count - 1}];",
            f"    reg [{spec.stages - 1}:0] select_reg;",
            "    integer input_idx;",
            "",
            "    always @(posedge clk) begin",
            f"        for (input_idx = 0; input_idx < {input_count}; input_idx = input_idx + 1) begin",
            f"            input_stage[input_idx] <= data_in[input_idx*{spec.width} +: {spec.width}];",
            "        end",
            "        select_reg <= select_in;",
            "        data_out <= input_stage[select_reg];",
            "    end",
            "endmodule",
            "",
        ]
    )


def _render_stream_pipeline(spec: DesignSpec) -> str:
    if spec.stages < 1:
        raise ValueError("stream_pipeline requires at least one stage")

    ready_lines = [
        f"    assign ready_stage[{spec.stages - 1}] = out_ready | ~valid_stage[{spec.stages - 1}];",
    ]
    if spec.stages > 1:
        ready_lines.extend(
            [
                "    genvar ready_idx;",
                "    generate",
                f"        for (ready_idx = 0; ready_idx < {spec.stages - 1}; ready_idx = ready_idx + 1) begin : ready_chain",
                "            assign ready_stage[ready_idx] = ~valid_stage[ready_idx] | ready_stage[ready_idx + 1];",
                "        end",
                "    endgenerate",
            ]
        )

    return "\n".join(
        [
            f"module {spec.design_id} (",
            "    input  wire clk,",
            "    input  wire in_valid,",
            "    input  wire out_ready,",
            f"    input  wire [{spec.width - 1}:0] data_in,",
            "    output wire in_ready,",
            "    output wire out_valid,",
            f"    output wire [{spec.width - 1}:0] data_out",
            ");",
            "",
            f"    reg [{spec.width - 1}:0] data_stage [0:{spec.stages - 1}];",
            f"    reg [{spec.stages - 1}:0] valid_stage;",
            f"    wire [{spec.stages - 1}:0] ready_stage;",
            "    integer stage_idx;",
            "",
            *ready_lines,
            "    assign in_ready = ready_stage[0];",
            f"    assign out_valid = valid_stage[{spec.stages - 1}];",
            f"    assign data_out = data_stage[{spec.stages - 1}];",
            "",
            "    always @(posedge clk) begin",
            "        if (ready_stage[0]) begin",
            "            valid_stage[0] <= in_valid;",
            "            data_stage[0] <= data_in;",
            "        end",
            f"        for (stage_idx = 1; stage_idx < {spec.stages}; stage_idx = stage_idx + 1) begin",
            "            if (ready_stage[stage_idx]) begin",
            "                valid_stage[stage_idx] <= valid_stage[stage_idx - 1];",
            "                data_stage[stage_idx] <= data_stage[stage_idx - 1];",
            "            end",
            "        end",
            "    end",
            "endmodule",
            "",
        ]
    )
