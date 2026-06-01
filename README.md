# FPGA Timing and Congestion Prediction

Verilog-first tooling for building FPGA timing/congestion datasets, training graph models, and testing designs through an open-source iCE40 flow.

## What It Does

- Generates parameterized Verilog benchmark designs.
- Runs Yosys and nextpnr-ice40 sweeps.
- Parses timing, utilization, routing pressure, and critical-path data.
- Builds graph datasets for timing and congestion prediction.
- Trains baseline models and PyTorch Geometric GNNs.
- Can pack an iCE40 bitstream and optionally program a board when a valid PCF is supplied.

## Quick Commands

Generate a Verilog corpus:

```bash
fpga-prediction generate-corpus --output-dir artifacts/corpus --target-clock-mhz 100
```

Run the open-source FPGA flow:

```bash
fpga-prediction run-openflow-corpus \
  --corpus-dir artifacts/corpus \
  --output artifacts/runs.jsonl
```

Generate a small LED demo suitable for a real iCE40 board:

```bash
fpga-prediction generate-ice40-demo \
  --output-dir artifacts/demo \
  --design-id pipe_w8_s4 \
  --target-clock-mhz 25
```

Pack a bitstream:

```bash
fpga-prediction run-openflow-corpus \
  --corpus-dir artifacts/demo \
  --output artifacts/demo_runs.jsonl \
  --pcf board.pcf \
  --pack-bitstream
```

Program hardware:

```bash
fpga-prediction run-openflow-corpus \
  --corpus-dir artifacts/demo \
  --output artifacts/demo_runs.jsonl \
  --pcf board.pcf \
  --pack-bitstream \
  --program-device
```

## Dataset Checks

```bash
fpga-prediction audit-dataset \
  --dataset artifacts/expanded_multiseed_runs_with_routing.jsonl \
  --required-routing-labels congestion_score wire_utilization
```

```bash
fpga-prediction audit-samples \
  --samples artifacts/expanded_multiseed_preroute_design_samples_with_routing.jsonl \
  --required-labels wns_ns critical_path_delay_ns congestion_score wire_utilization
```

## Training

```bash
fpga-prediction train-gnn \
  --samples artifacts/expanded_multiseed_preroute_design_samples_with_routing.jsonl \
  --regression-target congestion_score \
  --model-variant summary-only \
  --epochs 20 \
  --model-output artifacts/models/congestion.pt
```

## Notes

- The checked-in code is source only. Generated datasets, graphs, bitstreams, and local environments stay ignored.
- Vivado and Quartus parsers are present, but the local verified hardware path is Yosys + nextpnr-ice40 + icepack.
- Real hardware programming requires a board-specific `.pcf` pin file for `clk` and LEDs.
