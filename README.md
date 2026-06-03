# FPGA Timing and Congestion Prediction

Verilog-first tooling for FPGA timing/congestion datasets, graph construction, and ML prediction.

The project can generate Verilog benchmarks, run Yosys/nextpnr-ice40, parse timing/utilization/routing data, build graph datasets, train baselines/GNNs, and pack iCE40 bitstreams.

## Quick Start

```bash
fpga-prediction generate-corpus --output-dir artifacts/corpus --target-clock-mhz 100
fpga-prediction run-openflow-corpus --corpus-dir artifacts/corpus --output artifacts/runs.jsonl
```

Board demo:

```bash
fpga-prediction generate-ice40-demo --output-dir artifacts/demo --design-id pipe_w8_s4 --target-clock-mhz 25
fpga-prediction run-openflow-corpus --corpus-dir artifacts/demo --output artifacts/demo_runs.jsonl --pcf board.pcf --pack-bitstream
```

## Status

Core pipeline works: Verilog generation, open-source FPGA flow, dataset parsing/audits, graph extraction, baselines, and PyTorch Geometric GNNs.

Still a bit left to wrap up: board-specific PCF validation, actual hardware programming, and optional Vivado/Quartus validation.
