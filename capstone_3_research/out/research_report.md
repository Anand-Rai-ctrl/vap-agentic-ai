# Edge ECE Literature Benchmark Synthesis

## Pareto Frontier
The following papers represent the optimal trade-off between latency and F1-score:
- **ECE-2026-204**: Sub-10ms INT8 Depthwise CNN for RISC-V Wearables (6.5ms, F1: 0.88)
- **ECE-2025-101**: Edge Quantized LoRa Anomaly Detector (14.2ms, F1: 0.94)
- **ECE-2026-205**: Pareto-Balanced Sparse TinyTransformer for Smart Grids (18.0ms, F1: 0.95)
- **ECE-2025-103**: Closed-Loop Self-Healing Silicon Verifier (22.8ms, F1: 0.96)
- **ECE-2026-206**: High-Recall Mixed-Precision Edge Radar SegNet (41.0ms, F1: 0.97)

## Production Studies Flagged
Papers with 'status': 'ok' are flagged as production-ready:
- ECE-2025-101, ECE-2025-103, ECE-2026-201, ECE-2026-204, ECE-2026-205, ECE-2026-206, ECE-2026-207, ECE-2026-208, ECE-2026-209.

## Excluded
- ECE-2025-102 (baseline_low_f1), ECE-2026-202 (latency_exceeded), ECE-2026-203 (low_f1).
- Quarantined: ECE-2026-210, ECE-2026-211, ECE-2026-212 (data issues).