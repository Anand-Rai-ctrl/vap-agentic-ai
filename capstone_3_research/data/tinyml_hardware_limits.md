# TinyML & Edge AI Hardware Benchmark Limits
- Peak SRAM activation and weight footprint must stay within sram_kb <= 256 KB for microcontroller deployment.
- Sustained edge inference power budget must remain at power_mw <= 150.0 mW under nominal load.
- INT8 post-training quantization should target real-time inference latency <= 25.0 ms on Cortex-M4 or ESP32-S3 nodes.
- Hard real-time production ceiling requires latency_ms <= 50.0 ms combined with diagnostic f1_score >= 0.85.
- Pareto-frontier selection keeps only non-dominated papers where no competing study achieves both lower latency_ms and higher f1_score.
- Quarantine any paper with missing keys, null metrics, non-numeric values, or NaN entries before computing Pareto rankings.
- Exported BibTeX citations should include only verified, non-quarantined qualifying studies with exact paper_id keys.
