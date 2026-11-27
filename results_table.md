| Variant | Accuracy (%) | Latency (ms) | Size (KB) | Gzip size (KB) |
|---|---|---|---|---|
| baseline | 89.13 | 1.039 | 811.5 | 752.6 |
| pruned | 90.19 | 0.883 | 811.5 | 450.7 |
| distilled | 87.58 | 0.352 | 206.9 | 190.9 |
| dynamic_quant | 89.11 | 2.322 | 221.1 | 164.7 |
| static_quant | 89.15 | 1.773 | 213.5 | 189.3 |
| pruned+quant | 90.22 | 1.155 | 213.5 | 135.8 |
| distilled+quant | 87.37 | 1.103 | 60.8 | 51.0 |
