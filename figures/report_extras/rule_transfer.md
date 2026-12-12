| GPU | workload | rule, own threshold | rule, other GPU's threshold | CoverSpec |
|---|---|---|---|---|
| A6000 | math | 32K: 1.22x (1.10-1.28, 3 seeds) | same | 1.13x (1.07-1.25, 3 seeds) |
| A6000 | code | 32K: 1.35x (1.15-1.45, 3 seeds) | 64K: 1.38x (1.24-1.45, 3 seeds) | 1.33x (1.22-1.38, 3 seeds) |
| A6000 | chat | 16K: 1.00x (0.93-1.11, 3 seeds) | never: 1.00x (1.00-1.00, 3 seeds) | 1.01x (0.95-1.10, 3 seeds) |
| A100 | math | 32K: 1.06x (1.04-1.10, 3 seeds) | same | 1.04x (1.00-1.06, 3 seeds) |
| A100 | code | 64K: 1.12x (1.05-1.16, 3 seeds) | 32K: 1.10x (1.04-1.18, 3 seeds) | 1.05x (1.02-1.10, 3 seeds) |
| A100 | chat | never: 1.00x (1.00-1.00, 3 seeds) | 16K: 0.92x (0.80-1.02, 3 seeds) | 0.89x (0.85-0.92, 3 seeds) |

Batch 16, Qwen3-1.7B. Speedup in decode tokens/s over vanilla at the same seed; mean (range).
