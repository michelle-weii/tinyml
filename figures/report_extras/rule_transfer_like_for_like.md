| GPU | workload | rule, own threshold | rule, other GPU's threshold | CoverSpec |
|---|---|---|---|---|
| A6000 | math | 32K: 1.23x (1.12-1.29) | same | 1.15x (1.08-1.26) |
| A6000 | code | 32K: 1.36x (1.16-1.47) | 64K: 1.39x (1.25-1.46) | 1.34x (1.24-1.40) |
| A6000 | chat | 16K: 1.00x (0.93-1.11) | never: 1.00x (1.00-1.00) | 1.01x (0.95-1.10) |
| A100 | math | 32K: 1.07x (1.05-1.11) | same | 1.05x (1.01-1.07) |
| A100 | code | 64K: 1.13x (1.06-1.17) | 32K: 1.11x (1.06-1.19) | 1.07x (1.02-1.12) |
| A100 | chat | never: 1.00x (1.00-1.00) | 16K: 0.92x (0.80-1.04) | 0.89x (0.84-0.93) |

Qwen3-1.7B, batch 16. Like-for-like speedup over vanilla, mean (range) over 3 seeds.
