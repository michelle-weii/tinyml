| batch | workload | CoverSpec, linear timing model | CoverSpec, + batch-squared term |
|---|---|---|---|
| 16 | math | 1.04x (1.00-1.06, 3 seeds) | 0.99x (0.95-1.06, 3 seeds) |
| 16 | code | 1.05x (1.02-1.10, 3 seeds) | 1.08x (1.01-1.14, 3 seeds) |
| 64 | math | 1.09x (1.07-1.11, 3 seeds) | 1.10x (1.09-1.13, 3 seeds) |
| 64 | code | 1.09x (1.08-1.11, 3 seeds) | 1.11x (1.09-1.12, 3 seeds) |
| 128 | math | 0.86x (0.83-0.90, 3 seeds) | 0.86x (0.83-0.89, 3 seeds) |
| 128 | code | 0.86x (0.86-0.87, 3 seeds) | 0.88x (0.86-0.90, 3 seeds) |

A100, Qwen3-1.7B, same predictor and settings; only the timing model differs. Speedup over vanilla at the same seed and batch size; mean (range).
