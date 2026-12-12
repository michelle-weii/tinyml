| batch | workload | linear timing model | + batch-squared term | steps speculating, linear | steps speculating, + squared |
|---|---|---|---|---|---|
| 16 | math | 1.05x (1.01-1.07) | 1.00x (0.96-1.07) | 43% | 41% |
| 16 | code | 1.07x (1.03-1.12) | 1.09x (1.02-1.15) | 37% | 37% |
| 64 | math | 1.11x (1.09-1.13) | 1.12x (1.11-1.15) | 40% | 36% |
| 64 | code | 1.11x (1.10-1.13) | 1.13x (1.11-1.14) | 42% | 38% |
| 128 | math | 0.87x (0.84-0.91) | 0.87x (0.84-0.90) | 14% | 11% |
| 128 | code | 0.88x (0.88-0.88) | 0.89x (0.87-0.91) | 23% | 20% |

Qwen3-1.7B, A100. Only the timing model differs. Like-for-like speedup over vanilla, mean (range) over 3 seeds.
