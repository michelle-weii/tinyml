| method | math | AIME 2026 | code | chat | average* |
|---|---|---|---|---|---|
| CoverSpec | 1.13x (1.07-1.25) | 1.38x (1.30-1.46) | 1.33x (1.22-1.38) | 1.01x (0.95-1.10) | **1.15x** |
| CoverSpec, no coverage | 1.17x (1.13-1.26) | 1.34x (1.16-1.50) | 1.23x (1.12-1.30) | 0.97x (0.96-0.98) | **1.12x** |
| CoverSpec, k only | 1.23x (1.08-1.38) | 1.36x (1.29-1.48) | 1.25x (1.23-1.27) | 0.96x (0.95-0.97) | **1.14x** |
| Simple rule | 1.22x (1.10-1.28) | 1.39x (1.31-1.53) | 1.35x (1.15-1.45) | 1.00x (0.93-1.11) | **1.18x** |
| Online α | 1.14x (1.06-1.19) | 1.23x (1.14-1.30) | 1.17x (1.07-1.22) | 1.04x (0.92-1.10) | **1.11x** |
| Best fixed (k, b) on dev | 1.14x (1.07-1.18) | 1.32x (1.16-1.48) | 1.26x (1.26-1.26) | 0.88x (0.56-1.23) | **1.08x** |

Qwen3-1.7B on A6000, batch 16, 16K output cap. Mean speedup over vanilla at the same seed (range over 3 seeds).
*Geometric mean of math, code and chat. Vanilla tok/s: math 489, AIME 2026 471, code 433, chat 307.
