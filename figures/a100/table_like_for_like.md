| method | math | AIME 2026 | code | chat | average* |
|---|---|---|---|---|---|
| CoverSpec | 1.05x (1.01-1.07) | 1.14x (1.13-1.16) | 1.07x (1.02-1.12) | 0.89x (0.84-0.93) | **1.00x** |
| CoverSpec, no coverage | 1.04x (1.02-1.06) | 1.17x (1.15-1.18) | 1.12x (1.09-1.16) | 0.90x (0.85-0.95) | **1.02x** |
| CoverSpec, k only | 1.05x (1.00-1.08) | 1.08x (1.05-1.13) | 1.04x (1.00-1.08) | 0.89x (0.83-0.92) | **0.99x** |
| CoverSpec, b only | 1.03x (0.99-1.05) | 1.05x (1.04-1.06) | 1.04x (1.01-1.06) | 0.69x (0.62-0.74) | **0.90x** |
| Simple rule | 1.07x (1.05-1.11) | 1.17x (1.16-1.18) | 1.13x (1.06-1.17) | 1.00x (1.00-1.00) | **1.07x** |
| Online α | 0.92x (0.91-0.93) | 1.03x (0.99-1.06) | 1.04x (0.99-1.09) | 0.90x (0.85-0.93) | **0.95x** |
| Best fixed (k, b) on dev | 1.04x (1.02-1.07) | 1.10x (1.06-1.13) | 1.02x (1.00-1.04) | 0.69x (0.66-0.73) | **0.90x** |

Like-for-like: vanilla's time for exactly the tokens each run produced, divided by the run's own time. Mean (range) over 3 seeds.
*Geometric mean of math, code and chat.
