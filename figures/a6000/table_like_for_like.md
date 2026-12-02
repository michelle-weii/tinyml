| method | math | AIME 2026 | code | chat | average* |
|---|---|---|---|---|---|
| CoverSpec | 1.15x (1.08-1.26) | 1.41x (1.33-1.49) | 1.34x (1.24-1.40) | 1.01x (0.95-1.10) | **1.16x** |
| CoverSpec, no coverage | 1.19x (1.14-1.29) | 1.36x (1.18-1.52) | 1.25x (1.14-1.32) | 0.97x (0.96-0.97) | **1.13x** |
| CoverSpec, k only | 1.25x (1.10-1.40) | 1.40x (1.32-1.51) | 1.26x (1.25-1.29) | 0.96x (0.95-0.97) | **1.15x** |
| CoverSpec, b only | 1.25x (1.18-1.35) | 1.35x (1.28-1.40) | 1.30x (1.24-1.41) | 0.85x (0.84-0.86) | **1.11x** |
| Simple rule | 1.23x (1.12-1.29) | 1.41x (1.32-1.54) | 1.36x (1.16-1.47) | 1.00x (0.93-1.11) | **1.19x** |
| Online α | 1.17x (1.08-1.21) | 1.26x (1.16-1.33) | 1.19x (1.10-1.25) | 1.04x (0.93-1.10) | **1.13x** |
| Best fixed (k, b) on dev | 1.16x (1.09-1.21) | 1.35x (1.20-1.51) | 1.28x (1.27-1.29) | 0.83x (0.73-0.94) | **1.07x** |

Like-for-like: vanilla's time for exactly the tokens each run produced, divided by the run's own time. Mean (range) over 3 seeds.
*Geometric mean of math, code and chat.
