# Replay demo

`index.html` replays one batch of a live CoverSpec run step by step, next to plain decoding on the same prompts and GPU:
a race of tokens generated over measured GPU time, the draft length chosen at every step against the batch's context,
and, for the current step, each request's budget, coverage and which drafted tokens were accepted. Everything comes
from the per-step logs; nothing is simulated.

```bash
python analysis/demo_data.py <live CoverSpec run dir> <plain-decoding run dir>   # writes demo/data.js
open demo/index.html                                                                # works offline, no server
```

Both run directories need `positions.parquet` (git-ignored; copy them from the cluster). Example, Qwen3-1.7B math on
the A6000: `results_live/Qwen3-1.7B/math/live_coverspec_k0-4-8_v2/seed0/test` and
`results/Qwen3-1.7B/math/vanilla/seed0/test`. `--batch N` picks a batch (default: the one where k changes most).

Controls: space plays and pauses, arrow keys step (shift for 100 steps), and clicking the timeline jumps there.
If the logs come from the engine's fake test runs, the page shows a "test data" banner.
