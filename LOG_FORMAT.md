# CoverSpec log format (draft for the 9 am kickoff)

Everyone reads and writes this format: Person 1's engine writes it, Person 3's checker
validates it, Persons 4 and 5 train and simulate from it. `common.py` is the code version.

## Where a run lives
```
results/<model>/<workload>/<policy>/seed<s>/<split>/
    run_meta.json       {"model", "gpu", "workload", "policy", "k", "b", "seed", "split", "batch_size"}
    positions.parquet   one row per drafted position (positions.jsonl also accepted)
    hidden.npz          every 4th cycle: request_id (n), cycle (n), h (n x d)
    DONE                written last, only after a clean finish
```
- `model`: `Qwen3-8B` or `Qwen3-1.7B`. `policy`: `vanilla`, or `fixed_k8_b5` etc. (b in percent).
- `<split>` is the one addition to the plan's layout, so logging (train/dev) and test runs of the
  same config don't overwrite each other.

## One row per drafted position
| column | meaning |
|---|---|
| `request_id` | `prompt_id` from `data/<workload>_<split>.jsonl` |
| `cycle` | 0, 1, 2, … per request |
| `k`, `b` | config this cycle. `k = 0` is a plain full-attention step, with `b = 0` |
| `position` | 1..k for drafted tokens; **0** for a `k = 0` step |
| `accepted` | 1 accepted, 0 rejected; **−1** on `k = 0` rows |
| `cov_2`, `cov_5`, `cov_10` | coverage of each budget, from the verification pass **before** this cycle |
| `context_len` | KV length at the start of the cycle |
| `batch_size` | requests still running in the batch this cycle |
| `tokens_read` | KV tokens read by the **whole batch** this cycle (drafts + verification) |
| `cycle_time_ms` | the **whole batch's** cycle time |
| `batch_id` | from the data file (*addition*) |
| `emitted` | tokens this request emitted this cycle, repeated on its rows (*addition*) |
| `is_last` | true on the request's final cycle: EOS or the 16K cap (*addition*) |

The three additions make the logs checkable and replayable. Without `emitted` and `is_last`,
a request's final cycle (which can be cut short by EOS or the cap) is ambiguous.

## Rules
1. **Only checked positions get rows.** Positions after the first rejection are never verified,
   so they are not written. A cycle with k = 8 that accepts 2 has three rows: `1, 1, 0`.
   If all k are accepted, there are k rows, all 1.
2. `emitted` = accepted count + 1, or 1 for k = 0. It can only be smaller on the `is_last` cycle.
3. `context_len` of the next cycle = this `context_len` + `emitted`.
4. Batch-mates run in lockstep: at a given (`batch_id`, `cycle`) they share `k`, `cycle_time_ms`,
   `tokens_read` and `batch_size`. `b` may differ per request.
5. Coverage is monotone: `cov_2 ≤ cov_5 ≤ cov_10` (nested top-b sets), all in [0, 1].
   Averaged over layers and KV-head groups, per the proposal.
6. Hidden state: the dense hidden state at the start of every cycle with `cycle % 4 == 0`
   (Person 4's script shrinks it to 256 dimensions before syncing).
7. Write `DONE` last. A run without `DONE` is treated as still running.

`watch_logs.py` enforces every rule above and posts a PASS/FAIL table to `processed/STATUS.md`.

## Decide at the kickoff
- Is a request's first cycle (straight after prefill) logged with coverage from the prefill's
  last position? (The proposal says yes.)
- Format: parquet (small, fast) or jsonl (easier to debug)? The scripts accept both.
- Hidden-state dimension before shrinking: 2048 (1.7B) / 4096 (8B), stored as float16.
