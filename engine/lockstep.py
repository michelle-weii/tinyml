"""Pure arithmetic for lockstep prefill (kept separate so the CPU tests can check it).

Every request of a batch must finish prefill in the same forward pass, so each pass gives
each request an equal share of its remaining prompt: chunk = ceil(remaining / passes_left).
With passes <= the shortest prompt, every chunk is >= 1 and all prompts end on the last pass.
"""
import math
from typing import Sequence


def prefill_passes(remaining: Sequence[int], tokens_per_pass: int) -> int:
    return max(1, min(math.ceil(sum(remaining) / tokens_per_pass), min(remaining)))


def prefill_chunk(remaining: int, passes_left: int) -> int:
    return math.ceil(remaining / passes_left)
