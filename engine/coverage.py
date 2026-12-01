"""Attention coverage at the three candidate budgets (pure torch: runs on CPU in the tests).

Definition (the system section should state it this way):

    For a request whose last full-attention pass produced scores s[l, h, j] (the softmax
    attention of the pass's query tokens to cached position j, averaged over the queries
    and over the query heads of KV group h, in layer l), PillarAttn keeps the n_recent most
    recent positions unconditionally and ranks the older "history" positions j < n_hist by
    s. At budget b it reads budget_tokens(b) positions in total, i.e. the top
        n_sel(b) = budget_tokens(b) - n_recent
    history positions of each (layer, KV head). Coverage is the share of the history's
    attention mass those positions hold, averaged over layers and KV heads:

        cov_b = mean_{l,h}  sum_{j in top n_sel(b)} s[l,h,j] / sum_{j < n_hist} s[l,h,j]

    The recent window is excluded because every budget keeps it (it cannot tell budgets
    apart), and because SparseSpec's verify kernel does not dump scores for the pass's own
    query positions. Top sets are nested, so cov_2 <= cov_5 <= cov_10.

Where the scores come from:
    * cycles >= 1: the previous cycle's verification pass (SparseSpec's `dump_logits`,
      the same tensor PillarAttn's top-k reads), with n_recent = A + 2 and
      n_hist = context_len - 1, exactly as PillarCachePtr.get_select_metadata.
    * cycle 0: the prompt's last position during prefill (`prompt_scores`), with
      n_recent = 1 and n_hist = prompt_len - 1.
"""
import math
from typing import List, Optional, Sequence

import torch

BUDGETS = (0.02, 0.05, 0.10)
# Extra fixed budgets for the budget-grid extension (fixed runs only; coverage is still logged at BUDGETS).
# 30% is the largest that fits SparseSpec's selected-KV buffer (6K tokens) at a 16K context.
EXTRA_BUDGETS = (0.01, 0.20, 0.30)


def budget_tokens(b: float, kv_len: int, min_budget: int) -> int:
    """KV positions a draft step reads at budget b (PillarCachePtr.get_select_metadata)."""
    return min(kv_len, max(min_budget, math.ceil(kv_len * b)))


def selection_size(kv_len: int, n_recent: int, min_budget: int, b: float, n_sel=None) -> int:
    """Positions selected at budget b: from n_sel (in BUDGETS order) when b is on the grid, else computed."""
    if n_sel is not None and round(b, 2) in BUDGETS:
        return n_sel[BUDGETS.index(round(b, 2))]
    return selection_sizes(kv_len, n_recent, min_budget, budgets=(b,))[1][0]


def selection_sizes(kv_len: int, n_recent: int, min_budget: int, budgets=BUDGETS):
    """(n_hist, [n_sel per budget]) for a request with kv_len cached tokens."""
    n_hist = max(0, kv_len - n_recent)
    n_sel = [min(n_hist, max(0, budget_tokens(b, kv_len, min_budget) - n_recent)) for b in budgets]
    return n_hist, n_sel


def prompt_scores(q_last: Sequence[torch.Tensor], keys: Sequence[torch.Tensor], scale: float) -> torch.Tensor:
    """Attention of the prompt's last token, per layer and KV head.

    q_last[l]: (num_qo_heads, head_dim), post-RoPE query of the last prompt token in layer l.
    keys[l]:   (prompt_len, num_kv_heads, head_dim), post-RoPE cached keys of the prompt.
    Returns (num_layers * num_kv_heads, prompt_len) float32, rows summing to 1.
    """
    rows = []
    for q, k in zip(q_last, keys):
        hq, d = q.shape
        n, hkv, _ = k.shape
        g = hq // hkv
        logits = torch.einsum("hgd,nhd->hgn", q.float().reshape(hkv, g, d), k.float()) * scale
        rows.append(torch.softmax(logits, dim=-1).mean(dim=1))      # (hkv, n)
    return torch.cat(rows, dim=0)


@torch.no_grad()
def coverage(hists: List[torch.Tensor], n_sel: Sequence[Sequence[int]],
             want_index: Optional[Sequence[int]] = None, chunk_elems: int = 1 << 26):
    """Coverage for R requests.

    hists[r]: (rows, n_hist_r) non-negative scores over request r's history positions
              (rows = layers * KV heads).
    n_sel[r]: positions selected at each budget (nondecreasing, each <= n_hist_r).
    want_index[r]: if given and > 0, also return the top-`want_index[r]` positions of each row
              (used to build cycle 0's sparse set). Ties are broken by torch.topk.
    Returns (cov: float32 tensor (R, len(budgets)) on CPU, index: list of (rows, n) LongTensors or None).
    """
    R = len(hists)
    nb = len(n_sel[0]) if R else 0
    cov = torch.ones(R, nb, device="cpu", dtype=torch.float32)  # explicit: the engine sets CUDA/fp16 defaults
    index: List[Optional[torch.Tensor]] = [None] * R
    order = sorted(range(R), key=lambda r: hists[r].shape[1])
    i = 0
    while i < R:
        # pack requests of similar length together, bounded memory
        j = i + 1
        while j < R and hists[order[j]].shape[1] * hists[order[j]].shape[0] * (j - i + 1) <= chunk_elems:
            j += 1
        group = order[i:j]
        i = j
        n_max = max(hists[r].shape[1] for r in group)
        k_max = max([max(n_sel[r]) for r in group] + [want_index[r] if want_index else 0 for r in group])
        if n_max == 0:
            continue
        k_max = min(k_max, n_max)
        rows = hists[group[0]].shape[0]
        device = hists[group[0]].device
        x = torch.full((len(group), rows, n_max), -1.0, device=device, dtype=torch.float32)
        for gi, r in enumerate(group):
            n = hists[r].shape[1]
            if n:
                x[gi, :, :n] = hists[r].float()
        for r in group:
            if any(m > hists[r].shape[1] for m in n_sel[r]):
                raise ValueError(f"n_sel {list(n_sel[r])} > n_hist {hists[r].shape[1]}")
        total = x.clamp_min(0).sum(-1, keepdim=True)                   # (G, rows, 1)
        m = torch.tensor([list(n_sel[r]) for r in group], device=device)  # (G, nb)
        if k_max > 0:
            top = torch.topk(x, k_max, dim=-1, sorted=True)
            csum = torch.cumsum(top.values.clamp_min(0), dim=-1)       # (G, rows, k_max)
            at = (m - 1).clamp_min(0)[:, None, :].expand(-1, rows, -1)
            sel = torch.gather(csum, 2, at) * (m > 0)[:, None, :]      # (G, rows, nb)
        else:
            sel = torch.zeros(len(group), rows, nb, device=device, dtype=torch.float32)
        ratio = torch.where(total > 0, sel / total.clamp_min(1e-30), torch.ones_like(sel))
        has_hist = torch.tensor([hists[r].shape[1] > 0 for r in group], device=device)[:, None]
        result = torch.where(has_hist, ratio.clamp(0, 1).mean(1), torch.ones(len(group), nb, device=device, dtype=torch.float32))
        cov[torch.tensor(group, device="cpu")] = result.float().cpu()
        if want_index:
            for gi, r in enumerate(group):
                if want_index[r] > 0 and hists[r].shape[1] > 0:
                    index[r] = top.indices[gi, :, :min(want_index[r], hists[r].shape[1])]
    return cov, (index if want_index else None)
