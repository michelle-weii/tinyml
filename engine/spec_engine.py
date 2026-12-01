"""CoverSpec's changes to SparseSpec (pinned at engine/SparseSpec, commit 5c9616c).

What is changed, for the system section:

1. Lockstep batches (default `--schedule lockstep`). SparseSpec's unified scheduler staggers
   requests so drafting and verification of different requests share a forward pass. Our log
   format, cost table and simulator need batch-wide cycles, so here every request of a batch
   is admitted at once, finishes prefill in the same forward pass, starts drafting at step 0
   and verifies in the same pass (CPU work synchronous: delayed verification off).
   `--schedule stock` keeps SparseSpec's own scheduling (greedy stagger + async CPU) and only
   measures throughput, to report the cost of lockstep.
2. Fixed batches: no refill when requests finish, no KV offloading to CPU.
3. Logging hook: one row per verified draft position (engine/recorder.py).
4. Coverage export at 2%, 5%, 10% from the verification pass's attention scores, i.e. the
   tensor PillarAttn already ranks (engine/coverage.py).
5. Cycle 0 (default `--cycle0 prefill`): the prompt's last position gives the first ranking,
   coverage and hidden state, so cycle 0 drafts sparsely like every other cycle (stock
   SparseSpec drafts cycle 0 over the full cache; `--cycle0 full` keeps that).
6. Hidden state: final-layer, post-norm state at the last accepted position (the one that
   produced the cycle's last token), saved for every cycle with cycle % 4 == 0.
7. num_min_budget is a setting (default 32 instead of SparseSpec's 128).

Runtime hooks only; the few edits that had to go inside SparseSpec's files are in
engine/patches/sparsespec.patch (per-request prefill chunk, no pinned offload pool,
one-time kernel warning).

CUDA graphs: SparseSpec captures one graph per token count, not per k; its fused kernel
serves drafting and verification. k only sets the score kernel's compiled stride, so each
fixed-configuration run (one k per process) needs nothing extra.
"""
import array
import contextlib
import logging
import math
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

SPARSESPEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SparseSpec")
if SPARSESPEC not in sys.path:
    sys.path.insert(0, SPARSESPEC)

# serve.distribute.tp -> communicator -> custom_all_reduce does `from vllm import _custom_ops`
# at import time. We run tp_ranks=1 and don't install SparseSpec's vLLM fork, so give it a stub
# whose meta_size() raises: SparseSpec then sets custom_ar = False, exactly its CPU/AMD path.
try:
    import vllm._custom_ops  # noqa: F401
except Exception:
    import types

    def _no_custom_ar(*_a, **_k):
        raise RuntimeError("vLLM custom all-reduce is not installed (single-GPU runs only)")

    _vllm = types.ModuleType("vllm")
    _ops = types.ModuleType("vllm._custom_ops")
    # only what custom_all_reduce touches at import; no module __getattr__ (inspect/pydantic
    # walk sys.modules and read __file__ etc., which a catch-all __getattr__ would hijack)
    _ops.meta_size = _no_custom_ar
    _vllm._custom_ops = _ops
    sys.modules.setdefault("vllm", _vllm)
    sys.modules.setdefault("vllm._custom_ops", _ops)

from serve.distribute.tp import setup_tp_worker  # noqa: E402
from serve.model.config import ModelArgs  # noqa: E402
from serve.model.graph_model import CUDAGraphModelWrapper  # noqa: E402
from serve.model.model import KVPool, Transformer  # noqa: E402
from serve.request.kv_cache_ptr.base import FullCachePtr  # noqa: E402
from serve.request.kv_cache_ptr.pillar import PillarCachePtr  # noqa: E402
from serve.request.request import Request  # noqa: E402
from serve.sampling.rejection_sampler import RejectionSampler  # noqa: E402
from serve.scheduler.scheduler import BaseScheduler  # noqa: E402
from serve.scheduler.spec_scheduler import SpecScheduler  # noqa: E402
from serve.utils import dtype_to_bytes, global_logging_config, setup_seed, wandb_logger  # noqa: E402

# SparseSpec's scheduler calls wandb_logger.step() after every forward pass, unguarded: once our
# engine/wandb_log.py has opened a run, that would wandb.log() ~100K times per run and charge the
# time to the next cycle's cycle_time_ms. Keep its in-memory counters (log_data), drop the upload.
wandb_logger.step = lambda *a, **k: None

from engine.coverage import BUDGETS, budget_tokens, coverage, prompt_scores, selection_size, selection_sizes  # noqa: E402
from engine.lockstep import prefill_chunk, prefill_passes  # noqa: E402
from engine.recorder import BatchRecorder, Outcome  # noqa: E402

logger = logging.getLogger("coverspec.engine")
S = Request.ReqExecType


def pow2ceil(x: int) -> int:
    return 1 << max(0, int(math.ceil(math.log2(max(1, x)))))


def gpu_label() -> str:
    p = torch.cuda.get_device_properties(0)
    name = p.name.replace("NVIDIA ", "")
    if "A100" in name:
        return "A100-80GB" if p.total_memory > 60 * 2**30 else "A100-40GB"
    if "A6000" in name:
        return "A6000"
    return name.replace(" ", "-")


# ---------------------------------------------------------------- runtime hooks
class HiddenTap(nn.Module):
    """Wraps the final norm: copies its output (the post-norm hidden state of every token in
    the forward pass) into a persistent buffer. Recorded inside CUDA graphs as one copy."""

    def __init__(self, norm: nn.Module, rows: int, dim: int, device, dtype):
        super().__init__()
        self.norm = norm
        self.buf = torch.zeros(rows, dim, device=device, dtype=dtype)
        self.overflow = False

    def forward(self, x):
        y = self.norm(x)
        n = y.shape[0]
        if n <= self.buf.shape[0]:
            self.buf[:n].copy_(y)
        else:                      # only possible in eager mode (graphs are <= 640 tokens)
            self.overflow = True
        return y


class PromptQCapture:
    """Keeps the post-RoPE queries of chosen token rows, per layer, during one eager forward."""
    rows: Optional[torch.Tensor] = None
    q: Dict[int, torch.Tensor] = {}

    @classmethod
    def install(cls):
        if getattr(PillarCachePtr, "_coverspec_hooked", False):
            return
        original = PillarCachePtr.__dict__["dispatch_attn_fwd"].__func__

        def dispatch_attn_fwd(klass, wrappers, attn_fwd_metadata, kv_pool, **kwargs):
            out = original(klass, wrappers, attn_fwd_metadata, kv_pool, **kwargs)
            if cls.rows is not None:
                cls.q[kwargs["layer_idx"]] = kwargs["q"].index_select(0, cls.rows).clone()
            return out

        # Patch the class itself: graph_model.py compares kv_cache_class == PillarCachePtr,
        # so a subclass would silently change graph capture.
        PillarCachePtr.dispatch_attn_fwd = classmethod(dispatch_attn_fwd)
        PillarCachePtr._coverspec_hooked = True


# ---------------------------------------------------------------- lockstep schedulers
class _Lockstep:
    """Shared by the speculative and the vanilla (k = 0) lockstep schedulers."""

    def begin_batch(self, engine, recorder: BatchRecorder, max_new: int):
        self.eng, self.rec, self.max_new = engine, recorder, max_new
        self._admitted = False
        self._t_last = None
        self._prefill_left = 0
        self.prefill_ms = self.logging_ms = 0.0
        self._final_prefill = False
        self._iter_kind = None
        self._iter_reads = 0
        self._rows = None
        self._log_only = 0.0          # seconds of logging-only work in this pass (live timing)
        self._after_plain = False     # live: the last cycle was a k = 0 step
        self._k0_streak = 0           # live v2: consecutive k = 0 cycles since the last decision

    # all requests of the batch at once, never refilled
    def admit_requests(self, pending_requests: List[Request]) -> None:
        if self._admitted or not pending_requests:
            return
        for r in pending_requests:
            r.attach_kv_pool(self.kv_pool)
            self.add_request(r)
        pending_requests.clear()
        self._admitted = True
        remaining = [r.len_token_ids - r.len_kv_cache for r in self.active_requests]
        self._prefill_left = prefill_passes(remaining, self.eng.prefill_tokens)
        self._t_last = time.perf_counter()

    def _plan_iteration(self):
        statuses = {r.status for r in self.active_requests}
        if len(statuses) != 1:
            raise RuntimeError(f"lockstep broken: statuses {statuses} in one forward pass")
        prefill = [r for r in self.active_requests if r.status == S.NORMAL and not r.prefilled]
        self._final_prefill = False
        if prefill:
            if len(prefill) != len(self.active_requests):
                raise RuntimeError("lockstep broken: prefill and decode in one forward pass")
            left = self._prefill_left
            for r in prefill:
                # equal shares, so every request finishes prefill in the same forward pass
                r.prefill_chunk = prefill_chunk(r.len_token_ids - r.len_kv_cache, left)
            self._prefill_left -= 1
            self._final_prefill = left == 1
            self._iter_kind = "prefill"
        else:
            self._iter_kind = next(iter(statuses))

    def _after_prepare(self, input_metadata):
        self._iter_reads = sum(r.len_loading_kv_cache for r in self.active_requests)
        indptr = input_metadata["token_indptr"]
        self._indptr = indptr
        if self._final_prefill:
            self._rows = [indptr[i + 1] - 1 for i in range(len(self.active_requests))]
            self._on_final_prefill_prepare()

    def _on_final_prefill_prepare(self):
        pass

    def _timed_update(self, update, *args):
        before = self._before_update(*args)
        completed = update(*args)
        t_end = time.perf_counter()
        ms = (t_end - self._t_last) * 1000.0
        self._log_only = 0.0
        completed = completed + self._after_update(before, completed, ms, *args)
        torch.cuda.synchronize()
        now = time.perf_counter()
        if getattr(self.eng, "live", None) is not None:
            # Live runs: the policy's own work (the coverage it reads, hidden-state projection, predictor,
            # re-selection at a new budget) is part of the cost being measured, so it is charged to the
            # next pass. Only logging-only work is excluded.
            self._t_last = t_end + self._log_only
            self.logging_ms += self._log_only * 1000.0
        else:
            self._t_last = now            # fixed runs: all of our logging work is excluded
            self.logging_ms += (now - t_end) * 1000.0
        return completed

    @contextlib.contextmanager
    def _logging_only(self, applies=True):
        """Time a block as logging-only (excluded from live cycle times) when `applies`."""
        t = time.perf_counter()
        yield
        if applies:
            torch.cuda.synchronize()
            self._log_only += time.perf_counter() - t

    def _cap(self, request, emitted):
        """Enforce the max_new_tokens cap (the prefill token counts towards it)."""
        out = request.len_token_ids - request.len_input
        if out >= self.max_new:
            excess = out - self.max_new
            if excess:
                del request.token_ids[len(request.token_ids) - excess:]
            return emitted - excess, True
        return emitted, False

    def _retire_capped(self, request, completed_now):
        if request in self.active_requests:
            self.active_requests.remove(request)
            request.retire()
            completed_now.append(request)

    def _start_requests(self, survivors, coverages, hiddens):
        for i, r in survivors:
            self.rec.start(r.prompt_id, r.len_kv_cache, coverages.get(i, (math.nan,) * 3), hiddens[i])

    def _hidden_row(self, row):
        return self.eng.tap.buf[row].clone()


class LockstepSpecScheduler(_Lockstep, SpecScheduler):
    def add_request(self, request: Request, is_restore: bool = False) -> None:
        assert not is_restore
        self.active_requests.append(request)
        request.cur_spec_idx = 0          # lockstep: everyone drafts from step 0
        request.initial_idx = 0

    def is_request_complete(self, request, check_idx=-1):
        """Stock SpecScheduler scans the last k+1 tokens for EOS but `break`s as soon as the output is
        shorter than the window, so an EOS within a request's first k+1 output tokens is missed;
        the next cycle then finds it and trims tokens emitted in the *previous* cycle (negative
        `emitted`). Same rule, but only the positions that exist are skipped."""
        if request.status in (S.VERIFY, S.STALL):
            if request.len_oracle_ctx is not None and request.len_kv_cache >= request.len_oracle_ctx:
                return True
            n_out = len(request.token_ids) - request.len_input
            for i in range(min(self.spec_stride + 1, n_out), 0, -1):
                if request.token_ids[-i] in self.eos_token_id:
                    request.token_ids = request.token_ids[:-i]      # clear tokens after the EOS
                    return True
            return False
        return super().is_request_complete(request, check_idx)

    def prepare_forward_inputs(self):
        assert not self.async_on, "lockstep runs with synchronous CPU (delayed verification off)"
        self._plan_iteration()
        out = super().prepare_forward_inputs()
        if out[0] is None:
            raise RuntimeError("empty forward pass in lockstep mode")
        self._after_prepare(out[0])
        return out

    def _on_final_prefill_prepare(self):
        if self.eng.need_prompt_scores:
            # eager forward so the query hook runs (graphs would skip Python code)
            self.eng.wrapper.captured_bsz, self._saved_bsz = None, self.eng.wrapper.captured_bsz
            PromptQCapture.rows = torch.tensor(self._rows, device=self.kv_pool.device, dtype=torch.long)
            PromptQCapture.q = {}

    def verify_outputs(self, request, output_token_ids, **kwargs):
        request.cs_out_len = len(output_token_ids)          # A + 1, before any EOS trimming
        if hasattr(request, "cs_b"):                        # live: this request's own budget
            kwargs = dict(kwargs, budget_ratio=request.cs_b)
        return super().verify_outputs(request, output_token_ids, **kwargs)

    def update_requests(self, token_indptr, gen_ids, gen_probs, input_metadata):
        live = getattr(self.eng, "live", None)
        if live is not None and getattr(live, "v2", False) and self._iter_kind == S.NORMAL:
            return self._timed_update(self._plain_update_v2, token_indptr, gen_ids, gen_probs, input_metadata)
        return self._timed_update(super().update_requests, token_indptr, gen_ids, gen_probs, input_metadata)

    def _plain_update_v2(self, *args):
        """Live v2 k = 0 step. After a NORMAL step SparseSpec builds a fresh drafting pointer per request with a
        cold-start selection (`from_kv_cache`), which v1 then throws away to restore the request's own pointer.
        v2 hands SparseSpec the request's own pointer back and skips that pointer's selection update, so the
        result is the same as v1 without the throw-away work (docs/LIVE_OVERHEAD.md, fix (a))."""
        cls = self.spec_cache_class
        had_from = "from_kv_cache" in cls.__dict__
        had_disp = "dispatch_update_selected_indices" in cls.__dict__
        saved_from = cls.__dict__.get("from_kv_cache")
        saved_disp = cls.__dict__.get("dispatch_update_selected_indices")
        orig_disp = cls.dispatch_update_selected_indices

        def keep_pointer(ptr, **_):
            return ptr, {"cs_keep": True}

        def dispatch(**kw):
            metas = [m for m in kw["selected_indices_metadatas"] if not m.get("cs_keep")]
            return orig_disp(**dict(kw, selected_indices_metadatas=metas))

        cls.from_kv_cache = staticmethod(keep_pointer)
        cls.dispatch_update_selected_indices = staticmethod(dispatch)
        try:
            return SpecScheduler.update_requests(self, *args)
        finally:
            for name, had, saved in (("from_kv_cache", had_from, saved_from),
                                     ("dispatch_update_selected_indices", had_disp, saved_disp)):
                if had:
                    setattr(cls, name, saved)
                else:
                    delattr(cls, name)

    def _before_update(self, token_indptr, gen_ids, gen_probs, input_metadata):
        reqs = list(enumerate(self.active_requests))
        if self._iter_kind == S.VERIFY:
            return dict(reqs=reqs, len_before={id(r): r.len_token_ids for _, r in reqs},
                        verify_start=list(input_metadata["verify_kv_indptr"]))
        if self._iter_kind == S.NORMAL:    # live k = 0 step: keep each request's sparse-cache pointer
            return dict(reqs=reqs, stash={id(r): r.kv_cache_ptr for _, r in reqs})
        return dict(reqs=reqs)

    def _after_update(self, before, completed, ms, token_indptr, gen_ids, gen_probs, input_metadata):
        extra = []
        if self._iter_kind == "prefill":
            self.prefill_ms += ms
            if self._final_prefill:
                self._finish_prefill(before["reqs"], completed, extra)
            return extra
        self.rec.add_iteration(ms, self._iter_reads)
        if self._iter_kind == S.DRAFT:
            return extra
        if self._iter_kind == S.NORMAL:
            return self._after_plain_step(before, completed, token_indptr, extra)
        # ---- verification: close the cycle
        k = self.spec_stride
        live = self.eng.live
        done = {id(r) for r in completed}
        outcomes, cov_jobs, members, survivors = {}, [], [], []
        for idx, r in before["reqs"]:
            a = r.cs_out_len - 1
            base = before["len_before"][id(r)] - k          # tokens before this cycle's output
            got = r.len_token_ids - base
            finished = id(r) in done
            emitted = got + 1 if (finished and got < a + 1) else got   # EOS was trimmed: count it
            emitted, capped = self._cap(r, emitted)
            if capped:
                self._retire_capped(r, extra)
                finished = True
            o = Outcome(n_accepted=a, emitted=emitted, is_last=finished)
            b_used = getattr(r, "cs_b", self.eng.b)
            members.append((r, a, b_used, finished))
            if not finished:
                ctx = self.rec.context_len(r.prompt_id)
                ptr = r.kv_cache_ptr
                n_hist, n_sel = selection_sizes(ptr.len_kv_cache, a + 2, self.eng.min_budget)
                assert ptr.len_kv_cache == ctx + a + 1 and n_hist == ctx - 1, (ptr.len_kv_cache, ctx, a)
                self.eng.check_selection(ptr, n_sel, b_used, n_recent=a + 2)
                cov_jobs.append((r.prompt_id, before["verify_start"][idx], n_hist, n_sel))
                if self.rec.next_needs_hidden(r.prompt_id):
                    o.next_hidden = self._hidden_row(token_indptr[idx] + a)
                survivors.append((idx, r, a))
            outcomes[r.prompt_id] = o
        if cov_jobs:
            with self._logging_only(live is None or not live.uses_coverage):
                dump = input_metadata["dump_logits"]       # (layers, kv_heads, MAX_TOTAL_VERIFY_KV_LEN)
                rows = dump.shape[0] * dump.shape[1]
                hists = [dump[:, :, s:s + n].reshape(rows, n) for _, s, n, _ in cov_jobs]
                cov, _ = coverage(hists, [j[3] for j in cov_jobs])
                for (pid, _, _, _), c in zip(cov_jobs, cov.tolist()):
                    outcomes[pid].next_coverage = c
        with self._logging_only():
            self.rec.end_cycle(outcomes)
        if live is not None:
            self._live_next(k, members, survivors, outcomes, input_metadata)
        return extra

    # ---------------------------------------------------------------- live adaptive mode
    def _after_plain_step(self, before, completed, token_indptr, extra):
        """Live k = 0 step: requests decoded one token with full attention (SparseSpec's NORMAL path).
        SparseSpec then turns a NORMAL request into a fresh drafting pointer with a cold-start
        (full-cache) selection; we put the request's previous pointer back instead, so its last
        PillarAttn ranking survives until speculation resumes."""
        live = self.eng.live
        done = {id(r) for r in completed}
        outcomes, members, survivors = {}, [], []
        for idx, r in before["reqs"]:
            emitted, capped = self._cap(r, 1)
            finished = id(r) in done
            if capped:
                self._retire_capped(r, extra)
                finished = True
            if not finished:
                new, old = r.kv_cache_ptr, before["stash"][id(r)]
                if new is not old:
                    old.indices = new.indices
                    new.indices = array.array("i")     # the discarded pointer must not free the pages
                    r.kv_cache_ptr = old
                survivors.append((idx, r, None))
            o = Outcome(n_accepted=None, emitted=emitted, is_last=finished,
                        next_coverage=live.coverage_of(r.prompt_id))
            if not finished and self.rec.next_needs_hidden(r.prompt_id):
                o.next_hidden = self._hidden_row(token_indptr[idx + 1] - 1)
            outcomes[r.prompt_id] = o
            members.append((r, None, 0.0, finished))
        before["stash"].clear()
        with self._logging_only():
            self.rec.end_cycle(outcomes)
        self._live_next(0, members, survivors, outcomes, None)
        return extra

    def _live_next(self, k_done, members, survivors, outcomes, input_metadata):
        """After a cycle: update the policy, choose the next cycle's k and budgets, and apply them."""
        live = self.eng.live
        for r, a, b, finished in members:
            live.observe(r.prompt_id, k_done, b, a)
            if finished:
                live.finish(r.prompt_id)
        if not survivors:
            return
        fresh = [(r, outcomes[r.prompt_id].next_hidden) for _, r, _ in survivors
                 if outcomes[r.prompt_id].next_hidden is not None]
        projected = dict(zip([id(r) for r, _ in fresh], live.project([h for _, h in fresh]))) \
            if live.uses_hidden else {}
        for _, r, _ in survivors:
            pid = r.prompt_id
            cov = outcomes[pid].next_coverage if k_done else None
            live.update(pid, self.rec.context_len(pid), cov, projected.get(id(r)))
        if getattr(live, "v2", False) and k_done == 0:
            self._k0_streak = getattr(self, "_k0_streak", 0) + 1
            if self._k0_streak % 4:                  # v2 fix (c): stay off, re-decide every 4th k = 0 cycle
                self._apply_plan(0, {}, survivors, input_metadata)
                return
        k_next, budgets = live.decide([r.prompt_id for _, r, _ in survivors])
        if k_next:
            self._k0_streak = 0
        self._apply_plan(k_next, budgets, survivors, input_metadata)

    def _apply_plan(self, k_next, budgets, survivors, input_metadata):
        reselect = []
        for idx, r, a in survivors:
            b_new = budgets[r.prompt_id] if k_next else r.cs_b
            if k_next and input_metadata is not None and b_new != r.cs_b:
                reselect.append((idx, r, a, b_new))        # fresh scores: re-rank at the new budget
            elif k_next and self._after_plain:
                self._cap_recent(r.kv_cache_ptr, b_new)    # resuming after k = 0 steps
            r.cs_b = b_new
        if reselect:
            self._reselect(reselect, input_metadata)
        if k_next:
            self.spec_stride = k_next                     # lockstep: the whole batch drafts k_next
        else:
            for _, r, _ in survivors:
                r.status = S.NORMAL                        # next pass: one full-attention token each
        self._after_plain = k_next == 0
        self.rec.set_cycle(k_next, {r.prompt_id: (r.cs_b if k_next else 0.0) for _, r, _ in survivors})

    def _cap_recent(self, ptr, b):
        """After k = 0 steps there are no fresh scores: draft from the last ranking plus the most recent
        tokens, keeping the total within the new budget (the next verification re-ranks properly)."""
        budget = budget_tokens(b, ptr.len_kv_cache, self.eng.min_budget)
        sel = ptr.len_selected_indices_gpu
        keep_recent = max(2, budget - sel)
        if ptr.len_loading_indices - sel > keep_recent:
            ptr.len_loading_indices = min(sel + keep_recent, len(ptr.indices))

    def _reselect(self, items, input_metadata):
        """Redo PillarAttn's top-k for requests whose budget changed, on the scores of the verification
        that just ran. Mirrors PillarCachePtr.dispatch_update_selected_indices, sized to these requests
        only (that function assumes every verifying request is included)."""
        metas = []
        for idx, r, a, b in items:
            m = r.kv_cache_ptr.get_select_metadata(num_accepted_tokens=a + 1, budget_ratio=b,
                                                   num_min_budget=self.eng.min_budget)
            metas.append((idx, m))
        verify_kv_indptr = input_metadata["verify_kv_indptr"]
        all_kv_indptr_cpu = self.spec_cache_args["all_kv_indptr_cpu"]
        dev = self.kv_pool.device
        as_t = lambda xs, dt: torch.tensor(np.asarray(xs, dtype=dt), device=dev)   # noqa: E731
        n = len(metas)
        ks = as_t([m["num_selected_tokens"] for _, m in metas], np.int32)
        _, out_idx = self.kv_pool.wrappers[1].run(
            in_val=input_metadata["dump_logits"], in_idx=self.spec_cache_args["all_kv_indices_gpu"],
            in_val_start_pos=as_t([verify_kv_indptr[i] for i, _ in metas], np.int32),
            in_idx_start_pos=as_t([all_kv_indptr_cpu[i] for i, _ in metas], np.int32),
            in_lens=as_t([m["num_effective_kv_len"] for _, m in metas], np.int32), ks=ks, num_requests=n)
        grid = (PillarCachePtr.NUM_LAYERS * PillarCachePtr.NUM_KV_HEADS, n, 1)
        PillarCachePtr.update_selected_indices_kernel[grid](
            out_idx, ks, as_t([m["ptr"] for _, m in metas], np.int64), PillarCachePtr.MAX_LEN_SELECTED_KV_CACHE)

    def _finish_prefill(self, reqs, completed, extra):
        eng = self.eng
        if eng.need_prompt_scores:
            eng.wrapper.captured_bsz = self._saved_bsz
            PromptQCapture.rows = None
            if eng.tap.overflow:
                raise RuntimeError("hidden-state buffer too small for the prefill pass; lower --prefill_tokens")
        done = {id(r) for r in completed}
        survivors = [(i, r) for i, r in reqs if id(r) not in done]
        for i, r in survivors:
            r.__dict__.pop("prefill_chunk", None)
        hiddens = {i: self._hidden_row(self._rows[i]) for i, _ in survivors}
        coverages, selection = {}, {}
        if eng.need_prompt_scores and survivors:
            layers = sorted(PromptQCapture.q)
            hists, sizes, want, idx_tensors = [], [], [], []
            for i, r in survivors:
                ptr = r.kv_cache_ptr
                ids = torch.tensor(list(ptr.indices), device=self.kv_pool.device, dtype=torch.long)
                keys = [self.kv_pool._physical_mem_gpu[l][ids, 0, 0] for l in layers]
                s = prompt_scores([PromptQCapture.q[l][i] for l in layers], keys, eng.sm_scale)
                n_hist, n_sel = selection_sizes(ptr.len_kv_cache, 1, eng.min_budget)
                hists.append(s[:, :n_hist]); sizes.append(n_sel); idx_tensors.append(ids)
                # live: rank for the largest budget; smaller budgets take a prefix (top-k is sorted)
                b_rank = max(BUDGETS) if eng.live is not None else eng.b
                want.append(selection_size(ptr.len_kv_cache, 1, eng.min_budget, b_rank, n_sel)
                            if eng.cycle0 == "prefill" else 0)
            with self._logging_only(eng.live is None or not eng.live.uses_coverage):
                cov, index = coverage(hists, sizes, want_index=want)
            for (i, r), c, top, ids, w, ns in zip(survivors, cov.tolist(), index, idx_tensors, want, sizes):
                coverages[i] = c
                if eng.cycle0 == "prefill" and eng.live is None:
                    self._set_initial_selection(r.kv_cache_ptr, top, ids, w)
                selection[i] = (top, ids, ns)
            PromptQCapture.q = {}
        for i, r in survivors:
            emitted, capped = self._cap(r, 0)
            if capped:          # max_new_tokens == 1: nothing left to draft
                self._retire_capped(r, extra)
        survivors = [(i, r) for i, r in survivors if r in self.active_requests]
        self._start_requests(survivors, coverages, hiddens)
        if eng.live is not None and survivors:
            self._live_cycle0(survivors, coverages, hiddens, selection)

    def _live_cycle0(self, survivors, coverages, hiddens, selection):
        """Choose cycle 0's configuration from the prompt's coverage and hidden state, then build each
        request's first sparse set at its chosen budget (k = 0 keeps a 10% set for when it resumes)."""
        live = self.eng.live
        projected = live.project([hiddens[i] for i, _ in survivors]) if live.uses_hidden else [None] * len(survivors)
        for (i, r), h in zip(survivors, projected):
            live.start(r.prompt_id, r.len_kv_cache, coverages[i], h)
        k0, budgets = live.decide([r.prompt_id for _, r in survivors])
        for i, r in survivors:
            r.cs_b = budgets[r.prompt_id] if k0 else max(live.budgets)
            top, ids, n_sel = selection[i]
            n = n_sel[BUDGETS.index(r.cs_b)]
            self._set_initial_selection(r.kv_cache_ptr, None if top is None else top[:, :n], ids, n)
        self._after_plain = False
        self._apply_plan(k0, budgets, [(i, r, None) for i, r in survivors], None)

    def _set_initial_selection(self, ptr, top, ids, n):
        """Cycle 0 drafts from the prompt's own ranking instead of the full cache."""
        if n <= 0 or top is None:
            ptr.len_selected_indices_gpu = 0
            ptr.len_loading_indices = ptr.len_kv_cache
            return
        L, H = PillarCachePtr.NUM_LAYERS, PillarCachePtr.NUM_KV_HEADS
        phys = ids[top].to(torch.int32).reshape(L, H, n)
        ptr.selected_indices_buffer_gpu[:, :, :n] = phys
        ptr.len_selected_indices_gpu = n
        ptr.len_loading_indices = n + 1           # + the most recent position, as in later cycles


class LockstepVanillaScheduler(_Lockstep, BaseScheduler):
    """k = 0: plain full-attention decoding, one token per request per step."""

    def prepare_forward_inputs(self):
        assert not self.async_on
        self._plan_iteration()
        out = super().prepare_forward_inputs()
        self._after_prepare(out[0])
        return out

    def update_requests(self, token_indptr, gen_ids, gen_probs, input_metadata):
        return self._timed_update(super().update_requests, token_indptr, gen_ids, gen_probs, input_metadata)

    def _before_update(self, token_indptr, *rest):
        return dict(reqs=list(enumerate(self.active_requests)))

    def _after_update(self, before, completed, ms, token_indptr, *rest):
        extra = []
        if self._iter_kind == "prefill":
            self.prefill_ms += ms
            if self._final_prefill:
                done = {id(r) for r in completed}
                survivors = [(i, r) for i, r in before["reqs"] if id(r) not in done]
                hiddens = {i: self._hidden_row(self._rows[i]) for i, _ in survivors}
                for i, r in survivors:
                    r.__dict__.pop("prefill_chunk", None)
                    if self._cap(r, 0)[1]:
                        self._retire_capped(r, extra)
                survivors = [(i, r) for i, r in survivors if r in self.active_requests]
                self._start_requests(survivors, {}, hiddens)
            return extra
        self.rec.add_iteration(ms, self._iter_reads)
        done = {id(r) for r in completed}
        outcomes = {}
        for idx, r in before["reqs"]:
            emitted, capped = self._cap(r, 1)
            finished = id(r) in done
            if capped:
                self._retire_capped(r, extra)
                finished = True
            o = Outcome(n_accepted=None, emitted=emitted, is_last=finished)
            if not finished and self.rec.next_needs_hidden(r.prompt_id):
                o.next_hidden = self._hidden_row(token_indptr[idx + 1] - 1)
            outcomes[r.prompt_id] = o
        self.rec.end_cycle(outcomes)
        return extra


# ---------------------------------------------------------------- engine
class Engine:
    """Loads the model once; runs batches of prompts at one fixed (k, b)."""

    def __init__(self, model_id: str, k: int, b: float, *, max_batch: int, max_context: int,
                 max_prompt: int, capacity_tokens: int, min_budget: int = 32, temperature: float = 0.65,
                 schedule: str = "lockstep", cycle0: str = "prefill", prefill_tokens: int = 2048,
                 mem_fraction: float = 0.92, cuda_graph: bool = True, dtype=torch.float16, live=None):
        if not logging.getLogger().hasHandlers():
            global_logging_config()
        assert schedule in ("lockstep", "stock") and cycle0 in ("prefill", "full")
        self.live = live
        if live is not None:
            # one build serves every choice: kernels and buffers for the largest k and budget
            assert schedule == "lockstep" and cycle0 == "prefill", "live mode runs lockstep with cycle0=prefill"
            k, b = max(live.draft_lengths), max(BUDGETS)
        self.k, self.b, self.min_budget = int(k), float(b), int(min_budget)
        self.schedule, self.cycle0, self.prefill_tokens = schedule, cycle0, int(prefill_tokens)
        self.need_prompt_scores = self.k > 0 and schedule == "lockstep"
        # fixed runs may also use an EXTRA_BUDGETS value (budget-grid extension); coverage stays at BUDGETS
        self.b_index = BUDGETS.index(round(b, 2)) if self.k and round(b, 2) in BUDGETS else -1
        device = "cuda:0"
        torch.set_default_device(device)
        torch.set_default_dtype(dtype)
        torch.inference_mode().__enter__()      # as SparseSpec's run.py: the whole process is inference

        cfg = ModelArgs.from_name(model_id)
        self.cfg = cfg
        if max_context + self.k + 8 > cfg.max_position_embeddings:
            raise SystemExit(f"context {max_context} exceeds the model's {cfg.max_position_embeddings}")
        kv_token_bytes = cfg.head_dim * cfg.num_kv_heads * cfg.num_layers * dtype_to_bytes(dtype) * 2
        weights = cfg.element_size() * dtype_to_bytes(dtype)
        # graph capture needs 128 * 640 + 1024 free pages; keep a little headroom over the batch
        capacity = max(int(capacity_tokens * 1.02) + 1024, 128 * 640 + 2048)
        total = torch.cuda.get_device_properties(0).total_memory
        need = weights + capacity * kv_token_bytes + 6 * 2**30
        if need > total * mem_fraction:
            raise SystemExit(
                f"batch needs ~{need / 2**30:.1f} GB (weights {weights / 2**30:.1f}, KV {capacity} tokens "
                f"= {capacity * kv_token_bytes / 2**30:.1f}, ~6 GB buffers) but the GPU has "
                f"{total / 2**30:.0f} GB x {mem_fraction}: lower --batch_size (e.g. 8 for Qwen3-8B on 40GB)")

        # buffer sizes: lockstep verifies the whole batch at once, so SparseSpec's defaults
        # (256K verify tokens) are too small at batch 16 x 16K
        budget_max = max(self.min_budget, math.ceil(max(BUDGETS + ((b,) if self.k else ())) * max_context))
        PillarCachePtr.MAX_TOTAL_VERIFY_KV_LEN = pow2ceil(max(256 * 1024, max_batch * (max_context + self.k + 2)))
        PillarCachePtr.MAX_TOTAL_DRAFT_KV_LEN = pow2ceil(max(
            128 * 1024, max_batch * (budget_max + self.k + 4), max_batch * (max_prompt + self.k + 4)))
        if budget_max >= PillarCachePtr.MAX_LEN_SELECTED_KV_CACHE:
            raise SystemExit(f"budget {budget_max} tokens exceeds SparseSpec's selected-KV limit")
        KVPool.CPU_CAPACITY_RATIO = 0.0          # offloading is off: no pinned host pool (patch)
        if self.k + 1 >= RejectionSampler.MAX_SPEC_LEN:
            RejectionSampler.MAX_SPEC_LEN = math.ceil((self.k + 1) / 4) * 4    # as run.py
        if self.k and (self.k + 1) * cfg.num_qo_heads // cfg.num_kv_heads > 64:
            logger.warning("k=%d: (k+1) x GQA group > 64 packed rows; SparseSpec's score kernel truncates "
                           "the dump (affects PillarAttn's ranking and our coverage alike)", self.k)

        setup_seed(330)
        self.model = Transformer.from_pretrained(repo_id=model_id, device=device, dtype=dtype)
        self.model = setup_tp_worker(model=self.model, tp_ranks=1, device=device, dtype=dtype)
        cfg = self.model.config
        self.sm_scale = 1.0 / math.sqrt(cfg.head_dim)
        self.kv_cache_class = PillarCachePtr if self.k else FullCachePtr
        spec_args = dict(spec_stride=max(self.k, 1), budget_ratio=self.b if self.k else 0.05,
                         num_min_budget=self.min_budget, num_sink_tokens=4, max_batch_size=max_batch)
        self.kv_cache_class.initialize_class_metadata(
            dtype=dtype, head_dim=cfg.head_dim, num_qo_heads=cfg.num_qo_heads, num_kv_heads=cfg.num_kv_heads,
            num_layers=cfg.num_layers, capacity=capacity, device=device, max_batch_size=max_batch,
            spec_cache_args=spec_args)
        if self.need_prompt_scores:
            PromptQCapture.install()
        self.kv_pool = KVPool(config=cfg, capacity=capacity, device=device, dtype=dtype,
                              kv_cache_class=self.kv_cache_class, page_size=1, vanilla_backend=False)
        self.model.attach_kv_pool(self.kv_pool)
        tap_rows = max(640, self.prefill_tokens + 2 * max_batch + 64, max_batch * (self.k + 1))
        self.tap = HiddenTap(self.model.norm, tap_rows, cfg.dim, device, dtype)
        self.model.norm = self.tap
        self.wrapper = CUDAGraphModelWrapper(self.model)
        if cuda_graph:
            self.wrapper.eager_cuda_graph_mode(max_batch_size=int(max_batch * 2.5), num_cuda_graphs=14,
                                               max_padded_ratio=1)

        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        tok = self.tokenizer
        eos = [cfg.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")]
        flat = []
        for e in eos:
            flat.extend(e if isinstance(e, (list, tuple)) else [e])
        args = dict(
            model_name=model_id, max_batch_size=max_batch, num_requests=max_batch, admit_policy="oracle",
            tp_ranks=1, kv_cache="pillar" if self.k else "full", eos_token_id=[e for e in flat if e is not None],
            enable_wandb=False, async_cpu=(schedule == "stock"), enable_cuda_graph=cuda_graph,
            chunk_size=self.prefill_tokens, batch_policy="greedy", trace_name="coverspec",
            temperature=temperature, enable_torch_profiler=False, profiler_result_dir=None)
        if self.k:
            args.update(spec_args)
        if schedule == "lockstep":
            cls = LockstepSpecScheduler if self.k else LockstepVanillaScheduler
        else:
            cls = SpecScheduler if self.k else BaseScheduler
        self.scheduler = cls(self.kv_pool, self.wrapper, **args)
        self._selection_checked = False

    # sanity check that our coverage describes exactly the set SparseSpec will draft from
    def check_selection(self, ptr, n_sel, b=None, n_recent=None):
        b = self.b if b is None else b
        if round(b, 2) not in BUDGETS and n_recent is None:
            raise ValueError("check_selection needs n_recent for a budget outside BUDGETS")
        want = selection_size(ptr.len_kv_cache, n_recent or 0, self.min_budget, b, n_sel)
        if ptr.len_selected_indices_gpu != want:
            raise RuntimeError(f"coverage/selection mismatch: SparseSpec selected {ptr.len_selected_indices_gpu} "
                               f"positions, coverage assumes {want}")

    def tokenize(self, prompt: str) -> List[int]:
        return self.tokenizer(prompt, add_special_tokens=False)["input_ids"]

    def run_batch(self, batch_id: int, prompts: List[dict], max_new: int, seed: int) -> dict:
        """Run one fixed batch to completion. Lockstep: returns the recorder with its rows."""
        setup_seed(seed)
        reqs = []
        for p in prompts:
            ids = p["token_ids"]
            # lockstep enforces the cap itself (exactly, in _cap); stock uses SparseSpec's own check
            cap = max_new + self.k + 8 if self.schedule == "lockstep" else max_new
            r = Request(token_ids=ids, desired_output_length=cap)
            r.prompt_id, r.batch_id = p["prompt_id"], batch_id
            reqs.append(r)
        rec = BatchRecorder(batch_id, self.k, self.b)
        sch = self.scheduler
        if self.live is not None:
            self.live.reset()                  # fresh policy state per batch (also after the warm-up)
            rec.k, rec.b = 0, 0.0              # every cycle's k and b come from set_cycle
        if self.schedule == "lockstep":
            sch.begin_batch(self, rec, max_new)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        finished = sch.run(reqs)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        out_tokens = []
        for r in finished:
            ids = [t for t in r.token_ids[r.len_input:] if t != -233]
            out_tokens.append(min(len(ids), max_new))
        summary = dict(batch_id=int(batch_id), requests=len(finished), output_tokens=int(sum(out_tokens)),
                       max_output=int(max(out_tokens) if out_tokens else 0), wall_s=wall,
                       capped=int(sum(t >= max_new for t in out_tokens)))
        if self.schedule == "lockstep":
            cyc_ms = 0.0
            seen = set()
            logged = 0
            for i in range(len(rec.cols["cycle"])):
                key = rec.cols["cycle"][i]
                if key not in seen:
                    seen.add(key)
                    cyc_ms += rec.cols["cycle_time_ms"][i]
                if rec.cols["position"][i] <= 1:      # first row of each (request, cycle)
                    logged += rec.cols["emitted"][i]
            summary.update(cycles=rec.cycles, cycle_ms=cyc_ms, logged_tokens=int(logged),
                           prefill_ms=sch.prefill_ms, logging_ms=sch.logging_ms)
        return dict(summary=summary, recorder=rec)
