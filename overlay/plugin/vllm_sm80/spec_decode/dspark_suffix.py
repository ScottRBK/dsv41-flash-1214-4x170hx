# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hybrid GPU suffix/n-gram + DSpark speculator overlay (100% lossless).

With ``VLLM_DSPARK_SUFFIX_HYBRID=1``, :class:`SuffixHybridMixin` wraps the
DSpark speculator (``dspark_width.create_dspark_speculator``) so that after
DSpark runs its normal step — keeping DSpark's 128-token SWA context KV
cache (``precompute_and_store_context_kv``) and captured per-K CUDA graphs
100% in sync — a fast, zero-sync GPU suffix matcher checks whether each
request's recent token tail matches an earlier occurrence in its own
prompt/output history (``req_states.all_token_ids[:total_len]``) of length
``>= MIN_N`` (default 4, up to ``MAX_N`` = 16).

When a match is found, its continuation tokens overlay DSpark's draft tokens
up to ``min(tokens_avail, width)`` (keeping DSpark's drafts for any tail
slots beyond ``tokens_avail``). When no match exists, every tile exits after a
single coalesced 1-token filter load (``< 0.02 ms`` overhead, zero host sync).

Mathematical losslessness (exact same target distribution at both T=0 and T>0):

* Greedy drafting (``draft_logits is None``, works at both T=0 and T=1.0):
  both DSpark's greedy drafts and the suffix continuation are deterministic
  functions of already-committed tokens ``all_token_ids[:total_len]``. Under
  greedy verification (T=0) and one-hot standard or block rejection sampling
  (T>0), any deterministic draft sequence yields the exact target distribution.
  When ``VLLM_DSPARK_ADAPTIVE_DEPTH`` (``RowMaskState``) is active, overridden
  positions get high confidence/top-1 features so the row mask keeps the
  verbatim suffix continuation live rather than masking it on stale DSpark
  uncertainty; since the override is deterministic given past tokens, this
  remains 100% lossless.
* Probabilistic drafting (``draft_logits is not None``, T>0 standard or block
  verification): for every overridden position ``(req, k)`` we overwrite
  ``draft_logits[slot, k, :]`` with an exact one-hot logit vector (``0.0`` at
  the suffix token, ``-inf`` elsewhere), so ``RejectionSampler`` sees the exact
  point-mass proposal distribution ``q_k(tok) = 1`` for overridden slots and
  DSpark's exact ``q_k`` for non-overridden slots. When no request matches,
  the logits-overlay kernel exits on its first instruction with zero writes.

Dense residency: ``maybe_upgrade_all_token_ids`` (called from
``GraphMemModelRunner.__init__`` via ``attach_req_states``) upgrades
``req_states.all_token_ids`` from UVA host memory to dense GPU HBM when it
fits within :data:`_MAX_DENSE_TOKEN_IDS_BYTES` (8 MiB at ``max_num_seqs=8,
max_model_len=262144``), so scans run at HBM bandwidth instead of PCIe.
"""

from __future__ import annotations

import inspect
import os
from functools import cache
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm_sm80.spec_decode.dspark_row_mask import get_row_mask_state

logger = init_logger(__name__)

SWITCH = "VLLM_DSPARK_SUFFIX_HYBRID"
_BLOCK_L = 1024
_REDUCE_BLOCK = 256
_ONEHOT_BLOCK_V = 4096
# Cap dense GPU upgrade of req_states.all_token_ids (8 MiB for 8 x 262144).
_MAX_DENSE_TOKEN_IDS_BYTES = 256 << 20
_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


def _suffix_params() -> tuple[int, int, int, int]:
    """Validated ``(min_n, max_n, min_avail, max_window)`` from env vars."""
    min_n = int(envs.VLLM_DSPARK_SUFFIX_MIN_N)
    max_n = int(envs.VLLM_DSPARK_SUFFIX_MAX_N)
    min_avail = int(envs.VLLM_DSPARK_SUFFIX_MIN_AVAIL)
    max_window = int(envs.VLLM_DSPARK_SUFFIX_MAX_WINDOW)
    if min_n < 2:
        raise ValueError(f"VLLM_DSPARK_SUFFIX_MIN_N must be >= 2, got {min_n}")
    if max_n < min_n:
        raise ValueError(
            f"VLLM_DSPARK_SUFFIX_MAX_N ({max_n}) must be >= MIN_N ({min_n})"
        )
    if min_avail < 1:
        raise ValueError(
            f"VLLM_DSPARK_SUFFIX_MIN_AVAIL must be >= 1, got {min_avail}"
        )
    if max_window < 0:
        raise ValueError(
            f"VLLM_DSPARK_SUFFIX_MAX_WINDOW must be >= 0, got {max_window}"
        )
    return min_n, max_n, min_avail, max_window


@triton.jit(do_not_specialize=["L", "min_avail", "max_window"])
def _suffix_scan_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int64  [B]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    L,  # int64 (= max_model_len)
    min_avail,  # int64 (>= 1)
    max_window,  # int64 (0 = full sequence, >0 = last max_window tokens)
    MIN_N: tl.constexpr,
    MAX_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    Lp1 = tl.cast(L, tl.int64) + 1
    scratch_off = b * scratch_stride + blk

    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)
    if req_state_idx < 0:
        tl.store(scratch_ptr + scratch_off, tl.zeros((), tl.int64))
        return

    seq_len = tl.minimum(
        tl.load(total_len_ptr + req_state_idx).to(tl.int64),
        tl.cast(L, tl.int64),
    )
    num_sampled = tl.load(num_sampled_ptr + b)
    min_avail_i64 = tl.cast(min_avail, tl.int64)
    max_e = seq_len - 1 - min_avail_i64

    max_win_i64 = tl.cast(max_window, tl.int64)
    scan_start = tl.where(max_win_i64 > 0, tl.maximum(seq_len - max_win_i64, 0), 0)
    block_start = scan_start + blk * BLOCK_L

    eligible = (
        (num_sampled > 0)
        & (seq_len >= MIN_N + min_avail_i64)
        & (block_start <= max_e)
    )
    if not eligible:
        tl.store(scratch_ptr + scratch_off, tl.zeros((), tl.int64))
        return

    row_ptr = token_ids_ptr + req_state_idx * token_ids_stride
    e = block_start + tl.arange(0, BLOCK_L).to(tl.int64)
    in_range = (e >= (MIN_N - 1)) & (e <= max_e)

    # Single coalesced 1-token filter against the last committed token.
    suf0 = tl.load(row_ptr + (seq_len - 1)).to(tl.int32)
    tok0 = tl.load(row_ptr + e, mask=in_range, other=-1).to(tl.int32)
    match = in_range & (suf0 >= 0) & (tok0 == suf0)
    alive = tl.sum(match.to(tl.int32), axis=0) > 0

    # Verify remaining mandatory MIN_N - 1 trailing tokens; skip on empty tile.
    for d in tl.static_range(1, MIN_N):
        if alive:
            suf_d = tl.load(row_ptr + (seq_len - 1 - d)).to(tl.int32)
            tok_d = tl.load(row_ptr + (e - d), mask=match, other=-1).to(tl.int32)
            match = match & (suf_d >= 0) & (tok_d == suf_d)
            alive = tl.sum(match.to(tl.int32), axis=0) > 0

    best_score = tl.zeros((), tl.int64)
    if alive:
        match_len = tl.where(match, MIN_N, 0).to(tl.int64)
        for d in tl.static_range(MIN_N, MAX_N):
            if alive:
                suf_pos = seq_len - 1 - d
                suf_ok = suf_pos >= 0
                can_d = match & (e >= d) & suf_ok
                suf_d = tl.load(
                    row_ptr + tl.maximum(suf_pos, 0),
                    mask=suf_ok,
                    other=-2,
                ).to(tl.int32)
                tok_d = tl.load(row_ptr + (e - d), mask=can_d, other=-1).to(tl.int32)
                match = can_d & (suf_d >= 0) & (tok_d == suf_d)
                match_len = tl.where(match, d + 1, match_len)
                alive = tl.sum(match.to(tl.int32), axis=0) > 0
        # Pack (match_len, draft_start = e + 1) so max picks longest n, rightmost e.
        cand = tl.where(match_len >= MIN_N, match_len * Lp1 + (e + 1), 0)
        best_score = tl.max(cand, axis=0)

    tl.store(scratch_ptr + scratch_off, best_score)


@triton.jit(
    do_not_specialize=[
        "L",
        "n_blocks",
        "vocab_size",
        "width",
        "max_draft",
    ]
)
def _suffix_finalize_overlay_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int64  [B]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    drafts_ptr,  # *int64  [B, width]  (in/out)
    drafts_stride,
    override_len_ptr,  # *int32  [max_num_reqs]
    conf_out_ptr,  # *fp32   [max_num_reqs, max_draft]
    conf_out_stride,
    stats_out_ptr,  # *fp32   [max_num_reqs, 2, max_draft]
    stats_out_stride,
    L,
    n_blocks,
    vocab_size,
    width,
    max_draft,
    K_PO2: tl.constexpr,
    REDUCE_BLOCK: tl.constexpr,
    HAS_ROW_MASK: tl.constexpr,
    HAS_ROW_STATS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    Lp1 = tl.cast(L, tl.int64) + 1
    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)
    if req_state_idx < 0:
        tl.store(override_len_ptr + b, tl.zeros((), tl.int32))
        return

    score = tl.zeros((), tl.int64)
    rb = tl.arange(0, REDUCE_BLOCK).to(tl.int64)
    nb64 = tl.cast(n_blocks, tl.int64)
    for off in range(0, n_blocks, REDUCE_BLOCK):
        idx = off + rb
        vals = tl.load(
            scratch_ptr + b * scratch_stride + idx,
            mask=idx < nb64,
            other=0,
        )
        score = tl.maximum(score, tl.max(vals, axis=0))

    num_sampled = tl.load(num_sampled_ptr + b)
    has_match = (score > 0) & (num_sampled > 0)
    if not has_match:
        tl.store(override_len_ptr + b, tl.zeros((), tl.int32))
        return

    seq_len = tl.minimum(
        tl.load(total_len_ptr + req_state_idx).to(tl.int64),
        tl.cast(L, tl.int64),
    )
    best_n = score // Lp1
    draft_start = score - best_n * Lp1
    tokens_avail = tl.maximum(seq_len - draft_start, 0)

    k = tl.arange(0, K_PO2).to(tl.int64)
    w64 = tl.cast(width, tl.int64)
    cand_mask = (k < w64) & (k < tokens_avail)
    gather_idx = tl.minimum(draft_start + k, tl.cast(L, tl.int64) - 1)
    row_ptr = token_ids_ptr + req_state_idx * token_ids_stride
    tok = tl.load(row_ptr + gather_idx, mask=cand_mask, other=-1).to(tl.int64)
    tok_ok = cand_mask & (tok >= 0) & (tok < tl.cast(vocab_size, tl.int64))
    # Contiguous valid prefix only: stop at the first out-of-vocab token if any.
    first_bad = tl.min(tl.where(cand_mask & (~tok_ok), k, w64), axis=0)
    ov_len = tl.minimum(tl.minimum(tokens_avail, w64), first_bad)
    ov_mask = k < ov_len

    tl.store(override_len_ptr + b, ov_len.to(tl.int32))
    tl.store(drafts_ptr + b * drafts_stride + k, tok, mask=ov_mask)

    if HAS_ROW_MASK:
        md64 = tl.cast(max_draft, tl.int64)
        stat_mask = ov_mask & (k < md64)
        hi = tl.full([K_PO2], 0.999, dtype=tl.float32)
        tl.store(
            conf_out_ptr + req_state_idx * conf_out_stride + k,
            hi,
            mask=stat_mask,
        )
        if HAS_ROW_STATS:
            dst = stats_out_ptr + req_state_idx * stats_out_stride + k
            tl.store(dst, hi, mask=stat_mask)
            tl.store(
                dst + md64,
                tl.zeros([K_PO2], dtype=tl.float32),
                mask=stat_mask,
            )


@triton.jit(do_not_specialize=["vocab_size"])
def _suffix_onehot_draft_logits_kernel(
    draft_logits_ptr,  # [max_num_reqs, max_width, V]
    stride_r,
    stride_k,
    idx_mapping_ptr,  # [B]
    drafts_ptr,  # [B, width]
    drafts_stride,
    override_len_ptr,  # [max_num_reqs]
    vocab_size,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    ov_len = tl.load(override_len_ptr + b).to(tl.int64)
    if k >= ov_len:
        return
    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)
    if req_state_idx < 0:
        return
    tok = tl.load(drafts_ptr + b * drafts_stride + k).to(tl.int64)
    blk = tl.program_id(2).to(tl.int64)
    offs = blk * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
    mask = offs < tl.cast(vocab_size, tl.int64)
    vals = tl.where(offs == tok, 0.0, float("-inf"))
    dst = draft_logits_ptr + req_state_idx * stride_r + k * stride_k + offs
    tl.store(dst, vals.to(draft_logits_ptr.dtype.element_ty), mask=mask)


def reference_suffix_overlay(
    token_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    total_len: torch.Tensor,
    num_sampled: torch.Tensor,
    drafts: torch.Tensor,
    *,
    vocab_size: int,
    min_n: int = 4,
    max_n: int = 16,
    min_avail: int = 1,
    max_window: int = 0,
    conf_by_slot: torch.Tensor | None = None,
    stats_by_slot: torch.Tensor | None = None,
    draft_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU/torch reference of :func:`apply_suffix_overlay`."""
    num_reqs, width = drafts.shape
    max_model_len = token_ids.shape[1]
    override_len = torch.zeros(num_reqs, dtype=torch.int32, device=drafts.device)
    for b in range(num_reqs):
        slot = int(idx_mapping[b].item())
        if slot < 0 or int(num_sampled[b].item()) <= 0:
            continue
        seq_len = min(int(total_len[slot].item()), max_model_len)
        max_e = seq_len - 1 - min_avail
        if seq_len < min_n + min_avail or max_e < min_n - 1:
            continue
        scan_start = max(seq_len - max_window, 0) if max_window > 0 else 0
        row = token_ids[slot, :seq_len].tolist()
        best_n, best_start = 0, 0
        for e in range(max(scan_start, min_n - 1), max_e + 1):
            m = 0
            limit = min(max_n, e + 1, seq_len)
            while m < limit:
                s_tok = row[seq_len - 1 - m]
                if s_tok < 0 or row[e - m] != s_tok:
                    break
                m += 1
            if m >= min_n and (m > best_n or (m == best_n and e + 1 > best_start)):
                best_n = m
                best_start = e + 1
        if best_n == 0:
            continue
        avail = min(seq_len - best_start, width)
        ov = 0
        for k in range(avail):
            tok = row[best_start + k]
            if 0 <= tok < vocab_size:
                drafts[b, k] = tok
                ov += 1
            else:
                break
        override_len[b] = ov
        if ov > 0 and conf_by_slot is not None:
            k_cap = min(ov, conf_by_slot.shape[1])
            conf_by_slot[slot, :k_cap] = 0.999
            if stats_by_slot is not None:
                stats_by_slot[slot, 0, :k_cap] = 0.999
                stats_by_slot[slot, 1, :k_cap] = 0.0
        if ov > 0 and draft_logits is not None:
            for k in range(ov):
                tok = int(drafts[b, k].item())
                draft_logits[slot, k].fill_(float("-inf"))
                draft_logits[slot, k, tok] = 0.0
    return override_len


def apply_suffix_overlay(
    token_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    total_len: torch.Tensor,
    num_sampled: torch.Tensor,
    drafts: torch.Tensor,
    scratch: torch.Tensor,
    override_len: torch.Tensor,
    *,
    max_seq_len: int,
    max_model_len: int,
    vocab_size: int,
    min_n: int,
    max_n: int,
    min_avail: int = 1,
    max_window: int = 0,
    conf_by_slot: torch.Tensor | None = None,
    stats_by_slot: torch.Tensor | None = None,
    draft_logits: torch.Tensor | None = None,
) -> None:
    """Scan each active request's history and overlay matched suffix drafts."""
    num_reqs, width = drafts.shape
    if num_reqs == 0 or width == 0:
        return
    assert drafts.stride(1) == 1, drafts.stride()
    if not (drafts.is_cuda or _INTERPRET):
        ov = reference_suffix_overlay(
            token_ids,
            idx_mapping,
            total_len,
            num_sampled,
            drafts,
            vocab_size=vocab_size,
            min_n=min_n,
            max_n=max_n,
            min_avail=min_avail,
            max_window=max_window,
            conf_by_slot=conf_by_slot,
            stats_by_slot=stats_by_slot,
            draft_logits=draft_logits,
        )
        override_len[:num_reqs].copy_(ov)
        return

    scan_len = min(max(max_seq_len + width + 1, min_n + min_avail), max_model_len)
    if max_window > 0:
        scan_len = min(scan_len, max_window)
    n_blocks = max(1, min(triton.cdiv(scan_len, _BLOCK_L), scratch.shape[1]))

    _suffix_scan_kernel[(num_reqs, n_blocks)](
        token_ids,
        token_ids.stride(0),
        idx_mapping,
        total_len,
        num_sampled,
        scratch,
        scratch.stride(0),
        max_model_len,
        min_avail,
        max_window,
        MIN_N=min_n,
        MAX_N=max_n,
        BLOCK_L=_BLOCK_L,
        num_warps=4,
        num_stages=2,
    )

    has_row_mask = conf_by_slot is not None
    has_row_stats = has_row_mask and stats_by_slot is not None
    max_draft = conf_by_slot.shape[1] if has_row_mask else width
    k_po2 = max(1, triton.next_power_of_2(width))

    _suffix_finalize_overlay_kernel[(num_reqs,)](
        token_ids,
        token_ids.stride(0),
        idx_mapping,
        total_len,
        num_sampled,
        scratch,
        scratch.stride(0),
        drafts,
        drafts.stride(0),
        override_len,
        conf_by_slot if has_row_mask else None,
        conf_by_slot.stride(0) if has_row_mask else 0,
        stats_by_slot if has_row_stats else None,
        stats_by_slot.stride(0) if has_row_stats else 0,
        max_model_len,
        n_blocks,
        vocab_size,
        width,
        max_draft,
        K_PO2=k_po2,
        REDUCE_BLOCK=_REDUCE_BLOCK,
        HAS_ROW_MASK=has_row_mask,
        HAS_ROW_STATS=has_row_stats,
        num_warps=2,
        num_stages=1,
    )

    if draft_logits is not None:
        dl_vocab = draft_logits.shape[-1]
        v_blocks = triton.cdiv(dl_vocab, _ONEHOT_BLOCK_V)
        _suffix_onehot_draft_logits_kernel[(num_reqs, width, v_blocks)](
            draft_logits,
            draft_logits.stride(0),
            draft_logits.stride(1),
            idx_mapping,
            drafts,
            drafts.stride(0),
            override_len,
            dl_vocab,
            BLOCK_V=_ONEHOT_BLOCK_V,
            num_warps=8,
            num_stages=1,
        )


def maybe_upgrade_all_token_ids(req_states: Any, device: torch.device) -> bool:
    """Move ``req_states.all_token_ids`` from UVA pinned host memory to dense
    GPU memory when it fits under :data:`_MAX_DENSE_TOKEN_IDS_BYTES`.

    Must run at runner initialization before any requests are added.
    """
    tensor = getattr(req_states, "all_token_ids", None)
    if tensor is None or not hasattr(tensor, "_uva_buf"):
        return False
    nbytes = int(req_states.max_num_reqs) * int(req_states.max_model_len) * 4
    if nbytes > _MAX_DENSE_TOKEN_IDS_BYTES:
        logger.warning(
            "%s: keeping req_states.all_token_ids in UVA (%.1f MiB > %.1f MiB cap)",
            SWITCH,
            nbytes / (1 << 20),
            _MAX_DENSE_TOKEN_IDS_BYTES / (1 << 20),
        )
        return False
    from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor

    req_states.all_token_ids = StagedWriteTensor(
        (req_states.max_num_reqs, req_states.max_model_len),
        dtype=torch.int32,
        device=device,
        max_concurrency=tensor.max_concurrency,
        uva_instead_of_gpu=False,
    )
    logger.info(
        "%s: upgraded req_states.all_token_ids to dense GPU memory (%.1f MiB)",
        SWITCH,
        nbytes / (1 << 20),
    )
    return True


class SuffixHybridMixin:
    """Mixed in front of a DSpark speculator class by :func:`suffix_hybrid_class`."""

    _req_states: Any = None
    _suffix_scratch: torch.Tensor | None = None
    _suffix_override_len: torch.Tensor | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._suffix_min_n, self._suffix_max_n, self._suffix_min_avail, self._suffix_max_window = (
            _suffix_params()
        )
        max_scan = (
            min(self.max_model_len, self._suffix_max_window)
            if self._suffix_max_window > 0
            else self.max_model_len
        )
        max_blocks = max(1, triton.cdiv(max_scan, _BLOCK_L))
        self._suffix_scratch = torch.zeros(
            (self.max_num_reqs, max_blocks), dtype=torch.int64, device=self.device
        )
        self._suffix_override_len = torch.zeros(
            (self.max_num_reqs,), dtype=torch.int32, device=self.device
        )
        logger.info_once(
            "DSpark hybrid GPU suffix overlay on (%s=1): min_n=%d, max_n=%d, "
            "min_avail=%d, max_window=%d (%s drafting)",
            SWITCH,
            self._suffix_min_n,
            self._suffix_max_n,
            self._suffix_min_avail,
            self._suffix_max_window,
            "probabilistic" if self.draft_logits is not None else "greedy",
        )

    def attach_req_states(self, req_states: Any) -> None:
        """Bind the runner's ``RequestState`` and promote ``all_token_ids`` to HBM."""
        self._req_states = req_states
        maybe_upgrade_all_token_ids(req_states, self.device)

    def warm_suffix_kernels(self) -> None:
        """Compile the suffix overlay Triton kernels once before graph capture."""
        if self._req_states is None or self._suffix_scratch is None:
            return
        dev = self.device
        idx = torch.zeros(1, dtype=torch.int64, device=dev)
        num_sampled = torch.zeros(1, dtype=torch.int32, device=dev)
        state = get_row_mask_state()
        conf_by_slot = state.conf_by_slot if state is not None else None
        stats_by_slot = (
            state.stats_by_slot
            if state is not None and state.uses_stats
            else None
        )
        widths = getattr(self, "widths", (self.num_speculative_steps,))
        k_po2_seen: set[int] = set()
        for w in widths:
            k_po2 = max(1, triton.next_power_of_2(w))
            if k_po2 in k_po2_seen:
                continue
            k_po2_seen.add(k_po2)
            dummy_drafts = torch.zeros((1, w), dtype=torch.int64, device=dev)
            apply_suffix_overlay(
                self._req_states.all_token_ids.gpu,
                idx,
                self._req_states.total_len.gpu,
                num_sampled,
                dummy_drafts,
                self._suffix_scratch,
                self._suffix_override_len,
                max_seq_len=self._suffix_min_n + self._suffix_min_avail,
                max_model_len=self.max_model_len,
                vocab_size=self.vocab_size,
                min_n=self._suffix_min_n,
                max_n=self._suffix_max_n,
                min_avail=self._suffix_min_avail,
                max_window=self._suffix_max_window,
                conf_by_slot=conf_by_slot,
                stats_by_slot=stats_by_slot,
                draft_logits=self.draft_logits,
            )

    @torch.inference_mode()
    def propose(self, input_batch: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        result = super().propose(input_batch, *args, **kwargs)
        req_states = self._req_states
        if req_states is None or self._suffix_scratch is None or result.numel() == 0:
            return result
        signature = _propose_signature()
        known = {k: v for k, v in kwargs.items() if k in signature.parameters}
        bound = signature.bind_partial(self, input_batch, *args, **known).arguments
        if (
            bound.get("dummy_run", False)
            or bound.get("is_profile", False)
            or bound.get("num_speculative_tokens") == 0
        ):
            return result
        num_sampled = bound.get("num_sampled")
        if num_sampled is None:
            return result

        num_reqs = input_batch.num_reqs
        max_seq_len = int(
            input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
        )
        state = get_row_mask_state()
        conf_by_slot = state.conf_by_slot if state is not None else None
        stats_by_slot = (
            state.stats_by_slot
            if state is not None and state.uses_stats
            else None
        )
        apply_suffix_overlay(
            req_states.all_token_ids.gpu,
            input_batch.idx_mapping,
            req_states.total_len.gpu,
            num_sampled,
            result,
            self._suffix_scratch,
            self._suffix_override_len,
            max_seq_len=max_seq_len,
            max_model_len=self.max_model_len,
            vocab_size=self.vocab_size,
            min_n=self._suffix_min_n,
            max_n=self._suffix_max_n,
            min_avail=self._suffix_min_avail,
            max_window=self._suffix_max_window,
            conf_by_slot=conf_by_slot,
            stats_by_slot=stats_by_slot,
            draft_logits=self.draft_logits,
        )
        return result


@cache
def _propose_signature() -> inspect.Signature:
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    return inspect.signature(DFlashSpeculator.propose)


@cache
def suffix_hybrid_class(base: type) -> type:
    """``base`` with the lossless GPU suffix/n-gram overlay."""
    return type(f"SuffixHybrid{base.__name__}", (SuffixHybridMixin, base), {})
