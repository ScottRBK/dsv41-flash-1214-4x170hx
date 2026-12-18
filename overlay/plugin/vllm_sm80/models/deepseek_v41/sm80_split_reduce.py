# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified 2026-12 for dsv41-flash-1214-4x170hx (from Morrowmake/vllm-cmp170hx e11b375ab9).
"""DeepSeek-V4.1 prefill all-reduces beside compute, in two row slices
(``VLLM_SM80_PREFILL_REDUCE_OVERLAP``).

A decoder layer sums two TP partials: ``wo_b`` after the attention and the
MoE output (routed experts plus the shared-expert shard) after the FFN. In a
prefill step each is a large TP all-reduce between the compute that makes it
and the compute that needs it, so the step serialises them. Everything from
``wo_a`` to the MoE all-reduce — and the next non-Engram layer's entry mHC
and pre-attention projections (``wq_a/wkv``, compressor, indexer weights,
``q_norm``/``kv_norm``, ``wq_b`` + RoPE, ``index_query``) — depends only on
its own row. With the switch, an eager step of enough rows (default >= 512)
runs in two row slices A = ``[0, cut)`` and B = ``[cut, rows)`` and issues
the four all-reduces on a side stream, in program order:

    Layer L:
      main: attend(all) | wo_b(A) | wo_b(B) | FFN(A)        | FFN(B)        |
      side:               sum_w(A)| sum_w(B)|               | sum_F(A)      | sum_F(B)
    Layer L+1 (non-Engram, cross-layer overlap):
      main:                                                                 | mHC(A) + proj(A) | join(B) | mHC(B) + proj(B) | attend(all) | ...

``wo_b(B)`` runs beside ``sum wo_b(A)``, ``FFN(A)`` beside ``sum wo_b(B)``,
``FFN(B)`` beside ``sum FFN(A)``, and (with cross-layer overlap, on by
default) Layer L+1's slice-A mHC and pre-attention projections run beside
Layer L's ``sum FFN(B)``. At Engram layers, pipeline boundaries, decoder
replay, and the final collapse, any deferred :class:`SplitState` is joined so
they see the unsplit layer's tensors row for row.

Slice sizing and transport:
- Default minimum rows is 512 (``VLLM_SM80_PREFILL_REDUCE_OVERLAP_MIN_ROWS``),
  with :data:`SLICE_ALIGN` = 128 and :data:`MIN_SLICE_ROWS` = 256 (a multiple
  of Marlin's 64-row blocks and well above EXL3's 65-row prefill TC floor).
  Power-of-two steps (512, 1024, 2048, 4096) split at exact halves (256, 512,
  1024, 2048), and mid-size steps (e.g. 768 -> 384+384, 1536 -> 768+768) stay
  balanced rather than 2:1.
- Under ``VLLM_SM80_PREFILL_REDUCE_OVERLAP_TRANSPORT=ce`` (default), when the
  0-SM copy-engine ring (``ce_ring_all_reduce``) is built and accepts both
  slices, slices below the custom all-reduce limit (e.g. 256..819 rows =
  2.6..8.4 MiB) still split and run their side-stream sums over the copy
  engine instead of running synchronously or occupying 36 SMs on the
  high-priority side stream with ``two_shot_z``. Setting ``custom`` lets
  ``two_shot_z`` run on the side stream for A/B testing; setting
  ``large_only`` restores the legacy guard refusing any slice the custom
  all-reduce takes. Host-staged all-reduce slices are always refused.

Eager steps only (never during CUDA graph capture or replay), target decoder
layers (``DeepseekV4Model``), TP > 1.
"""

from collections.abc import Callable, Iterable

import torch

import vllm.envs as envs
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.utils.torch_utils import current_stream
from vllm_sm80 import capture
from vllm_sm80.distributed import ce_ring_all_reduce
from vllm_sm80.models.deepseek_v41 import sm80_attention
from vllm_sm80.models.deepseek_v41.sm80_moe import Sm80DeepseekV41MoE
from vllm_sm80.plugin import register_fork_env_vars

register_fork_env_vars()

logger = init_logger(__name__)

# Multiple of Marlin's 64-row blocks and EXL3 tensor-core M tiles; keeps
# 512/768/1024/1536/2048/4096-row steps split cleanly.
SLICE_ALIGN = 128
# Well above EXL3 prefill TC's 65-row minimum (MOE_PREFILL_MIN_ROWS = 65) and
# 4x Marlin's 64-row block size.
MIN_SLICE_ROWS = 256
MAX_SLICES = 4
_VALID_TRANSPORTS = ("ce", "custom", "large_only")


def _min_split_rows() -> int:
    rows = int(getattr(envs, "VLLM_SM80_PREFILL_REDUCE_OVERLAP_MIN_ROWS", 512))
    return max(2 * MIN_SLICE_ROWS, rows)


def _split_transport() -> str:
    mode = str(
        getattr(envs, "VLLM_SM80_PREFILL_REDUCE_OVERLAP_TRANSPORT", "ce")
    ).strip().lower()
    if mode not in _VALID_TRANSPORTS:
        raise ValueError(
            "VLLM_SM80_PREFILL_REDUCE_OVERLAP_TRANSPORT must be one of "
            f"{_VALID_TRANSPORTS}, got {mode!r}"
        )
    return mode


def cross_layer_overlap() -> bool:
    """Whether the last slice's FFN all-reduce stays in flight across
    consecutive non-Engram decoder layers so the next layer's slice-0 mHC and
    pre-attention work (or full causal slice-0 attention + wo_b when
    ``VLLM_SM80_PREFILL_SLICE_ATTN=1``) overlap it."""
    return bool(
        getattr(envs, "VLLM_SM80_PREFILL_REDUCE_OVERLAP_CROSS_LAYER", True)
    )


def num_slices() -> int:
    """Configured row-slice count (2..4, default 2) from
    ``VLLM_SM80_PREFILL_REDUCE_OVERLAP_SLICES``."""
    n = int(getattr(envs, "VLLM_SM80_PREFILL_REDUCE_OVERLAP_SLICES", 2))
    if n < 2 or n > MAX_SLICES:
        raise ValueError(
            f"VLLM_SM80_PREFILL_REDUCE_OVERLAP_SLICES must be in 2..{MAX_SLICES}, got {n}"
        )
    return n


def slice_attn_enabled() -> bool:
    """Whether causal per-slice prefill attention (``VLLM_SM80_PREFILL_SLICE_ATTN``)
    is enabled alongside ``VLLM_SM80_PREFILL_REDUCE_OVERLAP``."""
    return bool(getattr(envs, "VLLM_SM80_PREFILL_SLICE_ATTN", False))


def splits(layer) -> bool:
    """Whether the decoder layer issues both of its sums itself (TP ``wo_b``
    and the adopted MoE's :meth:`~Sm80DeepseekV41MoE.reduce`), so its eager
    steps may split. The hot pair ``prefill_reduce_overlap``
    (``vllm_sm80.hot_swap``) sets ``_split_reduce`` on these layers."""
    return isinstance(layer.ffn, Sm80DeepseekV41MoE) and layer.attn.reduces_wo_b()


def adopt_split_reduce(layers: Iterable) -> None:
    """Let the target decoder layers that :func:`splits` names split."""
    count = 0
    for layer in layers:
        if splits(layer):
            layer._split_reduce = True
            count += 1
    logger.info_once(
        "DeepSeek-V4.1 sm_80: %d decoder layers run eager steps of at least %d "
        "rows in up to %d row slices (transport=%s, cross_layer=%s, "
        "slice_attn=%s, VLLM_SM80_PREFILL_REDUCE_OVERLAP=1)",
        count,
        _min_split_rows(),
        num_slices(),
        _split_transport(),
        cross_layer_overlap(),
        slice_attn_enabled(),
        scope="global",
    )


def cut_rows(rows: int, *, min_rows: int | None = None) -> int | None:
    """Slice A's rows for a 2-way split: the multiple of :data:`SLICE_ALIGN`
    (128, or 512 when ``min_rows >= 1024``) nearest half of ``rows`` (halves
    round up); None when ``rows`` is below the threshold or either slice would
    be shorter than the minimum slice size."""
    threshold = _min_split_rows() if min_rows is None else max(2 * MIN_SLICE_ROWS, min_rows)
    if rows < threshold:
        return None
    align = 512 if threshold >= 1024 else SLICE_ALIGN
    min_slice = max(MIN_SLICE_ROWS, threshold // 2)
    cut = (rows + align) // (2 * align) * align
    if cut < min_slice or rows - cut < min_slice:
        return None
    return cut


def slice_bounds(
    rows: int,
    *,
    slices: int | None = None,
    min_rows: int | None = None,
) -> tuple[tuple[int, int], ...] | None:
    """Contiguous ``(start, end)`` row ranges covering ``[0, rows)`` for up to
    ``slices`` slices (default :func:`num_slices`).

    For ``slices == 2`` this returns ``((0, cut), (cut, rows))`` matching
    :func:`cut_rows` exactly. For ``slices in (3, 4)``, earlier slices round
    up to :data:`SLICE_ALIGN` so Slice 0 is at least as large as the final
    slice (maximizing cross-layer overlap against the previous layer's final
    FFN all-reduce), automatically stepping down to fewer slices (>= 2) when
    ``rows`` is too short for every slice to hold :data:`MIN_SLICE_ROWS`.
    """
    target = num_slices() if slices is None else slices
    if target < 2 or target > MAX_SLICES:
        raise ValueError(f"slices must be in 2..{MAX_SLICES}, got {target}")
    threshold = _min_split_rows() if min_rows is None else max(2 * MIN_SLICE_ROWS, min_rows)
    if rows < threshold:
        return None
    for k in range(target, 1, -1):
        if k == 2:
            cut = cut_rows(rows, min_rows=min_rows)
            return None if cut is None else ((0, cut), (cut, rows))
        if rows < k * MIN_SLICE_ROWS:
            continue
        rem = rows
        pos = 0
        cuts: list[tuple[int, int]] = []
        ok = True
        for j in range(k - 1):
            rem_slices = k - j
            sz = (
                (rem + rem_slices * SLICE_ALIGN - 1) // (rem_slices * SLICE_ALIGN)
            ) * SLICE_ALIGN
            max_sz = ((rem - (rem_slices - 1) * MIN_SLICE_ROWS) // SLICE_ALIGN) * SLICE_ALIGN
            sz = min(sz, max_sz)
            if sz < MIN_SLICE_ROWS:
                ok = False
                break
            cuts.append((pos, pos + sz))
            pos += sz
            rem -= sz
        if ok and rem >= MIN_SLICE_ROWS:
            cuts.append((pos, rows))
            return tuple(cuts)
    return None


def _host_takes(t: torch.Tensor) -> bool:
    comm = sm80_attention.get_tp_group().device_communicator
    host = getattr(comm, "hostshm_comm", None)
    return host is not None and bool(host.should_host_ar(t))


def _whole_path_takes(t: torch.Tensor) -> bool:
    """Whether the host-staged or the custom all-reduce takes ``t``."""
    if _host_takes(t):
        return True
    return sm80_attention.custom_all_reduce_takes(t)


def _ce_ring_takes_all(parts: Iterable[torch.Tensor]) -> bool:
    ring = ce_ring_all_reduce.ce_ring()
    return ring is not None and all(ring.takes(p) for p in parts)


def _ce_ring_takes_both(a: torch.Tensor, b: torch.Tensor) -> bool:
    return _ce_ring_takes_all((a, b))


def _workspace_locked() -> bool:
    """Whether the worker's scratch workspace is locked: true only after the
    profile and warm-up runs. Those runs must call every layer whole, so the
    workspace (sized by the largest call they make, then locked) holds the
    largest MoE call any later step makes, split or not: a step's slices are
    never larger than the whole calls the profile run made."""
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    return is_workspace_manager_initialized() and current_workspace_manager().is_locked()


def _bounds_accepted(x: torch.Tensor, bounds: tuple[tuple[int, int], ...]) -> bool:
    parts = tuple(x[a:b] for a, b in bounds)
    # Host-staged all-reduce never runs on the side stream.
    if any(_host_takes(p) for p in parts):
        return False
    transport = _split_transport()
    if transport == "ce":
        if _ce_ring_takes_all(parts):
            return True
        if any(sm80_attention.custom_all_reduce_takes(p) for p in parts):
            return False
        return True
    if transport == "custom":
        return True
    # transport == "large_only": legacy behaviour.
    return not any(sm80_attention.custom_all_reduce_takes(p) for p in parts)


def _split_eligible(x: torch.Tensor, mega_gate_metadata) -> bool:
    if not x.is_cuda or mega_gate_metadata is not None or capture.active:
        return False
    if not _workspace_locked():
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if (
        not is_forward_context_available()
        or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
    ):
        return False
    return True


def split_point(x: torch.Tensor, mega_gate_metadata) -> int | None:
    """Where an adopted layer splits this call's rows for a 2-way split (``x``:
    the attention input), or None to run the call whole. Every rank decides the
    same: the inputs are the step's row count and the TP group's settings."""
    if not _split_eligible(x, mega_gate_metadata):
        return None
    cut = cut_rows(x.shape[0])
    if cut is None:
        return None
    return cut if _bounds_accepted(x, ((0, cut), (cut, x.shape[0]))) else None


def split_bounds(
    x: torch.Tensor, mega_gate_metadata
) -> tuple[tuple[int, int], ...] | None:
    """Row slice bounds ``((a0, b0), ...)`` for this step, or None to run
    whole. Delegates to :func:`split_point` when ``num_slices() == 2`` so tests
    patching ``split_point`` remain authoritative."""
    n = num_slices()
    if n == 2:
        cut = split_point(x, mega_gate_metadata)
        return None if cut is None else ((0, cut), (cut, x.shape[0]))
    if not _split_eligible(x, mega_gate_metadata):
        return None
    for k in range(n, 1, -1):
        bounds = slice_bounds(x.shape[0], slices=k)
        if bounds is not None and _bounds_accepted(x, bounds):
            return bounds
    return None


def _normalize_bounds(
    cut_or_bounds: int | tuple[tuple[int, int], ...], rows: int
) -> tuple[tuple[int, int], ...]:
    if isinstance(cut_or_bounds, int):
        return ((0, cut_or_bounds), (cut_or_bounds, rows))
    return tuple(cut_or_bounds)


class _Pending:
    """A side-stream result; :meth:`wait` hands it to the current stream."""

    __slots__ = ("out", "done")

    def __init__(self, out: torch.Tensor, done: torch.cuda.Event | None):
        self.out = out
        self.done = done

    def wait(self) -> torch.Tensor:
        if self.done is not None:
            stream = current_stream()
            stream.wait_event(self.done)
            # Allocated on the side stream, last read on this one.
            self.out.record_stream(stream)
        return self.out


class SplitState:
    """Deferred end-of-layer state of a split decoder layer across N slices
    (``N >= 2``): slices ``0..N-2`` already finished or finishing their FFN
    all-reduce while later FFN slices ran, and slice ``N-1``'s FFN all-reduce
    is still in flight on the side stream, plus each slice's mHC tuple
    ``(residual, post_mix, res_mix, ffn_pre)``."""

    __slots__ = ("bounds", "rows", "moes", "mhcs")

    def __init__(
        self,
        cut: int,
        rows: int,
        moe_a: _Pending,
        moe_b: _Pending,
        mhc_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        mhc_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ):
        self.bounds: tuple[tuple[int, int], ...] = ((0, cut), (cut, rows))
        self.rows = rows
        self.moes: tuple[_Pending, ...] = (moe_a, moe_b)
        self.mhcs: tuple[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...
        ] = (mhc_a, mhc_b)

    @classmethod
    def from_slices(
        cls,
        bounds: tuple[tuple[int, int], ...],
        rows: int,
        moes: Iterable[_Pending],
        mhcs: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> "SplitState":
        state = cls.__new__(cls)
        state.bounds = tuple(bounds)
        state.rows = rows
        state.moes = tuple(moes)
        state.mhcs = tuple(mhcs)
        assert len(state.bounds) == len(state.moes) == len(state.mhcs) >= 2
        return state

    @property
    def cut(self) -> int:
        return self.bounds[0][1]

    @property
    def moe_a(self) -> _Pending:
        return self.moes[0]

    @property
    def moe_b(self) -> _Pending:
        return self.moes[-1]

    @property
    def mhc_a(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.mhcs[0]

    @property
    def mhc_b(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.mhcs[-1]

    def join(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Wait for all FFN sums and reassemble whole layer outputs."""
        out = torch.cat([m.wait() for m in self.moes])
        residual, post_mix, res_mix, ffn_pre = (
            torch.cat(parts) for parts in zip(*self.mhcs)
        )
        return out, residual, post_mix, res_mix, ffn_pre


class SideStream:
    """The device's stream for the split layers' all-reduces: one at a time,
    in program order, so every rank issues the same collectives in the same
    order on one stream. High priority: a ready all-reduce's blocks are
    dispatched ahead of the compute blocks still queued, so a sum starts when
    its input is ready rather than after the running grid drains."""

    def __init__(self, device: torch.device):
        self.stream = torch.cuda.Stream(device=device, priority=-1)

    def issue(
        self, fn: Callable[[torch.Tensor], torch.Tensor], t: torch.Tensor
    ) -> _Pending:
        """``fn(t)`` on the side stream, after the current stream's work so far."""
        self.stream.wait_stream(current_stream())
        with torch.cuda.stream(self.stream):
            out = fn(t)
            done = torch.cuda.Event()
            done.record(self.stream)
        # Allocated on the current stream, last read on the side stream.
        t.record_stream(self.stream)
        return _Pending(out, done)


class _Inline:
    """CPU stand-in for :class:`SideStream` (tests): ``fn(t)`` at once."""

    @staticmethod
    def issue(fn: Callable[[torch.Tensor], torch.Tensor], t: torch.Tensor) -> _Pending:
        return _Pending(fn(t), None)


_SIDE: dict[torch.device, SideStream] = {}


def side_stream(device: torch.device) -> SideStream | _Inline:
    if device.type != "cuda":
        return _Inline()
    side = _SIDE.get(device)
    if side is None:
        side = _SIDE[device] = SideStream(device)
    return side


def _reduce_wo_b_fn(attn) -> Callable[[torch.Tensor], torch.Tensor]:
    """Side-stream ``wo_b`` reducer: uses the 0-SM copy-engine ring when
    ``transport == 'ce'`` and the ring is built and accepts the slice,
    preserving round-once vs FP32 semantics; otherwise ``attn.reduce_wo_b``."""
    if _split_transport() != "ce":
        return attn.reduce_wo_b
    ring = ce_ring_all_reduce.ce_ring()
    if ring is None:
        return attn.reduce_wo_b
    round_once = bool(getattr(attn, "_wo_b_round_once", False))

    def reduce_wo_b_ce(partial: torch.Tensor) -> torch.Tensor:
        if round_once:
            if ring.takes(partial):
                return ring.round_once(partial)
        else:
            f32 = partial.float()
            if ring.takes(f32):
                return ring.all_reduce(f32).to(partial.dtype)
        return attn.reduce_wo_b(partial)

    return reduce_wo_b_ce


def _reduce_ffn_fn(ffn) -> Callable[[torch.Tensor], torch.Tensor]:
    """Side-stream FFN reducer: uses the 0-SM copy-engine ring when
    ``transport == 'ce'`` and the ring is built and accepts the slice,
    preserving round-once vs ring semantics; otherwise ``ffn.reduce``."""
    if _split_transport() != "ce":
        return ffn.reduce
    ring = ce_ring_all_reduce.ce_ring()
    if ring is None:
        return ffn.reduce
    round_once = bool(getattr(ffn, "_round_once", False))

    def reduce_ffn_ce(out: torch.Tensor) -> torch.Tensor:
        if ring.takes(out):
            return ring.round_once(out) if round_once else ring.all_reduce(out)
        return ffn.reduce(out)

    return reduce_ffn_ce


def _ffn_slices(
    layer,
    bounds: tuple[tuple[int, int], ...],
    rows: int,
    wo_b: list[_Pending],
    res_slices: tuple[torch.Tensor, ...],
    post_slices: tuple[torch.Tensor, ...],
    comb_slices: tuple[torch.Tensor, ...],
    attn_pre_slices: tuple[torch.Tensor, ...],
    input_ids: torch.Tensor | None,
    side: SideStream | _Inline,
) -> SplitState:
    ffn, ops = layer.ffn, layer._mhc_ops
    reduce_ffn = _reduce_ffn_fn(ffn)
    mixes = layer._mixes(False)
    moe: list[_Pending] = []
    mhc: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i, ((a, b), attn_sum) in enumerate(zip(bounds, wo_b)):
        res_h, post_h, comb_h, x_h, pre_h, _ = ops.mhc_fused_post_pre_delayed(
            attn_sum.wait(),
            res_slices[i],
            post_slices[i],
            comb_slices[i],
            *mixes,
            pre_mix=attn_pre_slices[i],
            norm_weight=layer.ffn_norm.weight,
            norm_eps=layer.ffn_norm.variance_epsilon,
        )
        ids = None if input_ids is None else input_ids[a:b]
        moe.append(side.issue(reduce_ffn, ffn.forward_partial(x_h, ids)))
        mhc.append((res_h, post_h, comb_h, pre_h))
    return SplitState.from_slices(bounds, rows, moe, mhc)


def post_attention_slices(
    layer,
    attn_out: torch.Tensor,
    cut_or_bounds: int | tuple[tuple[int, int], ...],
    res_slices: tuple[torch.Tensor, ...],
    post_slices: tuple[torch.Tensor, ...],
    comb_slices: tuple[torch.Tensor, ...],
    attn_pre_slices: tuple[torch.Tensor, ...],
    input_ids: torch.Tensor | None,
) -> SplitState:
    """Run ``wo_b``, FFN mHC post + pre, MoE, and both TP all-reduces across
    ``bounds`` on ``attn_out`` and already-sliced mHC tensors. Returns
    :class:`SplitState` with the final slice's FFN all-reduce still in flight
    on the side stream."""
    attn = layer.attn
    rows = attn_out.shape[0]
    bounds = _normalize_bounds(cut_or_bounds, rows)
    side = side_stream(attn_out.device)
    reduce_wo_b = _reduce_wo_b_fn(attn)
    # Issue all wo_b partials before awaiting slice 0's sum so slices 1..N-1
    # overlap slice 0's all-reduce on the side stream.
    wo_b = [
        side.issue(reduce_wo_b, attn.wo_b_partial(attn_out[a:b]))
        for a, b in bounds
    ]
    return _ffn_slices(
        layer,
        bounds,
        rows,
        wo_b,
        res_slices,
        post_slices,
        comb_slices,
        attn_pre_slices,
        input_ids,
        side,
    )


def post_attention(
    layer,
    positions: torch.Tensor,
    x: torch.Tensor,
    cut_or_bounds: int | tuple[tuple[int, int], ...],
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    attn_pre: torch.Tensor,
    input_ids: torch.Tensor | None,
    *,
    defer: bool = False,
):
    """``layer``'s attention on ``x`` (its normalised attention input), then
    ``wo_b``, the FFN's mHC post + pre, the MoE and both all-reduces across
    ``cut_or_bounds``.

    When ``VLLM_SM80_PREFILL_SLICE_ATTN=1`` and ``layer.attn.can_slice_attend``
    holds, each slice runs ``project_slice -> attend_slice -> wo_b_partial``
    and immediately issues its ``wo_b`` all-reduce so slices ``1..N-1``'s full
    attention + ``wo_b`` overlap slice 0's ``wo_b`` all-reduce (hiding the
    attention->FFN bubble even on entry and Engram layers).
    """
    attn = layer.attn
    rows = x.shape[0]
    bounds = _normalize_bounds(cut_or_bounds, rows)
    res_slices = tuple(residual[a:b] for a, b in bounds)
    post_slices = tuple(post_mix[a:b] for a, b in bounds)
    comb_slices = tuple(res_mix[a:b] for a, b in bounds)
    attn_pre_slices = tuple(attn_pre[a:b] for a, b in bounds)
    use_slice_attn = (
        slice_attn_enabled()
        and hasattr(attn, "can_slice_attend")
        and hasattr(attn, "prepare_slice_context")
        and hasattr(attn, "attend_slice")
        and attn.can_slice_attend(rows)
        and positions.shape[0] >= rows
    )
    if use_slice_attn:
        side = side_stream(x.device)
        reduce_wo_b = _reduce_wo_b_fn(attn)
        ctx = attn.prepare_slice_context(positions, rows, x.device)
        prev_ks: torch.Tensor | None = None
        wo_b: list[_Pending] = []
        for a, b in bounds:
            proj_s = attn.project_slice(x[a:b], positions[a:b])
            attn_out_s, prev_ks = attn.attend_slice(ctx, proj_s, a, b, prev_ks)
            wo_b.append(side.issue(reduce_wo_b, attn.wo_b_partial(attn_out_s)))
        state = _ffn_slices(
            layer,
            bounds,
            rows,
            wo_b,
            res_slices,
            post_slices,
            comb_slices,
            attn_pre_slices,
            input_ids,
            side,
        )
        return state if defer else state.join()

    attn_out = attn.attend(positions, x)
    state = post_attention_slices(
        layer,
        attn_out,
        bounds,
        res_slices,
        post_slices,
        comb_slices,
        attn_pre_slices,
        input_ids,
    )
    return state if defer else state.join()


def step_from_split(
    layer,
    pending: SplitState,
    positions: torch.Tensor,
    input_ids: torch.Tensor | None,
    *,
    capture_previous_aux: bool = False,
    mega_gate_metadata=None,
    defer_next: bool = False,
):
    """Execute a non-Engram decoder ``layer`` consuming the previous layer's
    :class:`SplitState`:

    - With ``VLLM_SM80_PREFILL_SLICE_ATTN=1`` (causal per-slice attention):
      slices ``0..N-2`` run their FULL attention-entry mHC, projections, KV
      cache writes, indexer, sparse attention, output QDQ, ``wo_a``, ``wo_b``,
      and issue their ``wo_b`` all-reduces on ``side`` **before** waiting for
      the previous layer's final slice FFN all-reduce; slice ``N-1`` then runs
      its full attention + ``wo_b`` while slice 0's ``wo_b`` all-reduce runs on
      ``side``. Eliminates both idle bubbles AND all 5 ``torch.cat`` copies.
    - Without ``VLLM_SM80_PREFILL_SLICE_ATTN``: slices ``0..N-2`` run mHC +
      pre-attention projections while the previous layer's final slice FFN
      all-reduce finishes, then slice ``N-1`` joins and attention runs whole
      via :meth:`attend_from_slices`.
    """
    attn, ops = layer.attn, layer._mhc_ops
    bounds, rows = pending.bounds, pending.rows
    attn_mixes = layer._mixes(True)
    attn_norm = {
        "norm_weight": layer.attn_norm.weight,
        "norm_eps": layer.attn_norm.variance_epsilon,
    }

    use_slice_attn = (
        slice_attn_enabled()
        and layer._split_reduce
        and hasattr(attn, "can_slice_attend")
        and hasattr(attn, "prepare_slice_context")
        and hasattr(attn, "attend_slice")
        and attn.can_slice_attend(rows)
        and positions.shape[0] >= rows
    )

    if use_slice_attn:
        dev = pending.mhcs[0][0].device
        side = side_stream(dev)
        reduce_wo_b = _reduce_wo_b_fn(attn)
        ctx = attn.prepare_slice_context(positions, rows, dev)
        prev_ks: torch.Tensor | None = None
        wo_b: list[_Pending] = []
        res_list: list[torch.Tensor] = []
        post_list: list[torch.Tensor] = []
        comb_list: list[torch.Tensor] = []
        pre_list: list[torch.Tensor] = []
        aux_list: list[torch.Tensor] = []
        for (a, b), moe_p, (res_i, post_i, comb_i, pre_i) in zip(
            bounds, pending.moes, pending.mhcs
        ):
            x_in = moe_p.wait()
            res_i, post_i, comb_i, attn_x_i, attn_pre_i, aux_i = (
                ops.mhc_fused_post_pre_delayed(
                    x_in,
                    res_i,
                    post_i,
                    comb_i,
                    *attn_mixes,
                    pre_mix=pre_i,
                    capture_aux=capture_previous_aux,
                    **attn_norm,
                )
            )
            proj_i = attn.project_slice(attn_x_i, positions[a:b])
            attn_out_i, prev_ks = attn.attend_slice(ctx, proj_i, a, b, prev_ks)
            wo_b.append(side.issue(reduce_wo_b, attn.wo_b_partial(attn_out_i)))
            res_list.append(res_i)
            post_list.append(post_i)
            comb_list.append(comb_i)
            pre_list.append(attn_pre_i)
            if capture_previous_aux:
                aux_list.append(aux_i)
        previous_aux = torch.cat(aux_list) if capture_previous_aux else None
        state = _ffn_slices(
            layer,
            bounds,
            rows,
            wo_b,
            tuple(res_list),
            tuple(post_list),
            tuple(comb_list),
            tuple(pre_list),
            input_ids,
            side,
        )
        if defer_next:
            return state, previous_aux
        x, residual, post_mix, res_mix, ffn_pre = state.join()
        return x, residual, post_mix, res_mix, ffn_pre, previous_aux

    # --- Whole-attention fallback (SLICE_ATTN=0 or unsupported layer) ---
    use_proj_slice = (
        hasattr(attn, "can_project_slice")
        and hasattr(attn, "project_slice")
        and hasattr(attn, "attend_from_slices")
        and attn.can_project_slice(rows)
        and positions.shape[0] >= rows
    )
    res_list = []
    post_list = []
    comb_list = []
    pre_list = []
    attn_x_list: list[torch.Tensor] = []
    proj_list = []
    aux_list = []
    for (a, b), moe_p, (res_i, post_i, comb_i, pre_i) in zip(
        bounds, pending.moes, pending.mhcs
    ):
        x_in = moe_p.wait()
        res_i, post_i, comb_i, attn_x_i, attn_pre_i, aux_i = (
            ops.mhc_fused_post_pre_delayed(
                x_in,
                res_i,
                post_i,
                comb_i,
                *attn_mixes,
                pre_mix=pre_i,
                capture_aux=capture_previous_aux,
                **attn_norm,
            )
        )
        res_list.append(res_i)
        post_list.append(post_i)
        comb_list.append(comb_i)
        pre_list.append(attn_pre_i)
        if capture_previous_aux:
            aux_list.append(aux_i)
        if use_proj_slice:
            proj_list.append(attn.project_slice(attn_x_i, positions[a:b]))
        else:
            attn_x_list.append(attn_x_i)

    previous_aux = torch.cat(aux_list) if capture_previous_aux else None

    if use_proj_slice:
        attn_out = attn.attend_from_slices(positions, *proj_list)
    else:
        attn_out = attn.attend(positions, torch.cat(attn_x_list))

    if layer._split_reduce:
        state = post_attention_slices(
            layer,
            attn_out,
            bounds,
            tuple(res_list),
            tuple(post_list),
            tuple(comb_list),
            tuple(pre_list),
            input_ids,
        )
        if defer_next:
            return state, previous_aux
        x, residual, post_mix, res_mix, ffn_pre = state.join()
        return x, residual, post_mix, res_mix, ffn_pre, previous_aux

    # Fallback when this layer does not split (e.g. hot-swap disabled it).
    residual = torch.cat(res_list)
    post_mix = torch.cat(post_list)
    res_mix = torch.cat(comb_list)
    attn_pre = torch.cat(pre_list)
    if hasattr(attn, "_o_proj"):
        x = attn._o_proj(attn_out, positions)
    else:
        x = attn.reduce_wo_b(attn.wo_b_partial(attn_out))
    residual, post_mix, res_mix, x, ffn_pre, _ = ops.mhc_fused_post_pre_delayed(
        x,
        residual,
        post_mix,
        res_mix,
        *layer._mixes(False),
        pre_mix=attn_pre,
        norm_weight=layer.ffn_norm.weight,
        norm_eps=layer.ffn_norm.variance_epsilon,
    )
    x = layer.ffn(x, input_ids, mega_gate_metadata)
    return x, residual, post_mix, res_mix, ffn_pre, previous_aux
