# SPDX-License-Identifier: MIT
# Adapted from adrienbrault/deepseek-v4.1-flash-4x-cmp170hx (MIT, Copyright 2026 Adrien Brault)
"""CUDA-graph capture of pure-decode build_attn_metadata() for sm_80 DeepSeek-V4.1.

Adapted for vLLM 0.32.1rc1 + DSpark up to K=10 (max_query_len <= 12).
Supports live mtime-checked toggle via DSV41_PREP_GRAPH_SWITCH=<path> for 1-boot A/B.
"""
from __future__ import annotations

from vllm.logger import init_logger
import os
import sys
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

logger = init_logger(__name__)

SWITCH_ENV = "VLLM_SM80_PREP_GRAPH_SWITCH"
STATIC_ENV = "VLLM_SM80_PREP_GRAPH"
_MAX_CACHED_GRAPHS = 32
_MAX_DECODE_QUERY_LEN = 12
_MAX_DECODE_TOKENS = 96


def _parse_enabled(raw: str | None) -> bool:
    return (raw or "").strip().lower() in ("1", "on", "true", "yes")


@dataclass
class PrepGraphStats:
    hits: int = 0
    warmups: int = 0
    captures: int = 0
    bypasses: int = 0
    failures: int = 0
    evictions: int = 0


@dataclass
class _CapturedEntry:
    graph: Any
    result: dict[str, Any]
    max_seq_objs: list[Any]
    decode_max_seq_objs: list[Any]


def _collect_seq_len_objs(attn_metadata: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    seen: set[int] = set()
    max_seq_objs: list[Any] = []
    decode_max_seq_objs: list[Any] = []
    for meta in attn_metadata.values():
        if meta is None or id(meta) in seen:
            continue
        seen.add(id(meta))
        if hasattr(meta, "max_seq_len"):
            max_seq_objs.append(meta)
        dec = getattr(meta, "decode", None)
        if dec is not None and id(dec) not in seen and hasattr(dec, "max_seq_len"):
            seen.add(id(dec))
            decode_max_seq_objs.append(dec)
    return max_seq_objs, decode_max_seq_objs


@dataclass
class PrepGraphCache:
    switch_path: str = ""
    enabled: bool = False
    max_entries: int = _MAX_CACHED_GRAPHS
    _mtime_ns: int = -1
    _pool: Any = None
    _capture_stream: Any = None
    _seen: set[Any] = field(default_factory=set)
    _failed: set[Any] = field(default_factory=set)
    _cache: OrderedDict[Any, _CapturedEntry] = field(default_factory=OrderedDict)
    stats: PrepGraphStats = field(default_factory=PrepGraphStats)

    @classmethod
    def from_env(cls) -> PrepGraphCache:
        sw = os.environ.get(SWITCH_ENV, "").strip()
        inst = cls(switch_path=sw)
        if sw:
            logger.info("VLLM_SM80_PREP_GRAPH switch ready path=%s", sw)
            inst.reload_switch()
        else:
            inst.enabled = _parse_enabled(os.environ.get(STATIC_ENV, "0"))
            if inst.enabled:
                logger.info("VLLM_SM80_PREP_GRAPH enabled")
        return inst

    def reload_switch(self) -> None:
        if not self.switch_path:
            return
        try:
            st = os.stat(self.switch_path)
        except OSError:
            if self._mtime_ns != -2:
                self._mtime_ns = -2
                self._set_enabled(False)
            return
        if st.st_mtime_ns == self._mtime_ns:
            return
        self._mtime_ns = st.st_mtime_ns
        try:
            with open(self.switch_path, "r", encoding="utf-8") as fh:
                en = _parse_enabled(fh.read())
        except Exception:
            en = False
        self._set_enabled(en)

    def _set_enabled(self, en: bool) -> None:
        if en != self.enabled:
            logger.info(
                "VLLM_SM80_PREP_GRAPH toggled %s -> %s (hits=%d captures=%d warmups=%d bypasses=%d failures=%d)",
                self.enabled, en, self.stats.hits, self.stats.captures,
                self.stats.warmups, self.stats.bypasses, self.stats.failures,
            )
            self.enabled = en

    def _build_key(
        self,
        *,
        attn_groups: Any,
        num_reqs: int,
        num_tokens: int,
        query_start_loc_gpu: Any,
        query_start_loc_cpu: Any,
        max_query_len: int,
        seq_lens: Any,
        max_seq_len: int,
        block_tables: Sequence[Any],
        slot_mappings: Any,
        seq_lens_cpu_upper_bound: Any,
        dcp_local_seq_lens: Any,
        dcp_local_seq_lens_cpu_upper_bound: Any,
        positions: Any,
        is_prefilling: Any,
        mm_req_doc_ranges: Any,
        model_specific_attn_metadata: Any,
        for_cudagraph_capture: bool,
        causal: Any,
        rswa_prefix_lens: Any,
        ubatch_idx: int,
        fast_prefill: Any,
    ) -> Any | None:
        if (
            for_cudagraph_capture
            or ubatch_idx != 0
            or dcp_local_seq_lens is not None
            or dcp_local_seq_lens_cpu_upper_bound is not None
            or fast_prefill is not None
            or mm_req_doc_ranges
            or positions is None
            or num_reqs <= 0
            or num_tokens <= 0
            or max_query_len > _MAX_DECODE_QUERY_LEN
            or num_tokens > _MAX_DECODE_TOKENS
            or num_reqs * max_query_len != num_tokens
        ):
            return None
        if rswa_prefix_lens is not None and rswa_prefix_lens.shape[0] < num_reqs:
            return None
        if is_prefilling is not None and bool(is_prefilling.any()):
            return None
        if isinstance(causal, bool):
            causal_key: Any = causal
        elif isinstance(causal, Mapping):
            causal_key = tuple(sorted(causal.items()))
        else:
            return None

        replay_ptr = 0
        if model_specific_attn_metadata is not None:
            rs = getattr(model_specific_attn_metadata, "replay_start", None)
            if rs is None or type(model_specific_attn_metadata).__name__ != "ReplayAttnMetadata":
                return None
            replay_ptr = int(rs.data_ptr())

        qsl_bytes = query_start_loc_cpu[: num_reqs + 1].numpy().tobytes()
        bt_sig = tuple(
            (int(bt.data_ptr()), tuple(bt.shape), tuple(bt.stride()))
            for bt in block_tables
        )
        return (
            id(attn_groups),
            num_reqs,
            num_tokens,
            max_query_len,
            qsl_bytes,
            causal_key,
            int(query_start_loc_gpu.data_ptr()),
            tuple(query_start_loc_gpu.shape),
            int(seq_lens.data_ptr()),
            tuple(seq_lens.shape),
            int(slot_mappings.data_ptr()),
            tuple(slot_mappings.shape),
            tuple(slot_mappings.stride()),
            int(positions.data_ptr()),
            tuple(positions.shape),
            bt_sig,
            replay_ptr,
            int(rswa_prefix_lens.data_ptr()) if rswa_prefix_lens is not None else 0,
        )

    def maybe_run(self, eager_fn: Callable[[], dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        if self.switch_path:
            self.reload_switch()
        if not self.enabled or not torch.cuda.is_available():
            return eager_fn()
        if torch.cuda.is_current_stream_capturing():
            return eager_fn()

        key = self._build_key(**kwargs)
        if key is None or key in self._failed:
            self.stats.bypasses += 1
            return eager_fn()

        entry = self._cache.get(key)
        if entry is not None:
            self._cache.move_to_end(key)
            entry.graph.replay()
            max_seq_len = kwargs["max_seq_len"]
            for m in entry.max_seq_objs:
                m.max_seq_len = max_seq_len
            for d in entry.decode_max_seq_objs:
                d.max_seq_len = max_seq_len
            self.stats.hits += 1
            return entry.result

        if key not in self._seen:
            self._seen.add(key)
            self.stats.warmups += 1
            return eager_fn()

        try:
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            if self._capture_stream is None:
                self._capture_stream = torch.cuda.Stream()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                g, pool=self._pool, stream=self._capture_stream,
                capture_error_mode="thread_local",
            ):
                result = eager_fn()
            g.replay()
            max_seq_objs, decode_max_seq_objs = _collect_seq_len_objs(result)
            if len(self._cache) >= self.max_entries:
                self._cache.popitem(last=False)
                self.stats.evictions += 1
            self._cache[key] = _CapturedEntry(
                graph=g, result=result,
                max_seq_objs=max_seq_objs,
                decode_max_seq_objs=decode_max_seq_objs,
            )
            self.stats.captures += 1
            return result
        except Exception as exc:
            self._failed.add(key)
            self.stats.failures += 1
            logger.warning("VLLM_SM80_PREP_GRAPH capture failed (falling back): %s", exc)
            return eager_fn()


_CACHE: PrepGraphCache | None = None
_INSTALLED = False


def install() -> bool:
    global _CACHE, _INSTALLED
    if _INSTALLED:
        return True
    sw = os.environ.get(SWITCH_ENV, "").strip()
    en = _parse_enabled(os.environ.get(STATIC_ENV, "0"))
    if not sw and not en:
        return False
    import vllm.v1.worker.gpu.attn_utils as au

    orig = au.build_attn_metadata
    _CACHE = PrepGraphCache.from_env()

    def wrapped_build_attn_metadata(
        attn_groups,
        num_reqs,
        num_tokens,
        query_start_loc_gpu,
        query_start_loc_cpu,
        max_query_len,
        seq_lens,
        max_seq_len,
        block_tables,
        slot_mappings,
        kv_cache_config,
        seq_lens_cpu_upper_bound=None,
        dcp_local_seq_lens=None,
        dcp_local_seq_lens_cpu_upper_bound=None,
        positions=None,
        is_prefilling=None,
        mm_req_doc_ranges=None,
        model_specific_attn_metadata=None,
        for_cudagraph_capture=False,
        causal=True,
        rswa_prefix_lens=None,
        ubatch_idx=0,
        fast_prefill=None,
        req_idx=None,
    ):
        return _CACHE.maybe_run(
            lambda: orig(
                attn_groups=attn_groups,
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                query_start_loc_gpu=query_start_loc_gpu,
                query_start_loc_cpu=query_start_loc_cpu,
                max_query_len=max_query_len,
                seq_lens=seq_lens,
                max_seq_len=max_seq_len,
                block_tables=block_tables,
                slot_mappings=slot_mappings,
                kv_cache_config=kv_cache_config,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                dcp_local_seq_lens=dcp_local_seq_lens,
                dcp_local_seq_lens_cpu_upper_bound=dcp_local_seq_lens_cpu_upper_bound,
                positions=positions,
                is_prefilling=is_prefilling,
                mm_req_doc_ranges=mm_req_doc_ranges,
                model_specific_attn_metadata=model_specific_attn_metadata,
                for_cudagraph_capture=for_cudagraph_capture,
                causal=causal,
                rswa_prefix_lens=rswa_prefix_lens,
                ubatch_idx=ubatch_idx,
                fast_prefill=fast_prefill,
                req_idx=req_idx,
            ),
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=query_start_loc_gpu,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=dcp_local_seq_lens,
            dcp_local_seq_lens_cpu_upper_bound=dcp_local_seq_lens_cpu_upper_bound,
            positions=positions,
            is_prefilling=is_prefilling,
            mm_req_doc_ranges=mm_req_doc_ranges,
            model_specific_attn_metadata=model_specific_attn_metadata,
            for_cudagraph_capture=for_cudagraph_capture,
            causal=causal,
            rswa_prefix_lens=rswa_prefix_lens,
            ubatch_idx=ubatch_idx,
            fast_prefill=fast_prefill,
        )

    au.build_attn_metadata = wrapped_build_attn_metadata
    for mod_name in (
        "vllm.v1.worker.gpu.model_states.default",
        "vllm.v1.worker.gpu.model_states.mamba_hybrid",
        "vllm.v1.worker.gpu.model_states.encoder_decoder",
        "vllm.v1.worker.gpu.spec_decode.speculator",
        "vllm.v1.worker.gpu.spec_decode.dflash.cudagraph",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and getattr(mod, "build_attn_metadata", None) is orig:
            setattr(mod, "build_attn_metadata", wrapped_build_attn_metadata)
    _INSTALLED = True
    return True
