#!/usr/bin/env python3
"""Anchor-checked patcher for vendored A4NX csrc -> TP4 port builds (768/640/512/384).

Applies Phase 1 items (a)-(e) plus GLM/Qwen family stripping without altering any
device kernel bodies. Refuses with ValueError if any anchor is missing or occurs
more than once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR_CSRC = HERE / "vendor" / "csrc"
CSRC_FILES = (
    "codec.cuh",
    "codec_q4n.cuh",
    "common.h",
    "module_a4nx.cpp",
    "moe_prefill.cu",
    "moe_prefill.h",
)


def replace_once(text: str, anchor: str, replacement: str, label: str) -> str:
    count = text.count(anchor)
    if count != 1:
        raise ValueError(f"anchor {label!r}: expected 1 match, found {count}")
    return text.replace(anchor, replacement, 1)


def patch_moe_prefill_h(text: str) -> str:
    text = replace_once(
        text,
        "#include <cstdint>\n",
        "#include <cstdint>\n#include <string>\n",
        "h:include_string",
    )
    text = replace_once(
        text,
        "}  // namespace exl3",
        "void set_modes(const std::string& act, const std::string& variant);\n"
        "std::string last_path();\n\n"
        "}  // namespace exl3",
        "h:set_modes_last_path",
    )
    return text


def patch_module_a4nx_cpp(text: str) -> str:
    text = replace_once(
        text,
        "#include \"moe_prefill.h\"\n",
        "#include \"moe_prefill.h\"\n\n"
        "#ifndef A4NX_LIB_NAME\n"
        "#define A4NX_LIB_NAME _a4nx_ds41_C\n"
        "#endif\n"
        "#define A4NX_TORCH_LIBRARY_(ns, m) TORCH_LIBRARY(ns, m)\n"
        "#define A4NX_TORCH_LIBRARY(ns, m) A4NX_TORCH_LIBRARY_(ns, m)\n"
        "#define A4NX_TORCH_LIBRARY_IMPL_(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)\n"
        "#define A4NX_TORCH_LIBRARY_IMPL(ns, k, m) A4NX_TORCH_LIBRARY_IMPL_(ns, k, m)\n",
        "cpp:lib_name_macro",
    )
    text = replace_once(
        text,
        "TORCH_LIBRARY(_a4nx_ds41_C, m) {\n"
        "  m.def(\"moe_out_prefill(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor packed_ptrs, Tensor packed_meta, \"\n"
        "        \"Tensor expert_map, int intermediate_size, int bits_x2, Tensor(a!) out, Tensor(b!) workspace) -> ()\");\n"
        "  m.def(\"moe_out_decode_tc(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor packed_ptrs, Tensor packed_meta, \"\n"
        "        \"Tensor expert_map, int intermediate_size, int bits_x2, Tensor(a!) out, Tensor(b!) workspace) -> ()\");\n"
        "  m.def(\"moe_workspace_size_prefill(int max_rows, int hidden_size, int intermediate_size, int topk, \"\n"
        "        \"int local_experts) -> int\", &exl3::moe_workspace_size_prefill);\n"
        "  m.def(\"moe_workspace_size_decode_tc(int max_rows, int hidden_size, int intermediate_size, int topk, \"\n"
        "        \"int local_experts) -> int\", &exl3::moe_workspace_size_decode_tc);\n"
        "}\n\n"
        "TORCH_LIBRARY_IMPL(_a4nx_ds41_C, CUDA, m) {",
        "A4NX_TORCH_LIBRARY(A4NX_LIB_NAME, m) {\n"
        "  m.def(\"moe_out_prefill(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor packed_ptrs, Tensor packed_meta, \"\n"
        "        \"Tensor expert_map, int intermediate_size, int bits_x2, Tensor(a!) out, Tensor(b!) workspace) -> ()\");\n"
        "  m.def(\"moe_out_decode_tc(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor packed_ptrs, Tensor packed_meta, \"\n"
        "        \"Tensor expert_map, int intermediate_size, int bits_x2, Tensor(a!) out, Tensor(b!) workspace) -> ()\");\n"
        "  m.def(\"moe_workspace_size_prefill(int max_rows, int hidden_size, int intermediate_size, int topk, \"\n"
        "        \"int local_experts) -> int\", &exl3::moe_workspace_size_prefill);\n"
        "  m.def(\"moe_workspace_size_decode_tc(int max_rows, int hidden_size, int intermediate_size, int topk, \"\n"
        "        \"int local_experts) -> int\", &exl3::moe_workspace_size_decode_tc);\n"
        "  m.def(\"set_modes(str act, str variant) -> ()\", &exl3::set_modes);\n"
        "  m.def(\"last_path() -> str\", &exl3::last_path);\n"
        "}\n\n"
        "A4NX_TORCH_LIBRARY_IMPL(A4NX_LIB_NAME, CUDA, m) {",
        "cpp:torch_library",
    )
    return text


def patch_moe_prefill_cu(text: str) -> str:
    # (0) Include <atomic> and define A4NX_I macro
    text = replace_once(
        text,
        "#include <algorithm>\n#include <cstddef>\n#include <cstdlib>\n",
        "#include <algorithm>\n#include <atomic>\n#include <cstddef>\n#include <cstdlib>\n\n"
        "#ifndef A4NX_I\n#define A4NX_I 768\n#endif\n",
        "cu:include_atomic_and_macro",
    )

    # (c) Limit five-block Qwen special case to Hidden == 2560 at all 6 sites
    text = replace_once(
        text,
        '  static_assert(!kI8 || kIntermediate != 5 * 128, "fused INT8: wide intermediate only");',
        '  static_assert(!kI8 || !(F::kHidden == 2560 && kIntermediate == 5 * 128), "fused INT8: wide intermediate only");',
        "cu:qwen_site1_down_operand_assert",
    )
    text = replace_once(
        text,
        "    if constexpr (kIntermediate == 5 * 128) {",
        "    if constexpr (F::kHidden == 2560 && kIntermediate == 5 * 128) {",
        "cu:qwen_site2_down_operand_branch",
    )
    text = replace_once(
        text,
        '  static_assert(kIntermediate != 5 * 128,\n'
        '                "the five-block layout stays on down_operand");',
        '  static_assert(!(F::kHidden == 2560 && kIntermediate == 5 * 128),\n'
        '                "the five-block layout stays on down_operand");',
        "cu:qwen_site3_down_operand_block_assert",
    )
    text = replace_once(
        text,
        "  return F::kTileRows == 8 && F::kIntermediate != 5 * 128 &&",
        "  return F::kTileRows == 8 && !(F::kHidden == 2560 && F::kIntermediate == 5 * 128) &&",
        "cu:qwen_site4_decode_glue_blocks",
    )
    text = replace_once(
        text,
        "  if constexpr (F::kCodebook == 4 && F::kTileRows != 8 && F::kIntermediate != 5 * 128)\n",
        "  if constexpr (F::kCodebook == 4 && F::kTileRows != 8 && !(F::kHidden == 2560 && F::kIntermediate == 5 * 128))\n",
        "cu:qwen_site5_fused_i8",
    )
    text = replace_once(
        text,
        "      if constexpr (F::kCodebook == 4 && F::kTileRows != 8 && F::kIntermediate != 5 * 128) {",
        "      if constexpr (F::kCodebook == 4 && F::kTileRows != 8 && !(F::kHidden == 2560 && F::kIntermediate == 5 * 128)) {",
        "cu:qwen_site6_fused_i8_down",
    )

    # (a) Parameterize Ds41* families with A4NX_I
    text = replace_once(
        text,
        "using Ds41Family = Family<5120, 768, 6, 10, 64>;\n"
        "using Ds41DecodeFamily = Family<5120, 768, 6, 10, 8>;\n"
        "using Ds41XFamily = Family<5120, 768, 5, 10, 64, 4>;\n"
        "using Ds41XDecodeFamily = Family<5120, 768, 5, 10, 8, 4>;\n"
        "using Ds41X6Family = Family<5120, 768, 6, 10, 64, 4>;\n"
        "using Ds41X6DecodeFamily = Family<5120, 768, 6, 10, 8, 4>;\n"
        "constexpr int kDs41XKey = 5 + kQ4NXFormatOffset;\n"
        "constexpr int kDs41X6Key = 6 + kQ4NXFormatOffset;\n"
        "// [a4nx-ds41 mix] task 7: A4NX gate/up 2.5 (bits_x2 5), down 3.0 (bits_x2 6) in one layer; key 128 + 5 + 16 * 6.\n"
        "using Ds41XMixFamily = Family<5120, 768, 5, 10, 64, 4, 6>;\n"
        "using Ds41XMixDecodeFamily = Family<5120, 768, 5, 10, 8, 4, 6>;",
        "using Ds41Family = Family<5120, A4NX_I, 6, 10, 64>;\n"
        "using Ds41DecodeFamily = Family<5120, A4NX_I, 6, 10, 8>;\n"
        "using Ds41XFamily = Family<5120, A4NX_I, 5, 10, 64, 4>;\n"
        "using Ds41XDecodeFamily = Family<5120, A4NX_I, 5, 10, 8, 4>;\n"
        "using Ds41X6Family = Family<5120, A4NX_I, 6, 10, 64, 4>;\n"
        "using Ds41X6DecodeFamily = Family<5120, A4NX_I, 6, 10, 8, 4>;\n"
        "constexpr int kDs41XKey = 5 + kQ4NXFormatOffset;\n"
        "constexpr int kDs41X6Key = 6 + kQ4NXFormatOffset;\n"
        "// [a4nx-ds41 mix] task 7: A4NX gate/up 2.5 (bits_x2 5), down 3.0 (bits_x2 6) in one layer; key 128 + 5 + 16 * 6.\n"
        "using Ds41XMixFamily = Family<5120, A4NX_I, 5, 10, 64, 4, 6>;\n"
        "using Ds41XMixDecodeFamily = Family<5120, A4NX_I, 5, 10, 8, 4, 6>;",
        "cu:ds41_families_macro",
    )

    # (b)+(d)+(e) Runtime-switchable prefill INT8 variant + t2c4 guard + t1c4 case
    text = replace_once(
        text,
        "inline int q4n_i8_gemm_variant() {\n"
        "  static const int v = [] {\n"
        "    const char* e = std::getenv(\"VLLM_EXL3_Q4N_I8_GEMM\");\n"
        "    const std::string s = e ? e : \"base\";\n"
        "    if (s == \"base\") return 0;\n"
        "    if (s == \"t2c4\") return 5;\n"
        "    TORCH_CHECK(false, \"VLLM_EXL3_Q4N_I8_GEMM must be base or t2c4\");\n"
        "    return 0;\n"
        "  }();\n"
        "  return v;\n"
        "}\n"
        "template <class S>\n"
        "void launch_gemm_items(const Gemm& p, int64_t max_tiles, cudaStream_t stream) {\n"
        "  launch_gemm<S, 4>(p, max_tiles * S::kProjections * S::kColBlocks, stream);\n"
        "}\n"
        "// gate/up (kGateUp) or down with the selected INT8 variant.\n"
        "template <class S, bool kGateUp>\n"
        "void launch_i8_gemm(const Gemm& p, int64_t max_tiles, cudaStream_t stream) {\n"
        "  constexpr int kBaseTpw = S::kTPW;\n"
        "  switch (q4n_i8_gemm_variant()) {\n"
        "    case 5: launch_gemm_items<I8Shape<S, kGateUp ? 2 : kBaseTpw, 4>>(p, max_tiles, stream); return;\n"
        "    default: launch_gemm_items<S>(p, max_tiles, stream); return;\n"
        "  }\n"
        "}",
        "inline std::atomic<int>& runtime_i8_gemm_variant() {\n"
        "  static std::atomic<int> v{[] {\n"
        "    const char* e = std::getenv(\"VLLM_EXL3_Q4N_I8_GEMM\");\n"
        "    const std::string s = e ? e : \"base\";\n"
        "    if (s == \"base\") return 0;\n"
        "    if (s == \"t2c4\") return 5;\n"
        "    if (s == \"t1c4\") return 6;\n"
        "    TORCH_CHECK(false, \"VLLM_EXL3_Q4N_I8_GEMM must be base, t2c4 or t1c4\");\n"
        "    return 0;\n"
        "  }()};\n"
        "  return v;\n"
        "}\n"
        "inline int q4n_i8_gemm_variant() {\n"
        "  return runtime_i8_gemm_variant().load(std::memory_order_relaxed);\n"
        "}\n"
        "template <class S>\n"
        "void launch_gemm_items(const Gemm& p, int64_t max_tiles, cudaStream_t stream) {\n"
        "  launch_gemm<S, 4>(p, max_tiles * S::kProjections * S::kColBlocks, stream);\n"
        "}\n"
        "// gate/up (kGateUp) or down with the selected INT8 variant.\n"
        "template <class S, bool kGateUp>\n"
        "void launch_i8_gemm(const Gemm& p, int64_t max_tiles, cudaStream_t stream) {\n"
        "  constexpr int kBaseTpw = S::kTPW;\n"
        "  constexpr int kT2 = kGateUp ? 2 : kBaseTpw;\n"
        "  switch (q4n_i8_gemm_variant()) {\n"
        "    case 5:\n"
        "      if constexpr (S::kN % (16 * kWarps * kT2) == 0) {\n"
        "        launch_gemm_items<I8Shape<S, kT2, 4>>(p, max_tiles, stream);\n"
        "      } else {\n"
        "        TORCH_CHECK(false, \"a4nx-tp4: prefill t2c4 requires N % 256 == 0\");\n"
        "      }\n"
        "      return;\n"
        "    case 6:\n"
        "      launch_gemm_items<I8Shape<S, kGateUp ? 1 : kBaseTpw, 4>>(p, max_tiles, stream);\n"
        "      return;\n"
        "    default: launch_gemm_items<S>(p, max_tiles, stream); return;\n"
        "  }\n"
        "}",
        "cu:launch_i8_gemm",
    )

    # Strip GLM/Qwen from served_shape and served_decode_shape
    text = replace_once(
        text,
        "bool served_shape(int64_t hidden, int64_t intermediate) {\n"
        "  if (hidden == Ds41Family::kHidden && intermediate == Ds41Family::kIntermediate) return true;  // [a4nx-ds41]\n"
        "  return (hidden == QwenFamily::kHidden &&\n"
        "          intermediate == QwenFamily::kIntermediate) ||\n"
        "         (hidden == GlmFamily::kHidden &&\n"
        "          intermediate == GlmFamily::kIntermediate);\n"
        "}\n\n"
        "// The shapes moe_out_decode_tc serves (the GLM families; the bits_x2 check\n"
        "// lives in run_decode).\n"
        "bool served_decode_shape(int64_t hidden, int64_t intermediate) {\n"
        "  if (hidden == Ds41Family::kHidden && intermediate == Ds41Family::kIntermediate) return true;  // [a4nx-ds41]\n"
        "  return hidden == GlmFamily::kHidden &&\n"
        "         intermediate == GlmFamily::kIntermediate;\n"
        "}",
        "bool served_shape(int64_t hidden, int64_t intermediate) {\n"
        "  return hidden == Ds41Family::kHidden && intermediate == Ds41Family::kIntermediate;\n"
        "}\n\n"
        "bool served_decode_shape(int64_t hidden, int64_t intermediate) {\n"
        "  return hidden == Ds41Family::kHidden && intermediate == Ds41Family::kIntermediate;\n"
        "}",
        "cu:served_shape_strip_glm_qwen",
    )

    # (e) Runtime-switchable prefill_one_plane for Q4N
    text = replace_once(
        text,
        "template <class F>\n"
        "int prefill_one_plane() {\n"
        "  if constexpr (F::kCodebook >= 3) {\n"
        "    static const int mode = [] {\n"
        "      const char* v = std::getenv(\"VLLM_EXL3_Q4N_PREFILL\");\n"
        "      const std::string s(v == nullptr ? \"\" : v);\n"
        "      if (s.empty() || s == \"fp16\") return 1;\n"
        "      if (s == \"acc\") return 3;\n"
        "      TORCH_CHECK(s == \"i8\" || s == \"i8b\" || s == \"i8bg\",\n"
        "                  \"VLLM_EXL3_Q4N_PREFILL must be fp16, acc, i8, i8b or i8bg\");\n"
        "      TORCH_CHECK(F::kCodebook == 4, \"VLLM_EXL3_Q4N_PREFILL=i8* serves Q4N-X (codebook 4) only\");\n"
        "      // i8: per-row INT8 scales; i8b: per-128-k block scales; i8bg: i8b for\n"
        "      // gate/up, the FP16 one-plane GEMM for down (which projection errs).\n"
        "      return s == \"i8\" ? 4 : s == \"i8b\" ? 5 : 6;\n"
        "    }();\n"
        "    return mode;\n"
        "  } else if constexpr (F::kTileRows <= 8) {",
        "inline std::atomic<int>& runtime_prefill_mode() {\n"
        "  static std::atomic<int> mode{[] {\n"
        "    const char* v = std::getenv(\"VLLM_EXL3_Q4N_PREFILL\");\n"
        "    const std::string s(v == nullptr ? \"\" : v);\n"
        "    if (s.empty() || s == \"fp16\") return 1;\n"
        "    if (s == \"acc\") return 3;\n"
        "    TORCH_CHECK(s == \"i8\" || s == \"i8b\" || s == \"i8bg\",\n"
        "                \"VLLM_EXL3_Q4N_PREFILL must be fp16, acc, i8, i8b or i8bg\");\n"
        "    return s == \"i8\" ? 4 : s == \"i8b\" ? 5 : 6;\n"
        "  }()};\n"
        "  return mode;\n"
        "}\n"
        "template <class F>\n"
        "int prefill_one_plane() {\n"
        "  if constexpr (F::kCodebook >= 3) {\n"
        "    const int m = runtime_prefill_mode().load(std::memory_order_relaxed);\n"
        "    if (m >= 4) TORCH_CHECK(F::kCodebook == 4, \"VLLM_EXL3_Q4N_PREFILL=i8* serves Q4N-X (codebook 4) only\");\n"
        "    return m;\n"
        "  } else if constexpr (F::kTileRows <= 8) {",
        "cu:prefill_one_plane_atomic",
    )

    # (e) Runtime-switchable decode variant & decode i8 enabled + LastPath state
    text = replace_once(
        text,
        "inline int q4n_decode_gemm_variant() {\n"
        "  static const int v = [] {\n"
        "    const char* e = std::getenv(\"VLLM_EXL3_Q4N_DECODE_GEMM\");\n"
        "    const std::string s = e ? e : \"base\";\n"
        "    if (s == \"base\") return 0;\n"
        "    if (s == \"t2c4\") return 4;\n"
        "    TORCH_CHECK(false, \"VLLM_EXL3_Q4N_DECODE_GEMM must be base or t2c4\");\n"
        "    return 0;\n"
        "  }();\n"
        "  return v;\n"
        "}\n"
        "// Lab (VLLM_EXL3_Q4N_DECODE=i8, Q4N-X decode families): per-row INT8\n"
        "// activations on the u8 x s8 IMMA path in the 8-row decode GEMMs too, with the\n"
        "// fused INT8 operand blocks. Changes decode numerics (as prefill i8 does).\n"
        "inline bool q4n_decode_i8_enabled() {\n"
        "  static const bool on = [] {\n"
        "    const char* v = std::getenv(\"VLLM_EXL3_Q4N_DECODE\");\n"
        "    return v != nullptr && std::string(v) == \"i8\";\n"
        "  }();\n"
        "  return on;\n"
        "}",
        "inline std::atomic<int>& runtime_decode_gemm_variant() {\n"
        "  static std::atomic<int> v{[] {\n"
        "    const char* e = std::getenv(\"VLLM_EXL3_Q4N_DECODE_GEMM\");\n"
        "    const std::string s = e ? e : \"base\";\n"
        "    if (s == \"base\") return 0;\n"
        "    if (s == \"t2c4\") return 4;\n"
        "    if (s == \"t1c4\") return 5;\n"
        "    TORCH_CHECK(false, \"VLLM_EXL3_Q4N_DECODE_GEMM must be base, t2c4 or t1c4\");\n"
        "    return 0;\n"
        "  }()};\n"
        "  return v;\n"
        "}\n"
        "inline int q4n_decode_gemm_variant() {\n"
        "  return runtime_decode_gemm_variant().load(std::memory_order_relaxed);\n"
        "}\n"
        "inline std::atomic<int>& runtime_decode_i8() {\n"
        "  static std::atomic<int> on{[] {\n"
        "    const char* v = std::getenv(\"VLLM_EXL3_Q4N_DECODE\");\n"
        "    return (v != nullptr && std::string(v) == \"i8\") ? 1 : 0;\n"
        "  }()};\n"
        "  return on;\n"
        "}\n"
        "inline bool q4n_decode_i8_enabled() {\n"
        "  return runtime_decode_i8().load(std::memory_order_relaxed) != 0;\n"
        "}\n"
        "struct LastPath {\n"
        "  std::atomic<int> tile_rows{0};\n"
        "  std::atomic<int> intermediate{0};\n"
        "  std::atomic<int> bits_x2{0};\n"
        "  std::atomic<int> down_bits_x2{0};\n"
        "  std::atomic<int> codebook{0};\n"
        "  std::atomic<int> fused_i8{0};\n"
        "  std::atomic<int> i8_decode{0};\n"
        "  std::atomic<int> prefill_mode{0};\n"
        "  std::atomic<int> variant{0};\n"
        "  std::atomic<int64_t> calls{0};\n"
        "};\n"
        "inline LastPath& last_path_state() {\n"
        "  static LastPath s;\n"
        "  return s;\n"
        "}",
        "cu:decode_atomics_and_last_path",
    )

    # (b)+(d) Guard STAGES=8 at I384 and guard t2c4 / add t1c4 in launch_i8_decode_gemm
    text = replace_once(
        text,
        "template <class S, int kPlanes = 0>\n"
        "void launch_decode_gemm(const Gemm& p, int64_t items, cudaStream_t stream) {\n"
        "  switch (decode_gemm_stages()) {\n"
        "    case 4: launch_gemm<Staged<S, 4>, kPlanes>(p, items, stream); break;\n"
        "    case 6: launch_gemm<Staged<S, 6>, kPlanes>(p, items, stream); break;\n"
        "    case 8: launch_gemm<Staged<S, 8>, kPlanes>(p, items, stream); break;\n"
        "    default: launch_gemm<S, kPlanes>(p, items, stream); break;\n"
        "  }\n"
        "}\n"
        "template <class S, bool kGateUp>\n"
        "void launch_i8_decode_gemm(const Gemm& p, int64_t max_tiles, int64_t items,\n"
        "                           cudaStream_t stream) {\n"
        "  constexpr int kBaseTpw = S::kTPW;\n"
        "  switch (q4n_decode_gemm_variant()) {\n"
        "    case 4: launch_gemm_items<I8Shape<S, kGateUp ? 2 : kBaseTpw, 4>>(p, max_tiles, stream); return;\n"
        "    default: launch_decode_gemm<S, 4>(p, items, stream); return;\n"
        "  }\n"
        "}",
        "template <class S, int kPlanes = 0>\n"
        "void launch_decode_gemm(const Gemm& p, int64_t items, cudaStream_t stream) {\n"
        "  switch (decode_gemm_stages()) {\n"
        "    case 4: launch_gemm<Staged<S, 4>, kPlanes>(p, items, stream); break;\n"
        "    case 6: launch_gemm<Staged<S, 6>, kPlanes>(p, items, stream); break;\n"
        "    case 8:\n"
        "      if constexpr (S::kChunks >= 7) {\n"
        "        launch_gemm<Staged<S, 8>, kPlanes>(p, items, stream);\n"
        "      } else {\n"
        "        TORCH_CHECK(false, \"a4nx-tp4: decode stages=8 requires kChunks >= 7\");\n"
        "      }\n"
        "      break;\n"
        "    default: launch_gemm<S, kPlanes>(p, items, stream); break;\n"
        "  }\n"
        "}\n"
        "template <class S, bool kGateUp>\n"
        "void launch_i8_decode_gemm(const Gemm& p, int64_t max_tiles, int64_t items,\n"
        "                           cudaStream_t stream) {\n"
        "  constexpr int kBaseTpw = S::kTPW;\n"
        "  constexpr int kT2 = kGateUp ? 2 : kBaseTpw;\n"
        "  switch (q4n_decode_gemm_variant()) {\n"
        "    case 4:\n"
        "      if constexpr (S::kN % (16 * kWarps * kT2) == 0) {\n"
        "        launch_gemm_items<I8Shape<S, kT2, 4>>(p, max_tiles, stream);\n"
        "      } else {\n"
        "        TORCH_CHECK(false, \"a4nx-tp4: decode t2c4 requires N % 256 == 0\");\n"
        "      }\n"
        "      return;\n"
        "    case 5:\n"
        "      launch_gemm_items<I8Shape<S, kGateUp ? 1 : kBaseTpw, 4>>(p, max_tiles, stream);\n"
        "      return;\n"
        "    default: launch_decode_gemm<S, 4>(p, items, stream); return;\n"
        "  }\n"
        "}",
        "cu:launch_decode_gemm_and_i8",
    )

    # (e) Record last_path in run_family right after fused_i8 and i8_decode
    text = replace_once(
        text,
        "  bool i8_decode = false;\n"
        "  if constexpr (F::kCodebook == 4 && F::kTileRows == 8 && decode_glue_blocks<F>())\n"
        "    i8_decode = q4n_decode_i8_enabled();\n"
        "  route<F><<<1, kRouteThreads, (3 * local_experts + 1) * sizeof(int), stream>>>(",
        "  bool i8_decode = false;\n"
        "  if constexpr (F::kCodebook == 4 && F::kTileRows == 8 && decode_glue_blocks<F>())\n"
        "    i8_decode = q4n_decode_i8_enabled();\n"
        "  {\n"
        "    auto& lp = last_path_state();\n"
        "    lp.tile_rows.store(static_cast<int>(kTileRows), std::memory_order_relaxed);\n"
        "    lp.intermediate.store(static_cast<int>(kIntermediate), std::memory_order_relaxed);\n"
        "    lp.bits_x2.store(F::kBitsX2, std::memory_order_relaxed);\n"
        "    lp.down_bits_x2.store(F::kDownBitsX2, std::memory_order_relaxed);\n"
        "    lp.codebook.store(F::kCodebook, std::memory_order_relaxed);\n"
        "    lp.fused_i8.store(fused_i8 ? 1 : 0, std::memory_order_relaxed);\n"
        "    lp.i8_decode.store(i8_decode ? 1 : 0, std::memory_order_relaxed);\n"
        "    const int pm = (kTileRows == 8) ? (i8_decode ? 4 : q4n_planes<F>()) : prefill_one_plane<F>();\n"
        "    lp.prefill_mode.store(pm, std::memory_order_relaxed);\n"
        "    int vcode = 0;\n"
        "    if (kTileRows == 8 && i8_decode) {\n"
        "      const int dv = q4n_decode_gemm_variant();\n"
        "      vcode = dv == 4 ? 2 : (dv == 5 ? 1 : 0);\n"
        "    } else if (kTileRows != 8 && pm == 4) {\n"
        "      const int pv = q4n_i8_gemm_variant();\n"
        "      vcode = pv == 5 ? 2 : (pv == 6 ? 1 : 0);\n"
        "    }\n"
        "    lp.variant.store(vcode, std::memory_order_relaxed);\n"
        "    lp.calls.fetch_add(1, std::memory_order_relaxed);\n"
        "  }\n"
        "  route<F><<<1, kRouteThreads, (3 * local_experts + 1) * sizeof(int), stream>>>(",
        "cu:record_last_path",
    )

    # (b) Guard unfused i8_operand<kIntermediate> and i8_operand<kIntermediate, true>
    text = replace_once(
        text,
        "            if (!fused_i8) {\n"
        "              i8_operand<kIntermediate>\n"
        "                  <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(\n"
        "                      table, operand, unscale, 1, 2);\n"
        "              C10_CUDA_KERNEL_LAUNCH_CHECK();\n"
        "            }\n"
        "            timer.mark(\"down_i8\");\n"
        "            launch_i8_gemm<Down, false>(p, max_tiles, stream);\n"
        "          }\n"
        "          break;\n"
        "        case 5:\n"
        "          if constexpr (F::kCodebook == 4) {\n"
        "            i8_operand<kIntermediate, true>\n"
        "                <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(\n"
        "                    table, operand, unscale, 1, 2);\n"
        "            C10_CUDA_KERNEL_LAUNCH_CHECK();\n"
        "            launch_gemm<Down, 5>(p, items, stream);\n"
        "          }\n"
        "          break;",
        "            if (!fused_i8) {\n"
        "              if constexpr (kIntermediate % 256 == 0) {\n"
        "                i8_operand<kIntermediate>\n"
        "                    <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(\n"
        "                        table, operand, unscale, 1, 2);\n"
        "                C10_CUDA_KERNEL_LAUNCH_CHECK();\n"
        "              } else {\n"
        "                TORCH_CHECK(false, \"a4nx-tp4: unfused i8_operand requires I % 256 == 0\");\n"
        "              }\n"
        "            }\n"
        "            timer.mark(\"down_i8\");\n"
        "            launch_i8_gemm<Down, false>(p, max_tiles, stream);\n"
        "          }\n"
        "          break;\n"
        "        case 5:\n"
        "          if constexpr (F::kCodebook == 4) {\n"
        "            if constexpr (kIntermediate % 256 == 0) {\n"
        "              i8_operand<kIntermediate, true>\n"
        "                  <<<warp_grid(assignments), 32 * kOperandWarps, 0, stream>>>(\n"
        "                      table, operand, unscale, 1, 2);\n"
        "              C10_CUDA_KERNEL_LAUNCH_CHECK();\n"
        "              launch_gemm<Down, 5>(p, items, stream);\n"
        "            } else {\n"
        "              TORCH_CHECK(false, \"a4nx-tp4: i8b down requires I % 256 == 0\");\n"
        "            }\n"
        "          }\n"
        "          break;",
        "cu:guard_unfused_i8_operand",
    )

    # Strip GLM/Qwen dispatch in run()
    text = replace_once(
        text,
        "  if (hidden == GlmFamily::kHidden &&\n"
        "      intermediate == GlmFamily::kIntermediate) {\n"
        "    if (bits_x2 == GlmFamily::kBitsX2) {\n"
        "      run_family<GlmFamily>(x, ids, ids64, weights, expert_map, map64,\n"
        "                            global_experts, pointers, metadata, local_experts,\n"
        "                            rows, topk, out, workspace, stream);\n"
        "      return;\n"
        "    }\n"
        "    if (bits_x2 == kGlmQ4NKey) {\n"
        "      run_family<GlmQ4NFamily>(x, ids, ids64, weights, expert_map, map64,\n"
        "                               global_experts, pointers, metadata, local_experts,\n"
        "                               rows, topk, out, workspace, stream);\n"
        "      return;\n"
        "    }\n"
        "    if (bits_x2 == kGlmQ4N6Key) {\n"
        "      run_family<GlmQ4N6Family>(x, ids, ids64, weights, expert_map, map64,\n"
        "                                global_experts, pointers, metadata, local_experts,\n"
        "                                rows, topk, out, workspace, stream);\n"
        "      return;\n"
        "    }\n"
        "    if (bits_x2 == kGlmQ4NXKey) {\n"
        "      run_family<GlmQ4NXFamily>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers, metadata,\n"
        "                                local_experts, rows, topk, out, workspace, stream);\n"
        "      return;\n"
        "    }\n"
        "    if (bits_x2 == kGlmQ4NX6Key) {\n"
        "      run_family<GlmQ4NX6Family>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers, metadata,\n"
        "                                 local_experts, rows, topk, out, workspace, stream);\n"
        "      return;\n"
        "    }\n"
        "    TORCH_CHECK(\n"
        "        bits_x2 == Glm35Family::kBitsX2,\n"
        "        \"EXL3 MoE prefill runs the GLM 5-bit or 3.5-bit family, not bits_x2 \",\n"
        "        bits_x2);\n"
        "    run_family<Glm35Family>(x, ids, ids64, weights, expert_map, map64,\n"
        "                            global_experts, pointers, metadata, local_experts,\n"
        "                            rows, topk, out, workspace, stream);\n"
        "    return;\n"
        "  }\n"
        "  TORCH_CHECK(hidden == QwenFamily::kHidden &&\n"
        "                  intermediate == QwenFamily::kIntermediate &&\n"
        "                  bits_x2 == QwenFamily::kBitsX2,\n"
        "              \"EXL3 MoE prefill run of an unserved shape or format\");\n"
        "  run_family<QwenFamily>(x, ids, ids64, weights, expert_map, map64,\n"
        "                         global_experts, pointers, metadata, local_experts,\n"
        "                         rows, topk, out, workspace, stream);",
        "  TORCH_CHECK(false, \"a4nx-tp4 prefill: unserved shape (\", hidden, \", \", intermediate, \")\");",
        "cu:strip_glm_qwen_run",
    )

    # Strip GLM dispatch in run_decode()
    text = replace_once(
        text,
        "  TORCH_CHECK(\n"
        "      hidden == GlmFamily::kHidden && intermediate == GlmFamily::kIntermediate,\n"
        "      \"EXL3 MoE decode tensor-core run of an unserved shape\");\n"
        "  if (bits_x2 == GlmFamily::kBitsX2) {\n"
        "    run_family<GlmDecodeFamily, kDownOnly>(\n"
        "        x, ids, ids64, weights, expert_map, map64, global_experts, pointers,\n"
        "        metadata, local_experts, rows, topk, out, workspace, stream,\n"
        "        activated_down);\n"
        "    return;\n"
        "  }\n"
        "  if (bits_x2 == kGlmQ4NKey) {\n"
        "    // Q4N serves the full tensor-core mode only: the mixed role modes run a scalar mul1 decode.\n"
        "    TORCH_CHECK(!kDownOnly && activated_down == nullptr,\n"
        "                \"EXL3 Q4N MoE decode serves the full tensor-core mode only\");\n"
        "    run_family<GlmQ4NDecodeFamily, false>(\n"
        "        x, ids, ids64, weights, expert_map, map64, global_experts, pointers,\n"
        "        metadata, local_experts, rows, topk, out, workspace, stream, nullptr);\n"
        "    return;\n"
        "  }\n"
        "  if (bits_x2 == kGlmQ4N6Key) {\n"
        "    TORCH_CHECK(!kDownOnly && activated_down == nullptr,\n"
        "                \"EXL3 Q4N MoE decode serves the full tensor-core mode only\");\n"
        "    run_family<GlmQ4N6DecodeFamily, false>(\n"
        "        x, ids, ids64, weights, expert_map, map64, global_experts, pointers,\n"
        "        metadata, local_experts, rows, topk, out, workspace, stream, nullptr);\n"
        "    return;\n"
        "  }\n"
        "  if (bits_x2 == kGlmQ4NXKey || bits_x2 == kGlmQ4NX6Key) {\n"
        "    TORCH_CHECK(!kDownOnly && activated_down == nullptr,\n"
        "                \"EXL3 Q4N MoE decode serves the full tensor-core mode only\");\n"
        "    if (bits_x2 == kGlmQ4NXKey)\n"
        "      run_family<GlmQ4NXDecodeFamily, false>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers,\n"
        "                                             metadata, local_experts, rows, topk, out, workspace, stream, nullptr);\n"
        "    else\n"
        "      run_family<GlmQ4NX6DecodeFamily, false>(x, ids, ids64, weights, expert_map, map64, global_experts, pointers,\n"
        "                                              metadata, local_experts, rows, topk, out, workspace, stream, nullptr);\n"
        "    return;\n"
        "  }\n"
        "  TORCH_CHECK(\n"
        "      bits_x2 == Glm35Family::kBitsX2,\n"
        "      \"EXL3 MoE decode runs the GLM 5-bit or 3.5-bit family, not bits_x2 \",\n"
        "      bits_x2);\n"
        "  run_family<Glm35DecodeFamily, kDownOnly>(\n"
        "      x, ids, ids64, weights, expert_map, map64, global_experts, pointers,\n"
        "      metadata, local_experts, rows, topk, out, workspace, stream,\n"
        "      activated_down);",
        "  TORCH_CHECK(false, \"a4nx-tp4 decode: unserved shape (\", hidden, \", \", intermediate, \")\");",
        "cu:strip_glm_run_decode",
    )

    # Strip GLM instantiations from moe_out_decode_tc hybrid arms and moe_decode_tc_projection
    text = replace_once(
        text,
        "    case DecodeTcMode::kDown:\n"
        "    case DecodeTcMode::kGateDown:\n"
        "    case DecodeTcMode::kUpDown: {\n"
        "      TORCH_CHECK(bits_x2 == moe_prefill::GlmFamily::kBitsX2 ||\n"
        "                      bits_x2 == moe_prefill::Glm35Family::kBitsX2,\n"
        "                  \"EXL3 MoE hybrid decode requires a GLM format\");\n"
        "      const double limit = bits_x2 == moe_prefill::GlmFamily::kBitsX2\n"
        "                               ? moe_prefill::GlmFamily::kSwigluLimit\n"
        "                               : moe_prefill::Glm35Family::kSwigluLimit;\n"
        "      if (mode == DecodeTcMode::kDown) {\n"
        "        moe_out_decode_tc_down(x, topk_ids, topk_weights, packed_ptrs,\n"
        "                               packed_meta, expert_map, intermediate_size,\n"
        "                               bits_x2, out, workspace, limit);\n"
        "      } else {\n"
        "        moe_out_decode_tc_mixed(x, topk_ids, topk_weights, packed_ptrs,\n"
        "                                packed_meta, expert_map, intermediate_size,\n"
        "                                bits_x2, out, workspace, limit,\n"
        "                                mode == DecodeTcMode::kGateDown);\n"
        "      }\n"
        "      return;\n"
        "    }",
        "    case DecodeTcMode::kDown:\n"
        "    case DecodeTcMode::kGateDown:\n"
        "    case DecodeTcMode::kUpDown:\n"
        "      TORCH_CHECK(false, \"a4nx-tp4: full decode mode only\");",
        "cu:strip_glm_hybrid_decode",
    )
    text = replace_once(
        text,
        "  if (bits_x2 == moe_prefill::GlmFamily::kBitsX2) {\n"
        "    moe_prefill::run_projection<moe_prefill::GlmDecodeFamily>(\n"
        "        xptr, topk_ids.data_ptr(), ids64, expert_map.data_ptr(), map64,\n"
        "        expert_map.numel(), packed_ptrs.data_ptr<int64_t>(),\n"
        "        packed_meta.data_ptr<int64_t>(), experts, rows, topk, projection,\n"
        "        operand_region, unscale, table, out_assignment, stream);\n"
        "    return;\n"
        "  }\n"
        "  moe_prefill::run_projection<moe_prefill::Glm35DecodeFamily>(\n"
        "      xptr, topk_ids.data_ptr(), ids64, expert_map.data_ptr(), map64,\n"
        "      expert_map.numel(), packed_ptrs.data_ptr<int64_t>(),\n"
        "      packed_meta.data_ptr<int64_t>(), experts, rows, topk, projection,\n"
        "      operand_region, unscale, table, out_assignment, stream);",
        "  (void)xptr; (void)operand_region; (void)ids64; (void)map64; (void)stream;\n"
        "  TORCH_CHECK(false, \"a4nx-tp4: mixed decode projection is not built\");",
        "cu:strip_glm_projection",
    )

    # (e) Add set_modes and last_path implementations at the end of namespace exl3
    text = replace_once(
        text,
        "\n}  // namespace exl3",
        "\nvoid set_modes(const std::string& act, const std::string& variant) {\n"
        "  if (act == \"i8\") {\n"
        "    moe_prefill::runtime_prefill_mode().store(4, std::memory_order_relaxed);\n"
        "    moe_prefill::runtime_decode_i8().store(1, std::memory_order_relaxed);\n"
        "  } else if (act == \"fp16\") {\n"
        "    moe_prefill::runtime_prefill_mode().store(1, std::memory_order_relaxed);\n"
        "    moe_prefill::runtime_decode_i8().store(0, std::memory_order_relaxed);\n"
        "  } else {\n"
        "    TORCH_CHECK(false, \"a4nx-tp4: act must be i8 or fp16, got \", act);\n"
        "  }\n"
        "  if (variant.empty() || variant == \"base\") {\n"
        "    moe_prefill::runtime_i8_gemm_variant().store(0, std::memory_order_relaxed);\n"
        "    moe_prefill::runtime_decode_gemm_variant().store(0, std::memory_order_relaxed);\n"
        "  } else if (variant == \"t2c4\") {\n"
        "    moe_prefill::runtime_i8_gemm_variant().store(5, std::memory_order_relaxed);\n"
        "    moe_prefill::runtime_decode_gemm_variant().store(4, std::memory_order_relaxed);\n"
        "  } else if (variant == \"t1c4\") {\n"
        "    moe_prefill::runtime_i8_gemm_variant().store(6, std::memory_order_relaxed);\n"
        "    moe_prefill::runtime_decode_gemm_variant().store(5, std::memory_order_relaxed);\n"
        "  } else {\n"
        "    TORCH_CHECK(false, \"a4nx-tp4: variant must be base, t2c4 or t1c4, got \", variant);\n"
        "  }\n"
        "}\n\n"
        "std::string last_path() {\n"
        "  const auto& lp = moe_prefill::last_path_state();\n"
        "  const int vcode = lp.variant.load(std::memory_order_relaxed);\n"
        "  const char* vstr = vcode == 2 ? \"t2c4\" : (vcode == 1 ? \"t1c4\" : \"base\");\n"
        "  return std::string(\"{\\\"tile_rows\\\":\") + std::to_string(lp.tile_rows.load(std::memory_order_relaxed)) +\n"
        "         \",\\\"intermediate\\\":\" + std::to_string(lp.intermediate.load(std::memory_order_relaxed)) +\n"
        "         \",\\\"bits_x2\\\":\" + std::to_string(lp.bits_x2.load(std::memory_order_relaxed)) +\n"
        "         \",\\\"down_bits_x2\\\":\" + std::to_string(lp.down_bits_x2.load(std::memory_order_relaxed)) +\n"
        "         \",\\\"codebook\\\":\" + std::to_string(lp.codebook.load(std::memory_order_relaxed)) +\n"
        "         \",\\\"fused_i8\\\":\" + std::to_string(lp.fused_i8.load(std::memory_order_relaxed)) +\n"
        "         \",\\\"i8_decode\\\":\" + std::to_string(lp.i8_decode.load(std::memory_order_relaxed)) +\n"
        "         \",\\\"prefill_mode\\\":\" + std::to_string(lp.prefill_mode.load(std::memory_order_relaxed)) +\n"
        "         \",\\\"variant\\\":\\\"\" + vstr + \"\\\"\" +\n"
        "         \",\\\"calls\\\":\" + std::to_string(lp.calls.load(std::memory_order_relaxed)) + \"}\";\n"
        "}\n\n"
        "}  // namespace exl3",
        "cu:impl_set_modes_last_path",
    )
    return text


def apply_patch(src_dir: Path, dst_dir: Path) -> dict[str, str]:
    """Copy vendored csrc -> dst_dir and apply all anchor-checked patches. Returns sha256 map."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in CSRC_FILES:
        src = src_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"missing vendored source: {src}")
        shutil.copy2(src, dst_dir / name)

    patchers = {
        "moe_prefill.h": patch_moe_prefill_h,
        "module_a4nx.cpp": patch_module_a4nx_cpp,
        "moe_prefill.cu": patch_moe_prefill_cu,
    }
    hashes = {}
    for name in CSRC_FILES:
        path = dst_dir / name
        if name in patchers:
            patched = patchers[name](path.read_text(encoding="utf-8"))
            path.write_text(patched, encoding="utf-8")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apply anchor-checked TP4 A4NX patches")
    ap.add_argument("--src", type=Path, default=VENDOR_CSRC)
    ap.add_argument("--dst", type=Path, required=True)
    args = ap.parse_args(argv)
    hashes = apply_patch(args.src, args.dst)
    print(json.dumps({"src": str(args.src), "dst": str(args.dst), "sha256": hashes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
