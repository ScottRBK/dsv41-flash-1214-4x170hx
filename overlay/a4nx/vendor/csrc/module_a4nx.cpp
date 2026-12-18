// [a4nx-ds41] Op registration for Alex Brandes's tensor-core EXL3 MoE kernels (moe_prefill.cu, Apache-2.0),
// instantiated for DeepSeek V4.1 Flash TP3 by patch_ds41.py. Library _a4nx_ds41_C, so it loads beside the image's
// _dsv41_tc_moe_C / _dsv41_mm_try / _dsv41_mm_v2try / exllamav3_ext without a name clash. Bench use only.
#include <torch/library.h>
#include <torch/types.h>
#include "moe_prefill.h"

namespace exl3 {
// moe_out_decode_tc's mixed role modes (VLLM_EXL3_MOE_DECODE_TC_MODE != full) call into his scalar spine (moe.cu),
// which this bench does not build. The full mode, the only one A4NX serves, never reaches these.
void moe_out_decode_tc_down(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                            const torch::Tensor&, const torch::Tensor&, int64_t, int64_t, torch::Tensor&,
                            torch::Tensor&, double) {
  TORCH_CHECK(false, "a4nx-ds41: VLLM_EXL3_MOE_DECODE_TC_MODE must be full (mixed modes are not built)");
}
void moe_out_decode_tc_mixed(const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                             const torch::Tensor&, const torch::Tensor&, int64_t, int64_t, torch::Tensor&,
                             torch::Tensor&, double, bool) {
  TORCH_CHECK(false, "a4nx-ds41: VLLM_EXL3_MOE_DECODE_TC_MODE must be full (mixed modes are not built)");
}
}  // namespace exl3

TORCH_LIBRARY(_a4nx_ds41_C, m) {
  m.def("moe_out_prefill(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor packed_ptrs, Tensor packed_meta, "
        "Tensor expert_map, int intermediate_size, int bits_x2, Tensor(a!) out, Tensor(b!) workspace) -> ()");
  m.def("moe_out_decode_tc(Tensor x, Tensor topk_ids, Tensor topk_weights, Tensor packed_ptrs, Tensor packed_meta, "
        "Tensor expert_map, int intermediate_size, int bits_x2, Tensor(a!) out, Tensor(b!) workspace) -> ()");
  m.def("moe_workspace_size_prefill(int max_rows, int hidden_size, int intermediate_size, int topk, "
        "int local_experts) -> int", &exl3::moe_workspace_size_prefill);
  m.def("moe_workspace_size_decode_tc(int max_rows, int hidden_size, int intermediate_size, int topk, "
        "int local_experts) -> int", &exl3::moe_workspace_size_decode_tc);
}

TORCH_LIBRARY_IMPL(_a4nx_ds41_C, CUDA, m) {
  m.impl("moe_out_prefill", &exl3::moe_out_prefill);
  m.impl("moe_out_decode_tc", &exl3::moe_out_decode_tc);
}
