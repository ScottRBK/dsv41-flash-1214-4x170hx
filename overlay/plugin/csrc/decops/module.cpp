// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

namespace decops {

void fused_gate_route_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    c10::optional<torch::Tensor> bias_vl,
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> row_live,
    torch::Tensor part_buf,
    torch::Tensor logits_f64,
    torch::Tensor locks,
    torch::Tensor out_weights,
    torch::Tensor out_ids,
    int64_t top_k,
    int64_t sentinel_lo,
    int64_t sentinel_hi,
    double scale,
    double eps);

void fast_route_cuda(
    torch::Tensor logits,
    torch::Tensor bias,
    c10::optional<torch::Tensor> bias_vl,
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> row_live,
    torch::Tensor out_weights,
    torch::Tensor out_ids,
    int64_t top_k,
    int64_t sentinel_lo,
    int64_t sentinel_hi,
    double scale,
    double eps,
    bool fp64_weights);

void wo_a_grouped_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor scale,
    torch::Tensor out,
    torch::Tensor part_buf,
    torch::Tensor locks);

int64_t mhc_prenorm_hb_for(int64_t M, int64_t hidden);

void mhc_post_prenorm_cuda(
    torch::Tensor x,
    torch::Tensor res,
    torch::Tensor post,
    torch::Tensor comb,
    torch::Tensor fn,
    torch::Tensor rc,
    torch::Tensor mix,
    torch::Tensor sqr,
    bool has_post,
    bool bf16_x3);

void mhc_finish_v2_fp32_cuda(
    torch::Tensor mix,
    torch::Tensor sqr,
    torch::Tensor hc_scale,
    torch::Tensor hc_base,
    torch::Tensor rc,
    torch::Tensor pre_in,
    torch::Tensor nw,
    torch::Tensor post,
    torch::Tensor comb,
    torch::Tensor next_pre,
    torch::Tensor layer_input,
    double rms_eps,
    double hc_eps,
    double hc_post_mult_value,
    double norm_eps,
    int64_t sinkhorn_repeat,
    bool has_pre_in,
    bool has_norm,
    int64_t part);

void mhc_glu_post_prenorm_cuda(
    torch::Tensor x,
    torch::Tensor res,
    torch::Tensor post,
    torch::Tensor comb,
    torch::Tensor fn,
    torch::Tensor rc,
    torch::Tensor mix,
    torch::Tensor sqr,
    bool has_post,
    bool round_mix,
    bool fp64_acc);

void bf16_thin_gemm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor out);

}  // namespace decops

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_gate_route", &decops::fused_gate_route_cuda,
          "Single-launch sm_80 FP64-exact fused MoE Gate + Top-K Route (M <= 64)");
    m.def("fast_route", &decops::fast_route_cuda,
          "Warp-register sm_80 exact-IEEE Top-K Route from FP32 logits");
    m.def("wo_a_grouped", &decops::wo_a_grouped_cuda,
          "Optimized sm_80 grouped MXFP8 wo_a GEMM (decode split-K + prefill)");
    m.def("mhc_prenorm_hb_for", &decops::mhc_prenorm_hb_for,
          "Select hidden block size HB for mhc_post_prenorm");
    m.def("mhc_post_prenorm", &decops::mhc_post_prenorm_cuda,
          "Optimized sm_80 bf16x3 mHC post + prenorm GEMM (Kernel A)");
    m.def("mhc_finish_v2_fp32", &decops::mhc_finish_v2_fp32_cuda,
          "Native sm_80 CUDA mHC delayed finish v2 FP32 (PART 0/1/2, decode + prefill)");
    m.def("mhc_glu_post_prenorm", &decops::mhc_glu_post_prenorm_cuda,
          "Native sm_80 CUDA SIMT mHC post + prenorm decode (M <= 64)");
    m.def("bf16_thin_gemm", &decops::bf16_thin_gemm_cuda,
          "Skinny-M sm_80 BF16 -> FP32/BF16 Thin GEMM for lm_head & markov_w2");
}
