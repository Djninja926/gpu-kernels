#include "common.h"

// Contract (one kernel doing what residual_add -> rmsnorm -> fp8_quant do in three)
//   residual[t][j] = x[t][j] + residual[t][j]           (written back in place)
//   rms            = sqrt( (1/H) * sum_j residual[t][j]^2 + eps )
//   out[t][j]      = fp8( clamp( residual[t][j] / rms * weight[j] / scale, -FP8_MAX, FP8_MAX ) )
//   x:        BF16 [num_tokens, H]
//   residual: BF16 [num_tokens, H], updated in place (the next layer needs it)
//   weight:   BF16 [H]
//   scale:    FP32, one element
//   out:      FP8 E4M3 [num_tokens, H]; dtype as in fp8_quant.cu
//
//   Rounding note: the sum should be rounded to BF16 before the norm, exactly
//   like the unfused chain, so results match the reference.
//
// Your kernel goes here (you write it):
//   __global__ void fused_add_rmsnorm_quant_kernel(...)

torch::Tensor fused_add_rmsnorm_quant(const torch::Tensor& x, torch::Tensor& residual,
                                      const torch::Tensor& weight, const torch::Tensor& scale,
                                      double eps, at::ScalarType out_dtype) {
  CHECK_INPUT(x);
  CHECK_INPUT(residual);
  CHECK_INPUT(weight);
  CHECK_INPUT(scale);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(residual, at::kBFloat16);
  CHECK_DTYPE(weight, at::kBFloat16);
  CHECK_DTYPE(scale, at::kFloat);
  TORCH_CHECK(x.dim() == 2 && x.sizes() == residual.sizes(), "x and residual must be [num_tokens, hidden]");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), "weight must be [hidden]");
  TORCH_CHECK(scale.numel() == 1, "scale must have one element");
  TORCH_CHECK(out_dtype == at::kFloat8_e4m3fn || out_dtype == at::kFloat8_e4m3fnuz,
              "out_dtype must be float8_e4m3fn or float8_e4m3fnuz");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty(x.sizes(), x.options().dtype(out_dtype));

  (void)stream; (void)eps;
  NOT_IMPLEMENTED("fused_add_rmsnorm_quant");
  return out;
}
