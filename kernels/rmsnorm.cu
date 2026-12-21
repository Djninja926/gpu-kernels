#include "common.h"

// Contract (per row t, hidden size H)
//   rms        = sqrt( (1/H) * sum_j x[t][j]^2  + eps )
//   out[t][j]  = (x[t][j] / rms) * weight[j]
//   x:      BF16 [num_tokens, H], contiguous
//   weight: BF16 [H]
//   out:    BF16 [num_tokens, H], preallocated by the wrapper
//   Accumulate the sum of squares in FP32.
//
// Your kernel goes here (you write it):
//   __global__ void rmsnorm_kernel(...)

torch::Tensor rmsnorm(const torch::Tensor& x, const torch::Tensor& weight, double eps) {
  CHECK_INPUT(x);
  CHECK_INPUT(weight);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(weight, at::kBFloat16);
  TORCH_CHECK(x.dim() == 2, "x must be [num_tokens, hidden]");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), "weight must be [hidden]");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty_like(x);

  const int64_t num_tokens = x.size(0);
  const int64_t hidden = x.size(1);
  (void)stream; (void)num_tokens; (void)hidden; (void)eps;
  NOT_IMPLEMENTED("rmsnorm");
  return out;
}
