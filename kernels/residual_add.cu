#include "common.h"

// Contract
//   out[i] = x[i] + residual[i]       for every element
//   x, residual: BF16, same shape [num_tokens, hidden], contiguous
//   out:         BF16, same shape, preallocated by the wrapper
//
// Your kernel goes here (you write it):
//   __global__ void residual_add_kernel(...)

torch::Tensor residual_add(const torch::Tensor& x, const torch::Tensor& residual) {
  CHECK_INPUT(x);
  CHECK_INPUT(residual);
  CHECK_DTYPE(x, at::kBFloat16);
  CHECK_DTYPE(residual, at::kBFloat16);
  TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual must have the same shape");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto out = torch::empty_like(x);

  // Pointers for your kernel:
  //   reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>())
  //   reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>())
  // Launch on `stream`, then check errors with C10_CUDA_KERNEL_LAUNCH_CHECK().
  (void)stream;
  NOT_IMPLEMENTED("residual_add");
  return out;
}
