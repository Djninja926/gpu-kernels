#pragma once

// Shared includes and input checks for the host wrappers.
// Kernels themselves should use raw pointers and plain types, not torch types.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>  // __nv_bfloat16; becomes hip_bf16.h on ROCm builds

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be on the GPU")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_DTYPE(x, t) TORCH_CHECK((x).scalar_type() == (t), #x " has the wrong dtype")
#define CHECK_INPUT(x) \
  CHECK_CUDA(x);       \
  CHECK_CONTIGUOUS(x)

// Placeholder until the kernel is written. Tests treat this message as "not implemented".
#define NOT_IMPLEMENTED(name) TORCH_CHECK(false, name ": not implemented yet")
