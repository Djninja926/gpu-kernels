"""Builds the kernels as a PyTorch extension: cuda_hip_kernels._C.

On a CUDA build of PyTorch this compiles with nvcc. On a ROCm build, PyTorch
converts the .cu sources to HIP automatically and compiles with hipcc.

Build:  pip install -e . --no-build-isolation
Faster: set TORCH_CUDA_ARCH_LIST (e.g. "9.0" for H100, "8.9" for RTX 4090)
        or PYTORCH_ROCM_ARCH="gfx942" for MI300X before building.
"""

from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

IS_ROCM = torch.version.hip is not None

sources = [
    "kernels/bindings.cpp",
    "kernels/residual_add.cu",
    "kernels/rmsnorm.cu",
    "kernels/fp8_quant.cu",
    "kernels/kv_cache_write.cu",
    "kernels/fused_add_rmsnorm_quant.cu",
]

# The "nvcc" key is passed to hipcc on ROCm builds.
gpu_flags = ["-O3"]
if not IS_ROCM:
    # Keeps source line info in the binary so Nsight Compute can map
    # metrics back to lines of your kernel. No effect on speed.
    gpu_flags.append("-lineinfo")

setup(
    name="cuda_hip_kernels",
    version="0.1.0",
    packages=["cuda_hip_kernels"],
    ext_modules=[
        CUDAExtension(
            name="cuda_hip_kernels._C",
            sources=sources,
            extra_compile_args={"cxx": ["-O3"], "nvcc": gpu_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
