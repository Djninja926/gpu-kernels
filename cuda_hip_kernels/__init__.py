"""Python entry point for the kernels.

    import cuda_hip_kernels as chk
    out = chk.rmsnorm(x, weight, 1e-6)

Each function calls the compiled extension (cuda_hip_kernels._C).
The PyTorch reference versions live in cuda_hip_kernels.reference.
"""

import torch

from . import reference  # noqa: F401
from ._C import (  # noqa: F401
    fp8_quant as _fp8_quant,
    fused_add_rmsnorm_quant as _fused_add_rmsnorm_quant,
    kv_cache_write,
    residual_add,
    rmsnorm,
)


def fp8_dtype() -> torch.dtype:
    """FP8 E4M3 type used by this GPU.

    MI300X (gfx942) uses the "fnuz" variant (max 240). NVIDIA GPUs and
    newer AMD GPUs use the OCP "fn" variant (max 448).
    """
    if torch.version.hip is not None:
        arch = torch.cuda.get_device_properties(0).gcnArchName
        if "gfx94" in arch:
            return torch.float8_e4m3fnuz
    return torch.float8_e4m3fn


def fp8_quant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return _fp8_quant(x, scale, fp8_dtype())


def fused_add_rmsnorm_quant(x, residual, weight, scale, eps: float = 1e-6):
    """residual += x (in place); returns fp8(rmsnorm(residual) * weight / scale)."""
    return _fused_add_rmsnorm_quant(x, residual, weight, scale, eps, fp8_dtype())
