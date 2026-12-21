"""PyTorch reference implementations.

These are the ground truth for tests and the "torch" baseline in benchmarks.
They follow the same contracts as the comments at the top of each kernels/*.cu file.
"""

import torch


def residual_add(x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return x + residual


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(x.dtype)


def fp8_quant(x: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    fp8_max = torch.finfo(out_dtype).max
    return (x.float() / scale).clamp(-fp8_max, fp8_max).to(out_dtype)


def kv_cache_write(key, value, key_cache, value_cache, slot_mapping) -> None:
    block_size = key_cache.shape[1]
    valid = slot_mapping >= 0
    slots = slot_mapping[valid]
    blocks = slots // block_size
    offsets = slots % block_size
    key_cache[blocks, offsets] = key[valid]
    value_cache[blocks, offsets] = value[valid]


def fused_add_rmsnorm_quant(x, residual, weight, scale, eps: float, out_dtype: torch.dtype):
    """residual += x (in place, rounded to BF16); returns FP8 output.

    Unlike the unfused chain, the normalized value is not rounded to BF16
    before quantizing.
    """
    residual.add_(x)
    rf = residual.float()
    inv_rms = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = rf * inv_rms * weight.float()
    fp8_max = torch.finfo(out_dtype).max
    return (normed / scale).clamp(-fp8_max, fp8_max).to(out_dtype)


def unfused_chain(x, residual, weight, scale, eps: float, out_dtype: torch.dtype):
    """The three-kernel version the fused kernel replaces (used as a benchmark baseline)."""
    new_residual = residual_add(x, residual)
    normed = rmsnorm(new_residual, weight, eps)
    return fp8_quant(normed, scale, out_dtype), new_residual
