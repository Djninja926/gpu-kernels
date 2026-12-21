"""Every kernel vs its PyTorch reference.

Run on a GPU machine:  pytest tests -q
Kernels that still say "not implemented yet" are reported as skipped.
"""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU (CUDA or ROCm)", allow_module_level=True)

import cuda_hip_kernels as chk
from cuda_hip_kernels import reference as ref

DEVICE = "cuda"  # also correct on ROCm builds of PyTorch
TOKENS = [1, 7, 128, 1000]
HIDDEN = [2056, 4096, 5120, 8192]  # 2056 = 8 * 257 catches tail handling bugs


def run_or_skip(fn, *args):
    try:
        return fn(*args)
    except RuntimeError as e:
        if "not implemented yet" in str(e):
            pytest.skip(str(e).splitlines()[0])
        raise


def assert_fp8_close(out: torch.Tensor, expected: torch.Tensor, max_code_diff: int = 1):
    """FP8 values may differ by at most one representable step (rounding at a tie)."""
    assert out.dtype == expected.dtype
    diff = (out.view(torch.uint8).int() - expected.view(torch.uint8).int()).abs()
    assert diff.max().item() <= max_code_diff, f"max FP8 code difference {diff.max().item()}"


def make(shape, dtype=torch.bfloat16):
    return torch.randn(shape, device=DEVICE, dtype=dtype)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_residual_add(tokens, hidden):
    x, r = make((tokens, hidden)), make((tokens, hidden))
    out = run_or_skip(chk.residual_add, x, r)
    torch.testing.assert_close(out, ref.residual_add(x, r), atol=0, rtol=0)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_rmsnorm(tokens, hidden):
    x, w = make((tokens, hidden)), make((hidden,))
    out = run_or_skip(chk.rmsnorm, x, w, 1e-6)
    torch.testing.assert_close(out, ref.rmsnorm(x, w, 1e-6), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_fp8_quant(tokens, hidden):
    x = make((tokens, hidden)) * 50
    scale = torch.tensor([0.25], device=DEVICE, dtype=torch.float32)
    out = run_or_skip(chk.fp8_quant, x, scale)
    assert_fp8_close(out, ref.fp8_quant(x, scale, chk.fp8_dtype()))


@pytest.mark.parametrize("tokens", [1, 37, 512])
def test_kv_cache_write(tokens):
    heads, head_size, block_size = 8, 128, 16
    num_blocks = (tokens + block_size - 1) // block_size + 4
    key, value = make((tokens, heads, head_size)), make((tokens, heads, head_size))
    slots = torch.randperm(num_blocks * block_size, device=DEVICE)[:tokens]
    slots[::5] = -1  # some padding tokens
    kc = torch.zeros((num_blocks, block_size, heads, head_size), device=DEVICE, dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    kc_ref, vc_ref = kc.clone(), vc.clone()

    run_or_skip(chk.kv_cache_write, key, value, kc, vc, slots)
    ref.kv_cache_write(key, value, kc_ref, vc_ref, slots)
    assert torch.equal(kc, kc_ref)
    assert torch.equal(vc, vc_ref)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_fused_add_rmsnorm_quant(tokens, hidden):
    x, r, w = make((tokens, hidden)), make((tokens, hidden)), make((hidden,))
    scale = torch.tensor([0.02], device=DEVICE, dtype=torch.float32)
    r_ref = r.clone()

    out = run_or_skip(chk.fused_add_rmsnorm_quant, x, r, w, scale, 1e-6)
    expected = ref.fused_add_rmsnorm_quant(x, r_ref, w, scale, 1e-6, chk.fp8_dtype())
    torch.testing.assert_close(r, r_ref, atol=0, rtol=0)  # residual updated in place
    assert_fp8_close(out, expected)
