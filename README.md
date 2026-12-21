# CUDA and HIP Kernels

Hand-written GPU kernels for LLM inference, written in CUDA, ported to HIP for AMD GPUs, and measured against hardware memory bandwidth limits.

**Status:** in progress (winter 2026-27). Results will appear here as each kernel is optimized.

## Kernels

| Kernel | What it does |
| --- | --- |
| `residual_add` | `out = x + residual` |
| `rmsnorm` | Root-mean-square normalization per token, with a learned weight |
| `fp8_quant` | BF16 to FP8 (E4M3) with a per-tensor scale |
| `kv_cache_write` | Writes each token's K and V into a paged KV cache through a slot mapping |
| `fused_add_rmsnorm_quant` | Residual add + RMSNorm + FP8 quantize in one kernel |

All five are memory-bound, so each is scored by achieved bandwidth as a percentage of the GPU's peak.

## Build and test (Linux, NVIDIA or AMD GPU)

```bash
pip install -r requirements-dev.txt
export TORCH_CUDA_ARCH_LIST="9.0"        # H100; use 8.9 for RTX 4090
# export PYTORCH_ROCM_ARCH="gfx942"      # MI300X
pip install -e . --no-build-isolation
pytest tests -q
python bench/bench.py --kernel all --label baseline
```

## Results

Coming soon: bandwidth vs token count for each optimization step, on NVIDIA and AMD.

## License

MIT
