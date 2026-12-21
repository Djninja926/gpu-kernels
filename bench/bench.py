"""Benchmark every kernel against its PyTorch baseline and the hardware limit.

All kernels here are memory-bound, so the score is achieved bandwidth:
    bandwidth = bytes moved / time,   % of peak = bandwidth / GPU peak bandwidth

Usage (on a GPU machine):
    python bench/bench.py --kernel rmsnorm --label rmsnorm-v1-vectorized
    python bench/bench.py --kernel all --label baseline --compile

Every run appends rows to results/<gpu>/results.csv with the git commit and label,
so the history of each optimization step survives files being overwritten.
"""

import argparse
import csv
import datetime
import re
import subprocess
from pathlib import Path

import torch

import cuda_hip_kernels as chk
from cuda_hip_kernels import reference as ref

REPO = Path(__file__).resolve().parent.parent
BF16 = 2  # bytes per element

# Approximate peak memory bandwidth in GB/s from vendor specs.
# Most specific names first. Override with --peak-gbps if your GPU is missing or differs.
PEAK_GBPS = [
    ("H100 NVL", 3900),
    ("H100 PCIe", 2000),
    ("H100", 3350),  # H100 SXM reports as "H100 80GB HBM3"
    ("H200", 4800),
    ("A100-SXM4-80GB", 2039),
    ("A100 80GB PCIe", 1935),
    ("A100", 1555),
    ("L40S", 864),
    ("RTX 5090", 1792),
    ("RTX 4090", 1008),
    ("MI355X", 8000),
    ("MI325X", 6000),
    ("MI300X", 5300),
]

TOKENS = [1, 16, 128, 512, 2048, 4096, 8192, 16384]
HIDDEN = [4096, 8192]
KV_HEADS, HEAD_SIZE, BLOCK_SIZE = 8, 128, 16
EPS = 1e-6


def gpu_peak_gbps(name: str, override: float | None) -> float | None:
    if override:
        return override
    for key, gbps in PEAK_GBPS:
        if key in name:
            return gbps
    return None


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=REPO) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def time_us(fn, warmup: int, iters: int, flush: torch.Tensor) -> float:
    """Median GPU time of fn() in microseconds, clearing the cache before each run."""
    for _ in range(warmup):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        flush.zero_()  # evicts the previous run's data from L2 / Infinity Cache
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    return times[len(times) // 2]


def cases(kernel: str, tokens: int, hidden: int, use_compile: bool):
    """Yields (impl_name, fn, bytes_moved) for one kernel and shape."""
    dev = "cuda"
    fp8 = chk.fp8_dtype()
    maybe_compile = (lambda f: torch.compile(f)) if use_compile else None

    if kernel == "residual_add":
        x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16)
        r = torch.randn_like(x)
        nbytes = 3 * tokens * hidden * BF16
        yield "ours", lambda: chk.residual_add(x, r), nbytes
        yield "torch", lambda: ref.residual_add(x, r), nbytes
        if maybe_compile:
            f = maybe_compile(ref.residual_add)
            yield "torch.compile", lambda: f(x, r), nbytes

    elif kernel == "rmsnorm":
        x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16)
        w = torch.randn(hidden, device=dev, dtype=torch.bfloat16)
        nbytes = 2 * tokens * hidden * BF16 + hidden * BF16
        yield "ours", lambda: chk.rmsnorm(x, w, EPS), nbytes
        yield "torch", lambda: ref.rmsnorm(x, w, EPS), nbytes
        if maybe_compile:
            f = maybe_compile(ref.rmsnorm)
            yield "torch.compile", lambda: f(x, w, EPS), nbytes

    elif kernel == "fp8_quant":
        x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16)
        s = torch.tensor([0.25], device=dev, dtype=torch.float32)
        nbytes = tokens * hidden * (BF16 + 1)
        yield "ours", lambda: chk.fp8_quant(x, s), nbytes
        yield "torch", lambda: ref.fp8_quant(x, s, fp8), nbytes
        if maybe_compile:
            f = maybe_compile(ref.fp8_quant)
            yield "torch.compile", lambda: f(x, s, fp8), nbytes

    elif kernel == "kv_cache_write":
        # `hidden` is unused here; the shape is set by heads and head size.
        key = torch.randn(tokens, KV_HEADS, HEAD_SIZE, device=dev, dtype=torch.bfloat16)
        value = torch.randn_like(key)
        num_blocks = (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE + 1
        kc = torch.zeros(num_blocks, BLOCK_SIZE, KV_HEADS, HEAD_SIZE, device=dev, dtype=torch.bfloat16)
        vc = torch.zeros_like(kc)
        slots = torch.randperm(num_blocks * BLOCK_SIZE, device=dev)[:tokens]
        nbytes = 4 * tokens * KV_HEADS * HEAD_SIZE * BF16 + tokens * 8
        yield "ours", lambda: chk.kv_cache_write(key, value, kc, vc, slots), nbytes
        yield "torch", lambda: ref.kv_cache_write(key, value, kc, vc, slots), nbytes

    elif kernel == "fused_add_rmsnorm_quant":
        x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16)
        r = torch.randn_like(x)
        w = torch.randn(hidden, device=dev, dtype=torch.bfloat16)
        s = torch.tensor([0.02], device=dev, dtype=torch.float32)
        # Minimum traffic: read x and residual, write residual and FP8 output.
        nbytes = 3 * tokens * hidden * BF16 + tokens * hidden + hidden * BF16
        yield "ours", lambda: chk.fused_add_rmsnorm_quant(x, r, w, s, EPS), nbytes
        # Baseline: the three-kernel chain, scored against the same minimum traffic.
        yield "torch unfused", lambda: ref.unfused_chain(x, r, w, s, EPS, fp8), nbytes
        if maybe_compile:
            f = maybe_compile(ref.unfused_chain)
            yield "torch.compile", lambda: f(x, r, w, s, EPS, fp8), nbytes


KERNELS = ["residual_add", "rmsnorm", "fp8_quant", "kv_cache_write", "fused_add_rmsnorm_quant"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", default="all", choices=["all"] + KERNELS)
    p.add_argument("--label", default="unlabeled", help="e.g. rmsnorm-v2-warp-reduce")
    p.add_argument("--tokens", type=int, nargs="*", default=TOKENS)
    p.add_argument("--hidden", type=int, nargs="*", default=HIDDEN)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--compile", action="store_true", help="also time torch.compile baselines")
    p.add_argument("--peak-gbps", type=float, default=None)
    p.add_argument("--flush-mib", type=int, default=512, help="cache-clearing buffer size")
    args = p.parse_args()

    gpu = torch.cuda.get_device_name(0)
    peak = gpu_peak_gbps(gpu, args.peak_gbps)
    if peak is None:
        print(f"Unknown peak bandwidth for '{gpu}'. Pass --peak-gbps to get % of peak.")
    backend = f"hip {torch.version.hip}" if torch.version.hip else f"cuda {torch.version.cuda}"
    commit = git_commit()
    flush = torch.empty(args.flush_mib * 2**20, device="cuda", dtype=torch.uint8)

    out_dir = REPO / "results" / re.sub(r"[^A-Za-z0-9]+", "_", gpu).strip("_")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.csv"
    new_file = not out_path.exists()

    fields = ["timestamp", "commit", "label", "gpu", "backend", "torch", "kernel", "impl",
              "tokens", "hidden", "time_us", "gbps", "pct_peak"]
    with open(out_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        print(f"{gpu} | {backend} | commit {commit} | label {args.label}")
        print(f"{'kernel':<26}{'impl':<15}{'tokens':>7}{'hidden':>7}{'us':>10}{'GB/s':>9}{'%peak':>7}")

        kernels = KERNELS if args.kernel == "all" else [args.kernel]
        for kernel in kernels:
            hidden_list = [0] if kernel == "kv_cache_write" else args.hidden
            for hidden in hidden_list:
                for tokens in args.tokens:
                    for impl, fn, nbytes in cases(kernel, tokens, hidden, args.compile):
                        try:
                            us = time_us(fn, args.warmup, args.iters, flush)
                        except RuntimeError as e:
                            if "not implemented yet" in str(e):
                                continue
                            raise
                        gbps = nbytes / (us * 1e-6) / 1e9
                        pct = 100.0 * gbps / peak if peak else float("nan")
                        print(f"{kernel:<26}{impl:<15}{tokens:>7}{hidden:>7}{us:>10.2f}{gbps:>9.1f}{pct:>7.1f}")
                        writer.writerow({
                            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                            "commit": commit, "label": args.label, "gpu": gpu, "backend": backend,
                            "torch": torch.__version__, "kernel": kernel, "impl": impl,
                            "tokens": tokens, "hidden": hidden, "time_us": round(us, 3),
                            "gbps": round(gbps, 1), "pct_peak": round(pct, 1),
                        })
    print(f"Appended to {out_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
