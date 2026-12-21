# CUDA and HIP Kernels

Winter break 2026-27 project. By mid-January 2027: know how to write and optimize CUDA and HIP kernels, and have a finished, public kernel project to put on a resume for NVIDIA and AMD. On the side, land one starter PR each in NVIDIA Dynamo and llm-d.

This is the near-term plan. The long-term plan (multi-GPU kernels inside vLLM, then Dynamo, llm-d and TARDIS) lives in the separate "Kernels for Distributed Inference" repo (`docs/PLAN.md`) and comes after this.

| | Track 1: Kernel project (main) | Track 2: Starter PRs (side) |
| --- | --- | --- |
| Goal | Learn kernel optimization; finished resume project | One merged or reviewed PR each in Dynamo and llm-d |
| Time | About 85% of the break | A few hours a week |
| Where | This repo (public) | Forks of ai-dynamo/dynamo and llm-d |
| Hardware | Rented GPUs on vast.ai (NVIDIA); an AMD MI300X provider (see Hardware) | None, or whatever the issue needs |
| Languages | CUDA C++, HIP, Python for tests and benchmarks | Mostly Rust and Python (Dynamo), mostly Go (llm-d); check each repo |

---

## Track 1: LLM inference kernels, CUDA to HIP

### What gets built

Four small kernels that run between the big matmuls in every transformer layer. Together they are the single-GPU core of the two long-term kernels in "Kernels for Distributed Inference".

| Kernel | What it does | Connects to |
| --- | --- | --- |
| Residual add | `out = x + residual` | Tensor Parallelism kernel (local part) |
| RMSNorm | Normalize each token's hidden vector; needs a parallel reduction per row | Tensor Parallelism kernel (local part) |
| FP8 quantize | Convert BF16 to FP8 (E4M3) with a per-tensor scale, for the next matmul | Tensor Parallelism kernel (fused quant variant) |
| Paged KV cache write | Scatter each token's K and V into fixed-size blocks through a slot mapping, like vLLM's `reshape_and_cache` | Distributed KV Caching kernel (local part) |

Then: **fuse residual add + RMSNorm + FP8 quantize into one kernel.**

### Worked example: why fusion matters

4096 tokens, hidden size 8192, BF16 (2 bytes). One tensor is 4096 x 8192 x 2 bytes = 64 MiB.

**Unfused, three kernels:**

| Kernel | Reads | Writes |
| --- | --- | --- |
| Residual add | x, residual: 128 MiB | new residual: 64 MiB |
| RMSNorm | new residual: 64 MiB | normed BF16: 64 MiB |
| FP8 quantize | normed BF16: 64 MiB | FP8 output: 32 MiB |
| **Total** | **256 MiB** | **160 MiB** |

That's 416 MiB of memory traffic.

**Fused, one kernel:** read x and residual (128 MiB), write the new residual (64 MiB, needed by the next layer) and the FP8 output (32 MiB). That's 224 MiB total.

All of these kernels are memory-bound, so time is roughly proportional to bytes moved. Fusion can be at most about 416 / 224 = **1.86x** faster. On an H100 SXM (about 3.35 TB/s peak), 224 MiB takes at least about 70 microseconds. How close a kernel gets to that floor is the scoreboard.

### Steps

Each kernel lives in one file and is **overwritten** as it improves. Git history keeps every version: one commit per optimization step, tagged, with its benchmark result logged (see "How progress is recorded").

1. **v0 naive:** all four kernels, one thread per element, run back to back. Correctness checked against the PyTorch reference.
2. **Measure:** time each kernel, compute achieved bandwidth (bytes moved / time) and % of peak.
3. **Optimize each kernel, one change at a time, profiling with Nsight Compute:**
   - Vectorized 128-bit loads and stores
   - Better thread-to-data mapping (one block or one warp per row)
   - Warp-shuffle reductions for RMSNorm, then shared memory across warps
   - Grid size and occupancy tuning
   - For the KV cache write: coalescing writes into paged blocks
4. **Fuse** residual add + RMSNorm + FP8 quantize.
5. **Port to HIP** and re-tune on AMD: 64-wide wavefronts vs 32-wide warps, LDS (shared memory) differences, MI300X memory system (about 5.3 TB/s peak, plus a 256 MB Infinity Cache).
6. **Compare** against PyTorch eager, `torch.compile`, and vLLM's production kernels (fused add + RMSNorm, `reshape_and_cache`). Report honestly: getting within 10-20% of a production kernel is a strong result.

### How progress is recorded

Because files are overwritten, the history lives in git and in the results log:

1. After each optimization step, run the tests, then the benchmark with a label, e.g. `--label rmsnorm-v2-warp-reduce`.
2. The benchmark appends one row per measurement to `results/<gpu>/results.csv`, with the git commit, label, GPU, shape, time, bandwidth and % of peak.
3. Commit the kernel change and the new results together, and tag the commit (`rmsnorm-v2`).
4. Write one or two lines in `docs/LEARNING.md` on what the change did and why.

To look at an old version: `git show rmsnorm-v1:csrc/rmsnorm.cu`. The charts at the end are drawn from the CSV, so every step stays visible.

### Measurement rules

- Warm up before timing; report the median of many runs.
- Use GPU-side timing (CUDA or HIP events), not CPU wall clock.
- Clear the GPU cache between runs (the benchmark does this), or results above the cache size will be inflated. This matters most on MI300X with its large Infinity Cache.
- Sweep realistic shapes: tokens 1 to 16384, hidden sizes 4096 and 8192.
- Record GPU model, driver, CUDA or ROCm version with every result (the benchmark does this).
- Report null and negative results plainly. Never round up a speedup.

### Deliverables

- [ ] Public repo with all kernels, tests and benchmarks; tags for every optimization step
- [ ] Charts: achieved bandwidth vs token count for each step, on an NVIDIA GPU and MI300X
- [ ] README write-up: what each optimization did and why, what transferred between NVIDIA and AMD and what didn't
- [ ] Resume line with real numbers

### Schedule (about 4 weeks)

| Week | Focus |
| --- | --- |
| 1 | CUDA basics up to a working reduction kernel; v0 of all four kernels passing tests; first benchmark run |
| 2 | Optimize each kernel with Nsight Compute; log what each change did |
| 3 | Fuse add + norm + quant; finish the KV cache kernel; start the HIP port |
| 4 | Tune on AMD; final benchmarks and charts; write-up; clean up the repo |

**Stretch:** a 2-GPU all-reduce fused with RMSNorm. This leads straight into the long-term Tensor Parallelism kernel.

### Learning resources

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) (memory hierarchy, warps, shared memory)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) (coalescing, occupancy)
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj): reduction and memory chapters
- [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/) (porting from CUDA, wavefront differences)
- vLLM's kernels in `csrc/` (layernorm and cache kernels) as real-world references, read after writing your own version

---

## Track 2: Starter PRs to Dynamo and llm-d

1. Set up each repo's dev environment and get its tests running.
2. Look for issues labeled `good first issue` or `help wanted`. Docs fixes, tests and small bug fixes all count.
3. Comment on the issue before starting so nobody duplicates the work.
4. Keep the PR small, follow the contributing guide, and follow each repo's policy on AI-assisted contributions.
5. Ask in the Dynamo and llm-d Slacks if stuck.

- [ ] Dynamo: issue picked
- [ ] Dynamo: PR opened
- [ ] llm-d: issue picked
- [ ] llm-d: PR opened

---

## Hardware

**NVIDIA: vast.ai.**
- Develop on a cheaper card (an RTX 4090 or 5090 is plenty for learning), then do final benchmark runs on an H100. Keep the GPU name with every result, since peak bandwidth differs a lot between cards.
- vast.ai instances are Docker containers. Pick a PyTorch image with the CUDA toolkit (`nvcc`) included.
- **Check profiling on day one.** Nsight Compute needs access to GPU performance counters, which the host controls. Run `ncu` on a tiny kernel right after renting. If it fails with `ERR_NVGPUCTRPERM`, that host has counters locked: switch hosts. Event timing still works either way.
- Stop or destroy instances when not in use; storage on stopped instances may still bill.

**AMD MI300X: likely not vast.ai.** MI300X availability on vast.ai is unreliable. Options: AMD Developer Cloud, RunPod, Hot Aisle or Vultr. Only needed from week 3, so book it then.

**On any GPU machine:** clone this repo to a path without spaces or `&` (e.g. `~/cuda-hip-kernels`), and run Claude Code inside `tmux`.
