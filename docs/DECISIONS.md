# Decisions

Newest at the bottom. Each entry: the decision, why, and what else was considered.

## 2026-12-21: Project setup

**Scope.** Winter break project separate from the long-term distributed inference plan (kept in the "Kernels for Distributed Inference" repo). Goal: learn to write optimized CUDA and HIP kernels and finish a public resume project for NVIDIA and AMD. Plan: `docs/CUDA and HIP Kernels.md`.

**Kernels.** Residual add, RMSNorm, FP8 quantize, paged KV cache write, then a fused add + RMSNorm + FP8 quantize. They are the single-GPU core of the two long-term kernels (Tensor Parallelism and Distributed KV Caching), so the work carries forward.

**Standalone public repo, not inside vLLM.** Easier to build, test and show; vLLM integration belongs to the long-term plan. Public from day one so the commit history shows progress.

**PyTorch C++/CUDA extension, not plain CMake.**
- Why: PyTorch gives a ground-truth reference in a few lines, GPU event timing, and tensor allocation for free. A ROCm build of PyTorch converts the same .cu sources to HIP, so the AMD port starts from working code. vLLM uses the same pattern.
- Considered: CMake with a C++ test and timing harness. More control and no Python layer, but every reference implementation, BF16/FP8 conversion check and timing loop would be hand-written, and the HIP build would need its own setup.
- Hedge: kernels use raw pointers and plain types, so they could move to a CMake harness later.

**One file per kernel, overwritten as it improves.** History lives in git: one commit and tag per optimization step, with its benchmark row (commit + label) appended to `results/<gpu>/results.csv`. Considered: a new file per version (v0, v1, ...). Rejected to keep the code clean; the CSV and tags keep the progression visible.

**Hardware.** NVIDIA GPUs rented on vast.ai: a cheaper card (RTX 4090/5090) for development, an H100 for final numbers. MI300X from another provider (vast.ai availability is unreliable), needed from week 3. Check that `ncu` can read performance counters on each new host.

**Agents.** `AGENTS.md` is the shared instruction file (Claude Code via `CLAUDE.md`, Codex and Antigravity directly). I write every kernel body and launch configuration; agents explain, review, and build everything around the kernels.
