# CUDA and HIP Kernels

Learning project: four LLM inference kernels (residual add, RMSNorm, FP8 quantize, paged KV cache write), plus a fused add + RMSNorm + FP8 quantize kernel. Written in CUDA, ported to HIP, built as a PyTorch extension, benchmarked against hardware limits. Public repo.

Instructions for any coding agent (Claude Code reads this through CLAUDE.md; Codex and Antigravity read it directly).

## Start of every session

1. Read the latest entry in `docs/PROGRESS.md`.
2. Read `docs/DECISIONS.md` before suggesting a change of direction.
3. For the task at hand, read the relevant part of `docs/CUDA and HIP Kernels.md` (the plan).

## End of every session (or when I say "wrap up")

1. Append a dated entry to `docs/PROGRESS.md`: what was done, results with real numbers, problems, next steps.
2. Add any decision to `docs/DECISIONS.md` with its reason.
3. Commit docs together with the work they describe.

## The most important rule

I write the kernel code (`\_\_global\_\_` functions and their launch configuration) myself. That is the point of this project. Agents may: explain concepts with concrete examples, review my kernels, point out bugs or slow patterns, suggest what to try next, and write everything around the kernels (bindings, tests, benchmark, build, plots). Do not write or rewrite a kernel body unless I explicitly ask for that specific kernel.

## Layout

* `kernels/<kernel>.cu`: one file per kernel. Overwritten as it improves; git tags keep old versions.
* `kernels/common.h`: shared checks and includes. `kernels/bindings.cpp`: exposes kernels to Python.
* `cuda\_hip\_kernels/reference.py`: PyTorch reference for every kernel (ground truth for tests, baseline for benchmarks).
* `tests/`: pytest, every kernel vs its reference.
* `bench/bench.py`: shape sweep, appends results to `results/<gpu>/results.csv`.
* `docs/`: plan, progress, decisions, `LEARNING.md` (what each optimization taught me).

## Kernel style

* Inside `\_\_global\_\_` functions use raw pointers and plain types (`\_\_nv\_bfloat16`, `float`), not torch types. Torch stays in the host wrappers. This keeps kernels portable to a plain CMake harness later.
* Accumulate in FP32.
* ROCm differences go behind `#ifdef USE\_ROCM`. On MI300X (gfx942), PyTorch's FP8 type is `float8\_e4m3fnuz`, not `float8\_e4m3fn`.

## Each optimization step

1. Change the kernel (overwrite the file).
2. `pytest tests -q` must pass.
3. `python bench/bench.py --kernel <name> --label <name>-v<N>-<short-desc>`
4. Commit kernel and results together, then `git tag <name>-v<N>`.
5. Add a line to `docs/LEARNING.md`: what changed, before and after numbers, why it helped (or didn't).

## Environment

* Laptop: Windows, no GPU. Shell commands for Windows cmd; quote paths (the folder name has spaces and `\&`). Locally, only read and edit code.
* GPU machines: Linux, rented on vast.ai (NVIDIA) and an MI300X provider later. Clone to `\~/cuda-hip-kernels`.
* Build: `pip install -r requirements-dev.txt` then `pip install -e . --no-build-isolation`. Set `TORCH\_CUDA\_ARCH\_LIST` (e.g. `9.0` for H100, `8.9` for RTX 4090) or `PYTORCH\_ROCM\_ARCH=gfx942` for MI300X to keep builds fast.
* Profile: `ncu` (NVIDIA), `rocprofv3` or `rocprof-compute` (AMD).

## Writing rules

* Report results honestly, including null or negative ones. Never round up a speedup.
* Explain with a concrete example first, then the general idea.
* Never use em dashes in anything written for me, in docs or in commit messages.

