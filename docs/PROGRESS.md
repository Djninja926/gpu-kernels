# Progress log

Newest entry at the bottom. Each entry: date, what was done, results (with numbers), problems, next steps.

## 2026-12-21: Repo created

**Done**

* Repo skeleton: build (`setup.py`), kernel stubs with contracts in `kernels/`, PyTorch references, tests, benchmark, docs.
* No kernels written yet. Every kernel raises "not implemented yet"; tests skip them.

**Next steps (in order)**

1. Push the repo to GitHub (public).
2. Week 1 learning: CUDA thread/block/grid model, global memory coalescing, a reduction kernel. Use the Programming Guide and PMPP.
3. Rent a cheap NVIDIA GPU on vast.ai. Clone, build, run `pytest tests -q` (all skipped), and check that `ncu` works on that host.
4. Write v0 `residual\_add` (one thread per element). Make its tests pass. Run the benchmark with `--label residual\_add-v0-naive`. Commit, tag `residual\_add-v0`.
5. Same for `rmsnorm` v0, `fp8\_quant` v0, `kv\_cache\_write` v0.
6. Run `python bench/bench.py --kernel all --label v0-baseline --compile` for the first full picture.

