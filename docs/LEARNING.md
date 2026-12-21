# Learning log

One entry per optimization step: what changed, before and after numbers, and why it helped or didn't. This is the raw material for the README write-up and for interview answers.

Format:

```
## rmsnorm-v2 (warp-shuffle reduction), 2026-12-28, RTX 4090
- Change: replaced the shared-memory tree reduction with __shfl_xor_sync within each warp.
- Result: 4096 x 8192: 61% -> 78% of peak (612 -> 786 GB/s).
- Why: fewer __syncthreads() and no shared-memory round trips.
- Nsight Compute: memory throughput up, stall_barrier down.
```

(The example above is a format example, not a real result.)

---
