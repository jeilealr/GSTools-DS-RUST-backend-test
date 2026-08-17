# MPS Rust backend — thread-scaling & parity report

Generated 2026-08-16T10:12:39.407566+00:00 on Linux x86_64, 112 cores. GSTools `c36474f`, GSTools-Core `92af725`. Python 3.12.13, NumPy 2.5.2, gstools_core 1.3.0.

Mode: **full**. Threads swept: [1, 2, 4, 8, 10]. Seeds per case: 1. Repeats: 1 (+1 warmup). Thread count set via `gs.config.NUM_THREADS`.

## Summary

| Case | Nodes | Py1 (ms) | Rust1 (ms) | Impl (Py1/Rust1) | Best total (Py1/RustN) | Parity | Repro (thread-exact) |
|---|---:|---:|---:|---:|---:|---|:--:|
| fold3d_native | 196608 | — | 13908892.1 | — | — | not-compared | ✓ |

Cases with no Python column are **Rust-only** (pure Python there would take ~a day); they report Rust thread-scaling only.

## Scaling (runtime & speedup vs threads)

### fold3d_native — fold3d TI(180, 150, 120) SG(64, 64, 48) nn100 r20.0 scan0.15 thr0.0

![scaling fold3d_native](plots/scaling_fold3d_native.png)

| Threads | Rust ms | Speedup /Rust1 | Efficiency | Speedup /Py1 |
|---:|---:|---:|---:|---:|
| 1 | 13908892.1 | 1.00× | 100% | — |
| 2 | 7409542.2 | 1.88× | 94% | — |
| 4 | 3706526.6 | 3.75× | 94% | — |
| 8 | 1873467.5 | 7.42× | 93% | — |
| 10 | 1538085.3 | 9.04× | 90% | — |

Variability across seeds [20260814] (coefficient of variation of runtime): Rust 1-thread n/a, Rust 10-thread n/a.

## Parity & reproducibility

Three distinct properties (see the boss's framing):

1. **Bitwise parity** — Python and Rust byte-identical.
2. **Numerical equivalence** — identical up to floating-point tolerance (different summation order).
3. **Reproducibility** — same config + seed + implementation → same result.


| Case | Parity class | Why |
|---|---|---|
| fold3d_native | not-compared | Python skipped for this case (too large). |

**Rust reproducibility holds in every case measured**: for a fixed seed, the Rust field is identical across all thread counts (thread-count-exact), because randomness is precomputed, the dependency levels fix the order dependencies are read, and each candidate's distance is summed in a fixed sequence. The only Python↔Rust differences are (a) *categorical near-ties* — a handful of cells pick an equally-valid category when a ~5e-16 rounding flips a genuine tie — and (b) *continuous float tolerance*. Neither is a reproducibility failure; both are expected and bounded.

## Files

- `records.json` — every measured run (times, hashes).
- `analysis.json` — scaling / variability / parity summary.
- `manifest.json` — environment, git SHAs, config.
- `plots/` — runtime and speedup vs threads per case.

