# MPS Rust backend — thread-scaling & parity report

Generated 2026-08-14T18:23:38.441879+00:00 on Darwin arm64, 10 cores. GSTools `c36474f`, GSTools-Core `92af725`. Python 3.14.6, NumPy 2.5.1, gstools_core 1.3.0.

Mode: **full**. Threads swept: [1, 2, 4, 8, 10]. Seeds per case: 3. Repeats: 3 (+1 warmup). Thread count set via `gs.config.NUM_THREADS`.

## Summary

| Case | Nodes | Py1 (ms) | Rust1 (ms) | Impl (Py1/Rust1) | Best total (Py1/RustN) | Parity | Repro (thread-exact) |
|---|---:|---:|---:|---:|---:|---|:--:|
| bivariate | 10000 | 79299.9 | 52127.5 | 1.51× | 9.49× | bitwise | ✓ |
| cat2d | 10000 | 7921.1 | 1532.9 | 5.17× | 19.63× | bitwise | ✓ |
| cont2d | 10000 | 6232.0 | 383.8 | 16.51× | 39.45× | bitwise | ✓ |
| fold3d | 24576 | 1564582.2 | 212373.1 | 3.16× † | 22.92× † | numerically-equivalent (bounded categorical near-tie) | ✓ |

† Python baseline measured on a **single seed** for very large cases; the speedup is computed against Rust on that **same seed** (fair), but note per-seed runtime varies — see the variability rows.

## Scaling (runtime & speedup vs threads)

### bivariate — bivariate Strebelle TI250² SG100² nn30 scan0.5 thr0.01

![scaling bivariate](plots/scaling_bivariate.png)

| Threads | Rust ms | Speedup /Rust1 | Efficiency | Speedup /Py1 |
|---:|---:|---:|---:|---:|
| 1 | 52127.5 | 1.00× | 100% | 1.51× |
| 2 | 26307.6 | 1.98× | 99% | 3.00× |
| 4 | 14030.9 | 3.72× | 93% | 5.70× |
| 8 | 8846.9 | 5.89× | 74% | 9.09× |
| 10 | 8355.1 | 6.24× | 62% | 9.49× |

Variability across seeds [20260814, 20261814, 20262814] (coefficient of variation of runtime): Rust 1-thread 0.5%, Rust 10-thread 3.0%, Python 1-thread 2.5%.

### cat2d — cat2d TI(160, 160) SG(100, 100) nn24 scan0.4 thr0.0

![scaling cat2d](plots/scaling_cat2d.png)

| Threads | Rust ms | Speedup /Rust1 | Efficiency | Speedup /Py1 |
|---:|---:|---:|---:|---:|
| 1 | 1532.9 | 1.00× | 100% | 5.17× |
| 2 | 900.7 | 1.70× | 85% | 8.79× |
| 4 | 528.2 | 2.90× | 73% | 15.00× |
| 8 | 412.0 | 3.72× | 47% | 19.23× |
| 10 | 407.9 | 3.76× | 38% | 19.63× |

Variability across seeds [20260814, 20261814, 20262814] (coefficient of variation of runtime): Rust 1-thread 13.3%, Rust 10-thread 13.1%, Python 1-thread 2.2%.

### cont2d — cont2d(L2) TI(160, 160) SG(100, 100) nn20 scan0.4 thr0.1

![scaling cont2d](plots/scaling_cont2d.png)

| Threads | Rust ms | Speedup /Rust1 | Efficiency | Speedup /Py1 |
|---:|---:|---:|---:|---:|
| 1 | 383.8 | 1.00× | 100% | 16.51× |
| 2 | 257.8 | 1.49× | 74% | 24.78× |
| 4 | 182.6 | 2.10× | 53% | 34.77× |
| 8 | 165.5 | 2.32× | 29% | 38.23× |
| 10 | 161.8 | 2.37× | 24% | 39.45× |

Variability across seeds [20260814, 20261814, 20262814] (coefficient of variation of runtime): Rust 1-thread 1.2%, Rust 10-thread 2.5%, Python 1-thread 3.3%.

### fold3d — fold3d TI(150, 125, 100) SG(32, 32, 24) nn50 r16.0 scan0.4 thr0.0

![scaling fold3d](plots/scaling_fold3d.png)

| Threads | Rust ms | Speedup /Rust1 | Efficiency | Speedup /Py1 |
|---:|---:|---:|---:|---:|
| 1 | 212373.1 | 1.00× | 100% | 3.16× |
| 2 | 118842.6 | 1.79× | 89% | 7.39× |
| 4 | 68466.4 | 3.10× | 78% | 15.01× |
| 8 | 49233.4 | 4.31× | 54% | 22.63× |
| 10 | 46334.8 | 4.58× | 46% | 22.92× |

Variability across seeds [20260814, 20261814, 20262814] (coefficient of variation of runtime): Rust 1-thread 44.5%, Rust 10-thread 20.5%.

## Parity & reproducibility

Three distinct properties (see the boss's framing):

1. **Bitwise parity** — Python and Rust byte-identical.
2. **Numerical equivalence** — identical up to floating-point tolerance (different summation order).
3. **Reproducibility** — same config + seed + implementation → same result.


| Case | Parity class | Why |
|---|---|---|
| bivariate | bitwise | Python and Rust produce byte-identical fields. |
| cat2d | bitwise | Python and Rust produce byte-identical fields. |
| cont2d | bitwise | Python and Rust produce byte-identical fields. |
| fold3d | numerically-equivalent (bounded categorical near-tie) | Categorical distances are quantized; a ~5e-16 summation-order difference (BLAS vs sequential fold) can flip a genuine tie, changing a few cells to an equally valid category. |

**Rust reproducibility holds in every case measured**: for a fixed seed, the Rust field is identical across all thread counts (thread-count-exact), because randomness is precomputed, the dependency levels fix the order dependencies are read, and each candidate's distance is summed in a fixed sequence. The only Python↔Rust differences are (a) *categorical near-ties* — a handful of cells pick an equally-valid category when a ~5e-16 rounding flips a genuine tie — and (b) *continuous float tolerance*. Neither is a reproducibility failure; both are expected and bounded.

## Files

- `records.json` — every measured run (times, hashes).
- `analysis.json` — scaling / variability / parity summary.
- `manifest.json` — environment, git SHAs, config.
- `plots/` — runtime and speedup vs threads per case.

