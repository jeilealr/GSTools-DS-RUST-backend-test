# MPS Rust backend - scaling, memory, parity and reproducibility

This report consolidates the two benchmark campaigns for the parallel Rust
Direct-Sampling backend and narrows the parity claims to what the stored
benchmark data and current harness directly establish.

Code under test:

- GSTools [`c36474f`](https://github.com/jeilealr/GSTools/commit/c36474f), branch [`feature/mps-direct-sampling`](https://github.com/jeilealr/GSTools/tree/feature/mps-direct-sampling)
- GSTools-Core [`92af725`](https://github.com/jeilealr/GSTools-Core/commit/92af725), branch [`ds-rust-backend`](https://github.com/jeilealr/GSTools-Core/tree/ds-rust-backend)
- Benchmark repository: [`GSTools-DS-RUST-backend-test`](https://github.com/jeilealr/GSTools-DS-RUST-backend-test)

Stored campaigns:

- [`20260814-150619_c36474f_92af725`](https://github.com/jeilealr/GSTools-DS-RUST-backend-test/tree/main/results/20260814-150619_c36474f_92af725): Python/Rust comparison and laptop scaling
- [`20260815-182126_c36474f_92af725`](https://github.com/jeilealr/GSTools-DS-RUST-backend-test/tree/main/results/20260815-182126_c36474f_92af725): native-scale HPC sweep

## Executive summary

- Rust was **1.5x to 16.5x faster than the Python backend with one Rust thread**, depending on the case.
- With 10 Rust threads, the measured speedup over the one-thread Python baseline was **9.5x to 39.4x** on the laptop cases.
- On the native 3-D case, 10 threads reduced runtime from **3 h 51 m to 26 m**, a **9.04x speedup at 90% parallel efficiency**.
- Rust output hashes were identical across the tested thread counts for each seed.
- Python and Rust were bitwise identical for `cat2d`, `cont2d`, and `bivariate` in the stored campaign. `fold3d` was not bitwise identical.
- In the measured 10,000-node cases, Rust reduced Python-tracked peak allocations by **15.8% to 44.4%**; whole-process peak RSS was effectively unchanged or slightly higher.

## Benchmark cases

| Case | Data and metric | Mode | Simulation nodes |
|---|---|---|---:|
| `cat2d` | 2-D categorical | DSBC, threshold 0 | 10,000 |
| `cont2d` | 2-D continuous L2 | DS, threshold 0.1 | 10,000 |
| `bivariate` | facies L1 + resistivity L2 | DS, threshold 0.01 | 10,000 |
| `fold3d` | 3-D categorical folded facies | DSBC, threshold 0 | 24,576 |
| `fold3d_native` | native 3-D categorical folded facies | DSBC, threshold 0 | 196,608 |

## 1. Python versus Rust and laptop scaling

The feasible-domain campaign used 3 seeds and 3 timed repeats. BLAS thread
counts were fixed at 1 so the thread sweep measured the Rust backend rather
than nested BLAS parallelism.

| Case | Rust 1 vs Python 1 | Rust 10 vs Python 1 | Python vs Rust field result |
|---|---:|---:|---|
| `cont2d` | **16.5x** | **39.4x** | bitwise for tested seeds |
| `cat2d` | 5.2x | 19.6x | bitwise for tested seeds |
| `bivariate` | 1.5x | 9.5x | bitwise for tested seeds |
| `fold3d` | 3.2x | 22.9x | **not bitwise** in the stored campaign |

The laptop showed diminishing returns after about four threads. For `fold3d`:

| Threads | Rust speedup vs Rust 1 | Efficiency |
|---:|---:|---:|
| 4 | 3.10x | 78% |
| 8 | 4.31x | 54% |
| 10 | 4.58x | 46% |

These values describe the tested Apple-Silicon laptop. They should not be used
as a general limit for the backend because the machine mixes performance and
efficiency cores.

Each plot shows runtime versus thread count on the left and measured speedup
on the right; the dashed line is ideal linear scaling.

**Continuous 2-D (`cont2d`)**

![Continuous 2-D runtime and speedup scaling](figures/scaling_cont2d.png)

**Categorical 2-D (`cat2d`)**

![Categorical 2-D runtime and speedup scaling](figures/scaling_cat2d.png)

**Bivariate Strebelle (`bivariate`)**

![Bivariate runtime and speedup scaling](figures/scaling_bivariate.png)

**Categorical folded facies 3-D (`fold3d`)**

![Folded-facies 3-D runtime and speedup scaling](figures/scaling_fold3d.png)

## 2. Native-scale 3-D scaling

The native case used TI `180x150x120`, SG `64x64x48` (196,608 nodes),
`n_neighbors=100`, `max_radius=20`, and `scan_fraction=0.15`. It was run on the
EVE HPC using up to 10 of 112 available cores.

| Threads | Runtime | ms/node | Speedup vs 1 thread | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 3 h 51 m (13,909 s) | 70.7 | 1.00x | 100% |
| 2 | 2 h 04 m (7,410 s) | 37.7 | 1.88x | 94% |
| 4 | 1 h 02 m (3,707 s) | 18.9 | 3.75x | 94% |
| 8 | 31 m (1,873 s) | 9.5 | 7.42x | 93% |
| 10 | **26 m (1,538 s)** | 7.8 | **9.04x** | **90%** |

This is the strongest scaling result in the campaign: the realistic workload
scaled close to linearly through 10 threads. The sweep does not establish what
happens at 16, 32, 64, or more threads.

**Native categorical folded-facies 3-D (`fold3d_native`)**

![Native folded-facies 3-D runtime and speedup scaling](figures/scaling_fold3d_native.png)

## 3. Memory result

The full memory campaign was run for `cat2d`, `cont2d`, and `bivariate`, each
with 10,000 simulation nodes. Python serial and Rust with one thread were
measured in separate child processes using seed `20260814`; BLAS thread counts
were fixed at one. The raw values are stored in
[`memory.json`](results/20260818-085216_gs-0.0.4.dev41_core-1.3.0/memory.json),
and the captured terminal output is in `memory-benchmark-output.txt`.

| Case | Python traced peak (MiB) | Rust traced peak (MiB) | Traced reduction | Python peak RSS (MiB) | Rust peak RSS (MiB) | Rust RSS delta (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `cat2d` | 3.67 | 3.10 | **15.8%** | 191.38 | 191.45 | +0.08 |
| `cont2d` | 3.96 | 3.10 | **21.7%** | 186.22 | 189.61 | +3.39 |
| `bivariate` | 7.10 | 3.95 | **44.4%** | 205.77 | 208.77 | +3.00 |

`tracemalloc` measures allocations visible to Python. On that measure, the Rust
backend lowered the peak by **15.8% to 44.4%**, with the largest reduction in
the bivariate case. This replaces the earlier unsupported headline with the stored
measurements.

Peak RSS is the operating system's high-water mark for the complete process,
including the Python interpreter, imported libraries, NumPy, and allocations
owned by the Rust extension. RSS did **not** decrease in this run: it was nearly
identical for `cat2d` and 3.00-3.39 MiB higher for Rust in the other two cases.
The two measurements answer different questions and should not be added or used
interchangeably.

The Python and Rust field hashes matched within every measured case, so the
memory comparison used equivalent outputs. Each table entry is one isolated
fixed-seed measurement, not a distribution over repeated runs; repeat the
campaign before attaching uncertainty bounds or generalizing small RSS
differences to other machines.

## 4. Parity and reproducibility

Three different properties must be kept separate:

1. **Bitwise parity**: Python and Rust fields have the same stored hash.
2. **Cross-backend numerical or scientific agreement**: differences have been measured and shown to be within an explicit criterion.
3. **Reproducibility**: the same implementation, configuration, and seed produces the same field.

### What the current harness establishes

| Check | Stored result | Safe interpretation |
|---|---|---|
| Python vs Rust: `cat2d`, `cont2d`, `bivariate` | hashes match | bitwise parity for tested seeds |
| Python vs Rust: `fold3d` | hashes differ | non-bitwise; size and effect of the difference are not quantified by the harness |
| Python vs Rust: `fold3d_native` | Python skipped | not compared |
| Rust across tested thread counts | hashes match per seed | thread-count-exact for the stored output of each configuration |

### Why a Python/Rust candidate choice can differ

For the unmasked categorical path used by the Python backend,
[`vec_categorical_dist`](https://github.com/jeilealr/GSTools/blob/feature/mps-direct-sampling/src/gstools/mps/distance.py) computes all candidate distances with `np.dot` over a
candidate-by-neighbour mismatch matrix. In GSTools-Core, the corresponding Rust
code in [`mps.rs`](https://github.com/jeilealr/GSTools-Core/blob/ds-rust-backend/src/mps.rs) accumulates each candidate distance with a sequential `fold` over neighbours.
The Rayon path in [`mps_engine.rs`](https://github.com/jeilealr/GSTools-Core/blob/ds-rust-backend/src/mps_engine.rs) parallelizes candidate rows while keeping each candidate's
neighbour reduction sequential and preserving candidate order.

Both scan paths keep the first candidate when the **computed** distances tie:
Python uses block `argmin` plus a strict `<` update, and the Rust scan also
updates its running best only when `d < best_d`.

Floating-point addition is not associative. A vectorized or BLAS reduction may
group additions differently from the Rust fold, so the final bit can differ.
That matters when two exact distances are tied or when their true separation is
small enough to be comparable with the numerical error. It is therefore too
strong to say that a change can occur only at an exact mathematical tie.
Categorical distances are especially tie-prone because they sum a discrete set
of mismatch weights, but continuous candidates can also be near-tied in
principle.

### Concrete reversal in an actual DirectSampling run

`real_run_tie_demo/` runs the public GSTools `DirectSampling` API with the same
training image, parameters, and seed on the Python and Rust backends. It then
replays the Python field while evaluating each shared data event with both the
production NumPy calculation and the compiled GSTools-Core categorical kernel.
The replay always writes the Python result, so it can isolate the first
output-changing choice before later differences cascade.

The reference configuration uses a synthetic three-facies TI of shape
`28x28x24`, an SG of shape `12x12x10` (1,440 nodes), 12 neighbours,
`max_radius=4`, `scan_fraction=0.05`, DSBC, and seed `20260811`. The first
path-order field difference occurs at path index 148, simulation node
`(11, 1, 4)`, while all earlier path nodes are identical.

Candidate B is encountered first at scan offset 3 and Candidate A later at
offset 142. Each mismatches 6 of the same 12 equally weighted neighbours. The
two candidates therefore select the same multiset of stored `f64` weights, and
their exact sums over those stored numbers are tied.

| Backend calculation | score(A) | score(B) | `A < B` | Selected value |
|---|---:|---:|:---:|---:|
| Python `numpy.dot` | `0.49999999999999994` | `0.50000000000000000` | `True` | A: category 1 |
| Rust sequential `f64` fold | `0.49999999999999994` | `0.49999999999999994` | `False` | B: category 0 |

Python computes A one ULP below B, so the strict comparison replaces the
earlier B with A. Rust computes a tie, so the same strict comparison is false
and B remains selected. Both backends follow the same rule; the reduction order
changes the computed comparison at an exactly tied objective.

The complete fields differ at 54 of 1,440 cells (3.75%) after subsequent data
events inherit the first alternative. The script also verifies that its replay
is bit-identical to the Python field, Rust is bit-identical at one and two
threads, and a continuous L2 control is bit-identical for this configuration.


## 5. Reproduction

Assuming the matching GSTools and GSTools-Core commits are installed:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Python vs Rust plus thread scaling
python scripts/benchmark_scaling.py --full \
  --cases cat2d,cont2d,bivariate,fold3d --seeds 3 --reps 3

# Native-scale Rust-only scaling
python scripts/benchmark_scaling.py --full --cases fold3d_native \
  --seeds 1 --reps 1 --threads 1,2,4,8,10 --scan 0.15

# Isolated memory measurements
python scripts/benchmark_scaling.py --measure-memory --full \
  --cases cat2d,cont2d,bivariate

# Rebuild a generated report from existing results
python scripts/benchmark_scaling.py --report-only results/<folder>
```

Run the real end-to-end candidate-selection demo with:

```bash
cd real_run_tie_demo
./run_demo.sh
```

## 6. Conclusions

- The Rust backend provides a large implementation speedup before parallelism and strong scaling on the realistic 3-D workload.
- The tested Rust fields are stable across the measured thread counts for each seed.
- The stored campaign demonstrates bitwise Python/Rust parity in three cases and a non-bitwise `fold3d` result.
- Reduction-order near-ties are a credible, code-consistent explanation for categorical divergence, and the included real run causally isolates an actual winner reversal.
- Numerical equivalence should be claimed only after the benchmark records explicit difference metrics, not from a hash mismatch alone.

## Caveats

- The laptop and HPC results were produced on different machines; compare speedup ratios within each experiment, not absolute runtimes between machines.
- The native run used `scan_fraction=0.15`, not the example's 0.5, so its absolute runtime is specific to that benchmark configuration.
- Performance, `np.dot` reduction order, and last-bit results may vary across NumPy, BLAS, CPU, compiler, and library versions.
