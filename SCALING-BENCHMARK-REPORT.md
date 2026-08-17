# MPS Rust backend — scaling, speedup & parity benchmark

Consolidated report for the parallelised Rust MPS Direct-Sampling backend.
Two complementary experiments:

1. **Python-vs-Rust + thread scaling** on feasible domains
   (MacBook M2 Pro; 10 cores available, up to 10 used) — how much faster Rust is, how it
   scales with threads, and whether results match Python.
2. **Native-scale thread scaling** on a realistic 3-D example
   (EVE HPC; 112 cores available, up to 10 used) — the **actual wall-clock
   runtime** of the full-size simulation and its **parallel efficiency** at
   grid 64x64x48 ≈ 197 000 nodes.


Both experiments used the **same code** — GSTools commit
[`c36474f`](https://github.com/jeilealr/GSTools/commit/c36474f) (branch
[`feature/mps-direct-sampling`](https://github.com/jeilealr/GSTools/tree/feature/mps-direct-sampling))
and GSTools-Core commit
[`92af725`](https://github.com/jeilealr/GSTools-Core/commit/92af725) (branch
[`ds-rust-backend`](https://github.com/jeilealr/GSTools-Core/tree/ds-rust-backend))


---

## Executive summary

- **Rust is much faster than pure Python** single-threaded already: **1.5×–16.5×**
  depending on the metric (the compiled engine alone, before any parallelism),
  with **~60–70 % less peak Python memory**.
- **Node-level parallelism scales near-linearly on real cores.** On the native
  3-D example (197 k nodes) on the HPC, 10 threads gave a **9.04× speedup at
  90 % efficiency** — a 3.9-hour run became **26 minutes**.
- **adding multi-thread to RUST back end reached ~20–40× speed-ups VS Python 1-thread** on
  the small domains (testing on big domains would have taken to long in python).
- **Reproducibility holds exactly**: for a fixed seed the Rust field is
  **identical across all thread counts** in every case. Python↔Rust results are
  **bitwise identical** for 2-D and continuous cases; the only differences are a
  bounded **categorical near-tie** in 3-D and floating-point tolerance in
  variation — neither is a reproducibility failure (explained below in section 4).
- **Runtime varies a lot from seed to seed**. This happens because of the algorithm, not
  because of Rust. Direct Sampling is random: each seed follows a different path and
  starts its training-image scan in a different place, so it looks at a different
  number of candidates before finding a match.

---

## The benchmark cases

The test cases were chosen to span the range of MPS problems — 2-D vs 3-D,
categorical vs continuous, single- vs multi-variable, synthetic vs real training
images:

- **cat2d** — a 2-D **categorical** field (facies-like classes, e.g. 0/1/2) on a
  synthetic training image, run in DSBC mode (`threshold = 0`). The simplest
  categorical case.
- **cont2d** — a 2-D **continuous** field on a synthetic training image, using the
  **L2** (root-mean-square) distance in DS mode. Stands in for a smooth
  petrophysical property (porosity, amplitude, …).
- **bivariate (Strebelle)** — a 2-D **multivariate** case: two properties
  simulated *together* from the classic **Strebelle** channel training image —
  **facies** (categorical, L1 distance) and **resistivity** (continuous, L2) —
  sharing one training-image location per node so they stay correlated.
- **fold3d (3-D)** — a **3-D categorical** field of folded geological facies
  (0/1) from a real 3-D training image (GAIA-UNIL fold). The most demanding case:
  3-D neighbourhoods and the largest grids (the native run uses ≈197 000 nodes).

(TI = training image, the example the patterns are copied from; SG = simulation
grid, the field being filled. DS = accept the first close-enough match; DSBC =
scan the budget and keep the best match — see §4/§2.)

---

## 1. Environments

| | Experiment 1 (Python-vs-Rust) | Experiment 2 (native scale) |
|---|---|---|
| Machine | laptop, macOS arm64 | EVE HPC, Linux x86_64 |
| Cores used (max in the sweep) | up to 10 | up to 10 |
| Code (git) | GSTools `c36474f`, Core `92af725` | same |
| Thread control | `gs.config.NUM_THREADS`, BLAS=1 | same |

---

## 2. Experiment 1 — Python vs Rust, and scaling (laptop)

Four domains, both backends, **3 seeds × 3 repeats**, threads presented: 1 and 10.
Speedups are computed on **matching seeds** (fair when the Python baseline is a
single seed).


| Case | Metric | Mode | Scan | Grill cell nodes | Py1/Rust1 | Py1/Rust10 | Parity | Repro |
|---|---|---|---:|---:|---:|---:|---|:--:|
| cont2d | continuous L2 | DS (0.1) | 0.4 | 10 000 | **16.5×** | **39.4×** | bitwise | ✓ |
| cat2d | categorical | DSBC (0.0) | 0.4 | 10 000 | 5.2× | 19.6× | bitwise | ✓ |
| bivariate (Strebelle) | facies L1 + resistivity L2 | DS (0.01) | 0.5 | 10 000 | 1.5× | 9.5× | bitwise | ✓ |
| fold3d (3-D) | categorical | DSBC (0.0) | 0.4 | 24 576 | 3.2× | 22.9× | numerically-equivalent | ✓ |

See section 4 to deep into the different results in Parity colum.

Even before parallelism, the Rust engine is 1.5–16.5× faster.
Cases with heavier continuous math (cont2d) gain most from the compiled code;
categorical cases gain less single-threaded but scale well on threads.

**A note on the laptop numbers — diminishing returns past ~4 threads.** Adding
threads still helps up to 10, but each extra thread adds *less and less*. For
fold3d, the runtime keeps dropping with more threads (3.1× at 4 → 4.6× at 10),
but the parallel efficiency falls off a cliff:

| Threads | fold3d speedup | Efficiency |
|---:|---:|---:|
| 4 | 3.10× | 78 % |
| 8 | 4.31× | 54 % |
| 10 | 4.58× | 46 % |

Going from 4 to 10 threads (2.5× more cores) bought only ~1.5× more speed. The
reason is the hardware: an Apple-Silicon laptop's 10 "cores" are **not all
equal** — a handful are fast **performance cores**, the rest are slower
**efficiency cores**. Once the fast cores are busy, extra threads land on the
slow efficiency cores and contribute much less, so the speedup flattens. This is
a **laptop limitation, not a limit of the Rust engine**: on the HPC's 112
**uniform, full-speed cores** the same kind of workload scales near-linearly
(90 % efficiency at 10 threads — Experiment 2). In short: the laptop *under*-
represents how well the parallel engine actually scales.

**Scaling plots** — each figure shows *runtime vs threads* (left) and *speedup
vs threads* (right), with the dashed line = ideal linear scaling:

![cont2d scaling](figures/scaling_cont2d.png)

![cat2d scaling](figures/scaling_cat2d.png)

![bivariate scaling](figures/scaling_bivariate.png)

![fold3d scaling](figures/scaling_fold3d.png)


---

## 3. Experiment 2 — native-scale 3-D thread scaling (EVE HPC; up to 10 of 112 cores)

The 3-D folded-facies example at its **native size**: TI 180×150×120, SG
**64×64×48 = 196 608 nodes**, `n_neighbors=100`, `max_radius=20`. Rust-only
(pure Python here would take longer). `scan_fraction` reduced from the example's
0.5 to **0.15** to keep it feasible (a documented deviation).

- **Parallel efficiency** — speedup ÷ number of threads. 100 % means every added
  core is fully used (perfect scaling); lower values mean diminishing returns
  (e.g. 9.04× on 10 threads = 90 % efficiency).

| Threads | Runtime | ms/node | Speedup vs 1 thread | Parallel efficiency |
|---:|---:|---:|---:|---:|
| 1 | 3 h 51 m (13 909 s) | 70.7 | 1.00× | 100 % |
| 2 | 2 h 04 m (7 410 s) | 37.7 | 1.88× | 94 % |
| 4 | 1 h 02 m (3 707 s) | 18.9 | 3.75× | 94 % |
| 8 | 31 m (1 873 s) | 9.5 | 7.42× | 93 % |
| 10 | **26 m (1 538 s)** | 7.8 | **9.04×** | **90 %** |

**Scaling plot** — runtime vs threads (left) and speedup vs threads (right); the
speedup line sits almost on the ideal-linear dashed line:

![fold3d native scaling](figures/scaling_fold3d_native.png)


**This is the key result.** On real cores the node-level parallelism scales
**near-linearly** (90–94 % efficiency): each doubling of threads roughly halves
the runtime, taking a ~3.9-hour simulation down to **26 minutes** at 10 threads.
The Rust field was **identical across all thread counts** (reproducible). Only
**10 of the node's 112 available cores were used** — the sweep stopped at 10
threads — so there is clear headroom to scale well beyond 10 (a natural next
sweep: 16, 32, 64).

---

## 4. Parity & reproducibility

> Python and Rust have
> tiny numerical differences (around 10⁻¹⁵) because they add the same numbers in a
> slightly different order. Usually this is invisible and the fields come out
> identical. In the **categorical 3-D** case it can matter: sometimes two candidate
> patterns are *exactly* tied, and that last-bit difference makes Python pick one
> and Rust pick another — an **equally valid** alternative. So when you compare
> **pure Python vs Rust**, the final fields can differ at a **small, bounded set of
> cells** (a few percent, not the whole field). This is **not a bug** — both are
> valid realisations honouring the same training image and conditioning. It does
> mean **pure Python and Rust won't always produce byte-identical fields**. But
> **running in Rust is fully reproducible**: the same seed gives the same field
> every time, on any number of threads. And once we move fully to Rust, this
> Python-vs-Rust difference is moot — Rust becomes the reference and is
> self-consistent. (The "pick a different node" effect is **categorical-only**; for
> continuous L1/L2/Lp the fields are identical, and for variation it's the same
> node with a value off by ~10⁻¹⁵.)

The rest of this section explains the above in detail.

"Parity" asks a simple question: **do Python and Rust give the same answer?**
There are three things to keep separate:

1. **Bitwise** — every number identical, down to the last bit (the two fields are
   byte-for-byte equal).
2. **Numerically-equivalent** — the same answer for all practical purposes, but
   *not* byte-for-byte: numbers differ only by tiny floating-point rounding
   (~10⁻¹⁵), or a few cells pick an equally-valid alternative.
3. **Reproducible** — the same code + seed always gives the same result.

What we observed:

| Case | Class |
|---|---|
| cont2d, cat2d, bivariate | **bitwise** — identical to the last bit |
| fold3d (3-D categorical) | **numerically-equivalent** — a few cells differ (explained below) |
| variation (earlier campaigns) | **numerically-equivalent** — values differ by ~10⁻¹⁵ |

### Where the tiny difference comes from

Python and Rust add up the **same numbers**, but in a **different order**:

- **Python** uses **NumPy → BLAS** (BLAS = "Basic Linear Algebra Subprograms", the
  fast math library NumPy calls under the hood for sums and dot products). It adds
  the numbers in a **chunked, blocked order** for speed.
- **Rust** adds them **one at a time, left to right** (a "sequential fold" — just
  a running total over the list).

Floating-point addition is **not perfectly associative**: adding the same numbers
in a different order can change the very **last bit** (~5×10⁻¹⁶). It's a rounding
artifact, **not a different algorithm** — substituting NumPy's summation into the
Rust run reproduces Python *exactly*, so the summation order is the only cause.

**A concrete example (three numbers).** Take `0.1`, `0.2`, `0.3`. Added
left-to-right (Rust's way):

```
(0.1 + 0.2) + 0.3  →  0.30000000000000004 + 0.3  →  0.6000000000000001
```

Grouped differently (closer to a blocked/pairwise sum):

```
0.1 + (0.2 + 0.3)  →  0.1 + 0.5  →  0.6
```

Same three numbers, two orders, two different results (`0.6000000000000001` vs
`0.6`) — because `0.1 + 0.2` already rounds *up* to `0.30000000000000004`, while
`0.2 + 0.3` happens to round to *exactly* `0.5`. A neighbourhood distance is just
a longer version of this sum, so Python's BLAS-blocked order and Rust's
left-to-right order can land on values that differ by ~10⁻¹⁵. **The same tiny
difference happens for every metric; it only ever *changes a result* when two
candidates are exactly tied — and only categorical distances tie.**

### What that tiny difference actually does (per metric)

The rounding happens for **every** metric, but its *effect* differs — and **only
categorical ever picks a different match**:

| Metric | What happens | Result |
|---|---|---|
| **L1 / L2 / Lp** | Distances are real numbers → two candidates essentially never tie → the **same** match is chosen → the copied value is identical | **bitwise** |
| **variation** | The **same** match is chosen when compared pure Python and Rust back-end, but the copied value is an *average* (a mean-shift) that rounds slightly differently → off by ~10⁻¹⁵ (invisible), on many cells | numerically-equivalent (Same node, slightly different value )|
| **categorical** | Distances are *quantized*, so two candidates can be **exactly** tied → the last bit picks a **different** match → one cell gets another, equally-valid category | numerically-equivalent |

**Why only categorical ties — "real-valued" vs "quantized".** The difference is
whether the distance can land on a *smooth* scale or only on *discrete steps*:

- **L1 / L2 / Lp are real-valued.** They're built from continuous measurements
  (porosity, amplitude, …), so the distance is a continuous number with many
  decimals (`0.4837291…`). With a virtually infinite range of possible values,
  two different candidates essentially **never** land on the exact same distance →
  **no ties** → the tiny rounding can't change *which* one is smallest → same
  winner in Python and Rust.
- **Categorical is quantized.** It's built from labels (facies 0/1/2), where each
  neighbour is just **match = 0** or **mismatch = 1**. The distance is the sum of
  the weights at the mismatching positions, so it can only take a small, discrete
  set of values — it comes in **steps** ("quantized"). Many candidates then hit
  the **exact same** distance → genuine ties → the last-bit rounding decides the
  tie differently → a **different, equally-valid** match.


### How a tie gets broken — and why the two engines can disagree

Both engines pick a match **exactly the same way**. Scanning candidates in the
(seed-fixed) order, each keeps a **running best** — the smallest distance seen so
far — and replaces it only when a new candidate is **strictly smaller**:

> *Is this candidate's distance strictly smaller than the best so far? If yes, it
> becomes the new best; if not, keep the current best.*

Same rule, same scan order, in Python and Rust. One consequence of *strictly*
smaller: on an exact tie the **first** candidate seen keeps the win — identically
in both engines. If the computed distances were bit-for-bit equal, Python and
Rust would always agree.

The disagreement appears **only** when the ~10⁻¹⁵ rounding makes two *truly
equal* distances come out unequal — and in **opposite directions**. Suppose the
scan sees candidate A first, then B, both truly `0.3`:

| Engine | computes A | computes B | visiting B: is B < A? | winner |
|---|---|---|:--:|:--:|
| **Python** | `0.2999999999999998` | `0.3000000000000001` | No | **A** |
| **Rust** | `0.3000000000000001` | `0.2999999999999998` | Yes → B replaces A | **B** |

Same rule, same order, same true distances — but Python happened to round A lower
and Rust rounded B lower (a byproduct of blocked-vs-sequential summation, *not*
any tie-break policy). The identical comparison fires **No** in one engine and
**Yes** in the other, so a different — but equally valid, exactly-tied — TI cell
is copied. **There is no algorithm choosing A or B; floating-point addition does,
and its direction is deterministic but data-dependent** (each engine always
reproduces its own choice, which is why each is fully reproducible).

So the "pick a different node" effect is **categorical-only**. It shows up in
**3-D** because 3-D neighbourhoods are dense (many cells sit at the same distance
from a node), so exact ties are common; in **2-D** they're rare, which is why 2-D
categorical (cat2d) stays **bitwise**.

---

## 5. Conclusions

- The Rust engine gives a solid **single-thread speedup (1.5–16.5×)** and large
  **memory savings (~60–70 %)** over pure Python, with identical or numerically-
  equivalent results.
- **Parallelism is the big win at scale**: near-linear scaling (**9× on 10
  threads, 90 % efficiency**) on the realistic 197k-node 3-D example — a ~4-hour
  run in ~26 minutes — with room to scale further on the 112-core HPC.
- **Reproducibility is exact** across thread counts; Python↔Rust differences are
  understood, bounded and expected (categorical near-tie / float tolerance).
- **Small grids mislead**: they have short, noisy runtimes and poor apparent
  scaling; realistic grids scale cleanly. Use larger domains and report per-seed
  variability.

**Suggested next steps:** sweep higher thread counts on the HPC (16, 32, 64) to
find where scaling saturates; run a couple more seeds at native scale to bound
the variability; and, if a strict Python↔Rust match is ever required for
categorical, decide the tie-break policy explicitly (otherwise treat as
numerically-equivalent).

---

## 6. How to reproduce

Assuming `gstools` (with the MPS module) and `gstools_core` are already
installed in the active environment (see `README.md`):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Experiment 1 — Python vs Rust + scaling (feasible domains):
python scripts/benchmark_scaling.py --full \
    --cases cat2d,cont2d,bivariate,fold3d --seeds 3 --reps 3

# Experiment 2 — native-scale 3-D thread scaling (Rust-only, HPC recommended):
python scripts/benchmark_scaling.py --full --cases fold3d_native \
    --seeds 1 --reps 1 --threads 1,2,4,8,10 --scan 0.15

# Peak-memory: Python-serial vs Rust, tracemalloc + RSS, isolated processes:
python scripts/benchmark_scaling.py --measure-memory --full \
    --cases cat2d,cont2d,bivariate

# Re-generate a report from an existing results folder (no re-runs):
python scripts/benchmark_scaling.py --report-only results/<folder>
```

Each run writes a timestamped `results/<ts>_<gstools-sha>_<core-sha>/` folder
with `REPORT.md`, `records.json`, `analysis.json`, `manifest.json` and `plots/`.

## 7. Caveats

- The two experiments are on **different machines** — do not compare their
  absolute times directly; compare *speedup ratios* within each.
- The native run used **`scan_fraction=0.15`** (not the example's 0.5) for
  feasibility; scaling behaviour is not sensitive to this, but absolute runtime
  is.
- Peak-memory savings are measured on the **Python** side (`tracemalloc`); the
  Rust engine's own allocations are not counted, so it is a Python-side saving,
  not a full-process one. For the true total-process figure, measure **RSS**
  (resident set size, the RAM the OS reports for the whole process). Both are
  produced by `python scripts/benchmark_scaling.py --measure-memory` (it runs
  each case's Python-serial and Rust simulation in isolated child processes and
  records `tracemalloc` peak and process peak RSS side by side).
