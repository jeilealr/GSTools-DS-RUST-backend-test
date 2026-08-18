# GSTools DS — Rust backend scaling & parity tests

Self-contained benchmark suite behind **`SCALING-BENCHMARK-REPORT.md`** (and its
PDF): thread-scaling, Python-vs-Rust speedup, and parity/reproducibility for the
parallelised Rust MPS **Direct Sampling** backend in GSTools.

Everything needed to reproduce the report lives in this one repo — the benchmark
driver, the two training-image inputs, the figures, and the reference result
folders the report's numbers come from.

## Assumptions (read first)

This repo **assumes `gstools` and `gstools_core` are already installed** in the
active environment, with the Rust core built and importable:

```bash
python -c "import gstools, gstools_core; print(gstools.__version__, gstools_core.__version__)"
```

If that fails, install/build them first (they are intentionally not vendored
here). The report was produced with GSTools `c36474f` and GSTools-Core `92af725`
(gstools `0.0.4.dev41`, gstools_core `1.3.0`).

Then the lightweight extras:

```bash
pip install -r requirements.txt
```

## Real Python/Rust candidate-selection demo

`real_run_tie_demo/` is the repository's executable explanation of why a
categorical Python/Rust field can be non-bitwise without either backend being
incorrect. It runs actual `DirectSampling` fields through both backends, then
captures the first output-changing node while their prior simulation state is
still identical.

In the reference run, two candidates have exactly tied stored-weight sums.
Python's `numpy.dot` rounds Candidate A one ULP below Candidate B and selects A;
Rust's sequential fold computes a tie and keeps the earlier Candidate B. Run it
with:

```bash
cd real_run_tie_demo
./run_demo.sh
```

The demo, its full expected output, and the limits of the conclusion are
documented in `real_run_tie_demo/README.md`.

## Reproduce the report

Both experiments are driven by the single script `scripts/benchmark_scaling.py`.
BLAS is pinned to one thread so the sweep measures Rust's Rayon parallelism, not
hidden library threads.

**Experiment 1 — Python-vs-Rust + scaling (the 4 comparable cases):**

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/benchmark_scaling.py --full \
    --cases cat2d,cont2d,bivariate,fold3d \
    --threads 1,2,4,8,10 --seeds 3
```

**Experiment 2 — native-scale 3-D (Rust-only; run on an HPC node):**

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/benchmark_scaling.py --full \
    --cases fold3d_native \
    --threads 1,2,4,8,10 --seeds 1 --scan 0.15
```

Each run writes a fresh timestamped folder under `results/` containing
`records.json`, `analysis.json`, `manifest.json`, `plots/`, and a `REPORT.md`.
Adjust `--threads` to your core count.

**Peak-memory comparison (Python-serial vs Rust):**

```bash
python scripts/benchmark_scaling.py --measure-memory --full \
    --cases cat2d,cont2d,bivariate
```

Runs each case's Python and Rust simulation in isolated child processes and
reports `tracemalloc` peak (Python-side) and process peak RSS side by side. The
stored full run measured **15.8–44.4% lower Python-tracked peaks**, while
whole-process RSS was effectively unchanged or slightly higher for Rust.

**Quick sanity run (small domains, ~1 min):**

```bash
python scripts/benchmark_scaling.py --quick --cases cat2d,cont2d,bivariate,fold3d \
    --threads 1,2 --seeds 1 --reps 1
```

### Re-analyse an existing run (no simulations)

```bash
python scripts/benchmark_scaling.py --report-only results/<timestamped-dir>
```

## Regenerate the PDF

```bash
python scripts/md2pdf.py SCALING-BENCHMARK-REPORT.md SCALING-BENCHMARK-REPORT.pdf
```

`md2pdf.py` renders Markdown → HTML → PDF via headless Google Chrome (macOS path
baked in) and inlines the `figures/` images, so the PDF is self-contained. It
needs only `markdown` + `pygments` (not numpy/gstools).

## The benchmark cases

| Case | Dim | Type | Source |
|---|---|---|---|
| `cat2d` | 2-D | categorical (DSBC) | synthetic |
| `cont2d` | 2-D | continuous L2 (DS) | synthetic |
| `bivariate` | 2-D | facies L1 + resistivity L2 | Strebelle TI (`data/`) |
| `fold3d` | 3-D | categorical (DSBC) | GAIA-UNIL fold TI (`data/`) |
| `fold3d_native` | 3-D | categorical, native size (~197k nodes) | GAIA-UNIL fold TI (`data/`) |

`cat2d`/`cont2d` are generated on the fly; `bivariate`, `fold3d` and
`fold3d_native` load the training images bundled in `data/`.

## Layout

```
SCALING-BENCHMARK-REPORT.md   the report (source of truth)
SCALING-BENCHMARK-REPORT.pdf  rendered PDF
scripts/
  benchmark_scaling.py        the whole campaign (cases, sweep, parity, plots, report)
  _harness.py                 env manifest, hashing, results-dir helpers
  md2pdf.py                   Markdown -> PDF (headless Chrome)
data/
  strebelle_facies_resistivity_ti.npz   bivariate TI
  gaia_unil_fold_categorical_3d.npz     3-D fold TI
figures/                      plots embedded in the report
results/                      the two reference runs behind the report's numbers
real_run_tie_demo/
  real_run_tie_demo.py        actual Python/Rust run + first-node forensics
  run_demo.sh                 controlled runner with BLAS threads pinned to 1
  EXPECTED-OUTPUT.txt         verified reference output
requirements.txt              pure-Python extras (gstools/gstools_core assumed installed)
```
