# Real-run candidate-selection tie demo

This is the repository's end-to-end Python/Rust candidate-selection example.
It runs a real categorical MPS Direct-Sampling simulation through the public
GSTools API with the same training image, parameters, and seed on both
backends. It then zooms in on the first output-changing candidate choice while
both simulations still have the same state.

The reference run exposes this decision:

| Backend calculation | score(A) | score(B) | `A < B` | Selected |
|---|---:|---:|:---:|:---:|
| Python `numpy.dot` | `0.49999999999999994` | `0.50000000000000000` | `True` | A |
| Rust `f64` fold | `0.49999999999999994` | `0.49999999999999994` | `False` | B |

Candidate B occurs first in scan order. Candidate A occurs later. Each
candidate mismatches 6 of the same 12 equally weighted neighbours, so their
exact sums over the stored weights are tied. Python's computed A score is one
ULP below its B score, so strict `A < B` replaces B. Rust computes a tie, so the
same strict comparison is false and the established rule keeps the earlier B.
A copies category 1; B copies category 0.

That is the point of the example: both backends implement the same objective
and tie-breaking rule. Floating-point addition is not associative, and a
vectorized/BLAS reduction need not group additions like a sequential Rust
fold. When the mathematical objective has more than one equally good
candidate, a last-bit difference can select a different—but valid—minimum.

## What the script verifies

1. It runs actual Python- and Rust-backed `DirectSampling` fields.
2. It replays the Python field and evaluates each shared data event with both
   repository kernels, always writing the Python result so the replay remains
   controlled.
3. It verifies that the captured node is the first field difference in
   simulation-path order. Therefore prior grid state, neighbour values,
   candidate order, and weights are shared; this is not a later cascade effect.
4. It verifies the two candidates use the same mismatch-weight multiset and
   have exactly equal sums when the stored IEEE-754 weights are treated as
   exact numbers.
5. It checks that Rust is bit-identical at one and two threads and runs a
   continuous L2 control, which is bit-identical for this particular case.

On the reference environment the first change is at simulation path index 148,
node `(11, 1, 4)`. The final fields differ at 54 of 1440 cells because that
first valid alternative changes data events seen by later nodes.

## Requirements

Use the matching GSTools and GSTools-Core revisions recorded in
`../SCALING-BENCHMARK-REPORT.md`:

- GSTools commit `c36474f` (`0.0.4.dev41`)
- GSTools-Core commit `92af725` (`1.3.0`)
- NumPy

The end-to-end runs use the public API. The forensic replay deliberately uses
private MPS instrumentation seams and the `mps_dist_block_cat` extension export,
so it is a version-specific diagnostic rather than stable library API.

## Run

From this directory:

```bash
./run_demo.sh
```

or directly:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python real_run_tie_demo.py
```

BLAS is pinned to one thread to keep the reference calculation controlled. A
successful reference run ends with:

```text
RESULT: real candidate-selection tie demonstrated
```

See `EXPECTED-OUTPUT.txt` for the complete reference output.

## Scope of the conclusion

This example demonstrates one real, causally isolated node selection. It does
not prove that every non-bitwise field has this cause, nor that continuous
distances can never be near-tied. Use the difference metrics recommended in
`../SCALING-BENCHMARK-REPORT.md` before claiming scientific or numerical
equivalence for another case.

The exact `numpy.dot` result can depend on NumPy, BLAS, and CPU. The script
fails clearly if the installed stack does not reproduce this reference
reversal. `EXPECTED-OUTPUT.txt` records the verified environment and result;
do not silently replace it with output from a non-reproducing platform.
