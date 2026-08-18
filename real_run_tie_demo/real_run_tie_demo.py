#!/usr/bin/env python3
"""Expose a real categorical DS candidate-choice divergence.

The script first runs the public GSTools DirectSampling API with the Python and
Rust backends.  It then replays the Python run while evaluating every shared
data event with both repository distance kernels.  The first differing output
node is therefore inspected before later simulation differences can cascade.

This diagnostic intentionally uses private MPS internals from the matching
GSTools/GSTools-Core revisions named in this repository's benchmark report.
"""

from __future__ import annotations

from fractions import Fraction
import sys

import numpy as np

try:
    import gstools as gs
    import gstools_core
    import gstools.mps.simulate as simulate
    from gstools.mps import DirectSampling, MPSModel, TrainingImage
    from gstools.mps.distance import compute_node_weights
except ImportError as exc:  # pragma: no cover - environment setup failure
    raise SystemExit(
        "gstools (with MPS) and gstools_core must be installed. See ../README.md."
    ) from exc


SEED = 20260811
TI_SHAPE = (28, 28, 24)
SG_SHAPE = (12, 12, 10)
N_NEIGHBORS = 12
MAX_RADIUS = 4.0
SCAN_FRACTION = 0.05


def categorical_ti(shape: tuple[int, ...]) -> np.ndarray:
    """Three-facies synthetic training image used by the benchmark campaign."""
    grid = np.indices(shape)
    values = grid[0] // 5 + grid[1] // 7 + grid[2] // 3
    return (values % 3).astype(np.float64)


def continuous_ti(shape: tuple[int, ...]) -> np.ndarray:
    """Smooth continuous control image with the same dimensions."""
    grid = np.indices(shape)
    return np.sin(grid[0] / 6.0) * np.cos(grid[1] / 8.0) + 0.15 * np.sin(
        (grid[0] + grid[1] + grid[2]) / 9.0
    )


def simulate_field(
    ti_data: np.ndarray,
    *,
    categorical: bool,
    rust: bool,
    threads: int = 1,
) -> np.ndarray:
    """Run one fresh simulation through the public GSTools API."""
    gs.config.USE_GSTOOLS_CORE = rust
    gs.config.NUM_THREADS = threads
    if categorical:
        training_image = TrainingImage(
            ti_data,
            categorical=True,
            n_neighbors=N_NEIGHBORS,
            max_radius=MAX_RADIUS,
        )
        threshold = 0.0
    else:
        training_image = TrainingImage(
            ti_data,
            categorical=False,
            distance="l2",
            n_neighbors=N_NEIGHBORS,
            max_radius=MAX_RADIUS,
        )
        threshold = 0.1
    model = MPSModel(
        training_image,
        scan_fraction=SCAN_FRACTION,
        threshold=threshold,
    )
    axes = [np.arange(float(size)) for size in SG_SHAPE]
    field = DirectSampling(model)(axes, seed=SEED, store=False)
    return np.asarray(field)


def _same_anchor(left, right) -> bool:
    return left is not None and right is not None and np.array_equal(left, right)


def find_first_real_reversal(ti_data: np.ndarray):
    """Replay shared Python state and capture the first value-changing scan.

    The replay always writes the Python-selected value.  At each node before
    the first reversal, however, it also asks the Rust scan kernel to evaluate
    exactly the same data event, candidate order, and stored weights.
    """
    required = getattr(gstools_core, "mps_dist_block_cat", None)
    if required is None:
        raise RuntimeError(
            "gstools_core has no mps_dist_block_cat export; use the revisions "
            "recorded in ../SCALING-BENCHMARK-REPORT.md"
        )

    original_scan = simulate._scan_for_match
    original_simulate_node = simulate._DirectSamplingEngine._simulate_node
    original_backend = gs.config.USE_GSTOOLS_CORE
    context: dict[str, object] = {}
    captured: dict[str, object] = {}

    def node_wrapper(self, curr_idx, node, u_start, u_fallback):
        context["node_index"] = int(curr_idx)
        context["node"] = tuple(int(value) for value in node)
        context.setdefault("path", self.path.copy())
        return original_simulate_node(self, curr_idx, node, u_start, u_fallback)

    def scan_with_both_backends(
        lo,
        win_shape,
        int_lags,
        de_values,
        cond_masks,
        lag_norms,
        u_start,
        scan_targets,
        cfg,
    ):
        # The outer replay is a Python-engine run.  Toggle only while invoking
        # this single-node stateless scan, and always return the Python anchor.
        gs.config.USE_GSTOOLS_CORE = False
        python_anchor = original_scan(
            lo,
            win_shape,
            int_lags,
            de_values,
            cond_masks,
            lag_norms,
            u_start,
            scan_targets,
            cfg,
        )
        if captured:
            return python_anchor

        try:
            gs.config.USE_GSTOOLS_CORE = True
            rust_anchor = original_scan(
                lo,
                win_shape,
                int_lags,
                de_values,
                cond_masks,
                lag_norms,
                u_start,
                scan_targets,
                cfg,
            )
        finally:
            gs.config.USE_GSTOOLS_CORE = False

        if _same_anchor(python_anchor, rust_anchor):
            return python_anchor

        variable = next(iter(int_lags))
        python_value = float(ti_data[tuple(python_anchor)])
        rust_value = float(ti_data[tuple(rust_anchor)])
        # Different anchors that copy the same category do not change the SG
        # state.  Keep going until a candidate choice changes the output value.
        if python_value == rust_value:
            return python_anchor

        weights = compute_node_weights(
            len(de_values[variable]),
            lag_norms[variable],
            cfg.distance_power,
            cond_masks[variable],
            cfg.cond_weight,
        )
        win_size = int(np.prod(win_shape))
        ti_size = int(np.prod(cfg.ti_shape))
        max_scan = max(
            1,
            min(win_size, int(cfg.scan_fraction * ti_size)),
        )
        start = int(u_start * win_size)
        positions = (start + np.arange(max_scan)) % win_size
        anchors = np.asarray(lo) + np.column_stack(
            np.unravel_index(positions, win_shape)
        )
        strides = cfg.ti_strides[variable]
        bases = (anchors @ strides).astype(np.int64)
        flat_lags = (int_lags[variable] @ strides).astype(np.int64)
        ti_events = cfg.ti_flat[variable][bases[:, None] + flat_lags[None, :]]
        python_distances = np.dot(
            (de_values[variable] != ti_events).astype(np.float64),
            weights,
        )
        rust_distances = np.asarray(
            required(
                de_values[variable],
                cfg.ti_flat_f64[variable],
                bases,
                flat_lags,
                weights,
            )
        )
        python_index = int(np.argmin(python_distances))
        rust_index = int(np.argmin(rust_distances))
        if not np.array_equal(anchors[python_index], python_anchor):
            raise RuntimeError("diagnostic Python argmin did not match the scan")
        if not np.array_equal(anchors[rust_index], rust_anchor):
            raise RuntimeError("diagnostic Rust argmin did not match the scan")

        mismatch_masks = np.vstack(
            [
                de_values[variable] != ti_events[python_index],
                de_values[variable] != ti_events[rust_index],
            ]
        )
        exact_sums = [
            sum(
                (Fraction.from_float(float(weight)) for weight in weights[mask]),
                start=Fraction(0),
            )
            for mask in mismatch_masks
        ]
        captured.update(
            node_index=context["node_index"],
            node=context["node"],
            path=context["path"],
            data_event=de_values[variable].copy(),
            lags=int_lags[variable].copy(),
            weights=weights.copy(),
            anchors=anchors,
            python_distances=python_distances,
            rust_distances=rust_distances,
            python_index=python_index,
            rust_index=rust_index,
            python_value=python_value,
            rust_value=rust_value,
            mismatch_masks=mismatch_masks,
            exact_sums=exact_sums,
            start=start,
            max_scan=max_scan,
            win_shape=tuple(int(value) for value in win_shape),
        )
        return python_anchor

    simulate._DirectSamplingEngine._simulate_node = node_wrapper
    simulate._scan_for_match = scan_with_both_backends
    try:
        replay = simulate_field(ti_data, categorical=True, rust=False)
    finally:
        simulate._scan_for_match = original_scan
        simulate._DirectSamplingEngine._simulate_node = original_simulate_node
        gs.config.USE_GSTOOLS_CORE = original_backend

    if not captured:
        raise RuntimeError(
            "this NumPy/BLAS build did not reproduce a value-changing scan "
            "reversal for the reference case"
        )
    return replay, captured


def print_reversal(case: dict[str, object]) -> bool:
    """Print the candidate-level evidence and return whether it is coherent."""
    a_index = case["python_index"]
    b_index = case["rust_index"]
    anchors = case["anchors"]
    masks = case["mismatch_masks"]
    python_distances = case["python_distances"]
    rust_distances = case["rust_distances"]

    exact_tie = case["exact_sums"][0] == case["exact_sums"][1]
    same_weight_multiset = sorted(case["weights"][masks[0]].tolist()) == sorted(
        case["weights"][masks[1]].tolist()
    )
    python_a_lt_b = bool(python_distances[a_index] < python_distances[b_index])
    rust_a_lt_b = bool(rust_distances[a_index] < rust_distances[b_index])

    print("\n=== 2. Shared-state candidate forensics ===")
    print(f"  simulation node : {case['node']} (path index {case['node_index']})")
    print(
        f"  search          : {case['max_scan']} candidates, "
        f"start={case['start']}, window={case['win_shape']}"
    )
    print(f"  data event      : {len(case['weights'])} informed neighbours")
    print("  Candidate B is encountered first; Candidate A appears later.")
    print(
        f"    B: scan offset {b_index:3d}, anchor "
        f"{tuple(int(value) for value in anchors[b_index])}, "
        f"copied category {case['rust_value']:.0f}, "
        f"mismatches {int(masks[1].sum())}/{len(masks[1])}"
    )
    print(
        f"    A: scan offset {a_index:3d}, anchor "
        f"{tuple(int(value) for value in anchors[a_index])}, "
        f"copied category {case['python_value']:.0f}, "
        f"mismatches {int(masks[0].sum())}/{len(masks[0])}"
    )
    print(f"  same mismatch-weight multiset: {same_weight_multiset}")
    print(f"  exact stored-f64 sums are tied: {exact_tie}")

    print("\n=== 3. The strict '<' decision ===")
    print("  Python / NumPy dot:")
    print(f"    score(A) = {python_distances[a_index]:.17f}")
    print(f"    score(B) = {python_distances[b_index]:.17f}")
    print(f"    score(A) < score(B): {python_a_lt_b}  -> winner A")
    print("  Rust / sequential f64 fold:")
    print(f"    score(A) = {rust_distances[a_index]:.17f}")
    print(f"    score(B) = {rust_distances[b_index]:.17f}")
    print(f"    score(A) < score(B): {rust_a_lt_b} -> keep earlier B")
    print(
        "  Interpretation: one-ULP reduction-order rounding changes the "
        "strict comparison."
    )
    print("  Both outcomes obey the same scan rule; the mathematically tied candidates")
    print("  copy different valid facies.")
    return bool(
        exact_tie
        and same_weight_multiset
        and b_index < a_index
        and python_a_lt_b
        and not rust_a_lt_b
    )


def main() -> int:
    core_version = getattr(gstools_core, "__version__", "?")
    print(
        f"Python {sys.version.split()[0]}, GSTools {gs.__version__}, "
        f"GSTools-Core {core_version}, NumPy {np.__version__}"
    )
    print(f"TI {TI_SHAPE}, SG {SG_SHAPE} = {int(np.prod(SG_SHAPE))} nodes, seed {SEED}")

    categorical = categorical_ti(TI_SHAPE)
    python_field = simulate_field(categorical, categorical=True, rust=False)
    rust_field = simulate_field(categorical, categorical=True, rust=True)
    differences = np.argwhere(python_field != rust_field)

    replay, case = find_first_real_reversal(categorical)
    replay_matches = bool(np.array_equal(replay, python_field))
    path = case["path"]
    path_difference_indices = np.flatnonzero(
        [python_field[tuple(node)] != rust_field[tuple(node)] for node in path]
    )
    first_path_difference = int(path_difference_indices[0])
    shared_until_case = first_path_difference == case["node_index"]
    case_node = case["node"]
    full_run_matches_case = bool(
        python_field[case_node] == case["python_value"]
        and rust_field[case_node] == case["rust_value"]
    )

    print("\n=== 1. Actual end-to-end DirectSampling runs ===")
    print(
        f"  differing cells : {len(differences)} / {python_field.size} "
        f"({100.0 * len(differences) / python_field.size:.2f}%)"
    )
    print(f"  diagnostic replay equals Python field: {replay_matches}")
    print(f"  fields are identical before captured path node: {shared_until_case}")
    print(
        f"  first path-order change: {case_node}: "
        f"Python {python_field[case_node]:.0f}, Rust {rust_field[case_node]:.0f}"
    )

    reversal_ok = print_reversal(case)

    rust_two_threads = simulate_field(
        categorical, categorical=True, rust=True, threads=2
    )
    rust_reproducible = bool(np.array_equal(rust_field, rust_two_threads))
    continuous = continuous_ti(TI_SHAPE)
    continuous_python = simulate_field(continuous, categorical=False, rust=False)
    continuous_rust = simulate_field(continuous, categorical=False, rust=True)
    continuous_control = bool(np.array_equal(continuous_python, continuous_rust))
    print("\n=== 4. Controls ===")
    print(f"  Rust 1 thread == Rust 2 threads: {rust_reproducible}")
    print(f"  continuous L2 control is bit-identical: {continuous_control}")
    print("  (The control describes this case only; continuous near-ties remain")
    print("  possible in principle.)")

    ok = bool(
        len(differences) > 0
        and replay_matches
        and shared_until_case
        and full_run_matches_case
        and reversal_ok
        and rust_reproducible
        and continuous_control
    )
    print(
        "\nRESULT: "
        + (
            "real candidate-selection tie demonstrated"
            if ok
            else "UNEXPECTED result; inspect the checks above"
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
