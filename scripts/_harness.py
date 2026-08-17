"""Shared helpers for the MPS Rust scaling/parity benchmark.

Self-contained: this repo assumes ``gstools`` (with the MPS module) and
``gstools_core`` are already installed in the active environment. Nothing here
imports GSTools at module load; the heavy imports happen lazily inside the
functions that need them, so this module can be imported just to collect
environment metadata.

Everything is deterministic and side-effect free apart from the explicit
``results_dir`` / ``write_json`` helpers.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Repository layout -----------------------------------------------------------

HARNESS_ROOT = Path(__file__).resolve().parent.parent  # repo root
DATA_ROOT = HARNESS_ROOT / "data"
RESULTS_ROOT = HARNESS_ROOT / "results"


def ensure_gstools_on_path():
    """No-op: this repo uses the *installed* gstools.

    Kept as a hook so scripts can call it uniformly. If you want to run against
    an in-tree checkout instead of the installed package, set the environment
    variable ``GSTOOLS_SRC`` to that ``.../GSTools/src`` directory.
    """
    src = os.environ.get("GSTOOLS_SRC")
    if src and src not in sys.path:
        sys.path.insert(0, src)


# Deterministic hashing -------------------------------------------------------


def sha256_array(arr):
    """SHA-256 of an ndarray, canonicalized over dtype, shape, and C-order bytes.

    NaN and inf are hashed by their exact IEEE-754 bytes, so two arrays with a
    NaN in the same position hash equal.
    """
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def arrays_bit_identical(a, b):
    """Exact equality including matching NaN/inf placement and dtype/shape."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b, equal_nan=True))


# Environment manifest --------------------------------------------------------


def _version(mod_name, attr="__version__"):
    try:
        mod = __import__(mod_name)
        return getattr(mod, attr, "unknown")
    except Exception as exc:  # noqa: BLE001
        return f"import-failed: {exc}"


def _command_version(*command):
    try:
        return (
            subprocess.check_output(command, stderr=subprocess.STDOUT).decode().strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return f"unavailable: {exc}"


def environment_manifest():
    """Collect a full environment fingerprint for reproducibility records."""
    ensure_gstools_on_path()

    core_avail = False
    core_version = None
    try:
        import gstools_core

        core_avail = True
        core_version = getattr(gstools_core, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        core_avail = False

    use_core = None
    gstools_version = None
    core_avail_flag = None
    try:
        import gstools as gs

        gstools_version = getattr(gs, "__version__", "unknown")
        use_core = bool(gs.config.USE_GSTOOLS_CORE)
        core_avail_flag = bool(gs.config._GSTOOLS_CORE_AVAIL)
    except Exception as exc:  # noqa: BLE001
        gstools_version = f"import-failed: {exc}"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
            "python_impl": platform.python_implementation(),
            "cpu_count": os.cpu_count(),
        },
        "versions": {
            "numpy": _version("numpy"),
            "gstools": gstools_version,
            "gstools_core": core_version,
            "rustc": _command_version("rustc", "--version"),
        },
        "backend": {
            "gstools_core_importable": core_avail,
            "GSTOOLS_CORE_AVAIL": core_avail_flag,
            "USE_GSTOOLS_CORE": use_core,
        },
        "executable": sys.executable,
    }


# Results directory + JSON ----------------------------------------------------


def timestamp_slug():
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def results_dir(create=True):
    """Return a fresh timestamped results directory."""
    env = environment_manifest()
    gsv = str(env["versions"]["gstools"]).replace(" ", "")[:12] or "nogs"
    core = str(env["versions"]["gstools_core"]).replace(" ", "")[:12] or "nocore"
    name = f"{timestamp_slug()}_gs-{gsv}_core-{core}"
    path = RESULTS_ROOT / name
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=_json_default)
        fh.write("\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)
