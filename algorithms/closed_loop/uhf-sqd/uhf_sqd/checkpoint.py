"""Checkpoint of a walker's configuration-recovery loop, so a long recovery can resume.

The checkpoint is kunalroy332's design, ported from kunalroy332/qcsc-prefect main at 149c564
(``algorithms/sbd/sbd/sqd.py``; commits 4a60460, dbf25c9 and 34d89f2 by kunalroy332, and 73aa034
by Boseong Kim for the per-spin carryover): after every recovery step
the walker writes ``ckpt_t<trial>_w<walker>.npz`` atomically, and a later run that finds it
continues with the next step. Two things differ from the source:

- **The whole loop state is kept**, so that a resumed run makes the same draws and reaches the
  same energies as an uninterrupted one. The source kept the occupancies, the best energy and the
  best carryover; it restarted the walker's random generator from its seed and fed the best
  carryover, not the last one, to the next step. Here the file also holds the generator state,
  the carryover of the last step, the best pass and the recovery trace.
- **The file records what it belongs to** (:func:`resume_key`): the samples and how they were
  obtained, the Hamiltonian and reference, the walker's initial occupancies and carryover,
  ``sqd_dim``, ``n_batches``, the walker seed, the subsampling keywords, and the solver's
  Davidson and carryover settings and extra arguments. A run with another key refuses it
  instead of resuming from it. The source had no such check in the flow. The values that come
  from UCCSD (the initial occupancies, a device walker's LUCJ parameters) are compared to
  ``APPROX_ATOL``, the rest exactly. A larger
  ``n_recovery_steps`` adds steps; a smaller one than the steps already completed is refused.
  Where the solver runs (its mode, communicator grid, executable and block names) may change.
- **A device walker resumes from its saved pool.** The file records where the walker's samples
  are (``samples_uri``: the pool the device run saved, or the saved pool it read). A resumed
  walker reads them from there and does not sample again; a device walker whose checkpoint has
  no saved pool stops before it samples.

An unreadable file is ignored with a warning and the walker starts from step 0, as in the source.
A failed write is logged and never stops the calculation.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "uhf-sqd-recovery-checkpoint/1"


# The SBDSolverJob settings that change a solve's result, and so enter the resume key.
# user_args are appended to the driver's command line and can override the others.
SOLVER_SETTINGS = ("integrals", "block", "iteration", "tolerance", "carryover_ratio")
SOLVER_SETTINGS += ("carryover_type", "user_args")

# The resume key's values that come from UCCSD on the reference: the walker's initial occupancies
# and a device walker's LUCJ parameters. UCCSD on a multithreaded BLAS is not bitwise reproducible
# from one run to the next (by about 1e-11 on a ROQUO login node), so the key keeps these values
# and a run whose values differ by at most APPROX_ATOL resumes. The other entries must be equal.
APPROX_ATOL = 1e-6


def array_sha256(*arrays) -> str:
    """One digest of the dtype, shape and contents of each array."""
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(f"{array.dtype.str}{array.shape};".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def checkpoint_path(directory: str | os.PathLike, trial_index: int, walker_index: int) -> Path:
    """The source's file name, one per trial and walker."""
    return Path(directory).expanduser() / f"ckpt_t{trial_index:02d}_w{walker_index}.npz"


def resume_key(
    *,
    packed_bits: np.ndarray,
    num_bits: int,
    elec_props,
    sqd_dim: int,
    n_batches: int,
    walker_seed: int,
    subsampling: dict[str, Any],
    solver,
    initial_occupancy: tuple[np.ndarray, np.ndarray],
    initial_carryover: tuple[np.ndarray, np.ndarray],
    sampling: dict[str, Any],
) -> dict[str, Any]:
    """What a checkpoint belongs to: everything that, besides the loop state, decides the steps.

    - The samples (their digest) and ``sampling``, how they were obtained: a saved pool, or the
      quantum source, shots, circuit settings and LUCJ parameters. A resumed walker reads its
      samples from the checkpoint's pool, so the settings that produced them are compared too.
    - The reference, the walker's initial occupancies and initial carryover (alpha, beta).
    - ``sqd_dim``, ``n_batches``, the walker seed and the subsampling keywords.
    - ``solver``, the ``SBDSolverJob``: its integrals, Davidson settings (block, iteration,
      tolerance), carryover settings (ratio, type) and extra driver arguments (``user_args``).
      Its mode, grid, executable and block names do not enter.
    """
    packed = np.ascontiguousarray(packed_bits, dtype=np.uint8)
    return {
        "samples_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
        "samples_shape": [int(n) for n in packed.shape],
        "num_bits": int(num_bits),
        "norb": int(elec_props.num_orbitals),
        "nelec": [int(n) for n in elec_props.num_electrons],
        "reference_cache_key": str(elec_props.reference_cache_key),
        "sqd_dim": int(sqd_dim),
        "n_batches": int(n_batches),
        "walker_seed": int(walker_seed),
        "subsampling": {name: subsampling[name] for name in sorted(subsampling)},
        "solver": {name: _plain(getattr(solver, name, None)) for name in SOLVER_SETTINGS},
        "initial": {
            "occupancy": [np.asarray(o, dtype=np.float64).tolist() for o in initial_occupancy],
            "carryover_sha256": array_sha256(
                *(np.asarray(c, dtype=bool) for c in initial_carryover)
            ),
        },
        "sampling": sampling,
    }


def _plain(value):
    return list(value) if isinstance(value, (list, tuple)) else value


def _occupancy_sha256(value) -> str:
    return array_sha256(*(np.asarray(o, dtype=np.float64) for o in value))


def _ucj_parameter_sha256(value) -> str:
    return array_sha256(np.asarray(value, dtype=np.float64))


# The sections of the key with a value compared to APPROX_ATOL: the value's name, and the name and
# digest of the field that checkpoints written before the value was kept have instead.
_APPROX_FIELDS = {
    "initial": ("occupancy", "occupancy_sha256", _occupancy_sha256),
    "sampling": ("ucj_parameter", "ucj_parameter_sha256", _ucj_parameter_sha256),
}


def _max_delta(value, saved) -> float | None:
    """The largest difference of two arrays of numbers, or None if their shapes differ."""
    try:
        now, then = np.asarray(value, dtype=np.float64), np.asarray(saved, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if now.shape != then.shape:
        return None
    return float(np.abs(now - then).max(initial=0.0))


def _same_section(name: str, value, saved, deltas: dict[str, float]) -> bool:
    """Whether one section of the key matches the checkpoint's; differences within
    APPROX_ATOL are recorded in ``deltas``."""
    if name not in _APPROX_FIELDS or not isinstance(value, dict) or not isinstance(saved, dict):
        return value == saved
    field_name, legacy_name, digest = _APPROX_FIELDS[name]
    if field_name not in value:
        return value == saved
    rest = {k: v for k, v in value.items() if k != field_name}
    if legacy_name in saved and field_name not in saved:
        # Written before the value was kept: only its digest is there, compared exactly.
        return {**rest, legacy_name: digest(value[field_name])} == saved
    if field_name not in saved or rest != {k: v for k, v in saved.items() if k != field_name}:
        return False
    delta = _max_delta(value[field_name], saved[field_name])
    if delta is None or delta > APPROX_ATOL:
        return False
    if delta:
        deltas[f"{name}.{field_name}"] = delta
    return True


@dataclass
class RecoveryState:
    """The recovery loop's state after ``next_step`` completed steps."""

    next_step: int
    avg_occ: tuple[np.ndarray, np.ndarray]
    carryover: np.ndarray
    carryover_b: np.ndarray
    rng_state: dict[str, Any]
    best_energy: float | None = None
    best_carryover: np.ndarray | None = None
    best_carryover_b: np.ndarray | None = None
    best_report: str | None = None
    best_num_post: int = 0
    best_net_dim: int = 0
    recovery_trace: list[dict] = field(default_factory=list)
    samples_uri: str | None = None


def _text(value: Any) -> np.ndarray:
    data = json.dumps(value, sort_keys=True)
    return np.array([data], dtype=f"<U{max(1, len(data))}")


def _json(array: np.ndarray) -> Any:
    return json.loads(str(np.asarray(array).reshape(-1)[0]))


def _bool_rows(array: np.ndarray | None, norb: int) -> np.ndarray:
    if array is None:
        return np.empty((0, norb), dtype=bool)
    array = np.asarray(array, dtype=bool)
    return array.reshape(-1, norb) if array.size else np.empty((0, norb), dtype=bool)


def save_checkpoint(path: Path, key: dict, state: RecoveryState, logger) -> None:
    """Write ``state`` atomically (tmp file, then rename). A failure is logged, never raised."""
    path = Path(path)
    norb = int(key["norb"])
    best = state.best_energy
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A temporary file of its own in the same directory, then an atomic rename: two writers
        # never share a temporary file. np.savez on a file handle keeps the file name.
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        with os.fdopen(fd, "wb") as fh:
            np.savez(
                fh,
                format=_text(FORMAT),
                resume_key=_text(key),
                next_step=np.int64(state.next_step),
                occ_a=np.asarray(state.avg_occ[0], dtype=np.float64),
                occ_b=np.asarray(state.avg_occ[1], dtype=np.float64),
                carryover=_bool_rows(state.carryover, norb),
                carryover_b=_bool_rows(state.carryover_b, norb),
                rng_state=_text(state.rng_state),
                best_energy=np.float64(np.nan if best is None else best),
                best_carryover=_bool_rows(state.best_carryover, norb),
                best_carryover_b=_bool_rows(state.best_carryover_b, norb),
                best_report=_text(state.best_report),
                best_num_post=np.int64(state.best_num_post),
                best_net_dim=np.int64(state.best_net_dim),
                recovery_trace=_text(state.recovery_trace),
                samples_uri=_text(state.samples_uri),
            )
        os.replace(tmp, path)
        tmp = None
        logger.info(
            "[ckpt] wrote %s (next_step=%d, best=%s)",
            path,
            state.next_step,
            "none" if best is None else f"{best:.10f}",
        )
    except Exception as exc:  # checkpointing must never break the calculation
        logger.warning(
            "[ckpt] checkpoint save failed (non-fatal): %s: %s", type(exc).__name__, str(exc)[:160]
        )
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)


def checkpoint_samples(path: Path) -> tuple[bool, str | None]:
    """Whether ``path`` holds a readable checkpoint, and where its samples are.

    Read before the walker samples, so that a resumed device walker reads its saved pool instead
    of sampling again. An unreadable file counts as no checkpoint, as in :func:`load_checkpoint`.
    """
    path = Path(path)
    if not path.exists():
        return False, None
    try:
        with np.load(path, allow_pickle=False) as ck:
            if "format" not in ck.files or _json(ck["format"]) != FORMAT:
                return False, None
            return True, _json(ck["samples_uri"]) if "samples_uri" in ck.files else None
    except Exception:
        return False, None


def load_checkpoint(path: Path, key: dict, logger) -> RecoveryState | None:
    """The state saved in ``path``, or None if there is none or it cannot be read.

    Raises:
        ValueError: The checkpoint belongs to other samples, another reference or other
            subspace settings.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as ck:
            if "format" not in ck.files or _json(ck["format"]) != FORMAT:
                raise ValueError("not a uhf-sqd recovery checkpoint (no format record)")
            saved_key = _json(ck["resume_key"])
            norb = int(key["norb"])
            best = float(ck["best_energy"])
            state = RecoveryState(
                next_step=int(ck["next_step"]),
                avg_occ=(np.array(ck["occ_a"]), np.array(ck["occ_b"])),
                carryover=_bool_rows(ck["carryover"], norb),
                carryover_b=_bool_rows(ck["carryover_b"], norb),
                rng_state=_json(ck["rng_state"]),
                best_energy=None if np.isnan(best) else best,
                best_carryover=_bool_rows(ck["best_carryover"], norb),
                best_carryover_b=_bool_rows(ck["best_carryover_b"], norb),
                best_report=_json(ck["best_report"]),
                best_num_post=int(ck["best_num_post"]),
                best_net_dim=int(ck["best_net_dim"]),
                recovery_trace=list(_json(ck["recovery_trace"])),
                samples_uri=_json(ck["samples_uri"]) if "samples_uri" in ck.files else None,
            )
    except Exception as exc:  # an unreadable checkpoint must never block a fresh start
        logger.warning("[ckpt] ignoring unreadable checkpoint %s (%s)", path, exc)
        return None
    deltas: dict[str, float] = {}
    diffs = sorted(
        name
        for name in set(key) | set(saved_key)
        if not _same_section(name, key.get(name), saved_key.get(name), deltas)
    )
    if diffs:
        raise ValueError(
            f"Checkpoint {path} belongs to another run ({', '.join(diffs)} differ). Use another "
            "checkpoint_dir, or remove the file to start this walker from step 0."
        )
    for what, delta in sorted(deltas.items()):
        logger.info(
            "[ckpt] %s differs from the checkpoint's by %.1e (at most %.0e): the same run",
            what,
            delta,
            APPROX_ATOL,
        )
    logger.info(
        "[ckpt] RESUME from %s: completed %d step(s), best_energy so far=%s",
        path,
        state.next_step,
        "none" if state.best_energy is None else f"{state.best_energy:.10f}",
    )
    return state
