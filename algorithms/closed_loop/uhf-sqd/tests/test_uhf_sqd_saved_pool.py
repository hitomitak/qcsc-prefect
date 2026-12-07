"""Saved sample pools and the recovery checkpoint of walker_sqd.

Ported from kunalroy332/qcsc-prefect main at 149c564: quantum_source="saved" (b9023b1, e7e1a53),
the pool check of 3968e58, and FE4S4_CKPT_DIR (4a60460, dbf25c9, 34d89f2, 73aa034). The walker
runs without a Prefect server. The solver is a stand-in whose results depend only on the
determinants it receives, so that two runs can be compared call for call.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from qcsc_prefect_sbd import SBDResult
from test_uhf_sqd_pool import DeviceSource, device_samples
from uhf_sqd import checkpoint, data_io, sqd
from uhf_sqd_helpers import NA, NB, NORB, fake_props, ints_to_rows, prepare_walker, run_walker


class InputSolver:
    """A stand-in for SBDSolverJob.run whose result is a function of its input only."""

    root_dir = None
    integrals = "unrestricted"
    solver_mode = "cpu"

    # The settings that enter a checkpoint's resume key, as on SBDSolverJob.
    block, iteration, tolerance, carryover_ratio, carryover_type = 4, 1, 1e-2, 0.1, 0

    def __init__(self, fail_on_call: int | None = None, **settings):
        self.calls: list[tuple[list[int], list[int]]] = []
        self.fail_on_call = fail_on_call
        self.__dict__.update(settings)

    async def run(self, *, ci_strings, nelec, norb, **kwargs):
        a = sorted(int(x) for x in np.asarray(ci_strings[0]))
        b = sorted(int(x) for x in np.asarray(ci_strings[1]))
        self.calls.append((a, b))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("solver job killed")
        rows_a, rows_b = ints_to_rows(a, norb), ints_to_rows(b, norb)
        return SBDResult(
            energy=-1.0 - 1e-3 * len(a) * len(b) - 1e-9 * (sum(a) + 3 * sum(b)),
            orbital_occupancies=(rows_a.mean(axis=0), rows_b.mean(axis=0)),
            carryover_bitstrings=rows_a[: min(4, len(a))],
            carryover_bitstrings_b=rows_b[: min(3, len(b))],
        )


@pytest.fixture
def storage(monkeypatch, tmp_path):
    monkeypatch.setattr(data_io, "S3Bucket", None)
    monkeypatch.setenv("SBD_LOCAL_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(sqd, "create_lucj_circuit", lambda **kwargs: "lucj-circuit")
    return tmp_path


def _no_source(*args, **kwargs):
    raise AssertionError("a walker on a saved pool must not load the quantum source")


def device_run(monkeypatch, **kwargs):
    """A device walker; returns its result, its telemetry and the solver calls."""
    solver = InputSolver()
    prepare_walker(monkeypatch, solver=solver, source=DeviceSource(*device_samples()))
    (energy, carryover), telemetry = run_walker(**kwargs)
    return energy, carryover, telemetry, solver


def saved_run(monkeypatch, pools, solver=None, **kwargs):
    solver = solver or InputSolver()
    logger = prepare_walker(monkeypatch, solver=solver)
    monkeypatch.setattr(sqd, "load_quantum_source", _no_source)
    (energy, carryover), telemetry = run_walker(saved_samples=pools, **kwargs)
    return energy, carryover, telemetry, solver, logger


def _equal_carryover(x, y):
    return all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(x, y, strict=True))


def test_a_reloaded_pool_gives_the_device_run_again(storage, monkeypatch):
    # Same samples and seed: the reload must make the same draws, solves and result.
    energy, carryover, telemetry, solver = device_run(monkeypatch, n_steps=2, n_batches=2)
    pool = telemetry["raw_samples_path"]
    energy2, carryover2, telemetry2, solver2, _ = saved_run(
        monkeypatch, [pool], n_steps=2, n_batches=2
    )
    assert solver2.calls == solver.calls and len(solver.calls) == 4
    assert energy2 == energy and _equal_carryover(carryover2, carryover)
    assert telemetry2["recovery_trace"] == telemetry["recovery_trace"]
    assert telemetry2["saved_samples_path"] == pool
    # A saved pool is diagonalized as it is: no new pool, no reset-mitigation record.
    for key in ("raw_samples_path", "shot_retention_rate", "reset_test_passed_shots"):
        assert key not in telemetry2


def test_a_pool_is_read_from_a_plain_path_too(storage, monkeypatch):
    _, _, telemetry, solver = device_run(monkeypatch)
    path = telemetry["raw_samples_path"].removeprefix("file://")
    _, _, _, solver2, _ = saved_run(monkeypatch, [path])
    assert solver2.calls == solver.calls


def _write_pool(path, bits, ref_meta=None, **overrides):
    arrays = {
        "packed_bits": np.packbits(bits, axis=1),
        "num_bits": np.array([bits.shape[1]], dtype=np.int64),
        "num_shots": np.array([len(bits)], dtype=np.int64),
    }
    if ref_meta is not None:
        text = json.dumps(ref_meta)
        arrays["ref_meta"] = np.array([text], dtype=f"<U{len(text)}")
    arrays.update(overrides)
    np.savez(path, **arrays)
    return str(path)


def _public_pool(tmp_path, n=200, seed=3, **kwargs):
    # A pool in the Zenodo deposit's format: packed_bits, num_bits, num_shots, no ref_meta.
    bits = np.random.default_rng(seed).integers(2, size=(n, 2 * NORB), dtype=np.uint8)
    return _write_pool(tmp_path / "public_pool.npz", bits, **kwargs)


def test_a_pool_without_a_reference_record_is_used_with_a_warning(storage, monkeypatch):
    pool = _public_pool(storage)
    energy, _, telemetry, solver, logger = saved_run(monkeypatch, [pool])
    assert solver.calls and np.isfinite(energy)
    assert any("has no reference record" in w for w in logger.warnings)


def test_a_pool_of_another_width_is_refused(storage, monkeypatch):
    bits = np.zeros((10, 2 * NORB + 2), dtype=np.uint8)
    pool = _write_pool(storage / "wide.npz", bits)
    with pytest.raises(ValueError, match=r"num_bits=14, but the current Hamiltonian needs"):
        saved_run(monkeypatch, [pool])


def _meta(**changes):
    meta = sqd._pool_ref_meta(fake_props())
    meta.update(changes)
    return meta


@pytest.mark.parametrize(
    "changes, what",
    [
        ({"nelec": [NA + 1, NB]}, "nelec"),
        ({"fcidump_sha256": "cd" * 32}, "fcidump_sha256"),
        ({"reference_cache_key": "v2|" + "ab" * 32 + "|af={'x': [0]}|nelec=(3, 2)"}, "guess"),
    ],
)
def test_a_pool_of_another_reference_is_refused_unless_allowed(storage, monkeypatch, changes, what):
    bits = np.random.default_rng(0).integers(2, size=(50, 2 * NORB), dtype=np.uint8)
    pool = _write_pool(storage / f"{what}.npz", bits, ref_meta=_meta(**changes))
    with pytest.raises(ValueError, match="sampled for a different reference"):
        saved_run(monkeypatch, [pool])
    _, _, _, solver, logger = saved_run(monkeypatch, [pool], allow_pool_mismatch=True)
    assert solver.calls and any("allow_pool_mismatch" in w for w in logger.warnings)


def test_a_pool_with_another_bit_layout_is_always_refused(storage, monkeypatch):
    bits = np.zeros((10, 2 * NORB), dtype=np.uint8)
    pool = _write_pool(storage / "layout.npz", bits, ref_meta=_meta(bit_layout="alpha-left"))
    with pytest.raises(ValueError, match="bit_layout"):
        saved_run(monkeypatch, [pool], allow_pool_mismatch=True)


def test_a_damaged_pool_is_refused(storage, monkeypatch):
    bits = np.zeros((10, 2 * NORB), dtype=np.uint8)
    pool = _write_pool(storage / "shots.npz", bits, num_shots=np.array([11]))
    with pytest.raises(ValueError, match="num_shots=11 but packed_bits has 10 rows"):
        saved_run(monkeypatch, [pool])


def test_walkers_past_the_list_reuse_the_first_pool(storage, monkeypatch):
    first = _public_pool(storage, seed=1)
    prepare_walker(monkeypatch, solver=InputSolver())
    monkeypatch.setattr(sqd, "load_quantum_source", _no_source)
    params = sqd.SamplerParameters(saved_samples=[first])
    _, telemetry = sqd.walker_sqd.fn(
        trial_index=0,
        walker_index=3,
        ucj_parameter=np.zeros(3),
        circuit_params=sqd.CircuitParameters(),
        elec_props=fake_props(),
        aa_indices=[],
        ab_indices=[],
        carryover=np.full((0, NORB), False),
        sqd_dim=40,
        solver_block_name="x",
        quantum_source="unused",
        random_seed=1,
        sampler_params=params,
    )
    assert telemetry["saved_samples_path"] == first


# ---- checkpoint / resume -------------------------------------------------------------------


def test_a_resumed_run_makes_the_same_solves_as_an_uninterrupted_one(storage, monkeypatch):
    pool = _public_pool(storage)
    energy, carryover, telemetry, solver, _ = saved_run(monkeypatch, [pool], n_steps=3)
    # The same run, killed in the solve of step 2 (call 2) and started again.
    ckpt = storage / "ckpt"
    killed = InputSolver(fail_on_call=2)
    with pytest.raises(RuntimeError, match="killed"):
        saved_run(monkeypatch, [pool], solver=killed, n_steps=3, checkpoint_dir=str(ckpt))
    assert checkpoint.checkpoint_path(ckpt, 0, 0).exists()
    energy2, carryover2, telemetry2, resumed, logger = saved_run(
        monkeypatch, [pool], n_steps=3, checkpoint_dir=str(ckpt)
    )
    assert killed.calls[:1] + resumed.calls == solver.calls
    assert energy2 == energy and _equal_carryover(carryover2, carryover)
    assert telemetry2["recovery_trace"] == telemetry["recovery_trace"]
    assert telemetry2["net_subspace_dim"] == telemetry["net_subspace_dim"]


def test_a_run_can_add_steps_to_a_finished_checkpoint(storage, monkeypatch):
    pool = _public_pool(storage)
    _, _, telemetry, solver, _ = saved_run(monkeypatch, [pool], n_steps=3, n_batches=2)
    ckpt = str(storage / "ckpt")
    _, _, _, first, _ = saved_run(monkeypatch, [pool], n_steps=1, n_batches=2, checkpoint_dir=ckpt)
    _, _, telemetry2, more, _ = saved_run(
        monkeypatch, [pool], n_steps=3, n_batches=2, checkpoint_dir=ckpt
    )
    assert first.calls + more.calls == solver.calls
    assert telemetry2["recovery_trace"] == telemetry["recovery_trace"]
    # Done: running it again solves nothing and returns the same result.
    energy3, _, telemetry3, none, _ = saved_run(
        monkeypatch, [pool], n_steps=3, n_batches=2, checkpoint_dir=ckpt
    )
    assert none.calls == [] and energy3 == telemetry["energy"]
    assert telemetry3["recovery_trace"] == telemetry["recovery_trace"]


@pytest.mark.parametrize(
    "change, what", [({"sqd_dim": 30}, "sqd_dim"), ({"n_batches": 2}, "n_batches")]
)
def test_a_checkpoint_of_other_settings_is_refused(storage, monkeypatch, change, what):
    pool = _public_pool(storage)
    ckpt = str(storage / "ckpt")
    saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=ckpt)
    with pytest.raises(ValueError, match=f"belongs to another run \\({what} differ"):
        saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt, **change)


def test_a_checkpoint_of_other_samples_is_refused(storage, monkeypatch):
    ckpt = str(storage / "ckpt")
    saved_run(monkeypatch, [_public_pool(storage, seed=3)], n_steps=1, checkpoint_dir=ckpt)
    other = _write_pool(
        storage / "other.npz",
        np.random.default_rng(9).integers(2, size=(200, 2 * NORB), dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="samples_sha256"):
        saved_run(monkeypatch, [other], n_steps=2, checkpoint_dir=ckpt)


def test_an_unreadable_checkpoint_starts_the_walker_again(storage, monkeypatch):
    pool = _public_pool(storage)
    _, _, _, solver, _ = saved_run(monkeypatch, [pool], n_steps=2)
    ckpt = storage / "ckpt"
    ckpt.mkdir()
    checkpoint.checkpoint_path(ckpt, 0, 0).write_bytes(b"not an npz")
    _, _, _, again, logger = saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=str(ckpt))
    assert again.calls == solver.calls
    assert any("ignoring unreadable checkpoint" in w for w in logger.warnings)


@pytest.mark.parametrize(
    "setting", [{"block": 20}, {"tolerance": 1e-8}, {"carryover_ratio": 0.5}, {"iteration": 5}]
)
def test_a_checkpoint_of_other_solver_settings_is_refused(storage, monkeypatch, setting):
    # Otherwise a finished checkpoint would return the energy of the old settings.
    pool = _public_pool(storage)
    ckpt = str(storage / "ckpt")
    saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt)
    with pytest.raises(ValueError, match=r"belongs to another run \(solver differ"):
        saved_run(
            monkeypatch, [pool], solver=InputSolver(**setting), n_steps=2, checkpoint_dir=ckpt
        )


def test_where_the_solver_runs_may_change(storage, monkeypatch):
    pool = _public_pool(storage)
    ckpt = str(storage / "ckpt")
    saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=ckpt)
    moved = InputSolver(solver_mode="gpu", adet_comm_size=2, root_dir="/elsewhere")
    _, _, telemetry, _, _ = saved_run(
        monkeypatch, [pool], solver=moved, n_steps=2, checkpoint_dir=ckpt
    )
    assert len(telemetry["recovery_trace"]) == 2 and telemetry["resumed_from_checkpoint"]


def test_a_checkpoint_of_more_steps_than_asked_is_refused(storage, monkeypatch):
    # A finished 3-step checkpoint must not stand in for a 1-step run.
    pool = _public_pool(storage)
    ckpt = str(storage / "ckpt")
    saved_run(monkeypatch, [pool], n_steps=3, checkpoint_dir=ckpt)
    with pytest.raises(
        ValueError, match="completed 3 recovery steps, more than n_recovery_steps=1"
    ):
        saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=ckpt)


def test_a_device_walker_resumes_from_its_saved_pool_without_sampling(storage, monkeypatch):
    energy, carryover, telemetry, solver = device_run(monkeypatch, n_steps=2)
    ckpt = str(storage / "ckpt")
    _, _, first, first_solver = device_run(monkeypatch, n_steps=1, checkpoint_dir=ckpt)
    # Started again: a device that would give other shots, which must not be asked.
    resumed_solver = InputSolver()
    other = DeviceSource(*device_samples(seed=5))
    prepare_walker(monkeypatch, solver=resumed_solver, source=other)
    (energy2, carryover2), telemetry2 = run_walker(n_steps=2, checkpoint_dir=ckpt)
    assert other.circuits == []
    assert first_solver.calls + resumed_solver.calls == solver.calls
    assert energy2 == energy and _equal_carryover(carryover2, carryover)
    assert telemetry2["recovery_trace"] == telemetry["recovery_trace"]
    assert telemetry2["raw_samples_path"] == first["raw_samples_path"]


def test_a_device_checkpoint_without_a_pool_stops_before_sampling(storage, monkeypatch):
    ckpt = str(storage / "ckpt")
    real_save = sqd.save_ndarray

    def no_pool(file_prefix, **arrays):
        if file_prefix.startswith("raw_samples_"):
            raise OSError("storage is full")
        return real_save(file_prefix=file_prefix, **arrays)

    monkeypatch.setattr(sqd, "save_ndarray", no_pool)
    device_run(monkeypatch, n_steps=1, checkpoint_dir=ckpt)
    other = DeviceSource(*device_samples(seed=5))
    prepare_walker(monkeypatch, solver=InputSolver(), source=other)
    with pytest.raises(ValueError, match="names no saved pool"):
        run_walker(n_steps=2, checkpoint_dir=ckpt)
    assert other.circuits == []


def _state(norb=NORB):
    return checkpoint.RecoveryState(
        next_step=1,
        avg_occ=(np.zeros(norb), np.zeros(norb)),
        carryover=np.zeros((0, norb), dtype=bool),
        carryover_b=np.zeros((0, norb), dtype=bool),
        rng_state=np.random.default_rng(0).bit_generator.state,
        best_energy=-1.0,
    )


class Log:
    def __init__(self):
        self.warnings = []

    def info(self, *args):
        pass

    def warning(self, message, *args):
        self.warnings.append(message % args)


def test_writers_use_temporary_files_of_their_own(tmp_path, monkeypatch):
    path = tmp_path / "ckpt_t00_w0.npz"
    key = {"norb": NORB}
    renamed = []
    real_replace = checkpoint.os.replace

    def replace(src, dst):
        renamed.append(src)
        real_replace(src, dst)

    monkeypatch.setattr(checkpoint.os, "replace", replace)
    checkpoint.save_checkpoint(path, key, _state(), Log())
    checkpoint.save_checkpoint(path, key, _state(), Log())
    assert len(set(renamed)) == 2 and all(str(src).endswith(".tmp") for src in renamed)
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    path = tmp_path / "ckpt_t00_w0.npz"
    log = Log()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.np, "savez", fail)
    checkpoint.save_checkpoint(path, {"norb": NORB}, _state(), log)
    assert list(tmp_path.iterdir()) == []
    assert any("checkpoint save failed" in w for w in log.warnings)


# ---- review round 2: inputs that change the steps but were not in the resume key ------------


def test_a_checkpoint_of_another_initial_carryover_is_refused(storage, monkeypatch):
    # In a DE run the walkers of trial t get the carryover of trial t-1; another one must not
    # reuse the old result.
    pool = _public_pool(storage)
    ckpt = str(storage / "ckpt")
    saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt)
    carryover = ints_to_rows([0b000111, 0b001011], NORB)
    with pytest.raises(ValueError, match=r"belongs to another run \(initial differ"):
        saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt, carryover=carryover)


def test_a_checkpoint_of_other_initial_occupancies_is_refused(storage, monkeypatch):
    pool = _public_pool(storage)
    ckpt = str(storage / "ckpt")
    saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=ckpt)
    other = fake_props()
    other.initial_occupancy = (np.full(NORB, 0.4), np.full(NORB, NB / NORB))
    with pytest.raises(ValueError, match=r"belongs to another run \(initial differ"):
        saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt, ep=other)


def _occupancy_shifted_by(delta):
    props = fake_props()
    props.initial_occupancy = tuple(o + delta for o in props.initial_occupancy)
    return props


def test_initial_occupancies_within_the_tolerance_resume(storage, monkeypatch):
    # UCCSD on a multithreaded BLAS gives the initial occupancies to about 1e-11 from run to run.
    pool = _public_pool(storage)
    _, _, telemetry, solver, _ = saved_run(monkeypatch, [pool], n_steps=2)
    ckpt = str(storage / "ckpt")
    _, _, _, first, _ = saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=ckpt)
    _, _, telemetry2, more, logger = saved_run(
        monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt, ep=_occupancy_shifted_by(2e-11)
    )
    assert first.calls + more.calls == solver.calls
    assert telemetry2["recovery_trace"] == telemetry["recovery_trace"]
    assert any("initial.occupancy differs" in m % a for m, a in logger.infos)


def test_initial_occupancies_beyond_the_tolerance_are_refused(storage, monkeypatch):
    pool = _public_pool(storage)
    ckpt = str(storage / "ckpt")
    saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=ckpt)
    shifted = _occupancy_shifted_by(2 * checkpoint.APPROX_ATOL)
    with pytest.raises(ValueError, match=r"belongs to another run \(initial differ"):
        saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=ckpt, ep=shifted)


def _to_digest_key(path):
    """Rewrite a checkpoint's key as written before the UCCSD values were kept: digests only."""
    with np.load(path, allow_pickle=False) as ck:
        arrays = {name: ck[name] for name in ck.files}
    key = checkpoint._json(arrays["resume_key"])
    key["initial"]["occupancy_sha256"] = checkpoint._occupancy_sha256(
        key["initial"].pop("occupancy")
    )
    if "ucj_parameter" in key["sampling"]:
        key["sampling"]["ucj_parameter_sha256"] = checkpoint._ucj_parameter_sha256(
            key["sampling"].pop("ucj_parameter")
        )
    arrays["resume_key"] = checkpoint._text(key)
    np.savez(path, **arrays)


def test_a_checkpoint_with_digests_only_resumes_with_equal_values(storage, monkeypatch):
    pool = _public_pool(storage)
    ckpt = storage / "ckpt"
    saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=str(ckpt))
    _to_digest_key(checkpoint.checkpoint_path(ckpt, 0, 0))
    _, _, telemetry, _, _ = saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=str(ckpt))
    assert telemetry["resumed_from_checkpoint"] and len(telemetry["recovery_trace"]) == 2


def test_a_checkpoint_with_digests_only_compares_them_exactly(storage, monkeypatch):
    pool = _public_pool(storage)
    ckpt = storage / "ckpt"
    saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=str(ckpt))
    _to_digest_key(checkpoint.checkpoint_path(ckpt, 0, 0))
    shifted = _occupancy_shifted_by(2e-11)
    with pytest.raises(ValueError, match=r"belongs to another run \(initial differ"):
        saved_run(monkeypatch, [pool], n_steps=2, checkpoint_dir=str(ckpt), ep=shifted)


def test_a_checkpoint_of_other_extra_solver_arguments_is_refused(storage, monkeypatch):
    # user_args are appended to the driver's command line and can override block or tolerance.
    pool = _public_pool(storage)
    ckpt = str(storage / "ckpt")
    saved_run(monkeypatch, [pool], n_steps=1, checkpoint_dir=ckpt)
    extra = InputSolver(user_args=["--block", "30"])
    with pytest.raises(ValueError, match=r"belongs to another run \(solver differ"):
        saved_run(monkeypatch, [pool], solver=extra, n_steps=2, checkpoint_dir=ckpt)


@pytest.mark.parametrize(
    "change", [{"shots": 300}, {"use_reset_mitigation": False}], ids=["shots", "reset"]
)
def test_a_device_checkpoint_of_other_sampling_settings_is_refused(storage, monkeypatch, change):
    # The checkpoint's pool came from other sampling settings: refuse it, and do not sample.
    ckpt = str(storage / "ckpt")
    device_run(monkeypatch, n_steps=1, checkpoint_dir=ckpt)
    other = DeviceSource(*device_samples(seed=5))
    prepare_walker(monkeypatch, solver=InputSolver(), source=other)
    with pytest.raises(ValueError, match=r"belongs to another run \(sampling differ"):
        run_walker(n_steps=2, checkpoint_dir=ckpt, **change)
    assert other.circuits == []


def test_a_device_checkpoint_of_other_lucj_parameters_is_refused(storage, monkeypatch):
    ckpt = str(storage / "ckpt")
    device_run(monkeypatch, n_steps=1, checkpoint_dir=ckpt)
    other = DeviceSource(*device_samples(seed=5))
    prepare_walker(monkeypatch, solver=InputSolver(), source=other)
    with pytest.raises(ValueError, match=r"belongs to another run \(sampling differ"):
        sqd.walker_sqd.fn(
            trial_index=0,
            walker_index=0,
            ucj_parameter=np.full(3, 0.1),
            circuit_params=sqd.CircuitParameters(),
            elec_props=fake_props(),
            aa_indices=[],
            ab_indices=[],
            carryover=np.full((0, NORB), False),
            sqd_dim=40,
            solver_block_name="x",
            quantum_source="test-source",
            random_seed=1,
            n_recovery_steps=2,
            sampler_params=sqd.SamplerParameters(shots=400),
            checkpoint_dir=ckpt,
        )
    assert other.circuits == []


@pytest.mark.parametrize("delta, resumes", [(2e-11, True), (1e-5, False)])
def test_device_lucj_parameters_are_compared_to_the_tolerance(storage, monkeypatch, delta, resumes):
    ckpt = str(storage / "ckpt")
    device_run(monkeypatch, n_steps=1, checkpoint_dir=ckpt)
    other = DeviceSource(*device_samples(seed=5))
    logger = prepare_walker(monkeypatch, solver=InputSolver(), source=other)
    shifted = np.zeros(3) + delta
    if resumes:
        _, telemetry = run_walker(n_steps=2, checkpoint_dir=ckpt, ucj_parameter=shifted)
        assert len(telemetry["recovery_trace"]) == 2
        assert any("sampling.ucj_parameter differs" in m % a for m, a in logger.infos)
    else:
        with pytest.raises(ValueError, match=r"belongs to another run \(sampling differ"):
            run_walker(n_steps=2, checkpoint_dir=ckpt, ucj_parameter=shifted)
    assert other.circuits == []


def test_a_device_walker_still_resumes_with_the_same_settings(storage, monkeypatch):
    ckpt = str(storage / "ckpt")
    device_run(monkeypatch, n_steps=1, checkpoint_dir=ckpt)
    other = DeviceSource(*device_samples(seed=5))
    prepare_walker(monkeypatch, solver=InputSolver(), source=other)
    _, telemetry = run_walker(n_steps=2, checkpoint_dir=ckpt)
    assert other.circuits == [] and len(telemetry["recovery_trace"]) == 2
