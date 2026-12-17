"""Flow parameters: the source's defaults, explicit reference settings, unknown keys refused.

The strictness tests follow the source's, by Boseong Kim.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from uhf_sqd.flow_params import (
    AllocationParameters,
    CircuitParameters,
    DEParameters,
    FlowParameters,
    ReferenceParameters,
    SamplerParameters,
)
from uhf_sqd.uhf import DEFAULT_UHF_CACHE_DIR


def test_defaults_are_the_source_defaults():
    fp = FlowParameters(fcidump="x.fcidump")
    assert (fp.sqd_dim, fp.n_recovery_steps, fp.n_batches, fp.random_seed) == (1_000_000, 1, 1, 24)
    assert fp.sampler.shots == 10_000
    c = fp.circ_params
    assert (c.n_lucj_layers, c.use_reset_mitigation, c.optimization_level) == (2, True, 3)
    assert (c.sabre_max_iterations, c.sabre_swap_trials, c.sabre_layout_trials) == (8, 10, 1024)
    assert (c.ab_stride, c.ucj_optimize) == (4, True)
    d = fp.de_params
    assert (d.num_walkers, d.iterations, d.randomization_factor, d.fxc, d.cr_prob) == (
        4,
        1,
        0.2,
        0.6,
        0.9,
    )
    r = fp.reference
    assert (r.af_groups, r.cache_dir, r.cache_read) == (None, DEFAULT_UHF_CACHE_DIR, True)
    assert (r.ccsd_max_cycle, r.ccsd_restarts) == (50, 10)
    assert fp.quantum_source == "uhf-sqd-random"
    assert fp.solver_block_ref == "sbd_solver_job/sbd-uhf-solver"


def test_fcidump_is_required():
    with pytest.raises(ValidationError, match="fcidump"):
        FlowParameters()


@pytest.mark.parametrize(
    "model, field",
    [
        (FlowParameters, "seed_cisd"),
        (FlowParameters, "hci_boost"),
        (FlowParameters, "active_space_manifest"),
        (FlowParameters, "oo_grad_tol"),
        (CircuitParameters, "use_error_aware_layout"),
        (SamplerParameters, "n_shot_batches"),
        (SamplerParameters, "dynamical_decoupling"),
        (DEParameters, "num_walker"),  # misspelled
        (ReferenceParameters, "af_group"),  # misspelled
    ],
)
def test_unknown_and_deferred_keys_are_rejected(model, field):
    kwargs = {"fcidump": "x.fcidump"} if model is FlowParameters else {}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model(**kwargs, **{field: 1})


def test_saved_pools_and_checkpoints_are_off_by_default():
    sampler = SamplerParameters()
    assert sampler.saved_samples == [] and sampler.allow_pool_mismatch is False
    assert FlowParameters(fcidump="x.fcidump").checkpoint_dir is None
    pools = ["file:///pools/a.npz", "/pools/b.npz"]
    assert SamplerParameters(saved_samples=pools).saved_samples == pools


def test_reference_settings_validate():
    with pytest.raises(ValidationError):
        ReferenceParameters(ccsd_max_cycle=0)
    groups = {"a": [0, 1], "b": [2], "up": ["a"], "down": ["b"], "pol": 0.6}
    assert ReferenceParameters(af_groups=groups).af_groups == groups
    assert ReferenceParameters(cache_dir=None).cache_dir is None


def test_json_round_trip():
    fp = FlowParameters(fcidump="x.fcidump", reference={"af_groups": {"a": [0], "up": ["a"]}})
    assert FlowParameters.model_validate_json(fp.model_dump_json()) == fp


def test_allocation_is_off_by_default_and_takes_the_holder_totals():
    assert FlowParameters(fcidump="x.fcidump").allocation is None
    one = {"walltime": "01:00:00", "step_memory": "300G"}
    fp = FlowParameters(fcidump="x.fcidump", allocation=one)  # four walkers by default
    a = fp.allocation
    assert (a.walltime, a.step_memory, a.work_dir) == ("01:00:00", "300G", None)
    assert (a.holder_gpus, a.holder_cpus, a.holder_memory) == (None, None, None)
    totals = AllocationParameters(**one, holder_gpus=2, holder_cpus=72, holder_memory="600G")
    assert (totals.holder_gpus, totals.holder_cpus, totals.holder_memory) == (2, 72, "600G")
    with pytest.raises(ValidationError, match="holder_gpus"):
        AllocationParameters(**one, holder_gpus=0)
    assert a.holders == 1 and AllocationParameters(**one, holders=2).holders == 2
    shared = AllocationParameters(**one, holders=2, holder_gpus=2, solves_per_holder=2)
    assert (a.solves_per_holder, shared.solves_per_holder) == (1, 2)
    with pytest.raises(ValidationError, match="holder_gpus of at least 2"):
        AllocationParameters(**one, holders=2, solves_per_holder=2)
    with pytest.raises(ValidationError, match="applies to holders > 1"):
        AllocationParameters(**one, holder_gpus=2, solves_per_holder=2)
    with pytest.raises(ValidationError, match="holders"):
        AllocationParameters(**one, holders=0)
    assert (a.acquire_timeout_s, a.lease_ttl_s) == (3600.0, 300)
    assert (a.heartbeat_interval_s, a.holder_poll_s, a.poll_interval_s) == (15.0, 10, 5.0)
    fast = AllocationParameters(**one, holder_poll_s=2, poll_interval_s=1.0)
    assert (fast.holder_poll_s, fast.poll_interval_s) == (2, 1.0)
    with pytest.raises(ValidationError, match="under half of lease_ttl_s"):
        AllocationParameters(**one, lease_ttl_s=60, heartbeat_interval_s=30)
    assert FlowParameters.model_validate_json(fp.model_dump_json()) == fp
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        AllocationParameters(**one, gpus=2)
    with pytest.raises(ValidationError, match="step_memory"):
        AllocationParameters(walltime="01:00:00")
