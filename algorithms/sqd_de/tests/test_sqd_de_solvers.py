"""Solver selection by the slug of ``solver_block_ref``."""

import pytest
from sqd_de.solvers import DICE_SLUG, SBD_SLUG, parse_block_ref, solver_class


class Dice:
    pass


class Sbd:
    pass


CLASSES = {DICE_SLUG: Dice, SBD_SLUG: Sbd}


@pytest.mark.parametrize(
    "ref,expected",
    [
        ("dice_shci_solver_job/sqd-solver", (Dice, "sqd-solver")),
        ("sbd_solver_job/davidson-solver", (Sbd, "davidson-solver")),
        # Prefect writes slugs with hyphens.
        ("sbd-solver-job/davidson-solver", (Sbd, "davidson-solver")),
        ("dice-shci-solver-job/a/b", (Dice, "a/b")),
    ],
)
def test_slug_selects_the_solver_class(ref, expected):
    assert solver_class(ref, CLASSES) == expected


@pytest.mark.parametrize("ref", ["other_solver/x", "sbd_solver_job", "/x", "sbd_solver_job/"])
def test_unknown_or_malformed_refs_are_rejected(ref):
    with pytest.raises(ValueError):
        solver_class(ref, CLASSES)


def test_parse_block_ref():
    assert parse_block_ref("sbd_solver_job/davidson-solver") == (
        "sbd_solver_job",
        "davidson-solver",
    )
