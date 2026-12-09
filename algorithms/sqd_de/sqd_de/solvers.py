"""Solver block selection by ``solver_block_ref`` (``"<block type slug>/<block name>"``)."""

from __future__ import annotations

from collections.abc import Mapping

DICE_SLUG = "dice_shci_solver_job"
SBD_SLUG = "sbd_solver_job"


def parse_block_ref(ref: str) -> tuple[str, str]:
    """Split ``"<block_type_slug>/<block_document_name>"``."""
    parts = ref.split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid solver_block_ref: {ref}")
    return parts[0], parts[1]


def solver_class(ref: str, classes: Mapping[str, type]) -> tuple[type, str]:
    """Return the solver block class selected by the slug of ``ref``, and the block name.

    ``classes`` maps the accepted slugs to their block classes. Prefect also writes slugs
    with hyphens (``sbd-solver-job``); both spellings are accepted.
    """
    slug, name = parse_block_ref(ref)
    normalized = slug.replace("-", "_")
    if normalized not in classes:
        accepted = ", ".join(f"'{slug}/<name>'" for slug in classes)
        raise ValueError(f"solver_block_ref must be one of {accepted}; got {ref!r}.")
    return classes[normalized], name
