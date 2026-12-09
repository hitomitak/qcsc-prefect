"""Serve the ``sqd`` deployment from a source checkout (same as ``sqd-deploy``).

Usage (from the repository root)::

    python algorithms/sqd/deploy.py

Each run uses the solver block of the Advanced SQD Settings block, which
``sqd-create-blocks`` saves; ``solver_block_ref`` overrides it for one run.
"""

from sqd.main import deploy

if __name__ == "__main__":
    deploy()
