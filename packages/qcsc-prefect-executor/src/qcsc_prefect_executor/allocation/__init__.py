"""Run the solves of a flow in one Slurm allocation, or in a pool of them (opt-in); see
:mod:`.lease` and :mod:`.pool`."""

from qcsc_prefect_executor.allocation.lease import (
    AllocationConfigError,
    AllocationError,
    AllocationExpiringError,
    AllocationLostError,
    AllocationTimeoutError,
    HPCAllocation,
    LeaseState,
    current_allocation,
    hpc_allocation,
    require_no_retries,
)
from qcsc_prefect_executor.allocation.pool import HPCAllocationPool, hpc_allocation_pool

__all__ = [
    "AllocationConfigError",
    "AllocationError",
    "AllocationExpiringError",
    "AllocationLostError",
    "AllocationTimeoutError",
    "HPCAllocation",
    "HPCAllocationPool",
    "LeaseState",
    "current_allocation",
    "hpc_allocation",
    "hpc_allocation_pool",
    "require_no_retries",
]
