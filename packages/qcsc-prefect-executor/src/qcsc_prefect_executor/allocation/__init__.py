"""Run the solves of a flow in one Slurm allocation (opt-in); see :mod:`.lease`."""

from qcsc_prefect_executor.allocation.lease import (
    AllocationBusyError,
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

__all__ = [
    "AllocationBusyError",
    "AllocationConfigError",
    "AllocationError",
    "AllocationExpiringError",
    "AllocationLostError",
    "AllocationTimeoutError",
    "HPCAllocation",
    "LeaseState",
    "current_allocation",
    "hpc_allocation",
    "require_no_retries",
]
