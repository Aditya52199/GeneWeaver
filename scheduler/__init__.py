"""
GeneWeaver Distributed Scheduler Package.

Dask coordination, multi-GPU load balancing, and task dispatching.
"""

from scheduler.chunk_dispatcher import (
    BalanceReport,
    BalancingStrategy,
    ChunkDispatcher,
    GPUPartition,
)
from scheduler.dask_client import ClusterInfo, DaskClusterManager
from scheduler.gpu_worker import (
    WorkerExecutionResult,
    process_chunk_batch_on_gpu,
)
from scheduler.result_collector import (
    DistributedExecutionSummary,
    GPULoadStats,
    ResultCollector,
)
from scheduler.task_manager import DistributedTaskManager

__all__ = [
    "BalanceReport",
    "BalancingStrategy",
    "ChunkDispatcher",
    "ClusterInfo",
    "DaskClusterManager",
    "DistributedExecutionSummary",
    "DistributedTaskManager",
    "GPULoadStats",
    "GPUPartition",
    "ResultCollector",
    "WorkerExecutionResult",
    "process_chunk_batch_on_gpu",
]
