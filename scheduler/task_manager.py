"""
Task Manager for GeneWeaver Distributed Scaling.

End-to-end coordinator: ingests chunks, balances arrays between GPUs,
dispatches Dask tasks, tracks execution progress, and collects results.
"""

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Union
import dask

from genomic_parser.sequence_chunker import GenomicChunk
from scheduler.chunk_dispatcher import BalancingStrategy, ChunkDispatcher
from scheduler.dask_client import DaskClusterManager
from scheduler.gpu_worker import process_chunk_batch_on_gpu
from scheduler.result_collector import DistributedExecutionSummary, ResultCollector


class DistributedTaskManager:
    """
    Coordinates distributed GPU sequence alignment across a Dask cluster.

    Ensures balanced distribution between GPU 0 and GPU 1 (or K GPUs).
    """

    def __init__(
        self,
        num_gpus: int = 2,
        strategy: BalancingStrategy = BalancingStrategy.BALANCED_LENGTH,
        dask_client: Optional[Any] = None,
    ):
        """
        Initialize DistributedTaskManager.

        Args:
            num_gpus: Number of GPU devices to coordinate (default: 2).
            strategy: Workload balancing algorithm.
            dask_client: Optional existing Dask Client.
        """
        self.num_gpus = num_gpus
        self.dispatcher = ChunkDispatcher(num_gpus=num_gpus, strategy=strategy)
        self.dask_client = dask_client

    def run_distributed_scan(
        self,
        chunks: List[Union[GenomicChunk, Dict[str, Any]]],
        guide_sequence: str,
        max_mismatches: int = 4,
    ) -> DistributedExecutionSummary:
        """
        Execute distributed CRISPR off-target scan across all assigned GPUs.

        Args:
            chunks: List of GenomicChunk objects or serialized dicts.
            guide_sequence: Target guide RNA sequence.
            max_mismatches: Maximum allowable mismatches.

        Returns:
            DistributedExecutionSummary with per-GPU load metrics.
        """
        # Step 1: Evenly partition sequence arrays between GPUs
        partitions = self.dispatcher.partition_chunks(chunks)

        start_time = time.perf_counter()

        # Step 2: Dispatch to Dask cluster
        if self.dask_client is not None:
            results = self._execute_on_client(
                client=self.dask_client,
                partitions=partitions,
                guide_sequence=guide_sequence,
                max_mismatches=max_mismatches,
            )
        else:
            with DaskClusterManager(num_gpus=self.num_gpus) as cluster_mgr:
                if cluster_mgr.client is not None:
                    results = self._execute_on_client(
                        client=cluster_mgr.client,
                        partitions=partitions,
                        guide_sequence=guide_sequence,
                        max_mismatches=max_mismatches,
                    )
                else:
                    # Fallback to Dask delayed multithreading scheduler
                    results = self._execute_with_dask_delayed(
                        partitions=partitions,
                        guide_sequence=guide_sequence,
                        max_mismatches=max_mismatches,
                    )

        wall_clock = time.perf_counter() - start_time

        # Step 3: Aggregate and evaluate load balance
        summary = ResultCollector.collect(
            worker_results=results,
            wall_clock_time=wall_clock,
            num_gpus=self.num_gpus,
        )

        return summary

    def _execute_on_client(
        self,
        client: Any,
        partitions: List[Any],
        guide_sequence: str,
        max_mismatches: int,
    ) -> List[Any]:
        """Submit partitioned tasks to Dask client and gather completed results."""
        futures = self.dispatcher.dispatch(
            dask_client=client,
            partitions=partitions,
            guide_sequence=guide_sequence,
            max_mismatches=max_mismatches,
        )
        return client.gather(futures)

    def _execute_with_dask_delayed(
        self,
        partitions: List[Any],
        guide_sequence: str,
        max_mismatches: int,
    ) -> List[Any]:
        """Execute tasks using Dask's delayed multithreaded scheduler."""
        delayed_tasks = []
        for part in partitions:
            if part.chunk_count == 0:
                continue

            task = dask.delayed(process_chunk_batch_on_gpu)(
                chunk_batch=part.chunks,
                guide_sequence=guide_sequence,
                target_gpu_id=part.gpu_id,
                max_mismatches=max_mismatches,
            )
            delayed_tasks.append(task)

        if not delayed_tasks:
            return []

        results = dask.compute(*delayed_tasks, scheduler="threads")
        return list(results)
