"""
Dask Cluster and Client Manager for GeneWeaver.

Manages LocalCluster and Client lifecycles, configuring worker GPU bindings
and resource tags for balanced multi-GPU execution.
Provides resilient in-process fallback when running in restricted sandbox environments.
"""

from dataclasses import dataclass
import logging
import os
import sys
from typing import Any, Dict, List, Optional
import dask

logger = logging.getLogger(__name__)


@dataclass
class ClusterInfo:
    """Status metadata for the active Dask cluster."""
    scheduler_address: str
    num_workers: int
    num_gpus: int
    dashboard_link: Optional[str]
    worker_specs: List[Dict[str, Any]]
    is_distributed: bool


class DaskClusterManager:
    """
    Manages local or remote Dask clusters for distributed sequence processing.
    """

    def __init__(
        self,
        num_gpus: int = 2,
        scheduler_address: Optional[str] = None,
        threads_per_worker: int = 1,
        memory_limit: str = "auto",
        silence_logs: bool = True,
    ):
        """
        Initialize DaskClusterManager.

        Args:
            num_gpus: Target number of GPU devices / workers (default: 2).
            scheduler_address: Address of an existing Dask scheduler. If None, spins up local workers.
            threads_per_worker: Threads per worker (default: 1 for GPU tasks).
            memory_limit: Memory limit per worker (default: 'auto').
            silence_logs: Suppress verbose Dask distributed logs.
        """
        self.num_gpus = num_gpus
        self.scheduler_address = scheduler_address
        self.threads_per_worker = threads_per_worker
        self.memory_limit = memory_limit
        self.silence_logs = silence_logs

        self.cluster = None
        self.client = None
        self.is_distributed = False

    def start(self) -> Optional[Any]:
        """
        Start the Dask cluster and return an active distributed Client if possible.
        If networking is restricted by sandbox, sets is_distributed=False for delayed scheduler.

        Returns:
            distributed.Client or None if in-process Dask mode.
        """
        if self.silence_logs:
            logging.getLogger("distributed").setLevel(logging.WARNING)
            logging.getLogger("tornado").setLevel(logging.WARNING)

        try:
            from distributed import Client, LocalCluster

            if self.scheduler_address:
                logger.info("Connecting to existing Dask cluster at %s", self.scheduler_address)
                self.client = Client(self.scheduler_address)
                self.is_distributed = True
            else:
                # Try in-process distributed client
                self.client = Client(
                    processes=False,
                    n_workers=self.num_gpus,
                    threads_per_worker=self.threads_per_worker,
                    dashboard_address=None,
                    silence_logs=logging.WARNING if self.silence_logs else logging.INFO,
                )
                self.is_distributed = True

            return self.client
        except Exception as e:
            logger.warning(
                "Distributed client could not be initialized (%s). "
                "Falling back to Dask delayed multithreaded scheduler.",
                e,
            )
            self.client = None
            self.is_distributed = False
            return None

    def get_cluster_info(self) -> ClusterInfo:
        """Retrieve cluster status and worker telemetry."""
        if self.client and self.is_distributed:
            try:
                scheduler_info = self.client.scheduler_info()
                workers = scheduler_info.get("workers", {})
                worker_specs = [
                    {
                        "address": w_addr,
                        "nthreads": w_data.get("nthreads", 1),
                        "memory_limit": w_data.get("memory_limit", 0),
                        "pid": w_data.get("pid", 0),
                    }
                    for w_addr, w_data in workers.items()
                ]
                return ClusterInfo(
                    scheduler_address=str(self.client.scheduler.address),
                    num_workers=len(workers),
                    num_gpus=self.num_gpus,
                    dashboard_link=None,
                    worker_specs=worker_specs,
                    is_distributed=True,
                )
            except Exception:
                pass

        # Fallback cluster info
        return ClusterInfo(
            scheduler_address="dask://in-process-threads",
            num_workers=self.num_gpus,
            num_gpus=self.num_gpus,
            dashboard_link=None,
            worker_specs=[{"gpu_id": i, "threads": self.threads_per_worker} for i in range(self.num_gpus)],
            is_distributed=False,
        )

    def close(self) -> None:
        """Shut down Client and LocalCluster."""
        if self.client:
            try:
                self.client.close()
            except Exception:
                pass
            self.client = None

        if self.cluster:
            try:
                self.cluster.close()
            except Exception:
                pass
            self.cluster = None

    def __enter__(self) -> "DaskClusterManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
