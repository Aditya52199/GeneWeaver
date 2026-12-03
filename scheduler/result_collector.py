"""
Result Collector for GeneWeaver Distributed Scaling.

Aggregates outputs from Dask GPU workers, computes multi-GPU load balancing statistics,
and formats off-target candidate reports.
"""

from dataclasses import asdict, dataclass
import statistics
import time
from typing import Any, Dict, List, Optional
import numpy as np

from scheduler.gpu_worker import WorkerExecutionResult


@dataclass
class GPULoadStats:
    """Metrics for an individual GPU in the distributed cluster."""
    gpu_id: int
    chunks_processed: int
    base_pairs_processed: int
    percentage_of_total_bp: float
    execution_time_seconds: float
    throughput_bp_per_sec: float
    hits_found: int
    vram_transferred_bytes: int


@dataclass
class DistributedExecutionSummary:
    """Comprehensive summary of distributed multi-GPU execution."""
    num_gpus: int
    total_chunks: int
    total_base_pairs: int
    wall_clock_time_seconds: float
    overall_throughput_bp_per_sec: float
    total_hits_found: int
    gpu_load_distribution: List[GPULoadStats]
    imbalance_percentage: float
    is_evenly_balanced: bool
    all_hits: List[Dict[str, Any]]

    def formatted_summary(self) -> str:
        """Produce an ASCII summary table of the distributed run."""
        lines = [
            "=" * 78,
            f" GeneWeaver Distributed Multi-GPU Execution Summary ({self.num_gpus} GPUs)",
            "=" * 78,
            f" Total Base Pairs       : {self.total_base_pairs:,} bp",
            f" Total Chunks           : {self.total_chunks:,}",
            f" Wall-Clock Time        : {self.wall_clock_time_seconds:.3f} s",
            f" Aggregate Throughput   : {self.overall_throughput_bp_per_sec:,.0f} bp/s",
            f" Off-Target Hits Found  : {self.total_hits_found:,}",
            f" Workload Imbalance     : {self.imbalance_percentage:.2f}% ({'Balanced ✓' if self.is_evenly_balanced else 'Imbalanced ✗'})",
            "-" * 78,
            f" {'GPU ID':<8} | {'Chunks':<8} | {'Base Pairs':<14} | {'% Workload':<12} | {'Time (s)':<10} | {'Throughput':<14}",
            "-" * 78,
        ]

        for g in self.gpu_load_distribution:
            lines.append(
                f" GPU {g.gpu_id:<4} | {g.chunks_processed:<8,d} | {g.base_pairs_processed:<14,d} | "
                f"{g.percentage_of_total_bp:>10.1f}% | {g.execution_time_seconds:<10.3f} | "
                f"{g.throughput_bp_per_sec:>12,.0f} bp/s"
            )

        lines.append("=" * 78)
        return "\n".join(lines)


class ResultCollector:
    """Aggregates and analyzes distributed execution outputs."""

    @staticmethod
    def collect(
        worker_results: List[WorkerExecutionResult],
        wall_clock_time: float,
        num_gpus: int = 2,
    ) -> DistributedExecutionSummary:
        """
        Aggregate results from Dask worker tasks.

        Args:
            worker_results: List of WorkerExecutionResult instances.
            wall_clock_time: Total elapsed wall-clock seconds.
            num_gpus: Number of GPUs participating.

        Returns:
            DistributedExecutionSummary.
        """
        total_chunks = sum(r.chunks_processed for r in worker_results)
        total_bp = sum(r.base_pairs_processed for r in worker_results)
        total_hits = sum(r.hits_found for r in worker_results)

        # Per-GPU breakdown
        gpu_stats_list = []
        for g_id in range(num_gpus):
            g_results = [r for r in worker_results if r.gpu_id == g_id]
            g_chunks = sum(r.chunks_processed for r in g_results)
            g_bp = sum(r.base_pairs_processed for r in g_results)
            g_hits = sum(r.hits_found for r in g_results)
            g_vram = sum(r.total_vram_transferred_bytes for r in g_results)
            g_time = max((r.execution_time_seconds for r in g_results), default=0.0)
            g_throughput = (g_bp / g_time) if g_time > 0 else 0.0
            g_pct = (g_bp / total_bp * 100.0) if total_bp > 0 else 0.0

            gpu_stats_list.append(
                GPULoadStats(
                    gpu_id=g_id,
                    chunks_processed=g_chunks,
                    base_pairs_processed=g_bp,
                    percentage_of_total_bp=round(g_pct, 2),
                    execution_time_seconds=round(g_time, 4),
                    throughput_bp_per_sec=round(g_throughput, 1),
                    hits_found=g_hits,
                    vram_transferred_bytes=g_vram,
                )
            )

        # Imbalance calculation
        bp_list = [g.base_pairs_processed for g in gpu_stats_list]
        max_bp = max(bp_list) if bp_list else 0
        min_bp = min(bp_list) if bp_list else 0
        imbalance = ((max_bp - min_bp) / max_bp * 100.0) if max_bp > 0 else 0.0

        # Collect and sort all hits by biological severity descending, then raw alignment score
        all_hits: List[Dict[str, Any]] = []
        for r in worker_results:
            all_hits.extend(r.hits)
        all_hits.sort(
            key=lambda h: (h.get("severity_score", h.get("score", 0)), h.get("score", 0)),
            reverse=True,
        )

        overall_throughput = (total_bp / wall_clock_time) if wall_clock_time > 0 else 0.0

        return DistributedExecutionSummary(
            num_gpus=num_gpus,
            total_chunks=total_chunks,
            total_base_pairs=total_bp,
            wall_clock_time_seconds=round(wall_clock_time, 4),
            overall_throughput_bp_per_sec=round(overall_throughput, 1),
            total_hits_found=total_hits,
            gpu_load_distribution=gpu_stats_list,
            imbalance_percentage=round(imbalance, 2),
            is_evenly_balanced=(imbalance <= 5.0) or (total_chunks < num_gpus),
            all_hits=all_hits,
        )
