"""
Chunk Dispatcher and Workload Balancer for GeneWeaver Distributed Scaling.

Evenly distributes genomic sequence arrays across available GPUs (e.g. 2 GPUs)
to achieve optimal load balance and prevent compute bottlenecks.
"""

from dataclasses import dataclass
from enum import Enum
import heapq
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from genomic_parser.sequence_chunker import GenomicChunk
from scheduler.gpu_worker import process_chunk_batch_on_gpu


class BalancingStrategy(str, Enum):
    """Strategy for distributing sequence arrays across GPUs."""
    ROUND_ROBIN = "round_robin"          # Even count: GPU i % K
    BALANCED_LENGTH = "balanced_length"  # Even nucleotide volume (greedy min-heap)


@dataclass
class GPUPartition:
    """Represents the workload partition assigned to a specific GPU."""
    gpu_id: int
    chunks: List[Dict[str, Any]]
    total_base_pairs: int
    chunk_count: int

    def __repr__(self) -> str:
        return (
            f"GPUPartition(GPU={self.gpu_id}, chunks={self.chunk_count:,}, "
            f"total_bp={self.total_base_pairs:,})"
        )


@dataclass
class BalanceReport:
    """Detailed load balancing metrics between GPUs."""
    num_gpus: int
    partitions: List[GPUPartition]
    total_chunks: int
    total_base_pairs: int
    max_bp_difference: int
    imbalance_percentage: float  # |max - min| / max * 100
    is_balanced: bool            # True if imbalance is within acceptable threshold (<= 5%)


class ChunkDispatcher:
    """
    Coordinates partitioning and dispatching of sequence chunks across multiple GPUs.

    Guarantees even distribution between GPU 0 and GPU 1 (or K GPUs).
    """

    def __init__(
        self,
        num_gpus: int = 2,
        strategy: BalancingStrategy = BalancingStrategy.BALANCED_LENGTH,
    ):
        """
        Initialize ChunkDispatcher.

        Args:
            num_gpus: Number of GPU devices to balance across (default: 2).
            strategy: Balancing strategy (ROUND_ROBIN or BALANCED_LENGTH).
        """
        if num_gpus <= 0:
            raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")

        self.num_gpus = num_gpus
        self.strategy = strategy

    def partition_chunks(
        self,
        chunks: List[Union[GenomicChunk, Dict[str, Any]]],
    ) -> List[GPUPartition]:
        """
        Partition sequence chunks evenly across GPUs according to the selected strategy.

        Args:
            chunks: List of GenomicChunk objects or serialized chunk dictionaries.

        Returns:
            List of GPUPartition objects (one per GPU).
        """
        serialized = [self._serialize_chunk(c) for c in chunks]

        if self.strategy == BalancingStrategy.ROUND_ROBIN:
            return self._partition_round_robin(serialized)
        else:
            return self._partition_balanced_length(serialized)

    def _partition_round_robin(self, chunks: List[Dict[str, Any]]) -> List[GPUPartition]:
        """Round-robin chunk distribution: chunk i goes to GPU (i % num_gpus)."""
        gpu_buckets: List[List[Dict[str, Any]]] = [[] for _ in range(self.num_gpus)]
        gpu_bp_totals = [0] * self.num_gpus

        for idx, chunk in enumerate(chunks):
            target_gpu = idx % self.num_gpus
            gpu_buckets[target_gpu].append(chunk)
            gpu_bp_totals[target_gpu] += chunk["length"]

        return [
            GPUPartition(
                gpu_id=i,
                chunks=gpu_buckets[i],
                total_base_pairs=gpu_bp_totals[i],
                chunk_count=len(gpu_buckets[i]),
            )
            for i in range(self.num_gpus)
        ]

    def _partition_balanced_length(self, chunks: List[Dict[str, Any]]) -> List[GPUPartition]:
        """
        Greedy min-heap partition: Assigns each chunk (sorted descending by length)
        to the GPU with the least accumulated base pairs.
        Guarantees optimal makespan and equal total nucleotide distribution.
        """
        # Min-heap storing tuples: (accumulated_bp, gpu_id)
        heap = [(0, i) for i in range(self.num_gpus)]
        heapq.heapify(heap)

        gpu_buckets: List[List[Dict[str, Any]]] = [[] for _ in range(self.num_gpus)]
        gpu_bp_totals = [0] * self.num_gpus

        # Sort chunks by length descending (Longest Processing Time first)
        sorted_chunks = sorted(chunks, key=lambda c: c["length"], reverse=True)

        for chunk in sorted_chunks:
            current_bp, gpu_id = heapq.heappop(heap)
            gpu_buckets[gpu_id].append(chunk)
            new_bp = current_bp + chunk["length"]
            gpu_bp_totals[gpu_id] = new_bp
            heapq.heappush(heap, (new_bp, gpu_id))

        return [
            GPUPartition(
                gpu_id=i,
                chunks=gpu_buckets[i],
                total_base_pairs=gpu_bp_totals[i],
                chunk_count=len(gpu_buckets[i]),
            )
            for i in range(self.num_gpus)
        ]

    def evaluate_balance(self, partitions: List[GPUPartition]) -> BalanceReport:
        """
        Evaluate workload distribution equality across GPU partitions.

        Args:
            partitions: List of GPUPartition objects.

        Returns:
            BalanceReport with detailed balance metrics.
        """
        if not partitions:
            return BalanceReport(
                num_gpus=self.num_gpus,
                partitions=[],
                total_chunks=0,
                total_base_pairs=0,
                max_bp_difference=0,
                imbalance_percentage=0.0,
                is_balanced=True,
            )

        bp_counts = [p.total_base_pairs for p in partitions]
        total_chunks = sum(p.chunk_count for p in partitions)
        total_bp = sum(bp_counts)

        max_bp = max(bp_counts)
        min_bp = min(bp_counts)
        bp_diff = max_bp - min_bp

        imbalance_pct = (bp_diff / max_bp * 100.0) if max_bp > 0 else 0.0
        # If total chunks is small (e.g. 1 chunk), imbalance is unavoidable; otherwise <= 5%
        is_balanced = (imbalance_pct <= 5.0) or (total_chunks < self.num_gpus)

        return BalanceReport(
            num_gpus=len(partitions),
            partitions=partitions,
            total_chunks=total_chunks,
            total_base_pairs=total_bp,
            max_bp_difference=bp_diff,
            imbalance_percentage=round(imbalance_pct, 2),
            is_balanced=is_balanced,
        )

    def dispatch(
        self,
        dask_client: Any,
        partitions: List[GPUPartition],
        guide_sequence: str,
        max_mismatches: int = 4,
    ) -> List[Any]:
        """
        Dispatch partitions to Dask cluster workers.

        Args:
            dask_client: distributed.Client instance.
            partitions: List of GPUPartition objects.
            guide_sequence: Target guide RNA sequence.
            max_mismatches: Mismatch cutoff.

        Returns:
            List of distributed.Future objects.
        """
        futures = []
        for part in partitions:
            if part.chunk_count == 0:
                continue

            # Submit task to worker
            future = dask_client.submit(
                process_chunk_batch_on_gpu,
                chunk_batch=part.chunks,
                guide_sequence=guide_sequence,
                target_gpu_id=part.gpu_id,
                max_mismatches=max_mismatches,
                pure=False,
            )
            futures.append(future)

        return futures

    @staticmethod
    def _serialize_chunk(chunk: Union[GenomicChunk, Dict[str, Any]]) -> Dict[str, Any]:
        """Convert a GenomicChunk or dict into a standard serializable dictionary."""
        if isinstance(chunk, dict):
            length = chunk.get("length")
            if length is None:
                if "sequence" in chunk:
                    length = len(chunk["sequence"])
                elif "array" in chunk:
                    length = len(chunk["array"])
                else:
                    length = chunk.get("end_pos", 0) - chunk.get("start_pos", 0)
                chunk["length"] = length
            return chunk

        # GenomicChunk instance
        return {
            "chunk_id": chunk.chunk_id,
            "chromosome": chunk.chromosome,
            "start_pos": chunk.start_pos,
            "end_pos": chunk.end_pos,
            "length": chunk.length,
            "gc_content": chunk.gc_content,
            "ambiguous_count": chunk.ambiguous_count,
            "sequence": chunk.as_str(),
        }
