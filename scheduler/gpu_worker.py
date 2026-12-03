"""
Dask GPU Worker for GeneWeaver Distributed Scaling.

Executes CUDA-accelerated sequence alignment and CRISPR scanning on an explicitly
assigned GPU device (e.g., GPU 0 or GPU 1).
"""

from dataclasses import dataclass
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from alignment.off_target_scoring import BiologicalScoringMatrix
from cuda_engine.device_manager import DeviceManager
from cuda_engine.gpu_matcher import CUDABatchCRISPRScanner, OffTargetHit


@dataclass
class WorkerExecutionResult:
    """Telemetry and results returned from a Dask GPU worker task."""
    gpu_id: int
    worker_pid: int
    chunks_processed: int
    base_pairs_processed: int
    execution_time_seconds: float
    hits_found: int
    hits: List[Dict[str, Any]]
    total_vram_transferred_bytes: int

    @property
    def throughput_bp_per_sec(self) -> float:
        """Throughput achieved by this worker in base pairs per second."""
        if self.execution_time_seconds > 0:
            return self.base_pairs_processed / self.execution_time_seconds
        return 0.0


def process_chunk_batch_on_gpu(
    chunk_batch: List[Dict[str, Any]],
    guide_sequence: str,
    target_gpu_id: int = 0,
    max_mismatches: int = 4,
) -> WorkerExecutionResult:
    """
    Task function executed on a Dask worker bound to a specific GPU device.

    Args:
        chunk_batch: List of serialized chunk dicts with keys:
                     {'chunk_id', 'chromosome', 'start_pos', 'end_pos', 'sequence' or 'array'}.
        guide_sequence: CRISPR guide RNA (e.g. 20bp spacer + 3bp PAM = 23bp).
        target_gpu_id: Hardware or virtual GPU device index (0 or 1).
        max_mismatches: Allowable mismatches across guide spacer.

    Returns:
        WorkerExecutionResult with processed metrics and hits.
    """
    start_time = time.perf_counter()
    worker_pid = os.getpid()

    # Initialize device context on worker
    DeviceManager.initialize()

    # If running with hardware CUDA, select the target device
    if not DeviceManager.is_simulator():
        try:
            from numba import cuda
            cuda.select_device(target_gpu_id)
        except Exception:
            pass

    scanner = CUDABatchCRISPRScanner(max_mismatches=max_mismatches)
    scoring_matrix = BiologicalScoringMatrix()
    total_bp = 0
    all_hits: List[Dict[str, Any]] = []

    for item in chunk_batch:
        seq = item.get("sequence")
        if seq is None and "array" in item:
            arr = item["array"]
            if isinstance(arr, np.ndarray):
                seq = bytes(arr).decode("ascii")
            else:
                seq = str(arr)

        if not seq:
            continue

        chunk_len = len(seq)
        total_bp += chunk_len

        # Run GPU scan
        detected_hits = scanner.scan_chunk(
            target_chunk_seq=seq,
            guide_seq=guide_sequence,
        )

        chr_name = item.get("chromosome", "unknown")
        start_offset = item.get("start_pos", 0)

        for h in detected_hits:
            bio_score = scoring_matrix.score_off_target(guide_sequence, h.sequence)
            all_hits.append({
                "chromosome": chr_name,
                "global_position": start_offset + h.position,
                "chunk_relative_position": h.position,
                "score": h.score,
                "mismatches": h.mismatches,
                "sequence": h.sequence,
                "pam": h.pam,
                "gpu_id": target_gpu_id,
                "severity_score": bio_score.severity_score,
                "mit_score": bio_score.mit_score,
                "severity_tier": bio_score.severity_tier.value,
                "seed_mismatches": bio_score.seed_mismatches,
                "distal_mismatches": bio_score.distal_mismatches,
                "mismatch_positions": list(bio_score.mismatch_positions),
            })

    elapsed = time.perf_counter() - start_time
    transfer_summary = scanner.memory_manager.get_transfer_summary()
    vram_bytes = transfer_summary.get("host_to_device_bytes", 0) + transfer_summary.get("device_to_host_bytes", 0)

    return WorkerExecutionResult(
        gpu_id=target_gpu_id,
        worker_pid=worker_pid,
        chunks_processed=len(chunk_batch),
        base_pairs_processed=total_bp,
        execution_time_seconds=round(elapsed, 4),
        hits_found=len(all_hits),
        hits=all_hits,
        total_vram_transferred_bytes=vram_bytes,
    )
