"""
Distributed Scaling Benchmark for GeneWeaver.

Benchmarks Dask multi-GPU load balancing and execution scaling
between 1 GPU and 2 GPUs across mock human genome sequence arrays.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from genomic_parser import GenomePipeline
from scheduler import (
    BalancingStrategy,
    ChunkDispatcher,
    DaskClusterManager,
    DistributedTaskManager,
)
from scripts.generate_test_data import create_mock_genome_fasta


def run_distributed_benchmark(
    fasta_path: str = "data/mock_human_genome.fasta",
    guide_seq: str = "GTCACCTGTAGTGACGTACACGG",
    num_gpus: int = 2,
    chunk_size: int = 10_000,
    overlap: int = 100,
):
    print("=" * 80)
    print(f" GeneWeaver Distributed Scaling Benchmark ({num_gpus} GPUs)")
    print("=" * 80)

    if not os.path.exists(fasta_path):
        print(f"[!] FASTA not found at {fasta_path}, generating mock genome...")
        create_mock_genome_fasta(output_path=fasta_path)

    # 1. Ingest and chunk sequence arrays
    print(f"\n[1] Slicing genome into NumPy sequence arrays (chunk_size={chunk_size:,} bp)...")
    pipeline = GenomePipeline(fasta_path=fasta_path, chunk_size=chunk_size, overlap=overlap)
    chunks = pipeline.process_all_chunks()
    total_bp = sum(c.length for c in chunks)
    print(f"    - Chunks created : {len(chunks):,}")
    print(f"    - Total volume   : {total_bp:,} bp across {pipeline.get_summary().chromosome_count} chromosomes")

    # 2. Test Workload Balancing
    print(f"\n[2] Partitioning Sequence Arrays Across {num_gpus} GPUs...")
    dispatcher = ChunkDispatcher(num_gpus=num_gpus, strategy=BalancingStrategy.BALANCED_LENGTH)
    partitions = dispatcher.partition_chunks(chunks)
    report = dispatcher.evaluate_balance(partitions)

    for p in partitions:
        pct = (p.total_base_pairs / total_bp * 100.0) if total_bp > 0 else 0
        print(f"    * GPU {p.gpu_id}: {p.chunk_count:,} chunks | {p.total_base_pairs:,} bp ({pct:.1f}% workload)")

    print(f"    - Max Difference : {report.max_bp_difference:,} bp")
    print(f"    - Imbalance      : {report.imbalance_percentage:.2f}% ({'Balanced ✓' if report.is_balanced else 'Imbalanced ✗'})")

    # 3. Distributed Execution with Dask
    print(f"\n[3] Launching Dask Distributed Cluster with {num_gpus} Workers...")
    task_manager = DistributedTaskManager(num_gpus=num_gpus, strategy=BalancingStrategy.BALANCED_LENGTH)

    t0 = time.perf_counter()
    summary = task_manager.run_distributed_scan(
        chunks=chunks,
        guide_sequence=guide_seq,
        max_mismatches=4,
    )
    t_dist = time.perf_counter() - t0

    print(f"\n" + summary.formatted_summary())

    if summary.all_hits:
        print(f"\n[+] Top Candidate Off-Target Hits:")
        for idx, hit in enumerate(summary.all_hits[:5]):
            print(
                f"    {idx+1}. [{hit['chromosome']}:{hit['global_position']:,}] "
                f"Score: {hit['score']:>2} | Mismatches: {hit['mismatches']} | "
                f"Seq: {hit['sequence']} | PAM: {hit['pam']} (Found on GPU {hit['gpu_id']})"
            )

    print("\n" + "=" * 80)
    print(" Distributed benchmark completed successfully.")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="GeneWeaver Distributed Multi-GPU Benchmark")
    parser.add_argument("--fasta", type=str, default="data/mock_human_genome.fasta")
    parser.add_argument("--gpus", type=int, default=2, help="Number of GPUs to balance across (default: 2)")
    parser.add_argument("--guide", type=str, default="GTCACCTGTAGTGACGTACACGG")
    parser.add_argument("--chunk-size", type=int, default=10_000)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()

    run_distributed_benchmark(
        fasta_path=args.fasta,
        guide_seq=args.guide,
        num_gpus=args.gpus,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )


if __name__ == "__main__":
    main()
