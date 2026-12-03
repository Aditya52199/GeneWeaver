"""
Unit tests for Dask distributed scheduler, workload balancing, and multi-GPU dispatch.
"""

import unittest
from genomic_parser.sequence_chunker import SequenceChunker
from scheduler.chunk_dispatcher import BalancingStrategy, ChunkDispatcher
from scheduler.gpu_worker import WorkerExecutionResult, process_chunk_batch_on_gpu
from scheduler.result_collector import ResultCollector
from scheduler.task_manager import DistributedTaskManager


class TestScheduler(unittest.TestCase):
    """Test suite for Dask multi-GPU coordination and array load balancing."""

    def setUp(self):
        # Create synthetic chunks of varying lengths
        self.test_chunks = [
            {"chunk_id": 0, "chromosome": "chr1", "start_pos": 0, "end_pos": 10000, "length": 10000, "sequence": "A" * 10000},
            {"chunk_id": 1, "chromosome": "chr1", "start_pos": 9900, "end_pos": 19900, "length": 10000, "sequence": "C" * 10000},
            {"chunk_id": 2, "chromosome": "chr2", "start_pos": 0, "end_pos": 8000, "length": 8000, "sequence": "G" * 8000},
            {"chunk_id": 3, "chromosome": "chr2", "start_pos": 7900, "end_pos": 15900, "length": 8000, "sequence": "T" * 8000},
            {"chunk_id": 4, "chromosome": "chrX", "start_pos": 0, "end_pos": 6000, "length": 6000, "sequence": "A" * 6000},
            {"chunk_id": 5, "chromosome": "chrX", "start_pos": 5900, "end_pos": 11900, "length": 6000, "sequence": "C" * 6000},
        ]
        self.guide = "GTCACCTGTAGTGACGTACACGG"

    def test_even_partitioning_two_gpus_round_robin(self):
        """Verify round-robin assigns equal chunk count across 2 GPUs."""
        dispatcher = ChunkDispatcher(num_gpus=2, strategy=BalancingStrategy.ROUND_ROBIN)
        partitions = dispatcher.partition_chunks(self.test_chunks)

        self.assertEqual(len(partitions), 2)
        # 6 chunks total -> 3 chunks on GPU 0 and 3 chunks on GPU 1
        self.assertEqual(partitions[0].chunk_count, 3)
        self.assertEqual(partitions[1].chunk_count, 3)
        self.assertEqual(partitions[0].gpu_id, 0)
        self.assertEqual(partitions[1].gpu_id, 1)

    def test_even_partitioning_two_gpus_balanced_length(self):
        """Verify balanced-length strategy minimizes base-pair imbalance between 2 GPUs."""
        dispatcher = ChunkDispatcher(num_gpus=2, strategy=BalancingStrategy.BALANCED_LENGTH)
        partitions = dispatcher.partition_chunks(self.test_chunks)

        self.assertEqual(len(partitions), 2)
        total_bp = sum(c["length"] for c in self.test_chunks)
        # Total bp = 10k + 10k + 8k + 8k + 6k + 6k = 48,000 bp
        # Optimal split: exactly 24,000 bp each!
        self.assertEqual(partitions[0].total_base_pairs, 24000)
        self.assertEqual(partitions[1].total_base_pairs, 24000)

        report = dispatcher.evaluate_balance(partitions)
        self.assertEqual(report.max_bp_difference, 0)
        self.assertEqual(report.imbalance_percentage, 0.0)
        self.assertTrue(report.is_balanced)

    def test_single_worker_batch_execution(self):
        """Verify worker task executes on assigned GPU partition and returns result."""
        # Insert target with exact guide match and PAM
        seq = "AAAAAAAAAA" + self.guide + "TTTTTTTTTT"
        sample_chunk = [{
            "chunk_id": 0,
            "chromosome": "chr1",
            "start_pos": 0,
            "end_pos": len(seq),
            "length": len(seq),
            "sequence": seq,
        }]

        res_gpu0 = process_chunk_batch_on_gpu(
            chunk_batch=sample_chunk,
            guide_sequence=self.guide,
            target_gpu_id=0,
            max_mismatches=2,
        )

        self.assertEqual(res_gpu0.gpu_id, 0)
        self.assertEqual(res_gpu0.chunks_processed, 1)
        self.assertEqual(res_gpu0.base_pairs_processed, len(seq))
        self.assertGreaterEqual(res_gpu0.hits_found, 1)
        self.assertEqual(res_gpu0.hits[0]["pam"], "CGG")

        # Test GPU 1 assignment
        res_gpu1 = process_chunk_batch_on_gpu(
            chunk_batch=sample_chunk,
            guide_sequence=self.guide,
            target_gpu_id=1,
            max_mismatches=2,
        )
        self.assertEqual(res_gpu1.gpu_id, 1)

    def test_result_collector_aggregation(self):
        """Verify ResultCollector calculates load balancing statistics between 2 GPUs."""
        r0 = WorkerExecutionResult(
            gpu_id=0,
            worker_pid=1001,
            chunks_processed=5,
            base_pairs_processed=50000,
            execution_time_seconds=0.1,
            hits_found=2,
            hits=[],
            total_vram_transferred_bytes=50000,
        )
        r1 = WorkerExecutionResult(
            gpu_id=1,
            worker_pid=1002,
            chunks_processed=5,
            base_pairs_processed=50000,
            execution_time_seconds=0.11,
            hits_found=1,
            hits=[],
            total_vram_transferred_bytes=50000,
        )

        summary = ResultCollector.collect([r0, r1], wall_clock_time=0.12, num_gpus=2)

        self.assertEqual(summary.total_chunks, 10)
        self.assertEqual(summary.total_base_pairs, 100000)
        self.assertEqual(summary.total_hits_found, 3)
        self.assertEqual(len(summary.gpu_load_distribution), 2)
        # Perfectly balanced 50% - 50%
        self.assertEqual(summary.gpu_load_distribution[0].percentage_of_total_bp, 50.0)
        self.assertEqual(summary.gpu_load_distribution[1].percentage_of_total_bp, 50.0)
        self.assertEqual(summary.imbalance_percentage, 0.0)
        self.assertTrue(summary.is_evenly_balanced)


if __name__ == "__main__":
    unittest.main()
