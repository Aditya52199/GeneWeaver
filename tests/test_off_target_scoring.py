"""
Unit tests for Biological Off-Target Scoring Matrix and Severity Ranking.
"""

import unittest

from alignment.off_target_scoring import (
    BiologicalScoringMatrix,
    SeverityTier,
)
from scheduler.gpu_worker import process_chunk_batch_on_gpu


class TestBiologicalScoringMatrix(unittest.TestCase):
    """Test suite for PAM-proximity biological off-target scoring."""

    def setUp(self):
        self.matrix = BiologicalScoringMatrix()
        # 20bp spacer + CGG PAM
        self.guide = "GTCACCTGTAGTGACGTACACGG"

    def test_exact_match_canonical_pam(self):
        """Exact match with canonical NGG PAM scores 100.0 (CRITICAL)."""
        res = self.matrix.score_off_target(self.guide, self.guide)

        self.assertEqual(res.total_mismatches, 0)
        self.assertEqual(res.seed_mismatches, 0)
        self.assertEqual(res.distal_mismatches, 0)
        self.assertEqual(res.pam_sequence, "CGG")
        self.assertEqual(res.pam_score, 1.0)
        self.assertEqual(res.mit_score, 1.0)
        self.assertEqual(res.severity_score, 100.0)
        self.assertEqual(res.severity_tier, SeverityTier.CRITICAL)

    def test_pam_proximity_distal_vs_seed_mismatch(self):
        """
        A PAM-distal mismatch (pos 1) is tolerated much more than a PAM-proximal
        seed mismatch (pos 14), yielding a higher off-target cleavage severity.
        """
        # Mutate position 1 (5' end, PAM-distal): G -> A
        distal_target = "A" + self.guide[1:]
        # Mutate position 14 (seed region, near 3' PAM): A -> T
        seed_target = self.guide[:13] + "T" + self.guide[14:]

        distal_score = self.matrix.score_off_target(self.guide, distal_target)
        seed_score = self.matrix.score_off_target(self.guide, seed_target)

        self.assertEqual(distal_score.total_mismatches, 1)
        self.assertEqual(distal_score.distal_mismatches, 1)
        self.assertEqual(distal_score.seed_mismatches, 0)
        self.assertEqual(distal_score.mismatch_positions, (1,))

        self.assertEqual(seed_score.total_mismatches, 1)
        self.assertEqual(seed_score.seed_mismatches, 1)
        self.assertEqual(seed_score.distal_mismatches, 0)
        self.assertEqual(seed_score.mismatch_positions, (14,))

        # Distal mismatch retains much higher off-target severity than seed mismatch
        self.assertGreater(distal_score.severity_score, seed_score.severity_score)
        self.assertEqual(distal_score.severity_tier, SeverityTier.CRITICAL)
        self.assertEqual(seed_score.severity_tier, SeverityTier.LOW)

    def test_pam_sequence_weights(self):
        """Canonical NGG > NAG > NGA > invalid PAM (NTT)."""
        ngg = self.matrix.score_off_target(self.guide, self.guide[:20] + "CGG")
        nag = self.matrix.score_off_target(self.guide, self.guide[:20] + "CAG")
        nga = self.matrix.score_off_target(self.guide, self.guide[:20] + "CGA")
        invalid = self.matrix.score_off_target(self.guide, self.guide[:20] + "CTT")

        self.assertGreater(ngg.severity_score, nag.severity_score)
        self.assertGreater(nag.severity_score, nga.severity_score)
        self.assertGreater(nga.severity_score, invalid.severity_score)
        self.assertEqual(invalid.severity_score, 0.0)
        self.assertEqual(invalid.severity_tier, SeverityTier.NEGLIGIBLE)

    def test_pairwise_distance_damping(self):
        """
        Two adjacent mismatches (e.g. pos 1 & 2) experience stronger distance
        damping than two widely separated mismatches (e.g. pos 1 & 8).
        """
        # Positions 1 and 2 have weight 0.000 each; positions 1 and 8 also have weight 0.000 each.
        # Only the mean pairwise distance term differs!
        adjacent = "AC" + self.guide[2:]
        spread = "A" + self.guide[1:7] + "A" + self.guide[8:]

        adj_score = self.matrix.score_off_target(self.guide, adjacent)
        spread_score = self.matrix.score_off_target(self.guide, spread)

        self.assertEqual(adj_score.total_mismatches, 2)
        self.assertEqual(spread_score.total_mismatches, 2)
        self.assertGreater(spread_score.severity_score, adj_score.severity_score)

    def test_rank_hits_orders_by_biological_severity(self):
        """rank_hits ranks distal off-targets above seed off-targets despite equal mismatch count."""
        distal_hit = {"id": "distal", "score": 37, "sequence": "A" + self.guide[1:]}
        seed_hit = {"id": "seed", "score": 37, "sequence": self.guide[:13] + "T" + self.guide[14:]}
        exact_hit = {"id": "exact", "score": 40, "sequence": self.guide}
        nag_hit = {"id": "nag", "score": 37, "sequence": self.guide[:20] + "CAG"}

        ranked = self.matrix.rank_hits(
            self.guide,
            [seed_hit, nag_hit, distal_hit, exact_hit],
        )

        self.assertEqual([h["id"] for h in ranked], ["exact", "distal", "nag", "seed"])
        self.assertEqual(ranked[0]["severity_tier"], "CRITICAL")
        self.assertIn("mismatch_positions", ranked[1])

    def test_gpu_worker_enriches_hits_with_biological_scores(self):
        """Verify GPU worker attaches biological severity scores to detected hits."""
        # Exact match and seed-mismatch target in same chunk
        seed_target = self.guide[:13] + "T" + self.guide[14:]
        seq = "AAAAAAAAAA" + seed_target + "TTTTTTTTTT" + self.guide + "CCCCCCCCCC"
        chunk = [{
            "chunk_id": 0,
            "chromosome": "chr1",
            "start_pos": 0,
            "end_pos": len(seq),
            "length": len(seq),
            "sequence": seq,
        }]

        res = process_chunk_batch_on_gpu(
            chunk_batch=chunk,
            guide_sequence=self.guide,
            target_gpu_id=0,
            max_mismatches=2,
        )

        self.assertEqual(res.hits_found, 2)
        for hit in res.hits:
            self.assertIn("severity_score", hit)
            self.assertIn("severity_tier", hit)
            self.assertIn("seed_mismatches", hit)

    def test_invalid_inputs_raise_value_error(self):
        """Invalid sequence lengths or weight vector lengths raise ValueError."""
        with self.assertRaises(ValueError):
            BiologicalScoringMatrix(positional_weights=[0.1] * 10)
        with self.assertRaises(ValueError):
            self.matrix.score_off_target("ACGT", self.guide)
        with self.assertRaises(ValueError):
            self.matrix.score_off_target(self.guide, "ACGT")


if __name__ == "__main__":
    unittest.main()
