"""
Biological Off-Target Scoring Matrix for GeneWeaver.

Implements CRISPR/Cas9 biological off-target severity scoring based on:
1. PAM sequence recognition & canonical/non-canonical PAM weighting (NGG, NAG, NGA).
2. PAM-proximity positional mismatch sensitivity (Hsu et al. 2013 seed-region model),
   where mismatches closer to the 3' PAM (positions 13-20) disrupt Cas9 cleavage
   far more strongly than PAM-distal mismatches (positions 1-12).
3. Mismatch clustering / mean pairwise distance damping and mismatch count scaling.
4. Severity tier classification and ranking for found off-target mutations.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Sequence, Tuple


class SeverityTier(str, Enum):
    """Biological severity classification for CRISPR off-target candidates."""
    CRITICAL = "CRITICAL"       # >= 75.0 (exact match or 1 distal mismatch w/ NGG)
    HIGH = "HIGH"               # >= 40.0 (high cleavage probability)
    MODERATE = "MODERATE"       # >= 15.0 (moderate cleavage risk)
    LOW = "LOW"                 # >= 2.0  (low cleavage risk, e.g. seed mismatches)
    NEGLIGIBLE = "NEGLIGIBLE"   # < 2.0   (minimal or non-PAM risk)


# Hsu et al. (2013) empirically derived SpCas9 positional mismatch weights.
# Indexed 0..19 in 5' -> 3' orientation (0 = PAM-distal, 19 = PAM-proximal).
# Higher weight indicates greater disruption of Cas9 cleavage upon mismatch.
SPCAS9_POSITIONAL_WEIGHTS: Tuple[float, ...] = (
    0.000, 0.000, 0.014, 0.000, 0.000,  # Positions 1-5   (PAM-distal)
    0.395, 0.317, 0.000, 0.389, 0.079,  # Positions 6-10  (PAM-distal)
    0.445, 0.508, 0.613, 0.851, 0.732,  # Positions 11-15 (Transition -> Seed)
    0.828, 0.615, 0.804, 0.685, 0.583,  # Positions 16-20 (PAM-proximal Seed)
)

# PAM 3' dinucleotide activity weights for SpCas9 (positions 22-23 of 23bp target)
DEFAULT_PAM_WEIGHTS: Dict[str, float] = {
    "GG": 1.00,   # Canonical NGG
    "AG": 0.25,   # Non-canonical NAG
    "GA": 0.16,   # Non-canonical NGA
}

# Seed region spans positions 13..20 (1-indexed, i.e., 8 bp immediately 5' of PAM)
SEED_START_INDEX_1BASED = 13


@dataclass(frozen=True)
class OffTargetScore:
    """Detailed biological scoring breakdown for a single guide-target pair."""
    guide_sequence: str
    target_sequence: str
    pam_sequence: str
    pam_score: float
    mit_score: float            # Normalized [0.0, 1.0] biological cleavage likelihood
    severity_score: float       # Scaled [0.0, 100.0] severity score for ranking
    severity_tier: SeverityTier
    total_mismatches: int
    seed_mismatches: int
    distal_mismatches: int
    mismatch_positions: Tuple[int, ...]  # 1-indexed positions (1..20)
    positional_penalty_sum: float


class BiologicalScoringMatrix:
    """
    Biological scoring matrix for ranking CRISPR/Cas9 off-target mutations.

    Combines PAM-proximity positional weights (seed vs. distal), mismatch
    clustering/spacing penalties, and PAM sequence recognition weights.
    """

    def __init__(
        self,
        positional_weights: Sequence[float] = SPCAS9_POSITIONAL_WEIGHTS,
        pam_weights: Dict[str, float] | None = None,
        seed_start_pos: int = SEED_START_INDEX_1BASED,
    ):
        if len(positional_weights) != 20:
            raise ValueError(
                f"positional_weights must have length 20 for 20bp spacer, got {len(positional_weights)}"
            )
        self.positional_weights = tuple(float(w) for w in positional_weights)
        self.pam_weights = dict(pam_weights) if pam_weights is not None else dict(DEFAULT_PAM_WEIGHTS)
        self.seed_start_pos = seed_start_pos

    def get_pam_weight(self, pam: str) -> float:
        """Return biological activity weight for a 3bp PAM sequence (e.g., 'CGG' -> 'GG')."""
        pam_clean = pam.strip().upper()
        if len(pam_clean) < 2:
            return 0.0
        dinucleotide = pam_clean[-2:]
        return self.pam_weights.get(dinucleotide, 0.0)

    def score_off_target(self, guide_seq: str, target_seq: str) -> OffTargetScore:
        """
        Compute biological off-target severity score for a 23bp guide vs 23bp target.

        Args:
            guide_seq: 20bp spacer (or 23bp spacer + PAM), 5'->3'.
            target_seq: 23bp genomic target (20bp protospacer + 3bp PAM), 5'->3'.

        Returns:
            OffTargetScore with MIT score, 0-100 severity score, tier, and mismatch breakdown.
        """
        guide_clean = guide_seq.strip().upper()
        target_clean = target_seq.strip().upper()

        if len(guide_clean) < 20:
            raise ValueError(f"guide_seq must be at least 20bp, got {len(guide_clean)}bp")
        if len(target_clean) < 23:
            raise ValueError(f"target_seq must be at least 23bp (20bp spacer + 3bp PAM), got {len(target_clean)}bp")

        spacer_guide = guide_clean[:20]
        spacer_target = target_clean[:20]
        pam = target_clean[20:23]

        pam_score = self.get_pam_weight(pam)

        mismatch_indices: List[int] = []
        for idx in range(20):
            g_base = spacer_guide[idx]
            t_base = spacer_target[idx]
            if g_base != t_base or t_base == "N" or g_base == "N":
                mismatch_indices.append(idx)

        mismatch_positions_1based = tuple(i + 1 for i in mismatch_indices)
        total_mm = len(mismatch_indices)
        seed_mm = sum(1 for pos in mismatch_positions_1based if pos >= self.seed_start_pos)
        distal_mm = total_mm - seed_mm
        positional_penalty_sum = sum(self.positional_weights[i] for i in mismatch_indices)

        if pam_score == 0.0:
            mit_score = 0.0
        elif total_mm == 0:
            mit_score = 1.0 * pam_score
        else:
            # Factor 1: Product of (1 - W[i]) across mismatched positions
            product_term = 1.0
            for idx in mismatch_indices:
                product_term *= (1.0 - self.positional_weights[idx])

            # Factor 2: Mean pairwise distance damping (clustered mismatches reduce cleavage)
            if total_mm > 1:
                pairwise_dists = [
                    mismatch_indices[b] - mismatch_indices[a]
                    for a in range(total_mm)
                    for b in range(a + 1, total_mm)
                ]
                mean_dist = sum(pairwise_dists) / len(pairwise_dists)
                distance_term = 1.0 / (((19.0 - mean_dist) / 19.0) * 4.0 + 1.0)
            else:
                distance_term = 1.0

            # Factor 3: Mismatch count quadratic damping
            count_term = 1.0 / (total_mm ** 2)

            mit_score = max(0.0, min(1.0, product_term * distance_term * count_term * pam_score))

        severity_score = round(mit_score * 100.0, 4)
        tier = self._classify_tier(severity_score)

        return OffTargetScore(
            guide_sequence=guide_clean[:23],
            target_sequence=target_clean[:23],
            pam_sequence=pam,
            pam_score=round(pam_score, 4),
            mit_score=round(mit_score, 6),
            severity_score=severity_score,
            severity_tier=tier,
            total_mismatches=total_mm,
            seed_mismatches=seed_mm,
            distal_mismatches=distal_mm,
            mismatch_positions=mismatch_positions_1based,
            positional_penalty_sum=round(positional_penalty_sum, 4),
        )

    @staticmethod
    def _classify_tier(severity_score: float) -> SeverityTier:
        """Map 0-100 severity score to a discrete biological risk tier."""
        if severity_score >= 75.0:
            return SeverityTier.CRITICAL
        if severity_score >= 40.0:
            return SeverityTier.HIGH
        if severity_score >= 15.0:
            return SeverityTier.MODERATE
        if severity_score >= 2.0:
            return SeverityTier.LOW
        return SeverityTier.NEGLIGIBLE

    def rank_hits(
        self,
        guide_seq: str,
        hits: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Score and rank a list of candidate off-target hit dictionaries by biological severity.

        Enriches each hit dictionary in-place (on a shallow copy) with:
        `severity_score`, `mit_score`, `pam_score`, `severity_tier`,
        `seed_mismatches`, `distal_mismatches`, and `mismatch_positions`.
        """
        ranked: List[Dict[str, Any]] = []
        for hit in hits:
            seq = hit.get("sequence", "")
            scored = self.score_off_target(guide_seq, seq)
            enriched = dict(hit)
            enriched.update({
                "severity_score": scored.severity_score,
                "mit_score": scored.mit_score,
                "pam_score": scored.pam_score,
                "severity_tier": scored.severity_tier.value,
                "seed_mismatches": scored.seed_mismatches,
                "distal_mismatches": scored.distal_mismatches,
                "mismatch_positions": list(scored.mismatch_positions),
            })
            ranked.append(enriched)

        ranked.sort(
            key=lambda h: (h["severity_score"], h.get("score", 0)),
            reverse=True,
        )
        return ranked
