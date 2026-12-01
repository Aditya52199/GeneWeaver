"""
GeneWeaver Alignment Package.

Provides CPU baseline and specialized CRISPR alignment algorithms.
"""

from alignment.off_target_scoring import (
    DEFAULT_PAM_WEIGHTS,
    SPCAS9_POSITIONAL_WEIGHTS,
    BiologicalScoringMatrix,
    OffTargetScore,
    SeverityTier,
)
from alignment.sequence_aligner import (
    AlignmentResult,
    AlignmentType,
    SequenceAligner,
    needleman_wunsch,
    smith_waterman,
)

__all__ = [
    "AlignmentResult",
    "AlignmentType",
    "BiologicalScoringMatrix",
    "DEFAULT_PAM_WEIGHTS",
    "OffTargetScore",
    "SPCAS9_POSITIONAL_WEIGHTS",
    "SequenceAligner",
    "SeverityTier",
    "needleman_wunsch",
    "smith_waterman",
]
