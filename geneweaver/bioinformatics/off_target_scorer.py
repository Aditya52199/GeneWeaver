"""Transparent, configurable heuristic ranking (not CFD or a probability)."""
from dataclasses import dataclass

@dataclass(frozen=True)
class HeuristicScorer:
    mismatch_penalty: float = 0.16
    seed_penalty: float = 0.11
    seed_start: int = 11
    pam_factor: float = 1.0

    def score(self, mismatch_positions, pam_compatible=True):
        positions = tuple(mismatch_positions)
        value = max(0.0, 1.0 - self.mismatch_penalty * len(positions) - self.seed_penalty * sum(p >= self.seed_start for p in positions))
        return round(value * (self.pam_factor if pam_compatible else 0.0), 6)
