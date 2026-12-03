"""Central defaults for bounded processing."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ScanConfig:
    chunk_size: int = 1_000_000
    max_mismatches: int = 4
    batch_starts: int = 65_536
    pam: str = "NGG"
    engine: str = "cpu"

    def __post_init__(self):
        if self.chunk_size < 1 or self.batch_starts < 1:
            raise ValueError("chunk_size and batch_starts must be positive")
        if self.max_mismatches < 0:
            raise ValueError("max_mismatches must be nonnegative")
