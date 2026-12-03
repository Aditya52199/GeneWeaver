"""Typed records shared by ingestion and scanning modules."""
from dataclasses import dataclass, field
from typing import Iterator
import numpy as np

@dataclass(frozen=True)
class SequenceRecord:
    identifier: str
    description: str
    sequence: str

@dataclass(frozen=True)
class GenomicChunk:
    chromosome: str
    start_position: int  # zero-based, half-open genomic coordinate origin
    sequence: bytes
    valid_starts: int
    chunk_index: int = 0

@dataclass
class ParseStats:
    record_count: int = 0
    total_bases: int = 0
    elapsed_seconds: float = 0.0

@dataclass(frozen=True)
class AlignmentHit:
    chromosome: str
    start: int
    end: int
    strand: str
    guide: str
    candidate: str
    pam: str
    mismatches: tuple[int, ...]
    similarity: float
    score: float
    engine: str = "cpu"
    annotations: dict = field(default_factory=dict)

@dataclass(frozen=True)
class EncodedRecord:
    identifier: str
    sequence: np.ndarray
