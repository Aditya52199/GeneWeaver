"""GeneWeaver: CRISPR candidate-site research tooling.

Results are computational candidates, not experimentally confirmed mutations.
"""
__version__ = "0.2.0"

# Compatibility exports for the original GeneWeaver prototype and its scripts.
from geneweaver.core.models import GenomicChunk
from geneweaver.bioinformatics.alignment import reverse_complement
from geneweaver.engines.cpu_engine import scan_chunk

WINDOW_LENGTH = 23
GUIDE_LENGTH = 20
PAM_LENGTH = 3
OVERLAP = WINDOW_LENGTH - 1
VALID_BASES = set(b"ACGT")
from dataclasses import dataclass

@dataclass(frozen=True)
class GenomeChunk:
    chromosome: str
    sequence: bytes
    start_position: int
    end_position: int
    valid_starts: int
    chunk_index: int = 0

class GenomicParser:
    """Legacy-compatible streaming parser interface."""
    def __init__(self, fasta_path, chunk_size=100000):
        from pathlib import Path
        self.fasta_path=Path(fasta_path); self.chunk_size=chunk_size; self.total_bases=0

    def parse_chunks(self, chunk_size=None):
        from geneweaver.bioinformatics.fasta_parser import iter_fasta
        from geneweaver.bioinformatics.sequence_chunker import chunk_sequence
        self.total_bases=0
        for rec in iter_fasta(self.fasta_path,invalid="mask"):
            self.total_bases += len(rec.sequence)
            size=chunk_size or self.chunk_size
            yield from chunk_sequence(rec.identifier,rec.sequence,size,WINDOW_LENGTH)

class CPUAlignmentEngine:
    """Adapter for the original object-oriented API."""
    def __init__(self, guide_sequence, max_mismatches=3):
        self.guide_sequence=guide_sequence
        self.max_mismatches=max_mismatches
    def scan_chunk(self, chunk):
        from types import SimpleNamespace
        return [SimpleNamespace(**hit) for hit in scan_chunk(chunk,self.guide_sequence,self.max_mismatches)[0]]

def calculate_gc_content(sequence):
    raw=sequence.encode() if isinstance(sequence,str) else sequence
    valid=sum(raw.count(bytes([base])) for base in b"ACGT")
    return round((raw.count(b"G")+raw.count(b"C"))/valid*100,2) if valid else 0.0

def calculate_candidate_score(mismatch_count, seed_mismatches):
    return round(max(0.0,min(100.0,100-mismatch_count*12-seed_mismatches*5)),2)

def classify_priority(score):
    return "High" if score>=80 else "Medium" if score>=55 else "Low"
