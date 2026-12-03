"""Streaming FASTA parsing through Biopython with normalized DNA."""
from pathlib import Path
from time import perf_counter
from Bio import SeqIO
from Bio.SeqUtils import seq3
from geneweaver.core.exceptions import FastaFormatError
from geneweaver.core.models import ParseStats, SequenceRecord

_ALLOWED = set("ACGTRYSWKMBDHVN")

class _FilteredFastaHandle:
    """File-like iterable that drops common FASTA comment lines."""
    def __init__(self, handle): self.handle=handle
    def read(self, size=-1): return "" if size == 0 else self.handle.read(size)
    def readline(self, size=-1):
        line=self.handle.readline(size)
        while line and line.startswith(("#","!")):
            line=self.handle.readline(size)
        return line
    def __iter__(self):
        while True:
            line=self.readline()
            if not line: break
            yield line

def normalize_dna(sequence: str, *, invalid: str = "error") -> str:
    text = "".join(sequence.split()).upper().replace("U", "T")
    bad = sorted(set(text) - _ALLOWED)
    if bad and invalid == "error":
        raise FastaFormatError(f"Invalid nucleotide symbol(s): {''.join(bad)}")
    if invalid == "mask":
        text = "".join(c if c in _ALLOWED else "N" for c in text)
    return "".join(c if c in "ACGT" else "N" for c in text)

def iter_fasta(path: str | Path, *, invalid: str = "error", stats: ParseStats | None = None):
    """Yield normalized FASTA records one record at a time."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    started = perf_counter()
    local = stats if stats is not None else ParseStats()
    seen = False
    try:
        with path.open("rt", encoding="utf-8") as handle:
            source = _FilteredFastaHandle(handle)
            for record in SeqIO.parse(source, "fasta"):
                seen = True
                seq = normalize_dna(str(record.seq), invalid=invalid)
                if not seq:
                    raise FastaFormatError(f"Empty sequence for record {record.id!r}")
                local.record_count += 1
                local.total_bases += len(seq)
                yield SequenceRecord(record.id, record.description, seq)
        if not seen:
            raise FastaFormatError(f"No FASTA records found in {path}")
    except (ValueError, UnicodeError) as exc:
        if isinstance(exc, FastaFormatError):
            raise
        raise FastaFormatError(f"Could not parse FASTA {path}: {exc}") from exc
    finally:
        local.elapsed_seconds += perf_counter() - started

def read_fasta(path: str | Path, *, invalid: str = "error"):
    """Materialize records when callers explicitly need whole-record access."""
    stats = ParseStats()
    records = list(iter_fasta(path, invalid=invalid, stats=stats))
    if not records:
        raise FastaFormatError(f"No FASTA records found in {path}")
    return records, stats
