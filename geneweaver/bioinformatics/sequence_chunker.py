"""Bounded sequence chunks with unique ownership of every full window."""
from collections.abc import Iterable, Iterator
from geneweaver.core.models import GenomicChunk

def chunk_sequence(identifier: str, sequence: str | bytes, chunk_size: int, window_length: int = 23) -> Iterator[GenomicChunk]:
    if chunk_size < window_length:
        raise ValueError(f"chunk_size must be at least window length ({window_length})")
    raw = sequence.encode("ascii") if isinstance(sequence, str) else sequence
    if not raw:
        return
    step = chunk_size - window_length + 1
    start = index = 0
    while start < len(raw):
        part = raw[start:min(len(raw), start + chunk_size)]
        owned = min(step, max(0, len(raw) - start - window_length + 1))
        if len(part) >= window_length and owned:
            yield GenomicChunk(identifier, start, part, owned, index)
        start += step
        index += 1

def iter_fasta_chunks(records: Iterable, chunk_size: int, window_length: int = 23):
    for record in records:
        yield from chunk_sequence(record.identifier, record.sequence, chunk_size, window_length)
