"""Compact 3-bit DNA encoding; N and IUPAC ambiguity map to code 4."""
import numpy as np
from geneweaver.core.models import SequenceRecord

_LUT = np.full(256, 4, dtype=np.uint8)
for _code, _base in enumerate(b"ACGT"):
    _LUT[_base] = _code

def encode_sequence(sequence: str | bytes) -> np.ndarray:
    raw = sequence.encode("ascii") if isinstance(sequence, str) else sequence
    return _LUT[np.frombuffer(raw.upper(), dtype=np.uint8)].copy()

def decode_sequence(encoded: np.ndarray) -> str:
    return "".join("ACGTN"[int(x)] for x in encoded)

def encode_record(record: SequenceRecord):
    return record.identifier, encode_sequence(record.sequence)
