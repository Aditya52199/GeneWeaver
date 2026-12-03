"""Reference Hamming alignment primitives."""
def hamming(guide: str | bytes, candidate: str | bytes):
    if len(guide) != len(candidate):
        raise ValueError("Hamming distance requires equal-length sequences")
    mismatches = tuple(i + 1 for i, (a, b) in enumerate(zip(guide, candidate)) if a != b)
    return len(mismatches), mismatches

def reverse_complement(sequence: str | bytes):
    table = bytes.maketrans(b"ACGTRYSWKMBDHVN", b"TGCAYRSWMKVHDBN")
    if isinstance(sequence, bytes):
        return sequence.translate(table)[::-1]
    return sequence.encode("ascii").translate(table)[::-1].decode("ascii")
