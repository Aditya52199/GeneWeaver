"""IUPAC-aware PAM pattern matching."""
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "N": "ACGT", "R": "AG", "Y": "CT", "S": "GC", "W": "AT", "K": "GT", "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG"}

def validate_pam(pattern: str) -> str:
    p = pattern.upper()
    if not p or any(c not in IUPAC for c in p):
        raise ValueError("PAM must be a nonempty IUPAC DNA pattern")
    return p

def pam_matches(sequence: str | bytes, pattern: str) -> bool:
    seq = sequence.decode("ascii") if isinstance(sequence, bytes) else sequence
    p = validate_pam(pattern)
    return len(seq) == len(p) and all(base in IUPAC[code] for base, code in zip(seq.upper(), p))

def find_pams(sequence: str | bytes, pattern: str):
    seq = sequence.decode("ascii") if isinstance(sequence, bytes) else sequence
    p = validate_pam(pattern)
    return [(i, seq[i:i+len(p)]) for i in range(len(seq)-len(p)+1) if pam_matches(seq[i:i+len(p)], p)]
