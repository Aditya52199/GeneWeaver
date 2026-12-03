"""Shared DNA alphabet and SpCas9 defaults."""
DNA_ALPHABET = "ACGTN"
BASE_TO_CODE = {base: i for i, base in enumerate(DNA_ALPHABET)}
CODE_TO_BASE = DNA_ALPHABET
DEFAULT_PAM = "NGG"
SPCAS9_GUIDE_LENGTH = 20
