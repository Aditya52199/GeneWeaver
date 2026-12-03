"""Input validation."""
def validate_guide(guide: str):
    normalized=guide.strip().upper().replace("U","T")
    if not normalized or any(c not in "ACGT" for c in normalized): raise ValueError("guide must contain only A/C/G/T")
    return normalized
