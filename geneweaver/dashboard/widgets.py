"""Shared UI formatting helpers."""
def format_alignment(guide, candidate):
    marks="".join("^" if a!=b else " " for a,b in zip(guide,candidate))
    return f"Guide:     {guide}\nCandidate: {candidate}\n           {marks}"

def format_alignment_markup(guide, candidate, mismatch_positions):
    positions={int(p) for p in mismatch_positions if str(p).strip().isdigit()}
    guide_markup="".join(f"[bold red]{base}[/]" if i+1 in positions else base for i,base in enumerate(guide))
    candidate_markup="".join(f"[bold red]{base}[/]" if i+1 in positions else base for i,base in enumerate(candidate))
    return f"Guide:     {guide_markup}\nCandidate: {candidate_markup}\n           {''.join('^' if i+1 in positions else ' ' for i in range(len(candidate)))}"
