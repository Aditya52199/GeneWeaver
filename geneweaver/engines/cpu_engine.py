"""Correct CPU reference scan for PAM-adjacent sites on both strands."""
from time import perf_counter
from geneweaver.bioinformatics.alignment import hamming, reverse_complement
from geneweaver.bioinformatics.pam_detector import pam_matches, validate_pam
from geneweaver.bioinformatics.off_target_scorer import HeuristicScorer

def scan_chunk(chunk, guide: str | bytes, max_mismatches=4, pam="NGG", *, engine="cpu"):
    guide_text = guide.decode("ascii") if isinstance(guide, bytes) else guide
    guide_text = guide_text.upper()
    pattern = validate_pam(pam)
    if not guide_text or any(c not in "ACGT" for c in guide_text):
        raise ValueError("Guide must be a nonempty A/C/G/T DNA sequence")
    if not 0 <= max_mismatches <= len(guide_text):
        raise ValueError("max_mismatches must be in [0, guide length]")
    raw = chunk.sequence.upper().encode("ascii") if isinstance(chunk.sequence,str) else chunk.sequence.upper()
    width = len(guide_text) + len(pattern)
    owned = min(chunk.valid_starts, max(0, len(raw) - width + 1))
    scorer = HeuristicScorer()
    hits = []
    pam_sites = 0
    for strand in ("+", "-"):
        oriented = raw if strand == "+" else reverse_complement(raw)
        total = max(0, len(oriented) - width + 1)
        for genomic_offset in range(owned):
            index = genomic_offset if strand == "+" else total - 1 - genomic_offset
            if index < 0 or index >= total:
                continue
            target = oriented[index:index+len(guide_text)]
            site_pam = oriented[index+len(guide_text):index+width]
            if len(site_pam) != len(pattern) or not pam_matches(site_pam, pattern):
                continue
            pam_sites += 1
            target_text=target.decode("ascii") if isinstance(target,bytes) else target
            mismatches, positions = hamming(guide_text, target_text)
            if mismatches > max_mismatches:
                continue
            score = scorer.score(positions)
            start = chunk.start_position + genomic_offset
            hit={"chromosome": chunk.chromosome, "start": start, "end": start + width,
                         "strand": strand, "guide": guide_text, "candidate": target_text,
                         "pam": site_pam.decode("ascii"), "mismatch_count": mismatches,
                         "mismatch_positions": list(positions), "sequence_similarity": 1-mismatches/len(guide_text),
                         "predicted_off_target_score": score, "score_model": "GeneWeaver heuristic v1 (not CFD)",
                         "engine": engine, "experimentally_validated": False, "chunk_index": chunk.chunk_index}
            # Compatibility aliases retained for the original single-file prototype API.
            seed_mismatches=sum(p>=11 for p in positions)
            legacy_score=max(0.0,min(100.0,100-mismatches*12-seed_mismatches*5))
            hit.update({"start_position":start,"end_position":start+width-1,"target":target_text,
                        "mismatch_positions_list":list(positions),"mismatch_positions":",".join(map(str,positions)),
                        "seed_mismatches":seed_mismatches,"gc_content":round((target.count(b"G")+target.count(b"C"))/len(target)*100,2),
                        "candidate_score":round(legacy_score,2),"priority":"High" if legacy_score>=80 else "Medium" if legacy_score>=55 else "Low"})
            hits.append(hit)
    return hits, {"windows_scanned": owned * 2, "candidates": len(hits), "pam_sites":pam_sites,"execution_engine":engine}

def scan_sequence(sequence: str | bytes, identifier: str, guide: str, max_mismatches=4, pam="NGG", chunk_size=1_000_000):
    from geneweaver.bioinformatics.sequence_chunker import chunk_sequence
    from time import perf_counter
    hits = []; started = perf_counter()
    for chunk in chunk_sequence(identifier, sequence, max(chunk_size, len(guide)+len(pam)), len(guide)+len(pam)):
        part, _ = scan_chunk(chunk, guide, max_mismatches, pam)
        hits.extend(part)
    hits.sort(key=lambda h: (-h["predicted_off_target_score"], h["chromosome"], h["start"], h["strand"]))
    return hits, perf_counter()-started
