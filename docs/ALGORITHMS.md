# Algorithms and biological interpretation

For each genomic window, the scanner checks a protospacer followed by the configured IUPAC PAM on the forward sequence and reverse complement. Hamming mismatches are reported as 1-based positions in the guide. Ambiguous reference bases are normalized to N and therefore do not count as canonical matches. Chunk overlap is `window_length - 1`; owned-start ranges prevent duplicate evaluation.

The score is GeneWeaver's configurable ranking heuristic: `max(0, 1 - 0.16*mismatches - 0.11*seed_mismatches)` for compatible PAMs. Seed positions are 11 through guide length. This is not CFD, a probability, or a validated biological prediction. PAM compatibility is a prerequisite for emitted sites. Experimental validation is always false in generated records.

FASTAs retain record IDs. Exported coordinates use 0-based half-open intervals. For a site at first base index 0 of a 23-base window, start=0 and end=23.
