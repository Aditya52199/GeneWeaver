# Architecture

```mermaid
flowchart LR
  FASTA[FASTA via Biopython] --> Chunks[Bounded overlap-safe chunks]
  Chunks --> CPU[CPU Hamming reference]
  Chunks --> CUDA[Optional Numba CUDA kernels]
  Chunks --> Dask[Optional Dask CPU workers]
  CPU --> PAM[IUPAC PAM and both-strand scan]
  CUDA --> PAM
  PAM --> Score[Transparent heuristic score]
  Score --> Export[CSV / TSV / JSON]
  CLI --> FASTA
  CLI --> UI[Optional Textual status dashboard]
```

The scanner streams FASTA records and chunks. Each complete guide+PAM window is owned by one chunk using `chunk_size - window_length + 1` as the stride. Coordinates are zero-based, half-open. Candidate records represent computational sequence matches only.
