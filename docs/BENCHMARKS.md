# Benchmarking

Run `python -m geneweaver.main benchmark --length 100000`. The CSV and Markdown reports contain measured CPU and, when hardware is available, CUDA baseline and shared-memory timings with candidate-output equivalence checks. Kernel and transfer times are included in the per-row notes. A missing CUDA device is recorded as unavailable. Small tasks may be slower on GPU because launch and transfer costs dominate. No fixed speedup is promised.
