# CUDA kernels

The baseline kernel assigns one candidate start per thread and compares against global guide memory. The shared kernel cooperatively stages the reused guide into block shared memory, followed by a block barrier, then compares. For a 20-base guide, the guide is only 20 bytes and may be cached; shared memory can add synchronization overhead, so it is exposed as a benchmark choice rather than presumed faster. Device transfer and synchronized kernel timings are recorded separately. Both kernels are optional and CPU fallback is identified in scan metrics.
