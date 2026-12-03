"""Worker-side pure function to avoid sharing initialized CUDA contexts."""
def scan_worker(chunk, guide, max_mismatches, pam, device_id=None):
    if device_id is None:
        from geneweaver.engines.cpu_engine import scan_chunk
        return scan_chunk(chunk, guide, max_mismatches, pam)
    from geneweaver.engines.cuda_engine import cuda, cuda_available, scan_chunk_cuda
    if not cuda_available():
        raise RuntimeError("GPU assignment reached a worker without a usable CUDA device")
    cuda.select_device(device_id)
    return scan_chunk_cuda(chunk, guide, max_mismatches, pam)
