"""CUDA launch configuration helpers."""
def launch_dimensions(items: int, threads: int = 128):
    if items < 0 or threads < 1: raise ValueError("invalid launch dimensions")
    return ((items + threads - 1)//threads, threads)
