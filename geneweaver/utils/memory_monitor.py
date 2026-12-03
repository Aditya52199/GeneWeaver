"""Best-effort process memory metrics; absent psutil yields None."""
def process_memory_bytes():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except (ImportError, OSError): return None
