"""CUDA device discovery with honest CPU-only fallback."""
from geneweaver.engines.cuda_engine import cuda, cuda_available

def discover_gpus():
    if not cuda_available(): return {"available":False,"count":0,"devices":[],"reason":"Numba CUDA unavailable or no CUDA device detected"}
    devices=[]
    try:
        for i in range(len(cuda.gpus)):
            with cuda.gpus[i]:
                d=cuda.get_current_device(); name=d.name.decode(errors="replace") if isinstance(d.name,bytes) else str(d.name)
                try: free_memory,total_memory=cuda.current_context().get_memory_info()
                except Exception: free_memory,total_memory=None,None
                devices.append({"id":i,"name":name,"compute_capability":list(d.compute_capability),"total_memory_bytes":total_memory or getattr(d,"total_memory",None),"available_memory_bytes":free_memory})
    except Exception as exc: return {"available":False,"count":0,"devices":[],"reason":str(exc)}
    return {"available":bool(devices),"count":len(devices),"devices":devices,"reason":None}
