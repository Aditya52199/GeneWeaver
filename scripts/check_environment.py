"""Report runtime dependency and CUDA availability."""
import importlib.util, json, platform, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geneweaver.engines.gpu_manager import discover_gpus
print(json.dumps({"python":platform.python_version(),"optional_packages":{n:bool(importlib.util.find_spec(n)) for n in ("numba","dask","distributed","textual","pytest","psutil")},"cuda":discover_gpus()},indent=2))
