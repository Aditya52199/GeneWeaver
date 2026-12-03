# Installation

Requires Python 3.11+. CPU-only: `python -m pip install -e .`. GPU tools: `python -m pip install -e '.[gpu]'`; actual CUDA requires a compatible NVIDIA driver and CUDA toolkit/runtime supported by the installed Numba. Dask: `python -m pip install -e '.[distributed]'`. Dashboard: `python -m pip install -e '.[dashboard]'`. Development: `python -m pip install -e '.[dev]'`.

Check the detected environment using `python scripts/check_environment.py`. CPU scan remains available without Numba or an NVIDIA device. Never interpret the CUDA simulator as GPU hardware.
