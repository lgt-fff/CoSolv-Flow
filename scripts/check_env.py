#!/usr/bin/env python3
"""Safe import and device smoke test for VBD + Waymax."""
from __future__ import annotations
import importlib
import os
import platform
import shutil
import subprocess
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

print(f"python={sys.version.split()[0]} platform={platform.platform()}")
print(f"XLA_PYTHON_CLIENT_PREALLOCATE={os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')}")
print(f"JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')}")


def report_import(name: str):
    try:
        mod = importlib.import_module(name)
        print(f"OK import {name} version={getattr(mod, '__version__', 'unknown')}")
        return mod
    except Exception as exc:
        print(f"FAIL import {name}: {type(exc).__name__}: {exc}")
        return None


np_mod = report_import("numpy")
torch = report_import("torch")
jax = report_import("jax")
report_import("waymax")
report_import("tensorflow")
report_import("lightning")
report_import("yaml")
report_import("tqdm")
report_import("scipy")
report_import("matplotlib")
report_import("mediapy")
report_import("vbd")

if np_mod is not None and int(str(np_mod.__version__).split(".")[0]) >= 2:
    print(f"WARN numpy={np_mod.__version__} >= 2.0 may conflict with TensorFlow 2.17 / Waymax; prefer numpy==1.26.4")

if torch is not None:
    print(f"torch.cuda.is_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"torch.cuda.device_count={torch.cuda.device_count()}")
        print(f"torch.cuda.name={torch.cuda.get_device_name(0)}")
        print(f"torch.cuda.capability={torch.cuda.get_device_capability(0)}")
        print(f"torch.cuda.memory_allocated={torch.cuda.memory_allocated(0)}")
        try:
            x = torch.randn((128, 128), device="cuda")
            y = x @ x
            torch.cuda.synchronize()
            print(f"OK torch CUDA matmul shape={tuple(y.shape)}")
        except Exception as exc:
            print(f"FAIL torch CUDA matmul: {type(exc).__name__}: {exc}")

if jax is not None:
    try:
        print(f"jax.devices={jax.devices()}")
        import jax.numpy as jnp
        print(f"OK jax calculation={float(jnp.sum(jnp.arange(8)))}")
    except Exception as exc:
        print(f"FAIL jax calculation: {type(exc).__name__}: {exc}")

if shutil.which("nvidia-smi"):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
            text=True,
        ).strip()
        print("nvidia-smi:\n" + out)
    except Exception as exc:
        print(f"INFO nvidia-smi unavailable at runtime: {exc}")

print("Smoke test complete. Any FAIL line requires fixing before baseline execution.")
