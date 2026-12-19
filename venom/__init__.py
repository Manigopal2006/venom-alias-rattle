"""Load Venom numerical kernels as Python callables."""

import ctypes
import hashlib
import importlib.abc
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np


def _compiler():
    configured = os.environ.get("VENOMC")
    if configured:
        return configured
    local = Path(__file__).resolve().parent.parent / "target" / "debug" / "venomc"
    if local.is_file():
        return str(local)
    found = shutil.which("venomc")
    if found:
        return found
    raise RuntimeError("Build venomc with cargo build or set VENOMC to its path.")


def load(path):
    """Compile a .vm file and return its callable kernel."""
    path = Path(path).resolve()
    source = path.read_bytes()
    compiler = Path(_compiler()).resolve()
    digest = hashlib.sha256(source + compiler.read_bytes() + sys.platform.encode()).hexdigest()
    cache = path.parent / ".venom-cache"
    cache.mkdir(exist_ok=True)
    library = cache / (digest + (".dylib" if sys.platform == "darwin" else ".so"))
    if not library.exists():
        subprocess.run([str(compiler), str(path), str(library)], check=True)

    header = re.search(rb"\bkernel\s+(\w+)\s*\((.*?)\)\s*->\s*(f32|f64)\s*\[\s*\]",
                       re.sub(rb"//[^\n]*", b"", source), re.S)
    if header is None:
        raise ValueError("Cannot read kernel signature")
    name = header.group(1).decode()
    arguments = re.findall(rb"(\w+)\s*:\s*(f32|f64)\s*\[\s*\]", header.group(2))
    names = [arg[0].decode() for arg in arguments]
    dtype = np.dtype("float32" if header.group(3) == b"f32" else "float64")
    lib = ctypes.CDLL(str(library))
    func = lib.venom_kernel
    func.argtypes = [ctypes.c_void_p] * (len(names) + 1) + [ctypes.c_size_t]
    func.restype = None

    def kernel(*arrays):
        if len(arrays) != len(names):
            raise TypeError(f"{name} expects {len(names)} arrays")
        torch = sys.modules.get("torch")
        if isinstance(arrays[0], np.ndarray):
            if any(not isinstance(a, np.ndarray) or a.dtype != dtype or not a.flags.c_contiguous for a in arrays):
                raise TypeError(f"Expected contiguous NumPy arrays of {dtype}")
            if any(a.shape != arrays[0].shape for a in arrays):
                raise ValueError("Input shapes must match")
            output = np.empty_like(arrays[0])
            func(*(a.ctypes.data for a in arrays), output.ctypes.data, output.size)
        elif torch is not None and isinstance(arrays[0], torch.Tensor):
            torch_dtype = torch.float32 if dtype == np.dtype("float32") else torch.float64
            if any(not isinstance(a, torch.Tensor) or a.device.type != "cpu"
                   or a.dtype != torch_dtype or not a.is_contiguous() or a.requires_grad for a in arrays):
                raise TypeError("Expected contiguous CPU tensors of the declared dtype without gradients")
            if any(a.shape != arrays[0].shape for a in arrays):
                raise ValueError("Input shapes must match")
            output = torch.empty_like(arrays[0])
            func(*(a.data_ptr() for a in arrays), output.data_ptr(), output.numel())
        else:
            raise TypeError("Expected NumPy arrays or CPU PyTorch tensors")
        return output

    kernel.__name__ = name
    kernel._library = lib
    return kernel


class _Loader(importlib.abc.Loader):
    def __init__(self, path):
        self.path = path

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        kernel = load(self.path)
        setattr(module, kernel.__name__, kernel)
        module.run = kernel


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        name = fullname.rsplit(".", 1)[-1] + ".vm"
        for directory in sys.path if path is None else path:
            candidate = Path(directory or ".") / name
            if candidate.is_file():
                return importlib.util.spec_from_loader(fullname, _Loader(candidate))
        return None


_finder = _Finder()


def install():
    """Enable importing .vm files from Python's module search path."""
    if _finder not in sys.meta_path:
        sys.meta_path.append(_finder)
