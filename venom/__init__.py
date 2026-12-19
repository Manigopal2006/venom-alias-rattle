"""Compile and call Venom numerical kernels."""

import ctypes
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

_DTYPES = {"f32": "float32", "f64": "float64", "i8": "int8", "i16": "int16",
           "i32": "int32", "i64": "int64", "u8": "uint8", "u16": "uint16", "u32": "uint32"}


def _compiler():
    configured = os.environ.get("VENOMC")
    if configured:
        return str(Path(configured).resolve())
    root = Path(__file__).resolve().parent.parent
    for profile in ("release", "debug"):
        local = root / "target" / profile / "venomc"
        if local.is_file():
            return str(local)
    found = shutil.which("venomc")
    if found:
        return found
    raise RuntimeError("Build venomc with cargo build or set VENOMC to its path.")


def _shapes(spec, arrays):
    bindings = {}
    for arg, array in zip(spec["args"], arrays):
        dims = arg["dims"]
        if not dims:
            continue
        if len(dims) != len(array.shape):
            raise ValueError(f"{arg['name']} expects rank {len(dims)}")
        for dim, size in zip(dims, array.shape):
            if dim.isdigit():
                if int(dim) != size:
                    raise ValueError(f"Expected dimension {dim}, got {size}")
            elif bindings.setdefault(dim, size) != size:
                raise ValueError(f"Dimension {dim} does not match")
    pair = spec["matmul"]
    reduction = spec["reduction"]
    if reduction is not None:
        a = arrays[reduction["a"]]
        if reduction["b"] is not None and tuple(arrays[reduction["b"]].shape) != tuple(a.shape):
            raise ValueError("dot inputs must have matching shapes")
        shape = ()
        n, m, k = int(a.numel()) if hasattr(a, "numel") else int(a.size), 0, 0
    elif pair is None:
        shape = tuple(arrays[0].shape)
        if any(tuple(a.shape) != shape for a in arrays):
            raise ValueError("Elementwise input shapes must match")
        n, m, k = int(arrays[0].numel()) if hasattr(arrays[0], "numel") else int(arrays[0].size), 0, 0
    else:
        a, b = (arrays[i] for i in pair)
        if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]:
            raise ValueError("matmul expects compatible rank two arrays")
        m, k, n = int(a.shape[0]), int(a.shape[1]), int(b.shape[1])
        shape = (m, n)
    dims = spec["output"]["dims"]
    if dims:
        try:
            declared = tuple(int(d) if d.isdigit() else bindings[d] for d in dims)
        except KeyError as e:
            raise ValueError(f"Unbound output dimension {e.args[0]}") from e
        if declared != shape:
            raise ValueError(f"Output shape {shape} does not match {declared}")
    return shape, n, m, k


def load(path):
    """Compile a kernel and return a callable accepting NumPy or CPU torch tensors."""
    path = Path(path).resolve()
    compiler = _compiler()
    spec = json.loads(subprocess.check_output([compiler, "--describe", str(path)], text=True))
    digest = hashlib.sha256(path.read_bytes() + Path(compiler).read_bytes()
                            + sys.platform.encode()).hexdigest()
    cache = path.parent / ".venom-cache"
    cache.mkdir(exist_ok=True)
    library = cache / (digest + (".dylib" if sys.platform == "darwin" else ".so"))
    if not library.exists():
        subprocess.run([compiler, str(path), str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    func = lib.venom_kernel
    func.argtypes = [ctypes.c_void_p] * (len(spec["args"]) + 1) + [ctypes.c_size_t] * 3
    func.restype = None
    autograd_function = None

    def torch_native(torch, *arrays):
        shape, n, m, k = _shapes(spec, arrays)
        dtype = getattr(torch, _DTYPES[spec["output"]["dtype"]])
        output = torch.empty(shape, dtype=dtype, device="cpu")
        func(*(a.data_ptr() for a in arrays), output.data_ptr(), n, m, k)
        return output

    def kernel(*arrays):
        nonlocal autograd_function
        if len(arrays) != len(spec["args"]):
            raise TypeError(f"{spec['name']} expects {len(spec['args'])} inputs")
        torch = sys.modules.get("torch")
        if isinstance(arrays[0], np.ndarray):
            for a, arg in zip(arrays, spec["args"]):
                if not isinstance(a, np.ndarray) or a.dtype != np.dtype(_DTYPES[arg["dtype"]]) or not a.flags.c_contiguous:
                    raise TypeError(f"{arg['name']} expects a contiguous NumPy array of {arg['dtype']}")
            shape, n, m, k = _shapes(spec, arrays)
            output = np.empty(shape, dtype=_DTYPES[spec["output"]["dtype"]])
            func(*(a.ctypes.data for a in arrays), output.ctypes.data, n, m, k)
        elif torch is not None and isinstance(arrays[0], torch.Tensor):
            for a, arg in zip(arrays, spec["args"]):
                dtype = getattr(torch, _DTYPES[arg["dtype"]], None)
                if (not isinstance(a, torch.Tensor) or a.device.type != "cpu" or a.dtype != dtype
                        or not a.is_contiguous()):
                    raise TypeError(f"{arg['name']} expects a contiguous CPU tensor of {arg['dtype']}")
            if any(a.requires_grad for a in arrays):
                if spec["output"]["dtype"] not in ("f32", "f64"):
                    raise TypeError("Gradients require floating point outputs")
                if autograd_function is None:
                    from .autograd import make_function
                    autograd_function = make_function(torch, spec["expression"],
                                                      lambda *xs: torch_native(torch, *xs))
                output = autograd_function.apply(*arrays)
            else:
                output = torch_native(torch, *arrays)
        else:
            raise TypeError("Expected NumPy arrays or CPU PyTorch tensors")
        return output

    kernel.__name__ = spec["name"]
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
