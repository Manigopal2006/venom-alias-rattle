"""Compile, formally verify, and call Venom numerical kernels."""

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

from .capability import (
    CAP_READ,
    CAP_WRITE,
    TensorCapability,
    build_numpy_capability,
    build_torch_capability,
    check_no_aliasing,
    extract_pep3118_array,
    format_inspection,
)
from .errors import VenomCapabilityError, VenomVerificationError

__all__ = [
    "CAP_READ",
    "CAP_WRITE",
    "TensorCapability",
    "VenomCapabilityError",
    "VenomVerificationError",
    "install",
    "load",
]

_DTYPES = {
    "f32": "float32",
    "f64": "float64",
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "i64": "int64",
    "u8": "uint8",
    "u16": "uint16",
    "u32": "uint32",
}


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


def _parse_compiler_failure(stderr_text):
    for line in reversed(stderr_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                payload = json.loads(stripped)
                return VenomVerificationError(
                    payload.get("diagnostic") or {},
                    payload.get("verification") or {},
                    raw_stderr=stderr_text,
                )
            except json.JSONDecodeError:
                pass
    return VenomVerificationError({"message": stderr_text.strip() or "Compilation failed"}, raw_stderr=stderr_text)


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


def load(path, *, inspect=False, strict=False, verify=True, solver=None):
    """Verify, compile, and return a callable accepting NumPy, CPU torch, or PEP 3118 buffers."""
    path = Path(path).resolve()
    compiler = _compiler()

    desc_proc = subprocess.run(
        [compiler, "--describe", "--json", str(path)],
        capture_output=True,
        text=True,
    )
    if desc_proc.returncode != 0:
        raise _parse_compiler_failure(desc_proc.stderr)
    spec = json.loads(desc_proc.stdout)

    mode_tag = "strict" if strict else ("fast" if verify else "unchecked")
    digest_input = (
        path.read_bytes()
        + Path(compiler).read_bytes()
        + sys.platform.encode()
        + f":{mode_tag}:{solver or ''}".encode()
    )
    digest = hashlib.sha256(digest_input).hexdigest()
    cache = path.parent / ".venom-cache"
    cache.mkdir(exist_ok=True)
    library = cache / (digest + (".dylib" if sys.platform == "darwin" else ".so"))
    proof_cache = cache / (digest + ".proof.json")

    verification = None
    binary_audit = None
    if not library.exists():
        cmd = [compiler, "--json"]
        if strict:
            cmd.append("--strict")
        if not verify:
            cmd.append("--unchecked")
        if solver:
            cmd.extend(["--solver", str(solver)])
        cmd.extend([str(path), str(library)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise _parse_compiler_failure(proc.stderr)
        if proc.stdout.strip():
            meta = json.loads(proc.stdout)
            verification = meta.get("verification")
            binary_audit = meta.get("binary_audit")
            proof_cache.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    elif proof_cache.is_file():
        meta = json.loads(proof_cache.read_text(encoding="utf-8"))
        verification = meta.get("verification")
        binary_audit = meta.get("binary_audit")

    lib = ctypes.CDLL(str(library))
    func = lib.venom_kernel
    func.argtypes = [ctypes.c_void_p] * (len(spec["args"]) + 1) + [ctypes.c_size_t] * 3
    func.restype = None
    guarded_func = getattr(lib, "venom_kernel_guarded", None)
    if guarded_func is not None:
        guarded_func.argtypes = [ctypes.POINTER(TensorCapability)] * (len(spec["args"]) + 1) + [ctypes.c_size_t] * 3
        guarded_func.restype = ctypes.c_int32
    _CAP_ERRORS = {
        1: "Capability permission violation (native guard)",
        2: "Capability byte bounds or overflow violation (native guard)",
        3: "Capability null or misaligned pointer violation (native guard)",
        4: "Capability memory aliasing violation (native guard)",
    }

    def _invoke(in_caps, in_ptrs, out_cap, out_ptr, n, m, k):
        if guarded_func is not None:
            rc = int(guarded_func(*(ctypes.byref(c) for _, c in in_caps), ctypes.byref(out_cap), n, m, k))
            if rc != 0:
                raise VenomCapabilityError(_CAP_ERRORS.get(rc, f"Native capability guard rejected call (code {rc})"))
        else:
            func(*in_ptrs, out_ptr, n, m, k)
    autograd_function = None
    last_caps = []

    if inspect:
        print(format_inspection(spec, verification=verification, binary_audit=binary_audit))

    def torch_native(torch, *arrays):
        shape, n, m, k = _shapes(spec, arrays)
        out_dtype_name = spec["output"]["dtype"]
        dtype = getattr(torch, _DTYPES[out_dtype_name])
        output = torch.empty(shape, dtype=dtype, device="cpu")
        in_caps = []
        in_ptrs = []
        for a, arg in zip(arrays, spec["args"]):
            cap, ptr = build_torch_capability(a, arg["dtype"], CAP_READ, arg["name"])
            in_caps.append((arg["name"], cap))
            in_ptrs.append(ptr)
        out_cap, out_ptr = build_torch_capability(output, out_dtype_name, CAP_READ | CAP_WRITE, "output")
        check_no_aliasing(in_caps, out_cap)
        last_caps.clear()
        last_caps.extend(in_caps)
        last_caps.append(("output", out_cap))
        _invoke(in_caps, in_ptrs, out_cap, out_ptr, n, m, k)
        return output

    def kernel(*arrays):
        nonlocal autograd_function
        if len(arrays) != len(spec["args"]):
            raise TypeError(f"{spec['name']} expects {len(spec['args'])} inputs")
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(arrays[0], torch.Tensor):
            for a, arg in zip(arrays, spec["args"]):
                dtype = getattr(torch, _DTYPES[arg["dtype"]], None)
                if (
                    not isinstance(a, torch.Tensor)
                    or a.device.type != "cpu"
                    or a.dtype != dtype
                    or not a.is_contiguous()
                ):
                    raise TypeError(f"{arg['name']} expects a contiguous CPU tensor of {arg['dtype']}")
            if any(a.requires_grad for a in arrays):
                if spec["output"]["dtype"] not in ("f32", "f64"):
                    raise TypeError("Gradients require floating point outputs")
                if autograd_function is None:
                    from .autograd import make_function

                    autograd_function = make_function(
                        torch, spec["expression"], lambda *xs: torch_native(torch, *xs)
                    )
                output = autograd_function.apply(*arrays)
            else:
                output = torch_native(torch, *arrays)
        else:
            np_arrays = []
            for a, arg in zip(arrays, spec["args"]):
                if isinstance(a, np.ndarray):
                    if a.dtype != np.dtype(_DTYPES[arg["dtype"]]) or not a.flags.c_contiguous:
                        raise TypeError(
                            f"{arg['name']} expects a contiguous NumPy array of {arg['dtype']}"
                        )
                    np_arrays.append(a)
                else:
                    np_arrays.append(extract_pep3118_array(a, arg["dtype"], arg["name"]))
            shape, n, m, k = _shapes(spec, np_arrays)
            out_dtype_name = spec["output"]["dtype"]
            output = np.empty(shape, dtype=_DTYPES[out_dtype_name])
            in_caps = []
            in_ptrs = []
            for a, arg in zip(np_arrays, spec["args"]):
                cap, ptr = build_numpy_capability(a, arg["dtype"], CAP_READ, arg["name"])
                in_caps.append((arg["name"], cap))
                in_ptrs.append(ptr)
            out_cap, out_ptr = build_numpy_capability(
                output, out_dtype_name, CAP_READ | CAP_WRITE, "output"
            )
            check_no_aliasing(in_caps, out_cap)
            last_caps.clear()
            last_caps.extend(in_caps)
            last_caps.append(("output", out_cap))
            _invoke(in_caps, in_ptrs, out_cap, out_ptr, n, m, k)
        return output

    kernel.__name__ = spec["name"]
    kernel._library = lib
    kernel.spec = spec
    kernel.verification = verification
    kernel.binary_audit = binary_audit
    kernel.inspect = lambda: format_inspection(
        spec,
        verification=verification,
        binary_audit=binary_audit,
        active_caps=last_caps or None,
    )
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
