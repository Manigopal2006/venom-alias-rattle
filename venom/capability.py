"""seL4-inspired runtime memory capability guard matching src/capability.rs."""

import ctypes
import sys

import numpy as np

from .errors import VenomCapabilityError

CAP_READ = 0x01
CAP_WRITE = 0x02

_ELEM_BYTES = {
    "f32": 4,
    "f64": 8,
    "i8": 1,
    "i16": 2,
    "i32": 4,
    "i64": 8,
    "u8": 1,
    "u16": 2,
    "u32": 4,
}


class TensorCapability(ctypes.Structure):
    """C-ABI mirror of Rust `#[repr(C)] pub struct TensorCapability`."""

    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("byte_len", ctypes.c_size_t),
        ("strides", ctypes.c_size_t * 4),
        ("shape", ctypes.c_size_t * 4),
        ("permissions", ctypes.c_uint8),
    ]

    def can_read(self):
        return bool(self.permissions & CAP_READ)

    def can_write(self):
        return bool(self.permissions & CAP_WRITE)

    def summary(self, label):
        start = self.base_ptr or 0
        end = start + self.byte_len
        flags = []
        if self.can_read():
            flags.append("READ")
        if self.can_write():
            flags.append("WRITE")
        shape = tuple(int(x) for x in self.shape)
        strides = tuple(int(x) for x in self.strides)
        return (
            f"  {label}: base=0x{start:x}..0x{end:x} ({self.byte_len} bytes) "
            f"perms={'|'.join(flags) or 'NONE'} shape={shape} strides={strides}"
        )


def _pack_four(values):
    if len(values) > 4:
        raise VenomCapabilityError(f"Capability supports up to rank 4, got rank {len(values)}")
    return (ctypes.c_size_t * 4)(*[int(v) for v in values], *([0] * (4 - len(values))))


def _validate_bounds(name, ptr, byte_len, shape, strides, elem_bytes, permissions):
    if byte_len > 0:
        if not ptr:
            raise VenomCapabilityError(f"{name}: null pointer for non-empty tensor")
        if elem_bytes > 0 and (ptr % elem_bytes) != 0:
            raise VenomCapabilityError(
                f"{name}: misaligned pointer 0x{ptr:x} for {elem_bytes}-byte elements"
            )
    if shape and byte_len > 0:
        if any(s < 0 for s in strides):
            raise VenomCapabilityError(f"{name}: negative strides are not permitted")
        if any(d == 0 for d in shape):
            return
        max_offset = sum((d - 1) * s for d, s in zip(shape, strides))
        required = max_offset + elem_bytes
        if required > byte_len:
            raise VenomCapabilityError(
                f"{name}: shape/strides require {required} bytes but capability grants {byte_len}"
            )
    if permissions == 0:
        raise VenomCapabilityError(f"{name}: capability has no permissions")


def build_numpy_capability(array, dtype_name, permissions, name):
    elem_bytes = _ELEM_BYTES[dtype_name]
    ptr = int(array.ctypes.data)
    byte_len = int(array.nbytes)
    shape = tuple(int(d) for d in array.shape)
    strides = tuple(int(s) for s in array.strides)
    _validate_bounds(name, ptr, byte_len, shape, strides, elem_bytes, permissions)
    cap = TensorCapability(
        base_ptr=ptr,
        byte_len=byte_len,
        strides=_pack_four(strides),
        shape=_pack_four(shape),
        permissions=permissions,
    )
    return cap, ptr


def build_torch_capability(tensor, dtype_name, permissions, name):
    elem_bytes = _ELEM_BYTES[dtype_name]
    ptr = int(tensor.data_ptr())
    byte_len = int(tensor.numel()) * elem_bytes
    shape = tuple(int(d) for d in tensor.shape)
    strides = tuple(int(s) * elem_bytes for s in tensor.stride())
    _validate_bounds(name, ptr, byte_len, shape, strides, elem_bytes, permissions)
    cap = TensorCapability(
        base_ptr=ptr,
        byte_len=byte_len,
        strides=_pack_four(strides),
        shape=_pack_four(shape),
        permissions=permissions,
    )
    return cap, ptr


def extract_pep3118_array(obj, dtype_name, name):
    """Wrap a generic PEP 3118 buffer (memoryview/bytearray/array) as zero-copy ndarray."""
    try:
        mv = memoryview(obj)
    except TypeError as exc:
        raise TypeError(f"{name} does not implement the PEP 3118 buffer protocol") from exc
    if not mv.c_contiguous:
        raise VenomCapabilityError(f"{name}: PEP 3118 buffer must be C-contiguous")
    np_dtype = {
        "f32": np.float32,
        "f64": np.float64,
        "i8": np.int8,
        "i16": np.int16,
        "i32": np.int32,
        "i64": np.int64,
        "u8": np.uint8,
        "u16": np.uint16,
        "u32": np.uint32,
    }[dtype_name]
    arr = np.frombuffer(mv, dtype=np_dtype)
    if mv.shape is not None and len(mv.shape) > 1:
        arr = arr.reshape(mv.shape)
    return arr


def check_no_aliasing(input_caps, output_cap, output_name="output"):
    """Reject execution if mutable output memory overlaps any input buffer."""
    out_len = int(output_cap.byte_len)
    if out_len == 0:
        return
    out_start = int(output_cap.base_ptr or 0)
    out_end = out_start + out_len
    for label, inp in input_caps:
        in_len = int(inp.byte_len)
        if in_len == 0:
            continue
        in_start = int(inp.base_ptr or 0)
        in_end = in_start + in_len
        if out_start < in_end and in_start < out_end:
            raise VenomCapabilityError(
                f"Aliasing violation: {output_name} [0x{out_start:x}, 0x{out_end:x}) "
                f"overlaps {label} [0x{in_start:x}, 0x{in_end:x})"
            )


def format_inspection(spec, verification=None, binary_audit=None, active_caps=None):
    lines = [
        f"Venom Kernel Inspection: {spec.get('name', '<unknown>')}",
        f"  Output: {spec['output']['dtype']}{spec['output']['dims']} "
        f"(elem_bytes={spec['output'].get('elem_bytes', '?')}, perms=READ|WRITE)",
        "  Inputs:",
    ]
    for arg in spec.get("args", []):
        lines.append(
            f"    - {arg['name']}: {arg['dtype']}{arg['dims']} "
            f"(elem_bytes={arg.get('elem_bytes', '?')}, perms=READ)"
        )
    if spec.get("requires"):
        lines.append("  Preconditions (requires):")
        for req in spec["requires"]:
            lines.append(f"    - {req}")
    if spec.get("ensures"):
        lines.append("  Postconditions (ensures):")
        for ens in spec["ensures"]:
            lines.append(f"    - {ens}")
    if spec.get("invariants"):
        lines.append("  Loop invariants:")
        for inv in spec["invariants"]:
            lines.append(f"    - {inv}")
    if spec.get("uses_unsafe"):
        lines.append("  Unsafe blocks: present (verified under SMT bounds obligations)")
    if verification:
        status = "VERIFIED" if verification.get("verified") else "UNVERIFIED"
        lines.append(
            f"  Verification: {status} (mode={verification.get('mode')}, "
            f"solver={verification.get('solver')}, elapsed={verification.get('elapsed_ms', 0)} ms)"
        )
        for ob in verification.get("obligations", []):
            mark = "✔" if ob.get("status") == "verified" else "✘"
            lines.append(f"    {mark} [{ob.get('kind')}] {ob.get('name')}: {ob.get('detail')}")
    if binary_audit:
        lines.append(
            f"  Binary Audit: tool={binary_audit.get('disassembler')} "
            f"status={binary_audit.get('disasm_status')} "
            f"insns={binary_audit.get('kernel_instructions')} "
            f"neon={binary_audit.get('neon_instructions')} "
            f"hygiene_ok={binary_audit.get('hygiene_ok')}"
        )
        sail = binary_audit.get("sail_isla") or {}
        if sail:
            lines.append(f"    Sail/Isla: {sail.get('status')} — {sail.get('note')}")
    if active_caps:
        lines.append("  Active Capabilities:")
        for label, cap in active_caps:
            lines.append(cap.summary(label))
    return "\n".join(lines)
