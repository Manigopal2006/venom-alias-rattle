# Venom (`.vm`)

Venom is a domain-specific kernel language, formal verifier, and Apple Silicon (ARM64) compiler designed as a compile-time safety guardrail for Python ML runtimes.

When Python loads or imports a `.vm` kernel, Venom parses the kernel and its formal contracts, verifies memory bounds, integer overflow safety, float division safety, and postconditions with an SMT solver (Z3 or CVC5), compiles it to a native shared library (`.dylib`/`.so`) with Cranelift, and wraps execution in both Python-side and native ARM64 seL4-style capability checks.

---

## What Is Implemented

- **Frontend & Language (`src/frontend.rs`)**
  - Single-kernel files using `kernel` or `fn`.
  - Both shorthand (`f32[N]`) and dependent tensor syntax (`Tensor<f32, [M, K]>`).
  - Compile-time shape generics: `fn name<const M: usize, const K: usize, const N: usize>(...)` with validation for duplicate, non-`usize`, and undeclared dimensions (`E027`–`E029`), exposed as `const_params` in `--describe --json`.
  - Supported dtypes: `f32`, `f64`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`.
  - Operations: elementwise `+`, `-`, `*`, `/` (float only), unary `-`, `relu`, `matmul`, `sum`, `dot`, and `requantize(a, multiplier, shift, zero)`.
  - Contracts & constructs: `requires`, `ensures` (with `result`), inductive `invariant` inside `for i in indices(a) { ... }`, and controlled `unsafe { ... }` blocks.

- **Formal Verification (`src/verifier.rs`)**
  - Speaks SMT-LIB 2 to Z3 (default, `-memory:1024`, 2 s Fast Mode / 10 s Strict Mode per-obligation timeout) or CVC5 (`VENOM_SMT_SOLVER=cvc5`, `VENOM_SMT_TIMEOUT_MS=...`).
  - **Fixed-width bit-vectors**: exact widened bit-vector encoding for integer overflow/underflow checks and `requantize` 64-bit multiplication safety.
  - **Quantized `matmul` & reductions**: worst-case accumulator bounds from input dtype ranges and `requires` dimension bounds, plus `ensures` checks against the accumulator range (tightened to `>= 0` when wrapped in `relu`).
  - **Floating-point abstract real model**: checks `ensures` (including `relu >= 0.0` for `matmul`/reductions and `is_finite` bounds) and **always** checks non-zero divisors (`div_nonzero`) even when no `requires` clause is specified.
  - **Inductive loop invariants**: checks base case (`i = 0`) and inductive step (`i -> i + 1` under `i < len`).
  - **Diagnostics (`src/diagnostics.rs`, `venom/errors.py`)**: Rust-style caret diagnostics with exact counterexamples on the CLI, and structured `VenomVerificationError` (`.counterexample`, `.contract`, `.line`, `.to_dict()`, `.to_json()`) in Python.

- **Native ARM64 Codegen (`src/backend.rs`)**
  - Lightweight Cranelift backend (`cranelift-*` 0.116, no LLVM dependency) compiling to native `.dylib`/`.so`.
  - Explicit `cranelift_codegen::verify_function` IR verification before emitting object code.
  - 128-bit SIMD vector loops (`f32x4`/`f64x2`, lowering `relu` via `fmax`) with scalar tail for vectorizable elementwise float kernels.
  - Nested `row`/`col`/`k` loops for `matmul` (supporting both float and widening integer `i8`/`i16`/`u8`/`u16` → `i32`).
  - Zero runtime bounds-checking overhead inside the proven `venom_kernel` inner loops.

- **seL4-Inspired Capability Isolation (`src/capability.rs`, `venom/capability.py`)**
  - Shared `#[repr(C)] TensorCapability` layout (`base_ptr`, `byte_len`, `strides[4]`, `shape[4]`, `permissions`), verified with `std::mem::offset_of!` unit tests.
  - Every compiled `.dylib` exports a native **`venom_kernel_guarded`** trampoline alongside `venom_kernel`.
  - Validates permissions (`1`), checked byte bounds / overflow (`2`), non-null & element alignment (`3`), and output/input non-aliasing (`4`) **once at entry in native ARM64 code** before calling `venom_kernel`.
  - Python mirrors these checks before invoking `venom_kernel_guarded` via `ctypes.byref(...)`.

- **Python Integration (`venom/__init__.py`, `venom/autograd.py`)**
  - Zero-copy execution for C-contiguous NumPy arrays, CPU PyTorch tensors (including autograd for floating-point kernels when `requires_grad=True`), and PEP 3118 buffers (`memoryview`/`bytearray`/`array.array`).
  - `sys.meta_path` import hook via `venom.install()`.
  - SHA-256 content-addressed cache in `.venom-cache/` storing compiled libraries and `.proof.json` reports (keyed on source, compiler binary, platform, mode, and solver).
  - Inspector mode via `venom.load("path.vm", inspect=True)` and `kernel.inspect()`.
  - Strict Mode (`--strict` / `strict=True`) via `src/strict.rs`: audits emitted ARM64 disassembly via `otool`/`objdump` for hygiene (unexpected `svc`/`blr`/`hvc`) and NEON usage, and checks for `isla-footprint`/`isla-axiomatic` on `PATH`.

- **Editor & LSP Support (`venom/lsp.py`, `editors/vscode/`)**
  - Stdio LSP server (`python3 -m venom.lsp`) backed by `venomc --verify --json`.
  - Publishes diagnostics with counterexamples on error, hover help, keyword completions, and **inline verification checkmarks via `textDocument/codeLens`** (`✔ Verified (<solver>, <count> obligations, <ms> ms)` / `✘ Verification failed`).
  - Local VS Code extension under `editors/vscode/`.

---

## Setup & Verification (Apple Silicon)

Requirements: Rust (stable), Python 3.10+, Apple Command Line Tools, and Z3 (`brew install z3`).

```zsh
source .venv/bin/activate
python3 -m pip install -e .
cargo build --offline          # or: cargo build --locked
cargo test --offline           # 3/3 Rust unit tests (capability layout, bounds, aliasing)
python3 -m unittest tests/test_venom.py -v   # 16/16 Python tests
```

Run the sample scripts:

```zsh
PYTHONPATH=.:examples python3 examples/demo.py
PYTHONPATH=. python3 examples/tensors.py
```

Environment variables:
- `VENOMC`: override path to the `venomc` binary (defaults to `target/release/venomc`, `target/debug/venomc`, then `PATH`).
- `VENOM_SMT_SOLVER`: set to `cvc5` or `z3`.
- `VENOM_SMT_TIMEOUT_MS`: override per-obligation SMT timeout.

---

## CLI Usage

```zsh
venomc INPUT.vm OUTPUT.dylib                 # Verify (Fast Mode) + compile
venomc --strict INPUT.vm OUTPUT.dylib        # Verify (Strict Mode) + compile + ARM64 audit
venomc --verify --json INPUT.vm              # Verify only, structured JSON output
venomc --describe --json INPUT.vm            # Inspect parsed signature, const_params & contracts
venomc --unchecked INPUT.vm OUTPUT.dylib     # Explicit opt-out skipping SMT verification
```

---

## Language Examples

```text
fn matmul_relu<const M: usize, const K: usize, const N: usize>(
    a: Tensor<f32, [M, K]>,
    b: Tensor<f32, [K, N]>
) -> Tensor<f32, [M, N]>
    ensures result >= 0.0
= relu(matmul(a, b))
```

```text
kernel safe_add(a: i32[N], b: i32[N]) -> i32[N]
    requires a >= -1000000 && a <= 1000000
    requires b >= -1000000 && b <= 1000000
    ensures result >= -2000000 && result <= 2000000
= a + b
```

```text
kernel unsafe_scale(a: i32[N]) -> i32[N]
    requires a >= -10000 && a <= 10000
    ensures result >= -20000 && result <= 20000
{
    for i in indices(a) {
        invariant i >= 0 && i <= N
        out[i] = unsafe { a[i] * 2 }
    }
}
```

### Included Example Kernels

| File | Behavior |
| --- | --- |
| `examples/vector_add.vm` | Elementwise `f32` addition (128-bit NEON SIMD loop + scalar tail) |
| `examples/indexed_add.vm` | Indexed `for i in indices(a)` loop addition |
| `examples/matmul_relu.vm` | Fused `f32` `relu(matmul(a, b))` |
| `examples/quantized_matmul.vm` | `i8 × i8 -> i32` matmul proven overflow-free under `requires K <= 65536` |
| `examples/requantize.vm` | `i32 -> i8` requantization with verified 64-bit multiply and clamp |
| `examples/safe_add_verified.vm` | `i32` addition proven overflow-free with `requires`/`ensures` |
| `examples/unsafe_scale.vm` | Controlled `unsafe { ... }` block with inductive loop invariant |
| `examples/buggy_overflow.vm` | Intentionally rejected by Z3 with exact `i8` overflow counterexample |
| `examples/dot.vm` | Unbounded `i8` dot product rejected by Z3 (`N = 131072`) until `requires N <= ...` is added |

---

## Python API

```python
import numpy as np
import venom

# Option 1: import hook
venom.install()
import vector_add

a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
print(vector_add.vector_add(a, b))

# Option 2: explicit load + inspection
k = venom.load("examples/safe_add_verified.vm", inspect=True)
out = k(np.array([1, 2], dtype=np.int32), np.array([3, 4], dtype=np.int32))
print(k.inspect())  # includes active TensorCapability descriptors after call
```

On verification failure, Python raises `VenomVerificationError` containing `.code`, `.line`, `.column`, `.contract`, `.counterexample`, `.hint`, and `.to_json()`. Capability violations raise `VenomCapabilityError`.

---

## Repository Layout

```text
src/
  main.rs         CLI entry point, compilation & linking driver
  frontend.rs     Lexer, parser, AST, const generics & contract validation
  verifier.rs     SMT-LIB 2 verifier (Z3/CVC5), bit-vectors, invariants & float reals
  backend.rs      Cranelift ARM64 codegen + native venom_kernel_guarded trampoline
  capability.rs   #[repr(C)] TensorCapability & layout/aliasing unit tests
  diagnostics.rs  Human- and JSON-formatted caret diagnostics
  strict.rs       ARM64 disassembly hygiene audit & Isla binary detection
venom/
  __init__.py     Import hook, SHA-256 cache, guarded ctypes invocation
  capability.py   ctypes TensorCapability mirror, PEP 3118 extraction & inspector
  autograd.py     PyTorch autograd.Function bridge for float kernels
  errors.py       VenomVerificationError & VenomCapabilityError
  lsp.py          Stdio LSP server (diagnostics, hover, completion, CodeLens ✔/✘)
editors/vscode/   VS Code language extension for .vm files
examples/         Sample .vm kernels and Python demos
tests/            Python verification, capability & execution test suite (16 tests)
```

---

## Current Limits / Not Yet Implemented

- **Data types & ops**: no `f16` or `u64` codegen; no `conv2d`, image resizing, or HWC→CHW CV preprocessing kernels/benchmarks yet.
- **Memory layout**: inputs must be C-contiguous (non-contiguous/strided views are rejected at execution time).
- **Loops & `unsafe`**: only single `for i in indices(a)` elementwise loops are supported; arbitrary nested loops, broadcasting, and raw pointer offset expressions are not implemented yet.
- **OpenCV**: OpenCV `Mat` works only via NumPy array compatibility (`cv2` is not installed or separately tested here).
- **Toolchain substitutions**: lexer/parser and diagnostics are hand-written (no `logos`/`chumsky`/`ariadne`), Z3/CVC5 runs as a subprocess, and Python uses `ctypes` + `subprocess` instead of an in-process PyO3/`rust-numpy` extension.
- **Strict Mode / Sail ARM**: `src/strict.rs` audits emitted disassembly via `otool`/`objdump` and detects `isla-footprint`/`isla-axiomatic` on `PATH`, but full Sail ARM NZCV symbolic execution is not wired up.
- **Editor support**: VS Code extension is included; no Zed extension yet.
- **Float verification**: uses abstract real arithmetic (avoiding slow IEEE-754 bit-blasting); `is_nan` is treated as `false` within that model after divisor safety checks.
- **macOS linker note**: `cc -dynamiclib` may emit `ld: warning: no platform load command found` on Cranelift-emitted object files (harmless warning).
