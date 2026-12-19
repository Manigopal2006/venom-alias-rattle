# Venom

Venom compiles numerical kernels in `.vm` files into native shared libraries using a
Rust frontend, an SMT-LIB 2 formal verifier (Z3 or CVC5), and a lightweight Cranelift
backend targeting Apple Silicon (ARM64). Python loads the compiled libraries with
zero-copy memory capabilities for NumPy, OpenCV `Mat`, CPU PyTorch tensors, and
PEP 3118 buffers.

## Setup on Apple Silicon

Install Rust, Python, Apple Command Line Tools, and Z3 (`brew install z3`), then run:

```zsh
source .venv/bin/activate
python3 -m pip install -e .
cargo build --locked
python3 examples/demo.py
python3 examples/tensors.py
python3 -m unittest tests/test_venom.py
```

By default, compilation runs formal verification in Fast Mode (`-memory:1024`,
2 s per-obligation timeout) before code generation. Use `VENOM_SMT_SOLVER=cvc5`
to switch solvers or `VENOM_SMT_TIMEOUT_MS` to adjust the timeout. Pass
`--unchecked` (or `verify=False` in Python) only when explicitly bypassing proofs.

The first load compiles the kernel and caches the library plus its proof report in
`.venom-cache` beside the source. Set `VENOMC` to override the compiler executable.

## CLI

```zsh
venomc INPUT.vm OUTPUT.dylib                  # Verify (Fast Mode) + compile
venomc --strict INPUT.vm OUTPUT.dylib         # Verify (Strict Mode) + compile + ARM64 audit
venomc --verify --json INPUT.vm               # Verify only, structured JSON output
venomc --describe --json INPUT.vm             # Inspect parsed signature, contracts & flags
venomc --unchecked INPUT.vm OUTPUT.dylib      # Explicit opt-out skipping SMT proofs
```

## Language

Each file declares one kernel (`kernel` or `fn`) and accepts either `f32[N]` or
`Tensor<f32, [N]>` shape syntax. Supported types are `f32`, `f64`, `i8`, `i16`,
`i32`, `i64`, `u8`, `u16`, and `u32`.

### Contracts & Formal Verification

Add `requires` (preconditions), `ensures` (postconditions using `result`),
`invariant` (inductive loop invariants), and controlled `unsafe { ... }` blocks:

```text
kernel safe_add(a: i32[N], b: i32[N]) -> i32[N]
    requires a >= -1000000 && a <= 1000000
    requires b >= -1000000 && b <= 1000000
    ensures result >= -2000000 && result <= 2000000
= a + b
```

```text
kernel quantized_matmul(a: i8[M,K], b: i8[K,N]) -> i32[M,N]
    requires K <= 65536
= matmul(a, b)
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

- **Integer arithmetic**: verified with exact fixed-width SMT-LIB 2 bit-vectors (`(_ BitVec w)` widened to detect any signed/unsigned overflow or underflow).
- **Reductions & quantized `matmul`**: verifies worst-case accumulator bounds from input dtype ranges and `requires` bounds on `K` or `N`.
- **`requantize(a, multiplier, shift, zero)`**: verifies 64-bit multiplication safety and clamped `i8`/`u8` postconditions.
- **Floating point (`f32`/`f64`)**: uses abstract real arithmetic bounds and non-zero divisor checks (avoiding slow IEEE-754 bit-blasting).
- **Loop invariants**: verified inductively (base case `i = 0`, step `i -> i + 1`).
- **Diagnostics**: failing proofs exit non-zero and render Rust-style caret diagnostics plus counterexamples; Python raises `VenomVerificationError` with `.counterexample` and `.to_json()`.

See `examples/buggy_overflow.vm` for a kernel rejected by Z3 with an exact counterexample.

## Python Integration & Capability Guard

```python
import venom

venom.install()
import vector_add

result = vector_add.vector_add(a, b)
```

Use `venom.load("path/to/kernel.vm", inspect=True)` to print active `TensorCapability`
descriptors (`base_ptr`, `byte_len`, `strides`, `shape`, `permissions`) and verified
proof obligations. Pass `strict=True` to enable Strict Mode binary auditing.

Before calling compiled ARM64 code, `venom/capability.py` (mirroring `src/capability.rs`)
validates non-null pointers, element alignment, shape/stride byte ranges, read/write
permissions, and non-aliasing (mutable output cannot overlap read-only inputs).

## Codegen & SIMD

- Eligible floating-point elementwise expressions—including `relu` (lowered via `fmax`)—use 128-bit SIMD vector loops (`f32x4`/`f64x2`) with a scalar tail.
- Matrix multiplication uses nested `row`/`col`/`k` loops without per-element division/modulo.
- Verified `unsafe { ... }` blocks compile with zero runtime bounds-checking overhead.

## Editor Support

Run the LSP server over stdio with `python3 -m venom.lsp`. It invokes
`venomc --verify --json` to publish exact line/column diagnostics and counterexamples,
and provides completions/hover help for contract and kernel keywords.

## Known Limits

- No `f16` code generation or general arbitrary nested loops/broadcasting yet.
- Python uses `ctypes` + `subprocess` rather than an in-process PyO3/`rust-numpy` extension.
- Strict Mode disassembles and audits emitted ARM64 instructions via `otool`/`objdump` and detects `isla-footprint`/`isla-axiomatic` if installed, but full Sail ARM NZCV symbolic execution requires an external Sail ARM IR model and Isla installation.
