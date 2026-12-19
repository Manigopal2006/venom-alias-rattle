# Venom

Venom compiles numerical kernels in `.vm` files into native shared libraries.
The frontend and Cranelift backend are written in Rust. Python loads the
libraries and passes contiguous NumPy or CPU PyTorch storage to them.

## Setup on Apple Silicon

Install Rust, Python and Apple Command Line Tools, then run from the repository:

```zsh
source .venv/bin/activate
python3 -m pip install -e .
cargo build --locked
python3 examples/demo.py
python3 examples/tensors.py
```

The first load compiles the kernel and caches the library in `.venom-cache`
beside the source. Set `VENOMC` to the compiler executable if it is outside
the repository. The system `cc` links Cranelift's native object file.

## Language

Each file declares one kernel. Elementwise expressions support input names,
decimal constants, parentheses, unary minus, arithmetic and `relu`.

```text
kernel scaled_sum(a: f32[N], b: f32[N]) -> f32[N] = (a + b) * 0.5
```

An indexed loop can express the same operation:

```text
kernel add(a: f32[N], b: f32[N]) -> f32[N] {
    for i in indices(a) {
        out[i] = a[i] + b[i]
    }
}
```

Use `matmul`, `sum` or `dot` for loops that accumulate values. These can be
wrapped in `relu` to fuse the activation.

```text
kernel layer(a: f32[M,K], b: f32[K,N]) -> f32[M,N] = relu(matmul(a, b))
kernel dot_product(a: i8[N], b: i8[N]) -> i32[] = dot(a, b)
```

The examples above are separate files. Supported types are `f32`, `f64`,
`i8`, `i16`, `i32`, `i64`, `u8`, `u16` and `u32`. Narrow integer
matrix products and reductions can accumulate into `i32`. Integer arithmetic
wraps at the result width. Integer division is unsupported.

Use `requantize` to convert an i32 accumulator to a clamped i8 or u8 result.
The scale is an integer multiplier divided by two raised to the shift.
The signed right shift rounds toward negative infinity.

~~~text
kernel quantize(a: i32[N]) -> i8[N] = requantize(a, 3, 8, 0)
~~~

Named dimensions must match across arguments and the result. An empty shape
`[]` leaves an input shape unspecified. Reduction outputs are scalars.
Inputs must be contiguous and share a NumPy or PyTorch backend. PyTorch
supports CPU tensors. Floating point kernels support autograd through a
PyTorch reconstruction of the expression during backpropagation.

```python
import venom

venom.install()
import vector_add

result = vector_add.vector_add(a, b)
```

Alternatively, use `venom.load("path/to/kernel.vm")` to get a callable.
Eligible floating point expressions use 128 bit vector operations with a
scalar tail. Other kernels use scalar loops.

## Editor support

The language server runs over standard I/O with `python3 -m venom.lsp`.
It provides compiler diagnostics, completions and keyword hover help.

For VS Code, open `editors/vscode` in an extension development window after
running `npm install` in that directory. The extension looks for the
workspace's `.venv` and built compiler. Configure `venom.pythonPath` and
`venom.compilerPath` to override those paths.

Other editors can launch the same language server for `.vm` files.

## Limits

The language supports elementwise indexed loops and built in reductions and
matrix multiplication. It has no general nested loop syntax, broadcasting
or GPU execution. Matrix multiplication uses
straightforward scalar accumulation.

Formal proofs, Sail ARM, Isla and seL4 style capability isolation are not
implemented. The compiler does not establish the PRD's formal guarantees.
