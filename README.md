# Venom

Venom compiles elementwise numerical expressions in `.vm` files into native
shared libraries and loads them from Python.

## Setup on Apple Silicon

With Rust, Apple Command Line Tools and Python installed, run from the repository:

```zsh
source .venv/bin/activate
python3 -m pip install -e .
cargo build
python3 examples/demo.py
```

The demo imports `examples/vector_add.vm` and prints `[5. 7. 9.]`.
The first import compiles the kernel into a `.venom-cache` directory beside
the source. Later imports reuse the cached library. Set `VENOMC` to the
absolute path of the compiler executable if it is installed elsewhere.

## Language

One file contains one elementwise kernel:

```text
kernel scaled_sum(a: f32[], b: f32[]) -> f32[] = (a + b) * 0.5
```

The available element types are `f32` and `f64`. Expressions support input
names, decimal constants, parentheses, unary minus and `+`, `-`, `*`, `/`.
Inputs must have matching shapes and types and be contiguous. The loader
accepts NumPy arrays and CPU PyTorch tensors without gradient tracking.
The result is a newly allocated array or tensor.

Use `venom.load("path/to/kernel.vm")` to obtain a callable, or call
`venom.install()` before importing a module with a matching `.vm` file.

## Implementation and limits

The Rust frontend emits C, which the system `cc` compiles into a native
library. On an ARM64 Mac this uses the system ARM64 compiler. The Python
bridge uses ctypes and passes contiguous input storage directly.

This is the numerical compiler foundation. Cranelift code generation,
explicit tensor shape generics, general loops, formal verification,
capability isolation, automatic differentiation and editor support are
not implemented.
