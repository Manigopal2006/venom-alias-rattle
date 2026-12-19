"""Verification, capability isolation, and execution tests for Venom."""

import array
import ctypes
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

import venom
from venom.capability import (
    CAP_READ,
    CAP_WRITE,
    TensorCapability,
    build_numpy_capability,
    check_no_aliasing,
)
from venom.errors import VenomCapabilityError, VenomVerificationError

ROOT = Path(__file__).resolve().parent.parent
HAS_SOLVER = shutil.which("z3") is not None or shutil.which("cvc5") is not None


class CapabilityTests(unittest.TestCase):
    def test_struct_layout_and_aliasing(self):
        a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        b = np.empty_like(a)
        cap_a, _ = build_numpy_capability(a, "f32", CAP_READ, "a")
        cap_b, _ = build_numpy_capability(b, "f32", CAP_READ | CAP_WRITE, "out")
        self.assertEqual(cap_a.byte_len, 16)
        self.assertTrue(cap_a.can_read())
        self.assertFalse(cap_a.can_write())
        check_no_aliasing([("a", cap_a)], cap_b)
        with self.assertRaises(VenomCapabilityError):
            check_no_aliasing([("a", cap_a)], cap_a)

    def test_misaligned_pointer_rejected(self):
        raw = np.zeros(12, dtype=np.uint8)
        view = np.frombuffer(raw[1:9], dtype=np.float32)
        with self.assertRaises(VenomCapabilityError):
            build_numpy_capability(view, "f32", CAP_READ, "misaligned")

    def test_pep3118_buffer_support(self):
        fn = venom.load(ROOT / "examples" / "vector_add.vm", verify=False)
        a = array.array("f", [1.0, 2.0, 3.0])
        b = array.array("f", [4.0, 5.0, 6.0])
        out = fn(a, b)
        np.testing.assert_allclose(out, np.array([5.0, 7.0, 9.0], dtype=np.float32))


class ExecutionTests(unittest.TestCase):
    def test_vector_add_and_matmul_relu(self):
        add = venom.load(ROOT / "examples" / "vector_add.vm", verify=False)
        a = np.array([1.0, -2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        b = np.array([4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)
        np.testing.assert_allclose(add(a, b), a + b)

        mm = venom.load(ROOT / "examples" / "matmul_relu.vm", verify=False)
        x = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
        y = np.array([[5.0, 6.0], [7.0, -8.0]], dtype=np.float32)
        expected = np.maximum(x @ y, 0.0)
        np.testing.assert_allclose(mm(x, y), expected)


@unittest.skipUnless(HAS_SOLVER, "Requires z3 or cvc5 on PATH")
class FormalVerificationTests(unittest.TestCase):
    def test_overflow_rejected_with_counterexample(self):
        with self.assertRaises(VenomVerificationError) as ctx:
            venom.load(ROOT / "examples" / "buggy_overflow.vm")
        err = ctx.exception
        self.assertTrue(err.counterexample)
        parsed = json.loads(err.to_json())
        self.assertFalse(parsed["ok"])
        self.assertIsNotNone(parsed["diagnostic"]["counterexample"])

    def test_verified_safe_add(self):
        fn = venom.load(ROOT / "examples" / "safe_add_verified.vm")
        a = np.array([10, -20, 30], dtype=np.int32)
        b = np.array([40, 50, -60], dtype=np.int32)
        np.testing.assert_array_equal(fn(a, b), a + b)
        self.assertTrue(fn.verification["verified"])
        self.assertIn("VERIFIED", fn.inspect())

    def test_verified_quantized_matmul(self):
        fn = venom.load(ROOT / "examples" / "quantized_matmul.vm")
        q = np.array([[1, -2], [3, 4]], dtype=np.int8)
        np.testing.assert_array_equal(fn(q, q), q.astype(np.int32) @ q.astype(np.int32))
        self.assertTrue(fn.verification["verified"])

    def test_unbounded_quantized_matmul_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "unbounded_qmm.vm"
            bad.write_text(
                "kernel bad_qmm(a: i8[M,K], b: i8[K,N]) -> i32[M,N] = matmul(a, b)\n",
                encoding="utf-8",
            )
            with self.assertRaises(VenomVerificationError) as ctx:
                venom.load(bad)
            self.assertIn("K", ctx.exception.counterexample or {})

    def test_verified_unsafe_scale_with_invariant(self):
        fn = venom.load(ROOT / "examples" / "unsafe_scale.vm")
        a = np.array([-5, 0, 12], dtype=np.int32)
        np.testing.assert_array_equal(fn(a), a * 2)
        self.assertTrue(fn.verification["verified"])

    def test_requantize_verified(self):
        fn = venom.load(ROOT / "examples" / "requantize.vm")
        a = np.array([-100000, 0, 256, 100000], dtype=np.int32)
        out = fn(a)
        self.assertEqual(out.dtype, np.int8)
        self.assertEqual(int(out[0]), -128)
        self.assertEqual(int(out[2]), 3)
        self.assertEqual(int(out[3]), 127)

    def test_float_div_by_zero_rejected_without_requires(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_div.vm"
            bad.write_text("kernel bad_div(a: f32[N], b: f32[N]) -> f32[N] = a / b\n", encoding="utf-8")
            with self.assertRaises(VenomVerificationError):
                venom.load(bad)

    def test_float_div_verified_with_requires(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "safe_div.vm"
            good.write_text(
                "kernel safe_div(a: f32[N], b: f32[N]) -> f32[N]\n"
                "    requires b >= 1.0\n"
                "= a / b\n",
                encoding="utf-8",
            )
            fn = venom.load(good)
            a = np.array([2.0, 9.0, 12.0], dtype=np.float32)
            b = np.array([1.0, 3.0, 4.0], dtype=np.float32)
            np.testing.assert_allclose(fn(a, b), a / b)
            self.assertTrue(fn.verification["verified"])

    def test_const_generics_syntax_and_matmul_ensures(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "generic_mm.vm"
            src.write_text(
                "fn generic_mm<const M: usize, const K: usize, const N: usize>"
                "(a: Tensor<f32, [M, K]>, b: Tensor<f32, [K, N]>) -> Tensor<f32, [M, N]>\n"
                "    ensures result >= 0.0\n"
                "= relu(matmul(a, b))\n",
                encoding="utf-8",
            )
            fn = venom.load(src)
            x = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
            y = np.array([[5.0, 6.0], [7.0, -8.0]], dtype=np.float32)
            np.testing.assert_allclose(fn(x, y), np.maximum(x @ y, 0.0))
            self.assertEqual(fn.spec["const_params"], ["M", "K", "N"])

            bad_ens = Path(tmp) / "bad_mm_ens.vm"
            bad_ens.write_text(
                "fn bad_mm<const M: usize, const K: usize, const N: usize>"
                "(a: Tensor<f32, [M, K]>, b: Tensor<f32, [K, N]>) -> Tensor<f32, [M, N]>\n"
                "    ensures result >= 0.0\n"
                "= matmul(a, b)\n",
                encoding="utf-8",
            )
            with self.assertRaises(VenomVerificationError):
                venom.load(bad_ens)

            undeclared = Path(tmp) / "undeclared_dim.vm"
            undeclared.write_text(
                "fn bad_dim<const M: usize>(a: Tensor<f32, [M, K]>) -> Tensor<f32, [M, K]> = a\n",
                encoding="utf-8",
            )
            with self.assertRaises(VenomVerificationError):
                venom.load(undeclared)

    def test_native_capability_guard_enforced(self):
        fn = venom.load(ROOT / "examples" / "vector_add.vm")
        guarded = fn._library.venom_kernel_guarded
        guarded.argtypes = [ctypes.POINTER(TensorCapability)] * 3 + [ctypes.c_size_t] * 3
        guarded.restype = ctypes.c_int32

        a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        b = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
        out = np.empty_like(a)
        cap_a, _ = build_numpy_capability(a, "f32", CAP_READ, "a")
        cap_b, _ = build_numpy_capability(b, "f32", CAP_READ, "b")
        cap_o, _ = build_numpy_capability(out, "f32", CAP_READ | CAP_WRITE, "out")

        # Valid call succeeds.
        self.assertEqual(guarded(ctypes.byref(cap_a), ctypes.byref(cap_b), ctypes.byref(cap_o), 4, 0, 0), 0)
        np.testing.assert_allclose(out, a + b)

        # Missing WRITE permission rejected (code 1).
        ro_out = TensorCapability(cap_o.base_ptr, cap_o.byte_len, cap_o.strides, cap_o.shape, CAP_READ)
        self.assertEqual(guarded(ctypes.byref(cap_a), ctypes.byref(cap_b), ctypes.byref(ro_out), 4, 0, 0), 1)

        # Undersized byte_len rejected (code 2).
        short_out = TensorCapability(cap_o.base_ptr, 8, cap_o.strides, cap_o.shape, CAP_READ | CAP_WRITE)
        self.assertEqual(guarded(ctypes.byref(cap_a), ctypes.byref(cap_b), ctypes.byref(short_out), 4, 0, 0), 2)

        # Misaligned pointer rejected (code 3).
        misaligned = TensorCapability((cap_o.base_ptr or 0) + 1, cap_o.byte_len, cap_o.strides, cap_o.shape, CAP_READ | CAP_WRITE)
        self.assertEqual(guarded(ctypes.byref(cap_a), ctypes.byref(cap_b), ctypes.byref(misaligned), 4, 0, 0), 3)

        # Aliased output overlapping input rejected (code 4).
        alias_out = TensorCapability(cap_a.base_ptr, cap_a.byte_len, cap_a.strides, cap_a.shape, CAP_READ | CAP_WRITE)
        self.assertEqual(guarded(ctypes.byref(cap_a), ctypes.byref(cap_b), ctypes.byref(alias_out), 4, 0, 0), 4)

    def test_lsp_codelens_checkmarks(self):
        from venom import lsp

        ok_src = (ROOT / "examples" / "safe_add_verified.vm").read_text(encoding="utf-8")
        diags, ver = lsp._verify_source(ok_src)
        self.assertEqual(diags, [])
        lsp._documents["file:///ok.vm"] = ok_src
        lsp._verifications["file:///ok.vm"] = ver
        lenses = lsp.code_lenses("file:///ok.vm")
        self.assertTrue(lenses[0]["command"]["title"].startswith("✔ Verified"))

        bad_src = (ROOT / "examples" / "buggy_overflow.vm").read_text(encoding="utf-8")
        diags, ver = lsp._verify_source(bad_src)
        self.assertTrue(diags)
        lsp._documents["file:///bad.vm"] = bad_src
        lsp._verifications["file:///bad.vm"] = ver
        lenses = lsp.code_lenses("file:///bad.vm")
        self.assertTrue(lenses[0]["command"]["title"].startswith("✘"))

    def test_torch_zero_copy_matmul_relu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        fn = venom.load(ROOT / "examples" / "matmul_relu.vm")
        x = torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=torch.float32, requires_grad=True)
        y = torch.tensor([[5.0, 6.0], [7.0, -8.0]], dtype=torch.float32, requires_grad=True)
        out = fn(x, y)
        expected = torch.relu(x @ y)
        torch.testing.assert_close(out, expected)
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(y.grad)


if __name__ == "__main__":
    unittest.main()
