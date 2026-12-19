use crate::frontend::{DType, Expr, Kernel};
use cranelift_codegen::ir::{types, AbiParam, InstBuilder, MemFlags, Type, Value};
use cranelift_codegen::ir::immediates::{Ieee32, Ieee64};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{default_libcall_names, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};

fn ty(t: DType) -> Type {
    match t {
        DType::F32 => types::F32, DType::F64 => types::F64,
        DType::I8 | DType::U8 => types::I8,
        DType::I16 | DType::U16 => types::I16,
        DType::I32 | DType::U32 => types::I32, DType::I64 => types::I64,
    }
}
fn bytes(t: DType) -> i64 { i64::from(ty(t).bytes()) }

fn address(b: &mut FunctionBuilder, base: Value, index: Value, size: i64) -> Value {
    let offset = b.ins().imul_imm(index, size);
    b.ins().iadd(base, offset)
}
fn load(b: &mut FunctionBuilder, base: Value, index: Value, dtype: DType, vector: bool) -> Value {
    let addr = address(b, base, index, bytes(dtype));
    let t = if vector {
        if dtype == DType::F32 { types::F32X4 } else { types::F64X2 }
    } else { ty(dtype) };
    b.ins().load(t, MemFlags::new(), addr, 0)
}
fn store(b: &mut FunctionBuilder, base: Value, index: Value, dtype: DType, value: Value) {
    let addr = address(b, base, index, bytes(dtype));
    b.ins().store(MemFlags::new(), value, addr, 0);
}
fn number(b: &mut FunctionBuilder, n: f64, dtype: DType, vector: bool) -> Value {
    let scalar = match dtype {
        DType::F32 => b.ins().f32const(Ieee32::with_float(n as f32)),
        DType::F64 => b.ins().f64const(Ieee64::with_float(n)),
        _ => b.ins().iconst(ty(dtype), n as i64),
    };
    if vector {
        let t = if dtype == DType::F32 { types::F32X4 } else { types::F64X2 };
        b.ins().splat(t, scalar)
    } else { scalar }
}
fn relu(b: &mut FunctionBuilder, x: Value, dtype: DType, vector: bool) -> Value {
    let zero = number(b, 0.0, dtype, vector);
    if vector && dtype.float() {
        return b.ins().fmax(x, zero);
    }
    let negative = if dtype.float() {
        b.ins().fcmp(FloatCC::LessThan, x, zero)
    } else if dtype.signed() {
        b.ins().icmp(IntCC::SignedLessThan, x, zero)
    } else {
        return x;
    };
    b.ins().select(negative, zero, x)
}
fn expr(b: &mut FunctionBuilder, e: &Expr, args: &[Value], i: Value, dtype: DType, vector: bool) -> Value {
    match e {
        Expr::Unsafe(inner, _) => expr(b, inner, args, i, dtype, vector),
        Expr::Arg(a) => load(b, args[*a], i, dtype, vector),
        Expr::Number(n) => number(b, *n, dtype, vector),
        Expr::Neg(x) => {
            let v = expr(b, x, args, i, dtype, vector);
            if dtype.float() { b.ins().fneg(v) } else { b.ins().ineg(v) }
        }
        Expr::Relu(x) => {
            let v = expr(b, x, args, i, dtype, vector);
            relu(b, v, dtype, vector)
        }
        Expr::Binary(op, a, c) => {
            let x = expr(b, a, args, i, dtype, vector);
            let y = expr(b, c, args, i, dtype, vector);
            if dtype.float() {
                match op {
                    '+' => b.ins().fadd(x, y), '-' => b.ins().fsub(x, y),
                    '*' => b.ins().fmul(x, y), '/' => b.ins().fdiv(x, y), _ => unreachable!(),
                }
            } else {
                match op {
                    '+' => b.ins().iadd(x, y), '-' => b.ins().isub(x, y),
                    '*' => b.ins().imul(x, y),
                    '/' if dtype.signed() => b.ins().sdiv(x, y),
                    '/' => b.ins().udiv(x, y), _ => unreachable!(),
                }
            }
        }
        Expr::Matmul(..) | Expr::Sum(..) | Expr::Dot(..) | Expr::Requantize(..) => unreachable!(),
    }
}

fn requantize(b: &mut FunctionBuilder, base: Value, i: Value, multiplier: i64,
              shift: i64, zero: i64, output: DType) -> Value {
    let x = load(b, base, i, DType::I32, false);
    let x = b.ins().sextend(types::I64, x);
    let x = b.ins().imul_imm(x, multiplier);
    let x = b.ins().sshr_imm(x, shift);
    let x = b.ins().iadd_imm(x, zero);
    let (lo, hi) = if output == DType::I8 { (-128, 127) } else { (0, 255) };
    let low = b.ins().iconst(types::I64, lo);
    let high = b.ins().iconst(types::I64, hi);
    let below = b.ins().icmp(IntCC::SignedLessThan, x, low);
    let x = b.ins().select(below, low, x);
    let above = b.ins().icmp(IntCC::SignedGreaterThan, x, high);
    let x = b.ins().select(above, high, x);
    b.ins().ireduce(ty(output), x)
}

fn widen(b: &mut FunctionBuilder, v: Value, input: DType, output: DType) -> Value {
    if input == output { v }
    else if input.signed() { b.ins().sextend(ty(output), v) }
    else { b.ins().uextend(ty(output), v) }
}

fn reduce(b: &mut FunctionBuilder, args: &[Value], out: Value, n: Value, a: usize,
          other: Option<usize>, input: DType, output: DType, activation: bool, ptr: Type) {
    let head = b.create_block();
    let body = b.create_block();
    let done = b.create_block();
    b.append_block_param(head, ptr);
    b.append_block_param(head, ty(output));
    let zero = b.ins().iconst(ptr, 0);
    let acc = number(b, 0.0, output, false);
    b.ins().jump(head, &[zero, acc]);
    b.switch_to_block(head);
    let i = b.block_params(head)[0];
    let acc = b.block_params(head)[1];
    let more = b.ins().icmp(IntCC::UnsignedLessThan, i, n);
    b.ins().brif(more, body, &[], done, &[]);
    b.switch_to_block(body);
    let v = load(b, args[a], i, input, false);
    let mut v = widen(b, v, input, output);
    if let Some(c) = other {
        let w = load(b, args[c], i, input, false);
        let w = widen(b, w, input, output);
        v = if output.float() { b.ins().fmul(v, w) } else { b.ins().imul(v, w) };
    }
    let next_acc = if output.float() { b.ins().fadd(acc, v) } else { b.ins().iadd(acc, v) };
    let next = b.ins().iadd_imm(i, 1);
    b.ins().jump(head, &[next, next_acc]);
    b.switch_to_block(done);
    let acc = if activation { relu(b, acc, output, false) } else { acc };
    store(b, out, zero, output, acc);
}
fn vectorizable(e: &Expr) -> bool {
    match e {
        Expr::Arg(_) | Expr::Number(_) => true,
        Expr::Neg(x) | Expr::Relu(x) | Expr::Unsafe(x, _) => vectorizable(x),
        Expr::Binary(_, a, b) => vectorizable(a) && vectorizable(b),
        _ => false,
    }
}

fn matmul(b: &mut FunctionBuilder, args: &[Value], out: Value, n: Value, m: Value, k: Value,
          a: usize, c: usize, input: DType, output: DType, activation: bool, ptr: Type) {
    let row_head = b.create_block();
    let row_body = b.create_block();
    let col_head = b.create_block();
    let col_body = b.create_block();
    let inner = b.create_block();
    let step = b.create_block();
    let finish = b.create_block();
    let row_next = b.create_block();
    let done = b.create_block();
    b.append_block_param(row_head, ptr);
    b.append_block_param(col_head, ptr);
    b.append_block_param(inner, ptr);
    b.append_block_param(inner, ty(output));

    let zero = b.ins().iconst(ptr, 0);
    b.ins().jump(row_head, &[zero]);

    b.switch_to_block(row_head);
    let row = b.block_params(row_head)[0];
    let more_rows = b.ins().icmp(IntCC::UnsignedLessThan, row, m);
    b.ins().brif(more_rows, row_body, &[], done, &[]);

    b.switch_to_block(row_body);
    let row_a = b.ins().imul(row, k);
    let row_out = b.ins().imul(row, n);
    b.ins().jump(col_head, &[zero]);

    b.switch_to_block(col_head);
    let col = b.block_params(col_head)[0];
    let more_cols = b.ins().icmp(IntCC::UnsignedLessThan, col, n);
    b.ins().brif(more_cols, col_body, &[], row_next, &[]);

    b.switch_to_block(col_body);
    let acc = number(b, 0.0, output, false);
    b.ins().jump(inner, &[zero, acc]);

    b.switch_to_block(inner);
    let j = b.block_params(inner)[0];
    let sum = b.block_params(inner)[1];
    let more_k = b.ins().icmp(IntCC::UnsignedLessThan, j, k);
    b.ins().brif(more_k, step, &[], finish, &[]);

    b.switch_to_block(step);
    let ai = b.ins().iadd(row_a, j);
    let ci = b.ins().imul(j, n);
    let ci = b.ins().iadd(ci, col);
    let x = load(b, args[a], ai, input, false);
    let y = load(b, args[c], ci, input, false);
    let (x, y) = if input != output {
        if input.signed() {
            (b.ins().sextend(ty(output), x), b.ins().sextend(ty(output), y))
        } else {
            (b.ins().uextend(ty(output), x), b.ins().uextend(ty(output), y))
        }
    } else { (x, y) };
    let next_sum = if output.float() {
        let product = b.ins().fmul(x, y);
        b.ins().fadd(sum, product)
    } else {
        let product = b.ins().imul(x, y);
        b.ins().iadd(sum, product)
    };
    let next_j = b.ins().iadd_imm(j, 1);
    b.ins().jump(inner, &[next_j, next_sum]);

    b.switch_to_block(finish);
    let sum = if activation { relu(b, sum, output, false) } else { sum };
    let out_idx = b.ins().iadd(row_out, col);
    store(b, out, out_idx, output, sum);
    let next_col = b.ins().iadd_imm(col, 1);
    b.ins().jump(col_head, &[next_col]);

    b.switch_to_block(row_next);
    let next_row = b.ins().iadd_imm(row, 1);
    b.ins().jump(row_head, &[next_row]);

    b.switch_to_block(done);
}

pub fn compile(kernel: &Kernel) -> Result<Vec<u8>, String> {
    let mut flags = settings::builder();
    flags.set("is_pic", "true").map_err(|e| e.to_string())?;
    flags.set("opt_level", "speed").map_err(|e| e.to_string())?;
    let isa = cranelift_native::builder().map_err(|e| e.to_string())?
        .finish(settings::Flags::new(flags)).map_err(|e| e.to_string())?;
    let mut module = ObjectModule::new(ObjectBuilder::new(isa, "venom", default_libcall_names())
        .map_err(|e| e.to_string())?);
    let ptr = module.target_config().pointer_type();
    let mut sig = module.make_signature();
    // Inputs, output, element count or columns, rows, reduction length.
    for _ in 0..kernel.args.len() + 4 { sig.params.push(AbiParam::new(ptr)); }
    let id = module.declare_function("venom_kernel", Linkage::Export, &sig).map_err(|e| e.to_string())?;
    let mut ctx = module.make_context();
    ctx.func.signature = sig;
    let mut fc = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fc);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let params = b.block_params(entry).to_vec();
        let count = kernel.args.len();
        let args = &params[..count];
        let (out, n, m, k) = (params[count], params[count+1], params[count+2], params[count+3]);
        if let Some((a, c, activation)) = kernel.matmul() {
            matmul(&mut b, args, out, n, m, k, a, c, kernel.args[a].1.dtype,
                   kernel.output.dtype, activation, ptr);
            b.ins().return_(&[]);
        } else if let Some((a, other, activation)) = kernel.reduction() {
            reduce(&mut b, args, out, n, a, other, kernel.args[a].1.dtype,
                   kernel.output.dtype, activation, ptr);
            b.ins().return_(&[]);
        } else {
            let dtype = kernel.output.dtype;
            let vector = dtype.float() && vectorizable(&kernel.expr);
            let head = b.create_block();
            let body = b.create_block();
            let exit = b.create_block();
            b.append_block_param(head, ptr);
            let zero = b.ins().iconst(ptr, 0);
            if vector {
                let vh = b.create_block();
                let vb = b.create_block();
                b.append_block_param(vh, ptr);
                b.ins().jump(vh, &[zero]);
                b.switch_to_block(vh);
                let i = b.block_params(vh)[0];
                let width = if dtype == DType::F32 { 4 } else { 2 };
                let next = b.ins().iadd_imm(i, width);
                let fits = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, next, n);
                b.ins().brif(fits, vb, &[], head, &[i]);
                b.switch_to_block(vb);
                let v = expr(&mut b, &kernel.expr, args, i, dtype, true);
                store(&mut b, out, i, dtype, v);
                b.ins().jump(vh, &[next]);
            } else { b.ins().jump(head, &[zero]); }
            b.switch_to_block(head);
            let i = b.block_params(head)[0];
            let more = b.ins().icmp(IntCC::UnsignedLessThan, i, n);
            b.ins().brif(more, body, &[], exit, &[]);
            b.switch_to_block(body);
            let v = if let Expr::Requantize(a, multiplier, shift, zero) = kernel.expr.strip_unsafe() {
                requantize(&mut b, args[*a], i, *multiplier, *shift, *zero, dtype)
            } else {
                expr(&mut b, &kernel.expr, args, i, dtype, false)
            };
            store(&mut b, out, i, dtype, v);
            let next = b.ins().iadd_imm(i, 1);
            b.ins().jump(head, &[next]);
            b.switch_to_block(exit);
            b.ins().return_(&[]);
        }
        b.seal_all_blocks();
        b.finalize();
    }
    if let Err(errors) = cranelift_codegen::verify_function(&ctx.func, module.isa()) {
        return Err(format!("Cranelift verifier error:\n{errors}\n\nIR:\n{}", ctx.func.display()));
    }
    module.define_function(id, &mut ctx).map_err(|e| format!("{e:?}"))?;

    // Emit native seL4-style capability guard trampoline (`venom_kernel_guarded`)
    // that validates permissions, alignment, byte bounds, and non-aliasing once
    // at entry before invoking the proven zero-bounds-check `venom_kernel`.
    // Return codes: 0 = ok, 1 = permission, 2 = bounds/overflow, 3 = null/align, 4 = aliasing.
    let mut gsig = module.make_signature();
    for _ in 0..kernel.args.len() + 4 { gsig.params.push(AbiParam::new(ptr)); }
    gsig.returns.push(AbiParam::new(types::I32));
    let gid = module
        .declare_function("venom_kernel_guarded", Linkage::Export, &gsig)
        .map_err(|e| e.to_string())?;
    let mut gctx = module.make_context();
    gctx.func.signature = gsig;
    let mut gfc = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut gctx.func, &mut gfc);
        let kernel_ref = module.declare_func_in_func(id, b.func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let params = b.block_params(entry).to_vec();
        let count = kernel.args.len();
        let in_caps = &params[..count];
        let (out_cap, n, m, k) = (params[count], params[count + 1], params[count + 2], params[count + 3]);

        let err_perm = b.create_block();
        let err_bounds = b.create_block();
        let err_align = b.create_block();
        let err_alias = b.create_block();
        let do_call = b.create_block();

        let checked_mul_bytes = |b: &mut FunctionBuilder, elems: Value, elem_bytes: i64, fail_blk| -> Value {
            let eb = b.ins().iconst(ptr, elem_bytes);
            let (prod, ovf) = b.ins().umul_overflow(elems, eb);
            let next = b.create_block();
            b.ins().brif(ovf, fail_blk, &[], next, &[]);
            b.switch_to_block(next);
            prod
        };
        let checked_mul_dims = |b: &mut FunctionBuilder, a: Value, c: Value, fail_blk| -> Value {
            let (prod, ovf) = b.ins().umul_overflow(a, c);
            let next = b.create_block();
            b.ins().brif(ovf, fail_blk, &[], next, &[]);
            b.switch_to_block(next);
            prod
        };

        let validate_cap = |b: &mut FunctionBuilder, cap_ptr: Value, need_perm: i64, req_bytes: Value, elem_bytes: i64| -> Value {
            let base = b.ins().load(ptr, MemFlags::new(), cap_ptr, 0);
            let byte_len = b.ins().load(ptr, MemFlags::new(), cap_ptr, 8);
            let perms = b.ins().load(types::I8, MemFlags::new(), cap_ptr, 80);
            let perms = b.ins().uextend(types::I32, perms);
            let need = b.ins().iconst(types::I32, need_perm);
            let masked = b.ins().band(perms, need);
            let perm_ok = b.ins().icmp(IntCC::Equal, masked, need);
            let b1 = b.create_block();
            b.ins().brif(perm_ok, b1, &[], err_perm, &[]);
            b.switch_to_block(b1);

            let bounds_ok = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, req_bytes, byte_len);
            let b2 = b.create_block();
            b.ins().brif(bounds_ok, b2, &[], err_bounds, &[]);
            b.switch_to_block(b2);

            let zero = b.ins().iconst(ptr, 0);
            let nonempty = b.ins().icmp(IntCC::NotEqual, req_bytes, zero);
            let check_ptr = b.create_block();
            let done_ptr = b.create_block();
            b.ins().brif(nonempty, check_ptr, &[], done_ptr, &[]);
            b.switch_to_block(check_ptr);
            let non_null = b.ins().icmp(IntCC::NotEqual, base, zero);
            let align_blk = b.create_block();
            b.ins().brif(non_null, align_blk, &[], err_align, &[]);
            b.switch_to_block(align_blk);
            let eb_mask = b.ins().iconst(ptr, elem_bytes - 1);
            let rem = b.ins().band(base, eb_mask);
            let aligned = b.ins().icmp(IntCC::Equal, rem, zero);
            b.ins().brif(aligned, done_ptr, &[], err_align, &[]);
            b.switch_to_block(done_ptr);
            base
        };

        let mut in_ranges: Vec<(Value, Value)> = Vec::new();
        let mut raw_args: Vec<Value> = Vec::with_capacity(count + 4);
        let mm = kernel.matmul();
        let red = kernel.reduction();
        for (idx, cap_ptr) in in_caps.iter().enumerate() {
            let eb = bytes(kernel.args[idx].1.dtype);
            let elems = if let Some((a_idx, _, _)) = mm {
                if idx == a_idx {
                    checked_mul_dims(&mut b, m, k, err_bounds)
                } else {
                    checked_mul_dims(&mut b, k, n, err_bounds)
                }
            } else {
                n
            };
            let req = checked_mul_bytes(&mut b, elems, eb, err_bounds);
            let base = validate_cap(&mut b, *cap_ptr, 0x01, req, eb);
            raw_args.push(base);
            in_ranges.push((base, req));
        }

        let out_eb = bytes(kernel.output.dtype);
        let out_elems = if mm.is_some() {
            checked_mul_dims(&mut b, m, n, err_bounds)
        } else if red.is_some() {
            b.ins().iconst(ptr, 1)
        } else {
            n
        };
        let out_req = checked_mul_bytes(&mut b, out_elems, out_eb, err_bounds);
        let out_base = validate_cap(&mut b, out_cap, 0x02, out_req, out_eb);

        // Non-aliasing check: output [out_base, out_base + out_req) must not overlap any input.
        let zero = b.ins().iconst(ptr, 0);
        let out_nonempty = b.ins().icmp(IntCC::NotEqual, out_req, zero);
        let alias_loop = b.create_block();
        b.ins().brif(out_nonempty, alias_loop, &[], do_call, &[]);
        b.switch_to_block(alias_loop);
        let (out_end, out_ovf) = b.ins().uadd_overflow(out_base, out_req);
        let alias_next = b.create_block();
        b.ins().brif(out_ovf, err_bounds, &[], alias_next, &[]);
        b.switch_to_block(alias_next);
        for (in_base, in_req) in in_ranges {
            let in_nonempty = b.ins().icmp(IntCC::NotEqual, in_req, zero);
            let chk_blk = b.create_block();
            let after_blk = b.create_block();
            b.ins().brif(in_nonempty, chk_blk, &[], after_blk, &[]);
            b.switch_to_block(chk_blk);
            let (in_end, in_ovf) = b.ins().uadd_overflow(in_base, in_req);
            let cmp1_blk = b.create_block();
            b.ins().brif(in_ovf, err_bounds, &[], cmp1_blk, &[]);
            b.switch_to_block(cmp1_blk);
            let out_lt_in_end = b.ins().icmp(IntCC::UnsignedLessThan, out_base, in_end);
            let cmp2_blk = b.create_block();
            b.ins().brif(out_lt_in_end, cmp2_blk, &[], after_blk, &[]);
            b.switch_to_block(cmp2_blk);
            let in_lt_out_end = b.ins().icmp(IntCC::UnsignedLessThan, in_base, out_end);
            b.ins().brif(in_lt_out_end, err_alias, &[], after_blk, &[]);
            b.switch_to_block(after_blk);
        }
        b.ins().jump(do_call, &[]);

        b.switch_to_block(do_call);
        raw_args.push(out_base);
        raw_args.push(n);
        raw_args.push(m);
        raw_args.push(k);
        b.ins().call(kernel_ref, &raw_args);
        let ok = b.ins().iconst(types::I32, 0);
        b.ins().return_(&[ok]);

        b.switch_to_block(err_perm);
        let c1 = b.ins().iconst(types::I32, 1);
        b.ins().return_(&[c1]);

        b.switch_to_block(err_bounds);
        let c2 = b.ins().iconst(types::I32, 2);
        b.ins().return_(&[c2]);

        b.switch_to_block(err_align);
        let c3 = b.ins().iconst(types::I32, 3);
        b.ins().return_(&[c3]);

        b.switch_to_block(err_alias);
        let c4 = b.ins().iconst(types::I32, 4);
        b.ins().return_(&[c4]);

        b.seal_all_blocks();
        b.finalize();
    }
    if let Err(errors) = cranelift_codegen::verify_function(&gctx.func, module.isa()) {
        return Err(format!("Cranelift guarded verifier error:\n{errors}\n\nIR:\n{}", gctx.func.display()));
    }
    module.define_function(gid, &mut gctx).map_err(|e| format!("{e:?}"))?;

    module.finish().emit().map_err(|e| e.to_string())
}
