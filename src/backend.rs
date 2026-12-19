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
    let sum = if output.float() {
        let product = b.ins().fmul(x, y);
        b.ins().fadd(sum, product)
    } else {
        let product = b.ins().imul(x, y);
        b.ins().iadd(sum, product)
    };
    let next_j = b.ins().iadd_imm(j, 1);
    b.ins().jump(inner, &[next_j, sum]);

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
    module.define_function(id, &mut ctx).map_err(|e| e.to_string())?;
    module.finish().emit().map_err(|e| e.to_string())
}
