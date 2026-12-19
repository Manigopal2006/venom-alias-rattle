//! Formal verification engine using SMT-LIB 2 (Z3 or CVC5).
//!
//! Uses fixed-width bit-vectors for exact hardware integer overflow semantics,
//! 64-bit bit-vectors for memory bounds and `unsafe` offsets, inductive checks
//! for loop invariants, and abstract real bounds for floating-point contracts.

use crate::diagnostics::{Diagnostic, Span};
use crate::frontend::{CmpOp, Contract, ContractArith, ContractExpr, DType, Expr, Kernel};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyMode {
    Fast,
    Strict,
}

#[derive(Clone, Debug)]
pub struct ObligationResult {
    pub name: String,
    pub kind: String,
    pub status: String, // "verified" | "failed" | "unknown"
    pub detail: String,
    pub line: usize,
    pub counterexample: Option<Map<String, Value>>,
}

#[derive(Clone, Debug)]
pub struct VerificationReport {
    pub solver: String,
    pub mode: String,
    pub verified: bool,
    pub elapsed_ms: u128,
    pub obligations: Vec<ObligationResult>,
    pub float_model: String,
}

impl VerificationReport {
    pub fn to_json(&self) -> Value {
        let obligations: Vec<_> = self
            .obligations
            .iter()
            .map(|o| {
                json!({
                    "name": o.name,
                    "kind": o.kind,
                    "status": o.status,
                    "detail": o.detail,
                    "line": o.line,
                    "counterexample": o.counterexample,
                })
            })
            .collect();
        json!({
            "solver": self.solver,
            "mode": self.mode,
            "verified": self.verified,
            "elapsed_ms": self.elapsed_ms,
            "float_model": self.float_model,
            "obligations": obligations,
        })
    }
}

#[derive(Clone, Debug)]
enum VarSort {
    Bv { bits: u32, signed: bool },
    Real,
}

impl VarSort {
    fn smt_type(&self) -> String {
        match self {
            VarSort::Bv { bits, .. } => format!("(_ BitVec {bits})"),
            VarSort::Real => "Real".into(),
        }
    }
}

struct SmtSession {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    solver_name: String,
}

fn find_solver(preferred: Option<&str>) -> Result<(String, bool), String> {
    let env_choice = env::var("VENOM_SMT_SOLVER").ok();
    let candidate = preferred.or(env_choice.as_deref());
    let list: Vec<&str> = match candidate {
        Some(name) => vec![name],
        None => vec!["z3", "cvc5"],
    };
    for bin in list {
        let ok = Command::new(bin)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if ok {
            let is_cvc5 = bin.contains("cvc5");
            return Ok((bin.to_string(), is_cvc5));
        }
    }
    Err("No SMT solver found (install z3 with `brew install z3`, install cvc5, or set VENOM_SMT_SOLVER).".into())
}

impl SmtSession {
    fn start(mode: VerifyMode, preferred: Option<&str>) -> Result<Self, String> {
        let (bin, is_cvc5) = find_solver(preferred)?;
        let default_ms: u64 = if mode == VerifyMode::Strict { 10_000 } else { 2_000 };
        let timeout_ms: u64 = env::var("VENOM_SMT_TIMEOUT_MS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_ms);

        let mut cmd = Command::new(&bin);
        if is_cvc5 {
            cmd.arg("--lang")
                .arg("smt2")
                .arg("--incremental")
                .arg(format!("--tlimit-per={timeout_ms}"));
        } else {
            let secs = timeout_ms.div_ceil(1000).max(1);
            cmd.arg("-in")
                .arg("-smt2")
                .arg(format!("-t:{timeout_ms}"))
                .arg(format!("-T:{secs}"))
                .arg("-memory:1024");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to start SMT solver `{bin}`: {e}"))?;
        let stdin = child.stdin.take().ok_or("Missing SMT stdin pipe")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("Missing SMT stdout pipe")?);

        let mut session = Self {
            child,
            stdin,
            stdout,
            solver_name: bin,
        };
        session.send("(set-option :produce-models true)")?;
        session.send("(set-logic ALL)")?;
        Ok(session)
    }

    fn send(&mut self, line: &str) -> Result<(), String> {
        writeln!(self.stdin, "{line}").map_err(|e| format!("SMT write error: {e}"))?;
        self.stdin.flush().map_err(|e| format!("SMT flush error: {e}"))
    }

    fn read_until_marker(&mut self) -> Result<String, String> {
        self.send("(echo \"__VENOM_END__\")")?;
        let mut buf = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("SMT read error: {e}"))?;
            if n == 0 {
                break;
            }
            if line.trim().trim_matches('"') == "__VENOM_END__" {
                break;
            }
            buf.push_str(&line);
        }
        Ok(buf.trim().to_string())
    }

    fn check_obligation(
        &mut self,
        declarations: &str,
        assertions: &[String],
        negated_goal: &str,
        vars: &BTreeMap<String, VarSort>,
    ) -> Result<(String, Option<Map<String, Value>>), String> {
        self.send("(push 1)")?;
        self.send(declarations)?;
        for a in assertions {
            self.send(&format!("(assert {a})"))?;
        }
        self.send(&format!("(assert (not {negated_goal}))"))?;
        self.send("(check-sat)")?;
        let status = self.read_until_marker()?;
        let normalized = if status.contains("unsat") {
            "unsat"
        } else if status.contains("sat") {
            "sat"
        } else {
            "unknown"
        };

        let model = if normalized == "sat" && !vars.is_empty() {
            let names: Vec<&str> = vars.keys().map(String::as_str).collect();
            self.send(&format!("(get-value ({}))", names.join(" ")))?;
            let raw = self.read_until_marker()?;
            Some(parse_get_value(&raw, vars))
        } else {
            None
        };
        self.send("(pop 1)")?;
        Ok((normalized.to_string(), model))
    }
}

impl Drop for SmtSession {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "(exit)");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

fn bv_lit(val: i128, bits: u32) -> String {
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let raw = (val as u128) & mask;
    format!("(_ bv{raw} {bits})")
}

fn real_lit(v: f64) -> String {
    if !v.is_finite() {
        return "0.0".into();
    }
    if v < 0.0 {
        format!("(- {})", format_positive_real(-v))
    } else {
        format_positive_real(v)
    }
}

fn format_positive_real(v: f64) -> String {
    let s = format!("{v}");
    if s.contains('e') || s.contains('E') {
        format!("{v:.12}")
    } else if s.contains('.') {
        s
    } else {
        format!("{s}.0")
    }
}

fn extend_bv(expr: &str, from_bits: u32, to_bits: u32, signed: bool) -> String {
    if to_bits <= from_bits {
        return expr.to_string();
    }
    let delta = to_bits - from_bits;
    if signed {
        format!("((_ sign_extend {delta}) {expr})")
    } else {
        format!("((_ zero_extend {delta}) {expr})")
    }
}

fn encode_bv_bounds(val_expr: &str, bits: u32, min_val: i128, max_val: i128, signed: bool) -> String {
    if signed {
        format!(
            "(and (bvsle {} {val_expr}) (bvsle {val_expr} {}))",
            bv_lit(min_val, bits),
            bv_lit(max_val, bits)
        )
    } else {
        format!(
            "(and (bvule {} {val_expr}) (bvule {val_expr} {}))",
            bv_lit(min_val, bits),
            bv_lit(max_val, bits)
        )
    }
}

fn encode_expr_bv(
    e: &Expr,
    kernel: &Kernel,
    work_bits: u32,
    signed: bool,
    arg_bits: u32,
    obligations: &mut Vec<(String, String, String, Span)>,
    out_bounds: (i128, i128),
) -> String {
    match e {
        Expr::Unsafe(inner, span) => {
            let inner_s = encode_expr_bv(inner, kernel, work_bits, signed, arg_bits, obligations, out_bounds);
            let check = encode_bv_bounds(&inner_s, work_bits, out_bounds.0, out_bounds.1, signed);
            obligations.push((
                "unsafe_arith_bounds".into(),
                "unsafe".into(),
                check,
                span.clone(),
            ));
            inner_s
        }
        Expr::Arg(i) => extend_bv(&kernel.args[*i].0, arg_bits, work_bits, signed),
        Expr::Number(n) => bv_lit(*n as i128, work_bits),
        Expr::Neg(x) => {
            let inner = encode_expr_bv(x, kernel, work_bits, signed, arg_bits, obligations, out_bounds);
            let res = format!("(bvneg {inner})");
            let check = encode_bv_bounds(&res, work_bits, out_bounds.0, out_bounds.1, signed);
            obligations.push((
                "neg_overflow".into(),
                "overflow".into(),
                check,
                kernel.header_span.clone(),
            ));
            res
        }
        Expr::Relu(x) => {
            let inner = encode_expr_bv(x, kernel, work_bits, signed, arg_bits, obligations, out_bounds);
            if signed {
                let z = bv_lit(0, work_bits);
                format!("(ite (bvslt {inner} {z}) {z} {inner})")
            } else {
                inner
            }
        }
        Expr::Binary(op, a, b) => {
            let lhs = encode_expr_bv(a, kernel, work_bits, signed, arg_bits, obligations, out_bounds);
            let rhs = encode_expr_bv(b, kernel, work_bits, signed, arg_bits, obligations, out_bounds);
            let (smt_op, label) = match op {
                '+' => ("bvadd", "add_overflow"),
                '-' => ("bvsub", "sub_overflow"),
                '*' => ("bvmul", "mul_overflow"),
                _ => ("bvadd", "arith_overflow"),
            };
            let res = format!("({smt_op} {lhs} {rhs})");
            let check = encode_bv_bounds(&res, work_bits, out_bounds.0, out_bounds.1, signed);
            obligations.push((
                label.into(),
                "overflow".into(),
                check,
                kernel.header_span.clone(),
            ));
            res
        }
        Expr::Matmul(..) | Expr::Sum(..) | Expr::Dot(..) | Expr::Requantize(..) => {
            bv_lit(0, work_bits)
        }
    }
}

fn encode_expr_real(e: &Expr, kernel: &Kernel) -> String {
    match e {
        Expr::Unsafe(x, _) => encode_expr_real(x, kernel),
        Expr::Arg(i) => kernel.args[*i].0.clone(),
        Expr::Number(n) => real_lit(*n),
        Expr::Neg(x) => format!("(- {})", encode_expr_real(x, kernel)),
        Expr::Relu(x) => {
            let inner = encode_expr_real(x, kernel);
            format!("(ite (< {inner} 0.0) 0.0 {inner})")
        }
        Expr::Binary(op, a, b) => {
            let lhs = encode_expr_real(a, kernel);
            let rhs = encode_expr_real(b, kernel);
            format!("({op} {lhs} {rhs})")
        }
        Expr::Matmul(..) | Expr::Sum(..) | Expr::Dot(..) | Expr::Requantize(..) => "0.0".into(),
    }
}

fn collect_divisors_real(e: &Expr, kernel: &Kernel, out: &mut Vec<String>) {
    match e {
        Expr::Unsafe(x, _) | Expr::Neg(x) | Expr::Relu(x) => collect_divisors_real(x, kernel, out),
        Expr::Binary('/', a, b) => {
            collect_divisors_real(a, kernel, out);
            collect_divisors_real(b, kernel, out);
            out.push(encode_expr_real(b, kernel));
        }
        Expr::Binary(_, a, b) => {
            collect_divisors_real(a, kernel, out);
            collect_divisors_real(b, kernel, out);
        }
        _ => {}
    }
}

fn encode_contract_arith(
    a: &ContractArith,
    vars: &BTreeMap<String, VarSort>,
    result_expr: Option<&str>,
    target_sort: &VarSort,
    subst: Option<(&str, &str)>,
) -> Result<String, String> {
    match a {
        ContractArith::Var(name) => {
            if name == "result" {
                return result_expr
                    .map(ToString::to_string)
                    .ok_or_else(|| "`result` is only valid inside `ensures` contracts".into());
            }
            if let Some((from, to)) = subst {
                if name == from {
                    return Ok(to.to_string());
                }
            }
            match (vars.get(name), target_sort) {
                (Some(VarSort::Bv { bits: fb, signed }), VarSort::Bv { bits: tb, .. }) => {
                    Ok(extend_bv(name, *fb, *tb, *signed))
                }
                (Some(VarSort::Real), VarSort::Real) => Ok(name.clone()),
                (None, _) => Ok(name.clone()),
                _ => Err(format!("Type mismatch for contract variable `{name}`")),
            }
        }
        ContractArith::Int(v) => Ok(match target_sort {
            VarSort::Bv { bits, .. } => bv_lit(*v, *bits),
            VarSort::Real => real_lit(*v as f64),
        }),
        ContractArith::Float(v) => match target_sort {
            VarSort::Real => Ok(real_lit(*v)),
            VarSort::Bv { .. } => Err("Floating-point literal used in integer contract".into()),
        },
        ContractArith::Neg(inner) => {
            let x = encode_contract_arith(inner, vars, result_expr, target_sort, subst)?;
            Ok(match target_sort {
                VarSort::Bv { .. } => format!("(bvneg {x})"),
                VarSort::Real => format!("(- {x})"),
            })
        }
        ContractArith::Binary(op, l, r) => {
            let lhs = encode_contract_arith(l, vars, result_expr, target_sort, subst)?;
            let rhs = encode_contract_arith(r, vars, result_expr, target_sort, subst)?;
            Ok(match target_sort {
                VarSort::Bv { signed, .. } => {
                    let smt = match (op, signed) {
                        ('+', _) => "bvadd",
                        ('-', _) => "bvsub",
                        ('*', _) => "bvmul",
                        ('/', true) => "bvsdiv",
                        ('/', false) => "bvudiv",
                        ('%', true) => "bvsrem",
                        ('%', false) => "bvurem",
                        _ => return Err(format!("Unsupported contract operator `{op}`")),
                    };
                    format!("({smt} {lhs} {rhs})")
                }
                VarSort::Real => format!("({op} {lhs} {rhs})"),
            })
        }
    }
}

fn contract_sort(
    e: &ContractExpr,
    vars: &BTreeMap<String, VarSort>,
    default_sort: &VarSort,
    has_result: bool,
) -> VarSort {
    fn arith_vars(a: &ContractArith, out: &mut Vec<String>) {
        match a {
            ContractArith::Var(v) => out.push(v.clone()),
            ContractArith::Neg(x) => arith_vars(x, out),
            ContractArith::Binary(_, l, r) => {
                arith_vars(l, out);
                arith_vars(r, out);
            }
            _ => {}
        }
    }
    let mut names = Vec::new();
    match e {
        ContractExpr::Cmp(_, l, r) => {
            arith_vars(l, &mut names);
            arith_vars(r, &mut names);
        }
        _ => return default_sort.clone(),
    }
    let mut best: Option<VarSort> = None;
    for name in names {
        if has_result && name == "result" {
            match (&best, default_sort) {
                (Some(VarSort::Real), _) | (_, VarSort::Real) => return VarSort::Real,
                (Some(VarSort::Bv { bits: b1, signed: s1 }), VarSort::Bv { bits: b2, signed: s2 }) => {
                    best = Some(VarSort::Bv {
                        bits: (*b1).max(*b2),
                        signed: *s1 || *s2,
                    });
                }
                (None, _) => best = Some(default_sort.clone()),
            }
            continue;
        }
        if let Some(s) = vars.get(&name) {
            match (&best, s) {
                (Some(VarSort::Real), _) | (_, VarSort::Real) => return VarSort::Real,
                (Some(VarSort::Bv { bits: b1, signed: s1 }), VarSort::Bv { bits: b2, signed: s2 }) => {
                    best = Some(VarSort::Bv {
                        bits: (*b1).max(*b2),
                        signed: *s1 || *s2,
                    });
                }
                (None, _) => best = Some(s.clone()),
            }
        }
    }
    best.unwrap_or_else(|| default_sort.clone())
}

fn encode_contract(
    e: &ContractExpr,
    vars: &BTreeMap<String, VarSort>,
    result_expr: Option<&str>,
    default_sort: &VarSort,
    subst: Option<(&str, &str)>,
) -> Result<String, String> {
    match e {
        ContractExpr::Bool(b) => Ok(if *b { "true" } else { "false" }.into()),
        ContractExpr::IsFinite(a) => {
            let x = encode_contract_arith(a, vars, result_expr, &VarSort::Real, subst)?;
            Ok(format!("(and (<= (- 340282350000000000000000000000000000000.0) {x}) (<= {x} 340282350000000000000000000000000000000.0))"))
        }
        ContractExpr::IsNan(_) => Ok("false".into()),
        ContractExpr::Not(x) => Ok(format!(
            "(not {})",
            encode_contract(x, vars, result_expr, default_sort, subst)?
        )),
        ContractExpr::And(a, b) => Ok(format!(
            "(and {} {})",
            encode_contract(a, vars, result_expr, default_sort, subst)?,
            encode_contract(b, vars, result_expr, default_sort, subst)?
        )),
        ContractExpr::Or(a, b) => Ok(format!(
            "(or {} {})",
            encode_contract(a, vars, result_expr, default_sort, subst)?,
            encode_contract(b, vars, result_expr, default_sort, subst)?
        )),
        ContractExpr::Cmp(op, l, r) => {
            let sort = contract_sort(e, vars, default_sort, result_expr.is_some());
            let lhs = encode_contract_arith(l, vars, result_expr, &sort, subst)?;
            let rhs = encode_contract_arith(r, vars, result_expr, &sort, subst)?;
            let smt_op = match (&sort, op) {
                (VarSort::Real, CmpOp::Eq) => "=",
                (VarSort::Real, CmpOp::Ne) => return Ok(format!("(not (= {lhs} {rhs}))")),
                (VarSort::Real, CmpOp::Lt) => "<",
                (VarSort::Real, CmpOp::Le) => "<=",
                (VarSort::Real, CmpOp::Gt) => ">",
                (VarSort::Real, CmpOp::Ge) => ">=",
                (VarSort::Bv { .. }, CmpOp::Eq) => "=",
                (VarSort::Bv { .. }, CmpOp::Ne) => return Ok(format!("(not (= {lhs} {rhs}))")),
                (VarSort::Bv { signed: true, .. }, CmpOp::Lt) => "bvslt",
                (VarSort::Bv { signed: true, .. }, CmpOp::Le) => "bvsle",
                (VarSort::Bv { signed: true, .. }, CmpOp::Gt) => "bvsgt",
                (VarSort::Bv { signed: true, .. }, CmpOp::Ge) => "bvsge",
                (VarSort::Bv { signed: false, .. }, CmpOp::Lt) => "bvult",
                (VarSort::Bv { signed: false, .. }, CmpOp::Le) => "bvule",
                (VarSort::Bv { signed: false, .. }, CmpOp::Gt) => "bvugt",
                (VarSort::Bv { signed: false, .. }, CmpOp::Ge) => "bvuge",
            };
            Ok(format!("({smt_op} {lhs} {rhs})"))
        }
    }
}

fn collect_contract_vars(e: &ContractExpr, out: &mut Vec<String>) {
    fn arith(a: &ContractArith, out: &mut Vec<String>) {
        match a {
            ContractArith::Var(s) if s != "result" => out.push(s.clone()),
            ContractArith::Neg(x) => arith(x, out),
            ContractArith::Binary(_, l, r) => {
                arith(l, out);
                arith(r, out);
            }
            _ => {}
        }
    }
    match e {
        ContractExpr::IsFinite(a) | ContractExpr::IsNan(a) => arith(a, out),
        ContractExpr::Not(x) => collect_contract_vars(x, out),
        ContractExpr::And(a, b) | ContractExpr::Or(a, b) => {
            collect_contract_vars(a, out);
            collect_contract_vars(b, out);
        }
        ContractExpr::Cmp(_, l, r) => {
            arith(l, out);
            arith(r, out);
        }
        ContractExpr::Bool(_) => {}
    }
}

fn contract_mentions_only(c: &Contract, allowed: &[String]) -> bool {
    let mut used = Vec::new();
    collect_contract_vars(&c.expr, &mut used);
    used.iter().all(|v| allowed.contains(v))
}

fn parse_smt_int(token: &str, sort: &VarSort) -> Option<Value> {
    let clean = token.trim().trim_matches(|c| c == '(' || c == ')');
    if let VarSort::Bv { bits, signed } = sort {
        let raw_u128 = if let Some(hex) = clean.strip_prefix("#x") {
            u128::from_str_radix(hex, 16).ok()?
        } else if let Some(bin) = clean.strip_prefix("#b") {
            u128::from_str_radix(bin, 2).ok()?
        } else if let Some(rest) = clean.strip_prefix("_ bv") {
            let num = rest.split_whitespace().next()?;
            num.parse::<u128>().ok()?
        } else {
            return None;
        };
        if *signed {
            let sign_bit = 1u128 << (bits - 1);
            let val: i128 = if *bits == 128 {
                raw_u128 as i128
            } else if raw_u128 & sign_bit != 0 {
                let full = 1u128 << bits;
                (raw_u128 as i128) - (full as i128)
            } else {
                raw_u128 as i128
            };
            return Some(json!(val.to_string()));
        }
        return Some(json!(raw_u128.to_string()));
    }
    if let Some(neg) = clean.strip_prefix("- ") {
        if let Ok(v) = neg.trim().parse::<f64>() {
            return Some(json!(-v));
        }
        if let Some(frac) = neg.trim().strip_prefix("/ ") {
            let mut parts = frac.split_whitespace();
            let a = parts.next()?.parse::<f64>().ok()?;
            let b = parts.next()?.parse::<f64>().ok()?;
            if b != 0.0 {
                return Some(json!(-a / b));
            }
        }
    }
    if let Some(frac) = clean.strip_prefix("/ ") {
        let mut parts = frac.split_whitespace();
        let a = parts.next()?.parse::<f64>().ok()?;
        let b = parts.next()?.parse::<f64>().ok()?;
        if b != 0.0 {
            return Some(json!(a / b));
        }
    }
    clean.parse::<f64>().ok().map(|v| json!(v))
}

fn parse_get_value(raw: &str, vars: &BTreeMap<String, VarSort>) -> Map<String, Value> {
    let mut map = Map::new();
    let trimmed = raw.trim();
    if !trimmed.starts_with('(') {
        return map;
    }
    let inner = trimmed
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(trimmed);

    let chars: Vec<char> = inner.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '(' {
            i += 1;
            continue;
        }
        let mut depth = 0;
        let start = i;
        while i < chars.len() {
            if chars[i] == '(' {
                depth += 1;
            } else if chars[i] == ')' {
                depth -= 1;
                if depth == 0 {
                    i += 1;
                    break;
                }
            }
            i += 1;
        }
        let pair: String = chars[start + 1..i.saturating_sub(1)].iter().collect();
        let pair = pair.trim();
        let mut split = pair.splitn(2, char::is_whitespace);
        if let (Some(name), Some(val_str)) = (split.next(), split.next()) {
            if let Some(sort) = vars.get(name) {
                if let Some(val) = parse_smt_int(val_str, sort) {
                    map.insert(name.to_string(), val);
                } else {
                    map.insert(name.to_string(), json!(val_str.trim()));
                }
            }
        }
    }
    map
}

fn build_decls(vars: &BTreeMap<String, VarSort>) -> String {
    vars.iter()
        .map(|(k, s)| format!("(declare-const {k} {})", s.smt_type()))
        .collect::<Vec<_>>()
        .join("\n")
}

fn dim_names(kernel: &Kernel) -> Vec<String> {
    let mut dims = Vec::new();
    for (_, t) in &kernel.args {
        for d in &t.dims {
            if !d.chars().all(|c| c.is_ascii_digit()) && !dims.contains(d) {
                dims.push(d.clone());
            }
        }
    }
    for d in &kernel.output.dims {
        if !d.chars().all(|c| c.is_ascii_digit()) && !dims.contains(d) {
            dims.push(d.clone());
        }
    }
    dims
}

fn result_from_status(
    name: String,
    kind: String,
    status: String,
    line: usize,
    model: Option<Map<String, Value>>,
    ok_detail: &str,
    fail_detail: &str,
) -> ObligationResult {
    match status.as_str() {
        "unsat" => ObligationResult {
            name,
            kind,
            status: "verified".into(),
            detail: ok_detail.into(),
            line,
            counterexample: None,
        },
        "sat" => ObligationResult {
            name,
            kind,
            status: "failed".into(),
            detail: fail_detail.into(),
            line,
            counterexample: model,
        },
        _ => ObligationResult {
            name,
            kind,
            status: "unknown".into(),
            detail: "SMT solver returned unknown/timeout".into(),
            line,
            counterexample: None,
        },
    }
}

pub fn verify(
    kernel: &Kernel,
    file: &str,
    mode: VerifyMode,
    preferred_solver: Option<&str>,
) -> Result<VerificationReport, (VerificationReport, Diagnostic)> {
    let started = Instant::now();
    let mode_name = if mode == VerifyMode::Strict { "strict" } else { "fast" };
    let mut session = match SmtSession::start(mode, preferred_solver) {
        Ok(s) => s,
        Err(msg) => {
            let report = VerificationReport {
                solver: preferred_solver.unwrap_or("none").into(),
                mode: mode_name.into(),
                verified: false,
                elapsed_ms: started.elapsed().as_millis(),
                obligations: vec![ObligationResult {
                    name: "solver_unavailable".into(),
                    kind: "environment".into(),
                    status: "unknown".into(),
                    detail: msg.clone(),
                    line: kernel.header_span.line,
                    counterexample: None,
                }],
                float_model: "abstract-real".into(),
            };
            let diag = Diagnostic::error("V000", msg, file, kernel.header_span.clone())
                .with_hint("Install Z3 with `brew install z3` or pass --unchecked to skip proofs.");
            return Err((report, diag));
        }
    };

    let mut obligations: Vec<ObligationResult> = Vec::new();
    let mut first_failure: Option<Diagnostic> = None;

    let mut record_failure = |res: &ObligationResult, span: Span, contract: Option<String>, hint: &str| {
        if first_failure.is_none() && res.status != "verified" {
            let code = if res.status == "unknown" { "V002" } else { "V001" };
            let mut diag = Diagnostic::error(code, res.detail.clone(), file, span).with_hint(hint);
            if let Some(c) = contract {
                diag = diag.with_contract(c);
            }
            if let Some(m) = res.counterexample.clone() {
                diag = diag.with_counterexample(m);
            }
            first_failure = Some(diag);
        }
    };

    let elem_bytes = kernel.output.dtype.byte_width() as i128;
    let dims = dim_names(kernel);

    // 1. Memory bounds & unsafe offset obligations (64-bit unsigned bit-vectors).
    let mut mem_vars: BTreeMap<String, VarSort> = BTreeMap::new();
    let mut mem_asserts: Vec<String> = Vec::new();
    let len_var = "__venom_len".to_string();
    mem_vars.insert(len_var.clone(), VarSort::Bv { bits: 64, signed: false });
    // Cap synthetic length below u64::MAX / elem_bytes (guaranteed by host allocator / Capability Guard).
    let max_elems = (i64::MAX as i128) / elem_bytes.max(1);
    mem_asserts.push(format!("(bvule {len_var} {})", bv_lit(max_elems, 64)));
    for d in &dims {
        mem_vars.insert(d.clone(), VarSort::Bv { bits: 64, signed: false });
        mem_asserts.push(format!("(bvule {d} {})", bv_lit(max_elems, 64)));
    }
    if let Some(idx_name) = &kernel.loop_index {
        mem_vars.insert(idx_name.clone(), VarSort::Bv { bits: 64, signed: false });
        mem_asserts.push(format!("(bvult {idx_name} {len_var})"));
        let idx_sort = VarSort::Bv { bits: 64, signed: false };
        let allowed: Vec<String> = dims
            .iter()
            .cloned()
            .chain(std::iter::once(idx_name.clone()))
            .collect();
        for req in &kernel.requires {
            if contract_mentions_only(req, &allowed) {
                if let Ok(a) = encode_contract(&req.expr, &mem_vars, None, &idx_sort, None) {
                    mem_asserts.push(a);
                }
            }
        }
        let byte_off = format!("(bvmul {idx_name} {})", bv_lit(elem_bytes, 64));
        let byte_len = format!("(bvmul {len_var} {})", bv_lit(elem_bytes, 64));
        let goal = format!(
            "(bvule (bvadd {byte_off} {}) {byte_len})",
            bv_lit(elem_bytes, 64)
        );
        let decls = build_decls(&mem_vars);
        let kind = if kernel.uses_unsafe { "unsafe" } else { "bounds" };
        let ob_name = if kernel.uses_unsafe {
            "unsafe_pointer_bounds"
        } else {
            "loop_index_bounds"
        };
        match session.check_obligation(&decls, &mem_asserts, &goal, &mem_vars) {
            Ok((status, model)) => {
                let res = result_from_status(
                    ob_name.into(),
                    kind.into(),
                    status,
                    kernel.header_span.line,
                    model,
                    "All loop element accesses stay strictly within allocated capability byte range",
                    "Memory access can exceed allocated capability byte range",
                );
                record_failure(
                    &res,
                    kernel.header_span.clone(),
                    Some(format!("{idx_name} * {elem_bytes} + {elem_bytes} <= len * {elem_bytes}")),
                    "Ensure index and tensor lengths fit within the capability byte range.",
                );
                obligations.push(res);
            }
            Err(e) => {
                let res = ObligationResult {
                    name: ob_name.into(),
                    kind: kind.into(),
                    status: "unknown".into(),
                    detail: e,
                    line: kernel.header_span.line,
                    counterexample: None,
                };
                record_failure(&res, kernel.header_span.clone(), None, "Check SMT solver installation.");
                obligations.push(res);
            }
        }

        // 2. Inductive loop invariant verification (base + step).
        if !kernel.invariants.is_empty() {
            let mut inv_vars = mem_vars.clone();
            let next_name = format!("{idx_name}_next");
            inv_vars.insert(next_name.clone(), VarSort::Bv { bits: 64, signed: false });
            let bound_dim = kernel
                .loop_input
                .and_then(|ai| kernel.args[ai].1.dims.first().cloned())
                .filter(|d| dims.contains(d));
            let mut inv_asserts = Vec::new();
            inv_asserts.push(format!("(bvule {len_var} {})", bv_lit(max_elems, 64)));
            if let Some(bd) = &bound_dim {
                inv_asserts.push(format!("(= {bd} {len_var})"));
            }
            for req in &kernel.requires {
                if contract_mentions_only(req, &dims) {
                    if let Ok(a) = encode_contract(&req.expr, &inv_vars, None, &idx_sort, None) {
                        inv_asserts.push(a);
                    }
                }
            }
            let inv_decls = build_decls(&inv_vars);
            for (k, inv) in kernel.invariants.iter().enumerate() {
                // Base case: i = 0
                let mut base_asserts = inv_asserts.clone();
                base_asserts.push(format!("(= {idx_name} {})", bv_lit(0, 64)));
                match encode_contract(&inv.expr, &inv_vars, None, &idx_sort, None) {
                    Ok(goal) => {
                        match session.check_obligation(&inv_decls, &base_asserts, &goal, &inv_vars) {
                            Ok((status, model)) => {
                                let res = result_from_status(
                                    format!("invariant_{k}_base"),
                                    "invariant".into(),
                                    status,
                                    inv.span.line,
                                    model,
                                    "Loop invariant holds on entry (i = 0)",
                                    "Loop invariant fails on entry (i = 0)",
                                );
                                record_failure(
                                    &res,
                                    inv.span.clone(),
                                    Some(inv.text.clone()),
                                    "Strengthen preconditions or adjust the invariant base case.",
                                );
                                obligations.push(res);
                            }
                            Err(e) => {
                                let res = ObligationResult {
                                    name: format!("invariant_{k}_base"),
                                    kind: "invariant".into(),
                                    status: "unknown".into(),
                                    detail: e,
                                    line: inv.span.line,
                                    counterexample: None,
                                };
                                record_failure(&res, inv.span.clone(), Some(inv.text.clone()), "Check SMT syntax.");
                                obligations.push(res);
                            }
                        }

                        // Inductive step: inv(i) && i < len => inv(i + 1)
                        let mut step_asserts = inv_asserts.clone();
                        step_asserts.push(format!("(bvult {idx_name} {len_var})"));
                        step_asserts.push(goal.clone());
                        step_asserts.push(format!("(= {next_name} (bvadd {idx_name} (_ bv1 64)))"));
                        let next_goal = encode_contract(
                            &inv.expr,
                            &inv_vars,
                            None,
                            &idx_sort,
                            Some((idx_name.as_str(), next_name.as_str())),
                        );
                        match next_goal {
                            Ok(ng) => match session.check_obligation(&inv_decls, &step_asserts, &ng, &inv_vars) {
                                Ok((status, model)) => {
                                    let res = result_from_status(
                                        format!("invariant_{k}_step"),
                                        "invariant".into(),
                                        status,
                                        inv.span.line,
                                        model,
                                        "Loop invariant is preserved inductively (i -> i + 1)",
                                        "Loop invariant is not preserved across loop iteration",
                                    );
                                    record_failure(
                                        &res,
                                        inv.span.clone(),
                                        Some(inv.text.clone()),
                                        "Ensure the invariant holds for i + 1 whenever it holds for i < len.",
                                    );
                                    obligations.push(res);
                                }
                                Err(e) => {
                                    let res = ObligationResult {
                                        name: format!("invariant_{k}_step"),
                                        kind: "invariant".into(),
                                        status: "unknown".into(),
                                        detail: e,
                                        line: inv.span.line,
                                        counterexample: None,
                                    };
                                    record_failure(&res, inv.span.clone(), Some(inv.text.clone()), "Check SMT syntax.");
                                    obligations.push(res);
                                }
                            },
                            Err(e) => {
                                let res = ObligationResult {
                                    name: format!("invariant_{k}_step"),
                                    kind: "invariant".into(),
                                    status: "unknown".into(),
                                    detail: e,
                                    line: inv.span.line,
                                    counterexample: None,
                                };
                                record_failure(&res, inv.span.clone(), Some(inv.text.clone()), "Check invariant variables.");
                                obligations.push(res);
                            }
                        }
                    }
                    Err(e) => {
                        let res = ObligationResult {
                            name: format!("invariant_{k}_encode"),
                            kind: "invariant".into(),
                            status: "unknown".into(),
                            detail: e,
                            line: inv.span.line,
                            counterexample: None,
                        };
                        record_failure(&res, inv.span.clone(), Some(inv.text.clone()), "Check invariant expression.");
                        obligations.push(res);
                    }
                }
            }
        }
    }

    // 3. Requantize verification (exact 64-bit signed bit-vectors).
    if let Expr::Requantize(a_idx, multiplier, shift, zero) = kernel.expr.strip_unsafe() {
        let mut vars: BTreeMap<String, VarSort> = BTreeMap::new();
        let a_name = kernel.args[*a_idx].0.clone();
        vars.insert(a_name.clone(), VarSort::Bv { bits: 32, signed: true });
        let default_sort = VarSort::Bv { bits: 64, signed: true };
        let mut asserts = Vec::new();
        for req in &kernel.requires {
            if let Ok(c) = encode_contract(&req.expr, &vars, None, &default_sort, None) {
                asserts.push(c);
            }
        }
        let x64 = format!("((_ sign_extend 32) {a_name})");
        let mult_lit = bv_lit(*multiplier as i128, 64);
        let shift_lit = bv_lit(*shift as i128, 64);
        let zero_lit = bv_lit(*zero as i128, 64);
        let x128 = format!("((_ sign_extend 96) {a_name})");
        let mult128 = bv_lit(*multiplier as i128, 128);
        let prod128 = format!("(bvmul {x128} {mult128})");
        let prod_goal = encode_bv_bounds(&prod128, 128, i64::MIN as i128, i64::MAX as i128, true);
        let decls = build_decls(&vars);
        match session.check_obligation(&decls, &asserts, &prod_goal, &vars) {
            Ok((status, model)) => {
                let res = result_from_status(
                    "requantize_mul_overflow".into(),
                    "overflow".into(),
                    status,
                    kernel.header_span.line,
                    model,
                    "i64(a) * multiplier never overflows 64-bit signed arithmetic",
                    "i64(a) * multiplier can overflow 64-bit signed arithmetic",
                );
                record_failure(
                    &res,
                    kernel.header_span.clone(),
                    Some("i64::MIN <= i64(a) * multiplier <= i64::MAX".into()),
                    "Reduce multiplier magnitude or add a `requires` bound on input range.",
                );
                obligations.push(res);
            }
            Err(e) => {
                let res = ObligationResult {
                    name: "requantize_mul_overflow".into(),
                    kind: "overflow".into(),
                    status: "unknown".into(),
                    detail: e,
                    line: kernel.header_span.line,
                    counterexample: None,
                };
                record_failure(&res, kernel.header_span.clone(), None, "Check SMT solver.");
                obligations.push(res);
            }
        }
        // Check clamped result satisfies ensures clauses.
        let shifted = format!("(bvashr (bvmul {x64} {mult_lit}) {shift_lit})");
        let biased = format!("(bvadd {shifted} {zero_lit})");
        let (lo, hi) = if kernel.output.dtype == DType::I8 { (-128, 127) } else { (0, 255) };
        let lo_l = bv_lit(lo, 64);
        let hi_l = bv_lit(hi, 64);
        let clamped_lo = format!("(ite (bvslt {biased} {lo_l}) {lo_l} {biased})");
        let clamped = format!("(ite (bvsgt {clamped_lo} {hi_l}) {hi_l} {clamped_lo})");
        for (k, ens) in kernel.ensures.iter().enumerate() {
            match encode_contract(&ens.expr, &vars, Some(&clamped), &default_sort, None) {
                Ok(goal) => match session.check_obligation(&decls, &asserts, &goal, &vars) {
                    Ok((status, model)) => {
                        let res = result_from_status(
                            format!("ensures_{k}"),
                            "contract".into(),
                            status,
                            ens.span.line,
                            model,
                            "Postcondition proven for all inputs satisfying preconditions",
                            "Postcondition violated",
                        );
                        record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Strengthen `requires` or fix the kernel/postcondition.");
                        obligations.push(res);
                    }
                    Err(e) => {
                        let res = ObligationResult {
                            name: format!("ensures_{k}"),
                            kind: "contract".into(),
                            status: "unknown".into(),
                            detail: e,
                            line: ens.span.line,
                            counterexample: None,
                        };
                        record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract syntax.");
                        obligations.push(res);
                    }
                },
                Err(e) => {
                    let res = ObligationResult {
                        name: format!("ensures_{k}"),
                        kind: "contract".into(),
                        status: "unknown".into(),
                        detail: e,
                        line: ens.span.line,
                        counterexample: None,
                    };
                    record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract expression.");
                    obligations.push(res);
                }
            }
        }
    }
    // 4. Quantized/integer matmul & reduction worst-case accumulation bounds.
    else if kernel.matmul().is_some() || kernel.reduction().is_some() {
        let out_dt = kernel.output.dtype;
        if !out_dt.float() {
            let (in_idx, other_idx, has_relu) = if let Some((a, b, act)) = kernel.matmul() {
                (a, Some(b), act)
            } else {
                let (a, b, act) = kernel.reduction().unwrap();
                (a, b, act)
            };
            let in_dt = kernel.args[in_idx].1.dtype;
            let (out_min, out_max) = out_dt.int_bounds().unwrap();
            let (in_min, in_max) = in_dt.int_bounds().unwrap();
            let count_dim = if kernel.matmul().is_some() {
                kernel.args[in_idx]
                    .1
                    .dims
                    .get(1)
                    .cloned()
                    .unwrap_or_else(|| "K".into())
            } else {
                kernel.args[in_idx]
                    .1
                    .dims
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "N".into())
            };

            let mut vars: BTreeMap<String, VarSort> = BTreeMap::new();
            for d in &dims {
                vars.insert(d.clone(), VarSort::Bv { bits: 64, signed: false });
            }
            let k_var = if count_dim.chars().all(|c| c.is_ascii_digit()) {
                count_dim.clone()
            } else {
                vars.entry(count_dim.clone())
                    .or_insert(VarSort::Bv { bits: 64, signed: false });
                count_dim.clone()
            };
            let a_el = format!("{}_elem", kernel.args[in_idx].0);
            vars.insert(a_el.clone(), VarSort::Bv { bits: in_dt.bits(), signed: in_dt.signed() });
            let b_el = other_idx.map(|bi| {
                let name = format!("{}_elem", kernel.args[bi].0);
                vars.insert(name.clone(), VarSort::Bv { bits: in_dt.bits(), signed: in_dt.signed() });
                name
            });

            let mut asserts = Vec::new();
            let dim_sort = VarSort::Bv { bits: 64, signed: false };
            for req in &kernel.requires {
                if contract_mentions_only(req, &dims) {
                    if let Ok(a) = encode_contract(&req.expr, &vars, None, &dim_sort, None) {
                        asserts.push(a);
                    }
                }
            }
            let k_expr = if count_dim.chars().all(|c| c.is_ascii_digit()) {
                bv_lit(count_dim.parse::<i128>().unwrap_or(0), 128)
            } else {
                format!("((_ zero_extend 64) {k_var})")
            };
            // Worst-case step magnitude across input dtype range.
            let (step_min, step_max) = if other_idx.is_some() {
                let candidates = [
                    in_min * in_min,
                    in_min * in_max,
                    in_max * in_min,
                    in_max * in_max,
                ];
                (*candidates.iter().min().unwrap(), *candidates.iter().max().unwrap())
            } else {
                (in_min, in_max)
            };
            let hi_acc = format!("(bvmul {} {k_expr})", bv_lit(step_max, 128));
            let lo_acc = format!("(bvmul {} {k_expr})", bv_lit(step_min, 128));
            let goal = if out_dt.signed() {
                format!(
                    "(and {} {})",
                    encode_bv_bounds(&hi_acc, 128, out_min, out_max, true),
                    encode_bv_bounds(&lo_acc, 128, out_min, out_max, true),
                )
            } else {
                encode_bv_bounds(&hi_acc, 128, out_min, out_max, false)
            };
            // Constrain k_expr to realistic allocation upper bound to avoid spurious wrap on 128-bit mul.
            let safe_k_cap = format!("(bvule {k_expr} {})", bv_lit(u32::MAX as i128, 128));
            asserts.push(safe_k_cap);
            let _ = (a_el, b_el);
            let decls = build_decls(&vars);
            match session.check_obligation(&decls, &asserts, &goal, &vars) {
                Ok((status, model)) => {
                    let res = result_from_status(
                        "accumulator_overflow".into(),
                        "overflow".into(),
                        status,
                        kernel.header_span.line,
                        model,
                        "Accumulator stays within target integer width for all valid reduction lengths",
                        "Accumulator can overflow target integer width for large reduction length",
                    );
                    record_failure(
                        &res,
                        kernel.header_span.clone(),
                        Some(format!(
                            "{out_min} <= acc({count_dim}) <= {out_max} for {} elements",
                            in_dt.name()
                        )),
                        &format!("Add a precondition such as `requires {count_dim} <= ...` to bound the reduction length."),
                    );
                    obligations.push(res);
                }
                Err(e) => {
                    let res = ObligationResult {
                        name: "accumulator_overflow".into(),
                        kind: "overflow".into(),
                        status: "unknown".into(),
                        detail: e,
                        line: kernel.header_span.line,
                        counterexample: None,
                    };
                    record_failure(&res, kernel.header_span.clone(), None, "Check SMT solver.");
                    obligations.push(res);
                }
            }

            // Check any `ensures` contracts against the worst-case accumulated output range.
            if !kernel.ensures.is_empty() {
                let mut ens_vars = vars.clone();
                let res_var = "__venom_result".to_string();
                let res_sort = VarSort::Bv { bits: 128, signed: out_dt.signed() };
                ens_vars.insert(res_var.clone(), res_sort.clone());
                let mut ens_asserts = asserts.clone();
                if has_relu && out_dt.signed() {
                    let z128 = bv_lit(0, 128);
                    let eff_lo = format!("(ite (bvslt {lo_acc} {z128}) {z128} {lo_acc})");
                    let eff_hi = format!("(ite (bvslt {hi_acc} {z128}) {z128} {hi_acc})");
                    ens_asserts.push(format!("(and (bvsle {eff_lo} {res_var}) (bvsle {res_var} {eff_hi}))"));
                } else if out_dt.signed() {
                    ens_asserts.push(format!("(and (bvsle {lo_acc} {res_var}) (bvsle {res_var} {hi_acc}))"));
                } else {
                    ens_asserts.push(format!("(and (bvule {lo_acc} {res_var}) (bvule {res_var} {hi_acc}))"));
                }
                let ens_decls = build_decls(&ens_vars);
                for (k, ens) in kernel.ensures.iter().enumerate() {
                    match encode_contract(&ens.expr, &ens_vars, Some(&res_var), &res_sort, None) {
                        Ok(ens_goal) => match session.check_obligation(&ens_decls, &ens_asserts, &ens_goal, &ens_vars) {
                            Ok((status, model)) => {
                                let res = result_from_status(
                                    format!("ensures_{k}"),
                                    "contract".into(),
                                    status,
                                    ens.span.line,
                                    model,
                                    "Postcondition holds over worst-case accumulator range",
                                    "Postcondition can be violated by accumulator output",
                                );
                                record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Strengthen `requires` bounds or adjust the postcondition.");
                                obligations.push(res);
                            }
                            Err(e) => {
                                let res = ObligationResult {
                                    name: format!("ensures_{k}"),
                                    kind: "contract".into(),
                                    status: "unknown".into(),
                                    detail: e,
                                    line: ens.span.line,
                                    counterexample: None,
                                };
                                record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract syntax.");
                                obligations.push(res);
                            }
                        },
                        Err(e) => {
                            let res = ObligationResult {
                                name: format!("ensures_{k}"),
                                kind: "contract".into(),
                                status: "unknown".into(),
                                detail: e,
                                line: ens.span.line,
                                counterexample: None,
                            };
                            record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract expression.");
                            obligations.push(res);
                        }
                    }
                }
            }
        } else {
            let has_relu = kernel
                .matmul()
                .map(|(_, _, act)| act)
                .or_else(|| kernel.reduction().map(|(_, _, act)| act))
                .unwrap_or(false);
            if !kernel.ensures.is_empty() {
                let mut ens_vars: BTreeMap<String, VarSort> = BTreeMap::new();
                let res_var = "__venom_result".to_string();
                ens_vars.insert(res_var.clone(), VarSort::Real);
                for d in &dims {
                    ens_vars.insert(d.clone(), VarSort::Real);
                }
                let mut ens_asserts = Vec::new();
                for d in &dims {
                    ens_asserts.push(format!("(>= {d} 0.0)"));
                }
                if has_relu {
                    ens_asserts.push(format!("(>= {res_var} 0.0)"));
                }
                for req in &kernel.requires {
                    if contract_mentions_only(req, &dims) {
                        if let Ok(a) = encode_contract(&req.expr, &ens_vars, None, &VarSort::Real, None) {
                            ens_asserts.push(a);
                        }
                    }
                }
                let ens_decls = build_decls(&ens_vars);
                for (k, ens) in kernel.ensures.iter().enumerate() {
                    match encode_contract(&ens.expr, &ens_vars, Some(&res_var), &VarSort::Real, None) {
                        Ok(ens_goal) => match session.check_obligation(&ens_decls, &ens_asserts, &ens_goal, &ens_vars) {
                            Ok((status, model)) => {
                                let res = result_from_status(
                                    format!("ensures_{k}"),
                                    "contract".into(),
                                    status,
                                    ens.span.line,
                                    model,
                                    "Postcondition proven under abstract real model",
                                    "Postcondition violated under abstract real model",
                                );
                                record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Strengthen `requires` or fix the postcondition.");
                                obligations.push(res);
                            }
                            Err(e) => {
                                let res = ObligationResult {
                                    name: format!("ensures_{k}"),
                                    kind: "contract".into(),
                                    status: "unknown".into(),
                                    detail: e,
                                    line: ens.span.line,
                                    counterexample: None,
                                };
                                record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract syntax.");
                                obligations.push(res);
                            }
                        },
                        Err(e) => {
                            let res = ObligationResult {
                                name: format!("ensures_{k}"),
                                kind: "contract".into(),
                                status: "unknown".into(),
                                detail: e,
                                line: ens.span.line,
                                counterexample: None,
                            };
                            record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract expression.");
                            obligations.push(res);
                        }
                    }
                }
            }
            obligations.push(ObligationResult {
                name: "float_abstract_model".into(),
                kind: "float".into(),
                status: "verified".into(),
                detail: "Floating-point accumulation uses abstract range model (no integer overflow possible)".into(),
                line: kernel.header_span.line,
                counterexample: None,
            });
        }
    }
    // 5. Elementwise integer overflow + user contracts (exact bit-vectors).
    else if !kernel.output.dtype.float() {
        let dt = kernel.output.dtype;
        let arg_bits = dt.bits();
        let signed = dt.signed();
        let work_bits = (arg_bits * 2).max(16);
        let bounds = dt.int_bounds().unwrap();

        let mut vars: BTreeMap<String, VarSort> = BTreeMap::new();
        for (name, t) in &kernel.args {
            vars.insert(name.clone(), VarSort::Bv { bits: t.dtype.bits(), signed: t.dtype.signed() });
        }
        for d in &dims {
            vars.insert(d.clone(), VarSort::Bv { bits: 64, signed: false });
        }
        let default_sort = VarSort::Bv { bits: work_bits, signed };
        let mut asserts = Vec::new();
        for req in &kernel.requires {
            match encode_contract(&req.expr, &vars, None, &default_sort, None) {
                Ok(a) => asserts.push(a),
                Err(e) => {
                    let res = ObligationResult {
                        name: "requires_encode".into(),
                        kind: "contract".into(),
                        status: "unknown".into(),
                        detail: e,
                        line: req.span.line,
                        counterexample: None,
                    };
                    record_failure(&res, req.span.clone(), Some(req.text.clone()), "Check precondition syntax/types.");
                    obligations.push(res);
                }
            }
        }

        let mut arith_obs = Vec::new();
        let result_expr = encode_expr_bv(&kernel.expr, kernel, work_bits, signed, arg_bits, &mut arith_obs, bounds);
        let decls = build_decls(&vars);

        for (ob_name, kind, goal, span) in arith_obs {
            match session.check_obligation(&decls, &asserts, &goal, &vars) {
                Ok((status, model)) => {
                    let res = result_from_status(
                        ob_name.clone(),
                        kind.clone(),
                        status,
                        span.line,
                        model,
                        "Bit-vector arithmetic proven free of overflow/underflow",
                        &format!("Integer arithmetic can overflow/underflow `{}`", dt.name()),
                    );
                    record_failure(
                        &res,
                        span,
                        Some(format!("{}::MIN <= result <= {}::MAX", dt.name(), dt.name())),
                        "Add `requires` bounds on inputs or widen the output integer type.",
                    );
                    obligations.push(res);
                }
                Err(e) => {
                    let res = ObligationResult {
                        name: ob_name,
                        kind,
                        status: "unknown".into(),
                        detail: e,
                        line: span.line,
                        counterexample: None,
                    };
                    record_failure(&res, span, None, "Check SMT solver.");
                    obligations.push(res);
                }
            }
        }

        for (k, ens) in kernel.ensures.iter().enumerate() {
            match encode_contract(&ens.expr, &vars, Some(&result_expr), &default_sort, None) {
                Ok(goal) => match session.check_obligation(&decls, &asserts, &goal, &vars) {
                    Ok((status, model)) => {
                        let res = result_from_status(
                            format!("ensures_{k}"),
                            "contract".into(),
                            status,
                            ens.span.line,
                            model,
                            "Postcondition proven for all inputs satisfying preconditions",
                            "Postcondition violated",
                        );
                        record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Strengthen `requires` or fix the kernel/postcondition.");
                        obligations.push(res);
                    }
                    Err(e) => {
                        let res = ObligationResult {
                            name: format!("ensures_{k}"),
                            kind: "contract".into(),
                            status: "unknown".into(),
                            detail: e,
                            line: ens.span.line,
                            counterexample: None,
                        };
                        record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract syntax.");
                        obligations.push(res);
                    }
                },
                Err(e) => {
                    let res = ObligationResult {
                        name: format!("ensures_{k}"),
                        kind: "contract".into(),
                        status: "unknown".into(),
                        detail: e,
                        line: ens.span.line,
                        counterexample: None,
                    };
                    record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract expression.");
                    obligations.push(res);
                }
            }
        }
    }
    // 6. Elementwise floating-point abstract real verification.
    else {
        let mut vars: BTreeMap<String, VarSort> = BTreeMap::new();
        for (name, _) in &kernel.args {
            vars.insert(name.clone(), VarSort::Real);
        }
        let default_sort = VarSort::Real;
        let mut asserts = Vec::new();
        for req in &kernel.requires {
            if let Ok(a) = encode_contract(&req.expr, &vars, None, &default_sort, None) {
                asserts.push(a);
            }
        }
        let result_expr = encode_expr_real(&kernel.expr, kernel);
        let decls = build_decls(&vars);

        let mut divisors = Vec::new();
        collect_divisors_real(&kernel.expr, kernel, &mut divisors);
        if !divisors.is_empty() {
            for (k, d) in divisors.iter().enumerate() {
                let goal = format!("(not (= {d} 0.0))");
                match session.check_obligation(&decls, &asserts, &goal, &vars) {
                    Ok((status, model)) => {
                        let res = result_from_status(
                            format!("div_nonzero_{k}"),
                            "float".into(),
                            status,
                            kernel.header_span.line,
                            model,
                            "Divisor proven non-zero under preconditions",
                            "Floating-point division by zero is possible",
                        );
                        record_failure(
                            &res,
                            kernel.header_span.clone(),
                            Some(format!("{d} != 0")),
                            "Add a `requires` precondition guaranteeing a non-zero divisor.",
                        );
                        obligations.push(res);
                    }
                    Err(e) => {
                        let res = ObligationResult {
                            name: format!("div_nonzero_{k}"),
                            kind: "float".into(),
                            status: "unknown".into(),
                            detail: e,
                            line: kernel.header_span.line,
                            counterexample: None,
                        };
                        record_failure(&res, kernel.header_span.clone(), None, "Check SMT solver.");
                        obligations.push(res);
                    }
                }
            }
        }

        for (k, ens) in kernel.ensures.iter().enumerate() {
            match encode_contract(&ens.expr, &vars, Some(&result_expr), &default_sort, None) {
                Ok(goal) => match session.check_obligation(&decls, &asserts, &goal, &vars) {
                    Ok((status, model)) => {
                        let res = result_from_status(
                            format!("ensures_{k}"),
                            "contract".into(),
                            status,
                            ens.span.line,
                            model,
                            "Postcondition proven under abstract real model",
                            "Postcondition violated under abstract real model",
                        );
                        record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Strengthen `requires` or fix the kernel/postcondition.");
                        obligations.push(res);
                    }
                    Err(e) => {
                        let res = ObligationResult {
                            name: format!("ensures_{k}"),
                            kind: "contract".into(),
                            status: "unknown".into(),
                            detail: e,
                            line: ens.span.line,
                            counterexample: None,
                        };
                        record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract syntax.");
                        obligations.push(res);
                    }
                },
                Err(e) => {
                    let res = ObligationResult {
                        name: format!("ensures_{k}"),
                        kind: "contract".into(),
                        status: "unknown".into(),
                        detail: e,
                        line: ens.span.line,
                        counterexample: None,
                    };
                    record_failure(&res, ens.span.clone(), Some(ens.text.clone()), "Check contract expression.");
                    obligations.push(res);
                }
            }
        }

        if obligations.iter().all(|o| o.kind != "float") {
            obligations.push(ObligationResult {
                name: "float_abstract_model".into(),
                kind: "float".into(),
                status: "verified".into(),
                detail: "Floating-point kernel uses abstract real bounds model (no IEEE-754 bit-blast timeout)".into(),
                line: kernel.header_span.line,
                counterexample: None,
            });
        }
    }

    let verified = obligations.iter().all(|o| o.status == "verified");
    let report = VerificationReport {
        solver: session.solver_name.clone(),
        mode: mode_name.into(),
        verified,
        elapsed_ms: started.elapsed().as_millis(),
        obligations,
        float_model: "abstract-real".into(),
    };

    if let Some(diag) = first_failure {
        Err((report, diag))
    } else {
        Ok(report)
    }
}
