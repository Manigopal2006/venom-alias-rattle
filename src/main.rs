use std::{env, fs, process::{self, Command}};

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, PartialEq)]
enum Type { F32, F64 }

impl Type {
    fn c(&self) -> &'static str {
        match self { Self::F32 => "float", Self::F64 => "double" }
    }
}

fn tokens(source: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for line in source.lines() {
        let mut chars = line.split("//").next().unwrap_or("").chars().peekable();
        while let Some(c) = chars.next() {
            if c.is_whitespace() { continue; }
            if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
                let mut s = String::from(c);
                while chars.peek().is_some_and(|x| x.is_ascii_alphanumeric() || *x == '_' || *x == '.') {
                    s.push(chars.next().unwrap());
                }
                out.push(s);
            } else if c == '-' && chars.peek() == Some(&'>') {
                chars.next(); out.push("->".into());
            } else if "(),:[]=+-*/".contains(c) {
                out.push(c.to_string());
            } else { return Err(format!("Unexpected character {c:?}")); }
        }
    }
    Ok(out)
}

struct Parser { tokens: Vec<String>, pos: usize, args: Vec<String> }
impl Parser {
    fn peek(&self) -> &str { self.tokens.get(self.pos).map(String::as_str).unwrap_or("") }
    fn take(&mut self) -> Result<String> {
        if self.pos >= self.tokens.len() { return Err("Unexpected end of source".into()); }
        let s = self.tokens[self.pos].clone(); self.pos += 1; Ok(s)
    }
    fn expect(&mut self, expected: &str) -> Result<()> {
        let got = self.take()?;
        if got != expected { return Err(format!("Expected {expected}, got {got}")); }
        Ok(())
    }
    fn identifier(&mut self) -> Result<String> {
        let s = self.take()?;
        if !s.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            || !s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            || s.starts_with("venom_") {
            return Err(format!("Invalid name {s}"));
        }
        Ok(s)
    }
    fn ty(&mut self) -> Result<Type> {
        let t = match self.take()?.as_str() {
            "f32" => Type::F32, "f64" => Type::F64,
            x => return Err(format!("Unsupported type {x}")),
        };
        self.expect("[")?; self.expect("]")?; Ok(t)
    }
    fn atom(&mut self) -> Result<String> {
        if self.peek() == "-" {
            self.take()?; return Ok(format!("(-{})", self.atom()?));
        }
        if self.peek() == "(" {
            self.take()?; let x = self.expr(0)?; self.expect(")")?; return Ok(format!("({x})"));
        }
        let s = self.take()?;
        if let Some(index) = self.args.iter().position(|a| a == &s) {
            return Ok(format!("venom_arg{index}[venom_i]"));
        }
        if s.parse::<f64>().is_ok_and(|v| v.is_finite()) && s.chars().all(|c| c.is_ascii_digit() || c == '.') {
            let value = s.parse::<f64>().unwrap();
            return Ok(format!("((venom_t)({value:e}))"));
        }
        Err(format!("Unknown expression {s}"))
    }
    fn expr(&mut self, min: u8) -> Result<String> {
        let mut lhs = self.atom()?;
        loop {
            let prec = match self.peek() { "+" | "-" => 1, "*" | "/" => 2, _ => break };
            if prec < min { break; }
            let op = self.take()?;
            let rhs = self.expr(prec + 1)?;
            lhs = format!("({lhs} {op} {rhs})");
        }
        Ok(lhs)
    }
    fn kernel(&mut self) -> Result<String> {
        self.expect("kernel")?;
        let name = self.identifier()?;
        self.expect("(")?;
        let mut ty = None;
        if self.peek() == ")" { return Err("At least one input is required".into()); }
        loop {
            let arg = self.identifier()?;
            if self.args.contains(&arg) { return Err(format!("Duplicate input {arg}")); }
            self.args.push(arg);
            self.expect(":")?;
            let t = self.ty()?;
            if ty.as_ref().is_some_and(|old| old != &t) { return Err("Input types must match".into()); }
            ty = Some(t);
            if self.peek() != "," { break; }
            self.take()?;
        }
        self.expect(")")?; self.expect("->")?;
        let result_ty = self.ty()?;
        if ty.as_ref() != Some(&result_ty) { return Err("Output type must match inputs".into()); }
        self.expect("=")?;
        let expr = self.expr(0)?;
        if !self.peek().is_empty() { return Err(format!("Unexpected token {}", self.peek())); }
        let args = self.args.iter().enumerate().map(|(i, _)| format!("const venom_t *venom_arg{i}")).collect::<Vec<_>>().join(", ");
        Ok(format!("#include <stddef.h>\ntypedef {} venom_t;\nvoid venom_kernel({args}, venom_t *venom_out, size_t venom_n) {{\n  for (size_t venom_i = 0; venom_i < venom_n; ++venom_i) venom_out[venom_i] = {expr};\n}}\n/* {name} */\n", result_ty.c()))
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 { return Err("Usage: venomc INPUT.vm OUTPUT.dylib".into()); }
    let source = fs::read_to_string(&args[1]).map_err(|e| e.to_string())?;
    let mut parser = Parser { tokens: tokens(&source)?, pos: 0, args: Vec::new() };
    let c = parser.kernel()?;
    let tmp = std::env::temp_dir().join(format!("venom-{}-{}.c", process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos()));
    fs::write(&tmp, c).map_err(|e| e.to_string())?;
    let status = Command::new("cc").arg(if cfg!(target_os = "macos") { "-dynamiclib" } else { "-shared" })
        .args(["-O2", "-fPIC", "-x", "c"]).arg(&tmp).arg("-o").arg(&args[2]).status();
    let _ = fs::remove_file(&tmp);
    let status = status.map_err(|e| format!("Could not start C compiler: {e}"))?;
    if !status.success() { return Err(format!("C compiler exited with {status}")); }
    Ok(())
}

fn main() {
    if let Err(e) = run() { eprintln!("venomc: {e}"); process::exit(1); }
}
