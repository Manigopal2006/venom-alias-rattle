use serde_json::{json, Value};

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType { F32, F64, I8, I16, I32, I64, U8, U16, U32 }

impl DType {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "f32" => Self::F32, "f64" => Self::F64, "i8" => Self::I8,
            "i16" => Self::I16, "i32" => Self::I32, "i64" => Self::I64,
            "u8" => Self::U8, "u16" => Self::U16, "u32" => Self::U32,
            _ => return Err(format!("Unknown type {s}")),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32", Self::F64 => "f64", Self::I8 => "i8",
            Self::I16 => "i16", Self::I32 => "i32", Self::I64 => "i64",
            Self::U8 => "u8", Self::U16 => "u16", Self::U32 => "u32",
        }
    }
    pub fn float(self) -> bool { matches!(self, Self::F32 | Self::F64) }
    pub fn signed(self) -> bool { !matches!(self, Self::U8 | Self::U16 | Self::U32) }
}

#[derive(Clone, Debug)]
pub struct TensorType { pub dtype: DType, pub dims: Vec<String> }

#[derive(Clone, Debug)]
pub enum Expr {
    Arg(usize), Number(f64), Neg(Box<Expr>),
    Binary(char, Box<Expr>, Box<Expr>), Relu(Box<Expr>), Matmul(usize, usize),
    Sum(usize), Dot(usize, usize), Requantize(usize, i64, i64, i64),
}

impl Expr {
    fn description(&self) -> Value {
        match self {
            Self::Arg(i) => json!(["arg", i]),
            Self::Number(n) => json!(["number", n]),
            Self::Neg(x) => json!(["neg", x.description()]),
            Self::Binary(op, a, b) => json!([op.to_string(), a.description(), b.description()]),
            Self::Relu(x) => json!(["relu", x.description()]),
            Self::Matmul(a,b) => json!(["matmul", a, b]),
            Self::Sum(a) => json!(["sum", a]),
            Self::Dot(a,b) => json!(["dot", a, b]),
            Self::Requantize(a,m,s,z) => json!(["requantize", a, m, s, z]),
        }
    }
}

pub struct Kernel {
    pub name: String,
    pub args: Vec<(String, TensorType)>,
    pub output: TensorType,
    pub expr: Expr,
}

impl Kernel {
    pub fn matmul(&self) -> Option<(usize, usize, bool)> {
        match &self.expr {
            Expr::Matmul(a, b) => Some((*a, *b, false)),
            Expr::Relu(inner) => match **inner {
                Expr::Matmul(a, b) => Some((a, b, true)), _ => None,
            },
            _ => None,
        }
    }
    pub fn description(&self) -> Value {
        let args: Vec<_> = self.args.iter().map(|(name, t)|
            json!({"name": name, "dtype": t.dtype.name(), "dims": t.dims})).collect();
        let reduction = match self.reduction() {
            Some((a, b, _)) => Some(json!({"a": a, "b": b})), None => None,
        };
        json!({"name": self.name, "args": args,
            "output": {"dtype": self.output.dtype.name(), "dims": self.output.dims},
            "matmul": self.matmul().map(|(a,b,_)| vec![a,b]), "reduction": reduction,
            "expression": self.expr.description()})
    }
    pub fn reduction(&self) -> Option<(usize, Option<usize>, bool)> {
        fn inner(e: &Expr, activation: bool) -> Option<(usize, Option<usize>, bool)> {
            match e {
                Expr::Sum(a) => Some((*a, None, activation)),
                Expr::Dot(a,b) => Some((*a, Some(*b), activation)),
                Expr::Relu(x) if !activation => inner(x, true),
                _ => None,
            }
        }
        inner(&self.expr, false)
    }
}

struct Parser { tokens: Vec<String>, pos: usize, args: Vec<String>, loop_index: Option<String> }
impl Parser {
    fn peek(&self) -> &str { self.tokens.get(self.pos).map(String::as_str).unwrap_or("") }
    fn take(&mut self) -> Result<String> {
        let s = self.tokens.get(self.pos).cloned().ok_or("Unexpected end of source")?;
        self.pos += 1; Ok(s)
    }
    fn expect(&mut self, s: &str) -> Result<()> {
        let got = self.take()?;
        if got == s { Ok(()) } else { Err(format!("Expected {s}, got {got}")) }
    }
    fn ident(&mut self) -> Result<String> {
        let s = self.take()?;
        if !s.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            || !s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(format!("Invalid name {s}"));
        }
        Ok(s)
    }
    fn ty(&mut self) -> Result<TensorType> {
        let dtype = DType::parse(&self.take()?)?;
        self.expect("[")?;
        let mut dims = Vec::new();
        if self.peek() != "]" {
            loop {
                let dim = self.take()?;
                if !(dim.chars().all(|c| c.is_ascii_digit())
                    || (dim.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                    && dim.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))) {
                    return Err(format!("Invalid dimension {dim}"));
                }
                dims.push(dim);
                if self.peek() != "," { break; }
                self.take()?;
            }
        }
        self.expect("]")?;
        Ok(TensorType { dtype, dims })
    }
    fn arg(&self, s: &str) -> Result<usize> {
        self.args.iter().position(|a| a == s).ok_or_else(|| format!("Unknown input {s}"))
    }
    fn integer(&mut self) -> Result<i64> {
        let negative = self.peek() == "-";
        if negative { self.take()?; }
        let value = self.take()?.parse::<i64>().map_err(|_| "Expected integer constant")?;
        if negative { value.checked_neg().ok_or_else(|| "Integer constant out of range".into()) }
        else { Ok(value) }
    }
    fn atom(&mut self) -> Result<Expr> {
        if self.peek() == "-" { self.take()?; return Ok(Expr::Neg(Box::new(self.atom()?))); }
        if self.peek() == "(" {
            self.take()?; let e = self.expr(0)?; self.expect(")")?; return Ok(e);
        }
        let s = self.take()?;
        if s == "relu" && self.peek() == "(" {
            self.take()?; let e = self.expr(0)?; self.expect(")")?;
            return Ok(Expr::Relu(Box::new(e)));
        }
        if s == "matmul" && self.peek() == "(" {
            self.take()?; let a = self.take()?; self.expect(",")?;
            let b = self.take()?; self.expect(")")?;
            return Ok(Expr::Matmul(self.arg(&a)?, self.arg(&b)?));
        }
        if s == "sum" && self.peek() == "(" {
            self.take()?; let a = self.take()?; self.expect(")")?;
            return Ok(Expr::Sum(self.arg(&a)?));
        }
        if s == "dot" && self.peek() == "(" {
            self.take()?; let a = self.take()?; self.expect(",")?;
            let b = self.take()?; self.expect(")")?;
            return Ok(Expr::Dot(self.arg(&a)?, self.arg(&b)?));
        }
        if s == "requantize" && self.peek() == "(" {
            self.take()?; let a = self.take()?; self.expect(",")?;
            let multiplier = self.integer()?; self.expect(",")?;
            let shift = self.integer()?; self.expect(",")?;
            let zero = self.integer()?; self.expect(")")?;
            return Ok(Expr::Requantize(self.arg(&a)?, multiplier, shift, zero));
        }
        if let Ok(i) = self.arg(&s) {
            if let Some(index) = self.loop_index.clone() {
                self.expect("[")?; self.expect(&index)?; self.expect("]")?;
            }
            return Ok(Expr::Arg(i));
        }
        if let Ok(v) = s.parse::<f64>() {
            if v.is_finite() { return Ok(Expr::Number(v)); }
        }
        Err(format!("Unknown expression {s}"))
    }
    fn expr(&mut self, min: u8) -> Result<Expr> {
        let mut lhs = self.atom()?;
        loop {
            let prec = match self.peek() { "+" | "-" => 1, "*" | "/" => 2, _ => break };
            if prec < min { break; }
            let op = self.take()?.chars().next().unwrap();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.expr(prec + 1)?));
        }
        Ok(lhs)
    }
    fn kernel(&mut self) -> Result<Kernel> {
        self.expect("kernel")?; let name = self.ident()?; self.expect("(")?;
        let mut args = Vec::new();
        loop {
            let arg = self.ident()?;
            if self.args.contains(&arg) { return Err(format!("Duplicate input {arg}")); }
            self.args.push(arg.clone()); self.expect(":")?;
            args.push((arg, self.ty()?));
            if self.peek() != "," { break; }
            self.take()?;
        }
        self.expect(")")?; self.expect("->")?; let output = self.ty()?;
        let expr = if self.peek() == "{" {
            self.take()?; self.expect("for")?;
            let index = self.ident()?;
            self.expect("in")?; self.expect("indices")?; self.expect("(")?;
            let input = self.take()?; self.arg(&input)?; self.expect(")")?;
            self.expect("{")?; self.expect("out")?; self.expect("[")?;
            self.expect(&index)?; self.expect("]")?; self.expect("=")?;
            self.loop_index = Some(index);
            let expr = self.expr(0)?;
            self.expect("}")?; self.expect("}")?;
            expr
        } else {
            self.expect("=")?; self.expr(0)?
        };
        if !self.peek().is_empty() { return Err(format!("Unexpected token {}", self.peek())); }
        let k = Kernel { name, args, output, expr };
        if self.loop_index.is_some() && (k.matmul().is_some() || k.reduction().is_some()) {
            return Err("Indexed loops require an elementwise expression".into());
        }
        if let Some((a,b,_)) = k.matmul() {
            let t = k.args[a].1.dtype;
            if k.args[b].1.dtype != t { return Err("matmul input types must match".into()); }
            if k.output.dtype != t && !(matches!(t, DType::I8 | DType::I16 | DType::U8 | DType::U16) && k.output.dtype == DType::I32) {
                return Err("matmul output must match inputs or use i32 for narrow integers".into());
            }
            for i in [a,b] {
                if !k.args[i].1.dims.is_empty() && k.args[i].1.dims.len() != 2 {
                    return Err("matmul requires rank two inputs".into());
                }
            }
            if !k.output.dims.is_empty() && k.output.dims.len() != 2 {
                return Err("matmul requires rank two output".into());
            }
        } else if let Some((a,b,_)) = k.reduction() {
            let t = k.args[a].1.dtype;
            if b.is_some_and(|i| k.args[i].1.dtype != t) {
                return Err("dot input types must match".into());
            }
            if k.output.dtype != t && !(matches!(t, DType::I8 | DType::I16 | DType::U8 | DType::U16) && k.output.dtype == DType::I32) {
                return Err("Reduction output must match input or use i32 for narrow integers".into());
            }
            if !k.output.dims.is_empty() { return Err("Reduction output must be scalar []".into()); }
        } else if let Expr::Requantize(a, multiplier, shift, zero) = &k.expr {
            if k.args[*a].1.dtype != DType::I32
                || !matches!(k.output.dtype, DType::I8 | DType::U8)
                || !((i32::MIN as i64)..=(i32::MAX as i64)).contains(multiplier)
                || !(0..=62).contains(shift) || !(-128..=255).contains(zero) {
                return Err("requantize expects i32 input, i8 or u8 output, an i32 multiplier, shift 0 to 62 and an 8 bit zero point".into());
            }
        } else {
            fn check(e: &Expr) -> bool {
                match e {
                    Expr::Matmul(..) | Expr::Sum(..) | Expr::Dot(..) | Expr::Requantize(..) => false,
                    Expr::Neg(x) | Expr::Relu(x) => check(x),
                    Expr::Binary(_,a,b) => check(a) && check(b),
                    _ => true,
                }
            }
            if !check(&k.expr) { return Err("matmul must be the result or inside relu".into()); }
            if k.args.iter().any(|(_,t)| t.dtype != k.output.dtype) {
                return Err("Elementwise input and output types must match".into());
            }
            fn integer_expr(e: &Expr) -> bool {
                match e {
                    Expr::Number(n) => n.fract() == 0.0,
                    Expr::Binary('/', _, _) => false,
                    Expr::Binary(_, a, b) => integer_expr(a) && integer_expr(b),
                    Expr::Neg(x) | Expr::Relu(x) => integer_expr(x),
                    _ => true,
                }
            }
            if !k.output.dtype.float() && !integer_expr(&k.expr) {
                return Err("Integer expressions require whole constants and do not support division".into());
            }
        }
        Ok(k)
    }
}

pub fn parse(source: &str) -> Result<Kernel> {
    let mut tokens = Vec::new();
    for line in source.lines() {
        let mut chars = line.split("//").next().unwrap_or("").chars().peekable();
        while let Some(c) = chars.next() {
            if c.is_whitespace() { continue; }
            if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
                let mut s = c.to_string();
                while chars.peek().is_some_and(|x| x.is_ascii_alphanumeric() || *x == '_' || *x == '.') {
                    s.push(chars.next().unwrap());
                }
                tokens.push(s);
            } else if c == '-' && chars.peek() == Some(&'>') {
                chars.next(); tokens.push("->".into());
            } else if "(),:[]=+-*/{}".contains(c) { tokens.push(c.to_string()); }
            else { return Err(format!("Unexpected character {c:?}")); }
        }
    }
    Parser { tokens, pos: 0, args: Vec::new(), loop_index: None }.kernel()
}
