use crate::diagnostics::{Diagnostic, Span};
use serde_json::{json, Value};

type PResult<T> = std::result::Result<T, Diagnostic>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
}

impl DType {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "f32" => Self::F32,
            "f64" => Self::F64,
            "i8" => Self::I8,
            "i16" => Self::I16,
            "i32" => Self::I32,
            "i64" => Self::I64,
            "u8" => Self::U8,
            "u16" => Self::U16,
            "u32" => Self::U32,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
        }
    }

    pub fn float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub fn signed(self) -> bool {
        !matches!(self, Self::U8 | Self::U16 | Self::U32)
    }

    pub fn bits(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::F64 => 64,
        }
    }

    pub fn byte_width(self) -> usize {
        (self.bits() / 8) as usize
    }

    pub fn int_bounds(self) -> Option<(i128, i128)> {
        match self {
            Self::I8 => Some((i8::MIN as i128, i8::MAX as i128)),
            Self::I16 => Some((i16::MIN as i128, i16::MAX as i128)),
            Self::I32 => Some((i32::MIN as i128, i32::MAX as i128)),
            Self::I64 => Some((i64::MIN as i128, i64::MAX as i128)),
            Self::U8 => Some((0, u8::MAX as i128)),
            Self::U16 => Some((0, u16::MAX as i128)),
            Self::U32 => Some((0, u32::MAX as i128)),
            Self::F32 | Self::F64 => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorType {
    pub dtype: DType,
    pub dims: Vec<String>,
}

#[derive(Clone, Debug)]
pub enum Expr {
    Arg(usize),
    Number(f64),
    Neg(Box<Expr>),
    Binary(char, Box<Expr>, Box<Expr>),
    Relu(Box<Expr>),
    Matmul(usize, usize),
    Sum(usize),
    Dot(usize, usize),
    Requantize(usize, i64, i64, i64),
    Unsafe(Box<Expr>, Span),
}

impl Expr {
    fn description(&self) -> Value {
        match self {
            Self::Arg(i) => json!(["arg", i]),
            Self::Number(n) => json!(["number", n]),
            Self::Neg(x) => json!(["neg", x.description()]),
            Self::Binary(op, a, b) => json!([op.to_string(), a.description(), b.description()]),
            Self::Relu(x) => json!(["relu", x.description()]),
            Self::Matmul(a, b) => json!(["matmul", a, b]),
            Self::Sum(a) => json!(["sum", a]),
            Self::Dot(a, b) => json!(["dot", a, b]),
            Self::Requantize(a, m, s, z) => json!(["requantize", a, m, s, z]),
            Self::Unsafe(x, _) => x.description(),
        }
    }

    pub fn contains_unsafe(&self) -> bool {
        match self {
            Self::Unsafe(..) => true,
            Self::Neg(x) | Self::Relu(x) => x.contains_unsafe(),
            Self::Binary(_, a, b) => a.contains_unsafe() || b.contains_unsafe(),
            _ => false,
        }
    }

    pub fn strip_unsafe(&self) -> &Expr {
        match self {
            Self::Unsafe(inner, _) => inner.strip_unsafe(),
            other => other,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    #[allow(dead_code)]
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

#[derive(Clone, Debug)]
pub enum ContractArith {
    Var(String),
    Int(i128),
    Float(f64),
    Neg(Box<ContractArith>),
    Binary(char, Box<ContractArith>, Box<ContractArith>),
}

#[derive(Clone, Debug)]
pub enum ContractExpr {
    Bool(bool),
    IsFinite(ContractArith),
    IsNan(ContractArith),
    Not(Box<ContractExpr>),
    And(Box<ContractExpr>, Box<ContractExpr>),
    Or(Box<ContractExpr>, Box<ContractExpr>),
    Cmp(CmpOp, ContractArith, ContractArith),
}

#[derive(Clone, Debug)]
pub struct Contract {
    pub expr: ContractExpr,
    pub text: String,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct Kernel {
    pub name: String,
    pub const_params: Vec<String>,
    pub args: Vec<(String, TensorType)>,
    pub output: TensorType,
    pub expr: Expr,
    pub requires: Vec<Contract>,
    pub ensures: Vec<Contract>,
    pub invariants: Vec<Contract>,
    pub loop_index: Option<String>,
    pub loop_input: Option<usize>,
    pub uses_unsafe: bool,
    pub header_span: Span,
}

impl Kernel {
    pub fn matmul(&self) -> Option<(usize, usize, bool)> {
        match self.expr.strip_unsafe() {
            Expr::Matmul(a, b) => Some((*a, *b, false)),
            Expr::Relu(inner) => match inner.strip_unsafe() {
                Expr::Matmul(a, b) => Some((*a, *b, true)),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn reduction(&self) -> Option<(usize, Option<usize>, bool)> {
        fn inner(e: &Expr, activation: bool) -> Option<(usize, Option<usize>, bool)> {
            match e.strip_unsafe() {
                Expr::Sum(a) => Some((*a, None, activation)),
                Expr::Dot(a, b) => Some((*a, Some(*b), activation)),
                Expr::Relu(x) if !activation => inner(x, true),
                _ => None,
            }
        }
        inner(&self.expr, false)
    }

    pub fn description(&self) -> Value {
        let args: Vec<_> = self
            .args
            .iter()
            .map(|(name, t)| {
                json!({
                    "name": name,
                    "dtype": t.dtype.name(),
                    "dims": t.dims,
                    "elem_bytes": t.dtype.byte_width(),
                    "permissions": 0x01u8,
                })
            })
            .collect();
        let reduction = match self.reduction() {
            Some((a, b, _)) => Some(json!({"a": a, "b": b})),
            None => None,
        };
        let reqs: Vec<_> = self.requires.iter().map(|c| c.text.clone()).collect();
        let enss: Vec<_> = self.ensures.iter().map(|c| c.text.clone()).collect();
        let invs: Vec<_> = self.invariants.iter().map(|c| c.text.clone()).collect();
        json!({
            "name": self.name,
            "const_params": self.const_params,
            "args": args,
            "output": {
                "dtype": self.output.dtype.name(),
                "dims": self.output.dims,
                "elem_bytes": self.output.dtype.byte_width(),
                "permissions": 0x03u8,
            },
            "matmul": self.matmul().map(|(a, b, _)| vec![a, b]),
            "reduction": reduction,
            "expression": self.expr.description(),
            "requires": reqs,
            "ensures": enss,
            "invariants": invs,
            "uses_unsafe": self.uses_unsafe,
            "has_loop": self.loop_index.is_some(),
        })
    }
}

#[derive(Clone, Debug)]
struct Token {
    text: String,
    span: Span,
}

fn tokenize(source: &str, file: &str) -> PResult<Vec<Token>> {
    let mut tokens = Vec::new();
    for (line_idx, raw_line) in source.lines().enumerate() {
        let line_num = line_idx + 1;
        let line = raw_line.split("//").next().unwrap_or("");
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c.is_whitespace() {
                i += 1;
                continue;
            }
            let start_col = i + 1;
            if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
                let mut s = String::new();
                while i < chars.len()
                    && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.')
                {
                    s.push(chars[i]);
                    i += 1;
                }
                tokens.push(Token {
                    text: s,
                    span: Span::new(line_num, start_col, i + 1),
                });
                continue;
            }
            let two = if i + 1 < chars.len() {
                Some((c, chars[i + 1]))
            } else {
                None
            };
            if let Some((a, b)) = two {
                let pair = match (a, b) {
                    ('-', '>') => Some("->"),
                    ('&', '&') => Some("&&"),
                    ('|', '|') => Some("||"),
                    ('=', '=') => Some("=="),
                    ('!', '=') => Some("!="),
                    ('<', '=') => Some("<="),
                    ('>', '=') => Some(">="),
                    _ => None,
                };
                if let Some(op) = pair {
                    i += 2;
                    tokens.push(Token {
                        text: op.into(),
                        span: Span::new(line_num, start_col, i + 1),
                    });
                    continue;
                }
            }
            if "(),:[]=+-*/{}%<>!;".contains(c) {
                i += 1;
                tokens.push(Token {
                    text: c.to_string(),
                    span: Span::new(line_num, start_col, i + 1),
                });
            } else {
                return Err(Diagnostic::error(
                    "E001",
                    format!("Unexpected character {c:?}"),
                    file,
                    Span::new(line_num, start_col, start_col + 1),
                ));
            }
        }
    }
    Ok(tokens)
}

struct Parser<'a> {
    tokens: Vec<Token>,
    pos: usize,
    args: Vec<String>,
    loop_index: Option<String>,
    file: &'a str,
    source: &'a str,
}

impl<'a> Parser<'a> {
    fn peek_tok(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn peek(&self) -> &str {
        self.peek_tok().map(|t| t.text.as_str()).unwrap_or("")
    }

    fn peek_at(&self, offset: usize) -> &str {
        self.tokens
            .get(self.pos + offset)
            .map(|t| t.text.as_str())
            .unwrap_or("")
    }

    fn cur_span(&self) -> Span {
        if let Some(tok) = self.peek_tok() {
            tok.span.clone()
        } else if let Some(last) = self.tokens.last() {
            Span::new(last.span.line, last.span.end_col, last.span.end_col + 1)
        } else {
            Span::line_only(1)
        }
    }

    fn err(&self, code: &'static str, msg: impl Into<String>, span: Span) -> Diagnostic {
        Diagnostic::error(code, msg, self.file, span)
    }

    fn take_tok(&mut self) -> PResult<Token> {
        let tok = self
            .tokens
            .get(self.pos)
            .cloned()
            .ok_or_else(|| self.err("E002", "Unexpected end of source", self.cur_span()))?;
        self.pos += 1;
        Ok(tok)
    }

    fn take(&mut self) -> PResult<String> {
        Ok(self.take_tok()?.text)
    }

    fn expect(&mut self, expected: &str) -> PResult<Span> {
        let tok = self.take_tok()?;
        if tok.text == expected {
            Ok(tok.span)
        } else {
            Err(self.err(
                "E003",
                format!("Expected `{expected}`, got `{}`", tok.text),
                tok.span,
            ))
        }
    }

    fn ident(&mut self) -> PResult<(String, Span)> {
        let tok = self.take_tok()?;
        let s = &tok.text;
        let valid = s
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !valid {
            return Err(self.err("E004", format!("Invalid identifier `{s}`"), tok.span));
        }
        Ok((tok.text, tok.span))
    }

    fn dims(&mut self) -> PResult<Vec<String>> {
        self.expect("[")?;
        let mut dims = Vec::new();
        if self.peek() != "]" {
            loop {
                let tok = self.take_tok()?;
                let dim = &tok.text;
                let ok = dim.chars().all(|c| c.is_ascii_digit())
                    || (dim
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                        && dim.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
                if !ok {
                    return Err(self.err("E005", format!("Invalid dimension `{dim}`"), tok.span));
                }
                dims.push(tok.text);
                if self.peek() != "," {
                    break;
                }
                self.take()?;
            }
        }
        self.expect("]")?;
        Ok(dims)
    }

    fn ty(&mut self) -> PResult<TensorType> {
        if self.peek() == "Tensor" {
            self.take()?;
            self.expect("<")?;
            let dt_tok = self.take_tok()?;
            let dtype = DType::parse(&dt_tok.text)
                .ok_or_else(|| self.err("E006", format!("Unknown type `{}`", dt_tok.text), dt_tok.span))?;
            self.expect(",")?;
            let dims = self.dims()?;
            self.expect(">")?;
            return Ok(TensorType { dtype, dims });
        }
        let dt_tok = self.take_tok()?;
        let dtype = DType::parse(&dt_tok.text)
            .ok_or_else(|| self.err("E006", format!("Unknown type `{}`", dt_tok.text), dt_tok.span))?;
        let dims = self.dims()?;
        Ok(TensorType { dtype, dims })
    }

    fn arg(&self, s: &str, span: &Span) -> PResult<usize> {
        self.args
            .iter()
            .position(|a| a == s)
            .ok_or_else(|| self.err("E007", format!("Unknown input `{s}`"), span.clone()))
    }

    fn integer(&mut self) -> PResult<i64> {
        let negative = self.peek() == "-";
        if negative {
            self.take()?;
        }
        let tok = self.take_tok()?;
        let value = tok
            .text
            .parse::<i64>()
            .map_err(|_| self.err("E008", "Expected integer constant", tok.span.clone()))?;
        if negative {
            value
                .checked_neg()
                .ok_or_else(|| self.err("E008", "Integer constant out of range", tok.span))
        } else {
            Ok(value)
        }
    }

    fn atom(&mut self) -> PResult<Expr> {
        if self.peek() == "-" {
            self.take()?;
            return Ok(Expr::Neg(Box::new(self.atom()?)));
        }
        if self.peek() == "unsafe" && self.peek_at(1) == "{" {
            let start = self.take_tok()?.span;
            self.expect("{")?;
            let inner = self.expr(0)?;
            let end = self.expect("}")?;
            let span = Span::new(start.line, start.col, end.end_col);
            return Ok(Expr::Unsafe(Box::new(inner), span));
        }
        if self.peek() == "(" {
            self.take()?;
            let e = self.expr(0)?;
            self.expect(")")?;
            return Ok(e);
        }
        let tok = self.take_tok()?;
        let s = tok.text.as_str();
        if s == "relu" && self.peek() == "(" {
            self.take()?;
            let e = self.expr(0)?;
            self.expect(")")?;
            return Ok(Expr::Relu(Box::new(e)));
        }
        if s == "matmul" && self.peek() == "(" {
            self.take()?;
            let a = self.take_tok()?;
            self.expect(",")?;
            let b = self.take_tok()?;
            self.expect(")")?;
            return Ok(Expr::Matmul(
                self.arg(&a.text, &a.span)?,
                self.arg(&b.text, &b.span)?,
            ));
        }
        if s == "sum" && self.peek() == "(" {
            self.take()?;
            let a = self.take_tok()?;
            self.expect(")")?;
            return Ok(Expr::Sum(self.arg(&a.text, &a.span)?));
        }
        if s == "dot" && self.peek() == "(" {
            self.take()?;
            let a = self.take_tok()?;
            self.expect(",")?;
            let b = self.take_tok()?;
            self.expect(")")?;
            return Ok(Expr::Dot(
                self.arg(&a.text, &a.span)?,
                self.arg(&b.text, &b.span)?,
            ));
        }
        if s == "requantize" && self.peek() == "(" {
            self.take()?;
            let a = self.take_tok()?;
            self.expect(",")?;
            let multiplier = self.integer()?;
            self.expect(",")?;
            let shift = self.integer()?;
            self.expect(",")?;
            let zero = self.integer()?;
            self.expect(")")?;
            return Ok(Expr::Requantize(
                self.arg(&a.text, &a.span)?,
                multiplier,
                shift,
                zero,
            ));
        }
        if let Ok(i) = self.arg(s, &tok.span) {
            if let Some(index) = self.loop_index.clone() {
                self.expect("[")?;
                let idx_tok = self.take_tok()?;
                if idx_tok.text != index {
                    return Err(self.err(
                        "E009",
                        format!("Expected loop index `{index}`, got `{}`", idx_tok.text),
                        idx_tok.span,
                    ));
                }
                self.expect("]")?;
            }
            return Ok(Expr::Arg(i));
        }
        if let Ok(v) = s.parse::<f64>() {
            if v.is_finite() {
                return Ok(Expr::Number(v));
            }
        }
        Err(self.err("E010", format!("Unknown expression `{s}`"), tok.span))
    }

    fn expr(&mut self, min: u8) -> PResult<Expr> {
        let mut lhs = self.atom()?;
        loop {
            let prec = match self.peek() {
                "+" | "-" => 1,
                "*" | "/" => 2,
                _ => break,
            };
            if prec < min {
                break;
            }
            let op = self.take()?.chars().next().unwrap();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.expr(prec + 1)?));
        }
        Ok(lhs)
    }

    fn contract_atom(&mut self) -> PResult<ContractArith> {
        if self.peek() == "-" {
            self.take()?;
            return Ok(ContractArith::Neg(Box::new(self.contract_atom()?)));
        }
        if self.peek() == "(" {
            self.take()?;
            let inner = self.contract_arith(0)?;
            self.expect(")")?;
            return Ok(inner);
        }
        let tok = self.take_tok()?;
        if let Ok(v) = tok.text.parse::<i128>() {
            return Ok(ContractArith::Int(v));
        }
        if let Ok(v) = tok.text.parse::<f64>() {
            if v.is_finite() {
                return Ok(ContractArith::Float(v));
            }
        }
        let valid = tok
            .text
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && tok.text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if valid {
            return Ok(ContractArith::Var(tok.text));
        }
        Err(self.err(
            "E011",
            format!("Invalid contract term `{}`", tok.text),
            tok.span,
        ))
    }

    fn contract_arith(&mut self, min: u8) -> PResult<ContractArith> {
        let mut lhs = self.contract_atom()?;
        loop {
            let prec = match self.peek() {
                "+" | "-" => 1,
                "*" | "/" | "%" => 2,
                _ => break,
            };
            if prec < min {
                break;
            }
            let op = self.take()?.chars().next().unwrap();
            lhs = ContractArith::Binary(op, Box::new(lhs), Box::new(self.contract_arith(prec + 1)?));
        }
        Ok(lhs)
    }

    fn contract_cmp(&mut self) -> PResult<ContractExpr> {
        let span = self.cur_span();
        let lhs = self.contract_arith(0)?;
        let op = match self.peek() {
            "==" => CmpOp::Eq,
            "!=" => CmpOp::Ne,
            "<" => CmpOp::Lt,
            "<=" => CmpOp::Le,
            ">" => CmpOp::Gt,
            ">=" => CmpOp::Ge,
            other => {
                return Err(self.err(
                    "E012",
                    format!("Expected comparison operator in contract, got `{other}`"),
                    span,
                ));
            }
        };
        self.take()?;
        let rhs = self.contract_arith(0)?;
        Ok(ContractExpr::Cmp(op, lhs, rhs))
    }

    fn contract_not(&mut self) -> PResult<ContractExpr> {
        if self.peek() == "!" {
            self.take()?;
            return Ok(ContractExpr::Not(Box::new(self.contract_not()?)));
        }
        if self.peek() == "true" {
            self.take()?;
            return Ok(ContractExpr::Bool(true));
        }
        if self.peek() == "false" {
            self.take()?;
            return Ok(ContractExpr::Bool(false));
        }
        if self.peek() == "is_finite" && self.peek_at(1) == "(" {
            self.take()?;
            self.expect("(")?;
            let inner = self.contract_arith(0)?;
            self.expect(")")?;
            return Ok(ContractExpr::IsFinite(inner));
        }
        if self.peek() == "is_nan" && self.peek_at(1) == "(" {
            self.take()?;
            self.expect("(")?;
            let inner = self.contract_arith(0)?;
            self.expect(")")?;
            return Ok(ContractExpr::IsNan(inner));
        }
        if self.peek() == "(" {
            let saved = self.pos;
            self.take()?;
            if let Ok(inner) = self.contract_or() {
                if self.peek() == ")" {
                    let after = self.peek_at(1);
                    let continues_arith = matches!(
                        after,
                        "+" | "-" | "*" | "/" | "%" | "==" | "!=" | "<" | "<=" | ">" | ">="
                    );
                    if !continues_arith {
                        self.take()?;
                        return Ok(inner);
                    }
                }
            }
            self.pos = saved;
        }
        self.contract_cmp()
    }

    fn contract_and(&mut self) -> PResult<ContractExpr> {
        let mut lhs = self.contract_not()?;
        while self.peek() == "&&" {
            self.take()?;
            lhs = ContractExpr::And(Box::new(lhs), Box::new(self.contract_not()?));
        }
        Ok(lhs)
    }

    fn contract_or(&mut self) -> PResult<ContractExpr> {
        let mut lhs = self.contract_and()?;
        while self.peek() == "||" {
            self.take()?;
            lhs = ContractExpr::Or(Box::new(lhs), Box::new(self.contract_and()?));
        }
        Ok(lhs)
    }

    fn slice_text(&self, start_pos: usize, end_pos: usize) -> String {
        if start_pos >= end_pos || start_pos >= self.tokens.len() {
            return String::new();
        }
        let first = &self.tokens[start_pos].span;
        let last = &self.tokens[end_pos.min(self.tokens.len()) - 1].span;
        if first.line == last.line {
            if let Some(line) = self.source.lines().nth(first.line.saturating_sub(1)) {
                let chars: Vec<char> = line.chars().collect();
                let s = first.col.saturating_sub(1).min(chars.len());
                let e = last.end_col.saturating_sub(1).min(chars.len());
                if s <= e {
                    return chars[s..e].iter().collect::<String>();
                }
            }
        }
        self.tokens[start_pos..end_pos.min(self.tokens.len())]
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn parse_contract(&mut self, keyword: &str) -> PResult<Contract> {
        let kw_span = self.expect(keyword)?;
        let start_pos = self.pos;
        let expr = self.contract_or()?;
        let end_pos = self.pos;
        if self.peek() == ";" {
            self.take()?;
        }
        let text = self.slice_text(start_pos, end_pos);
        let end_col = self
            .tokens
            .get(end_pos.saturating_sub(1))
            .map(|t| t.span.end_col)
            .unwrap_or(kw_span.end_col);
        let span = if kw_span.line
            == self
                .tokens
                .get(end_pos.saturating_sub(1))
                .map(|t| t.span.line)
                .unwrap_or(kw_span.line)
        {
            Span::new(kw_span.line, kw_span.col, end_col)
        } else {
            kw_span
        };
        Ok(Contract { expr, text, span })
    }

    fn kernel(&mut self) -> PResult<Kernel> {
        let header_span = if self.peek() == "fn" {
            self.take_tok()?.span
        } else {
            self.expect("kernel")?
        };
        let (name, _) = self.ident()?;
        let mut const_params = Vec::new();
        if self.peek() == "<" {
            self.take()?;
            if self.peek() != ">" {
                loop {
                    self.expect("const")?;
                    let (dim_name, dim_span) = self.ident()?;
                    if const_params.contains(&dim_name) {
                        return Err(self.err(
                            "E027",
                            format!("Duplicate const dimension parameter `{dim_name}`"),
                            dim_span,
                        ));
                    }
                    self.expect(":")?;
                    let ty_tok = self.take_tok()?;
                    if ty_tok.text != "usize" {
                        return Err(self.err(
                            "E028",
                            format!("Const generic dimension must have type `usize`, got `{}`", ty_tok.text),
                            ty_tok.span,
                        ));
                    }
                    const_params.push(dim_name);
                    if self.peek() != "," {
                        break;
                    }
                    self.take()?;
                }
            }
            self.expect(">")?;
        }
        self.expect("(")?;
        let mut args = Vec::new();
        loop {
            let (arg, arg_span) = self.ident()?;
            if self.args.contains(&arg) {
                return Err(self.err("E013", format!("Duplicate input `{arg}`"), arg_span));
            }
            self.args.push(arg.clone());
            self.expect(":")?;
            args.push((arg, self.ty()?));
            if self.peek() != "," {
                break;
            }
            self.take()?;
        }
        self.expect(")")?;
        self.expect("->")?;
        let output = self.ty()?;

        let mut requires = Vec::new();
        let mut ensures = Vec::new();
        while matches!(self.peek(), "requires" | "ensures") {
            if self.peek() == "requires" {
                requires.push(self.parse_contract("requires")?);
            } else {
                ensures.push(self.parse_contract("ensures")?);
            }
        }

        let mut invariants = Vec::new();
        let mut loop_input = None;
        let expr = if self.peek() == "{" {
            self.take()?;
            self.expect("for")?;
            let (index, _) = self.ident()?;
            self.expect("in")?;
            self.expect("indices")?;
            self.expect("(")?;
            let input = self.take_tok()?;
            loop_input = Some(self.arg(&input.text, &input.span)?);
            self.expect(")")?;
            self.expect("{")?;
            while self.peek() == "invariant" {
                invariants.push(self.parse_contract("invariant")?);
            }
            self.expect("out")?;
            self.expect("[")?;
            let idx_tok = self.take_tok()?;
            if idx_tok.text != index {
                return Err(self.err(
                    "E009",
                    format!("Expected loop index `{index}`, got `{}`", idx_tok.text),
                    idx_tok.span,
                ));
            }
            self.expect("]")?;
            self.expect("=")?;
            self.loop_index = Some(index);
            let expr = self.expr(0)?;
            if self.peek() == ";" {
                self.take()?;
            }
            self.expect("}")?;
            self.expect("}")?;
            expr
        } else {
            self.expect("=")?;
            let expr = self.expr(0)?;
            if self.peek() == ";" {
                self.take()?;
            }
            expr
        };

        if !self.peek().is_empty() {
            let tok = self.peek_tok().unwrap().clone();
            return Err(self.err("E014", format!("Unexpected token `{}`", tok.text), tok.span));
        }

        let uses_unsafe = expr.contains_unsafe();
        let k = Kernel {
            name,
            const_params,
            args,
            output,
            expr,
            requires,
            ensures,
            invariants,
            loop_index: self.loop_index.clone(),
            loop_input,
            uses_unsafe,
            header_span,
        };

        if !k.const_params.is_empty() {
            for (_, t) in &k.args {
                for d in &t.dims {
                    if !d.chars().all(|c| c.is_ascii_digit()) && !k.const_params.contains(d) {
                        return Err(self.err(
                            "E029",
                            format!("Undeclared const dimension `{d}` in kernel signature"),
                            k.header_span.clone(),
                        ));
                    }
                }
            }
            for d in &k.output.dims {
                if !d.chars().all(|c| c.is_ascii_digit()) && !k.const_params.contains(d) {
                    return Err(self.err(
                        "E029",
                        format!("Undeclared const dimension `{d}` in output signature"),
                        k.header_span.clone(),
                    ));
                }
            }
        }

        if k.loop_index.is_some() && (k.matmul().is_some() || k.reduction().is_some()) {
            return Err(self.err(
                "E015",
                "Indexed loops require an elementwise expression",
                k.header_span.clone(),
            ));
        }
        if let Some((a, b, _)) = k.matmul() {
            let t = k.args[a].1.dtype;
            if k.args[b].1.dtype != t {
                return Err(self.err("E016", "matmul input types must match", k.header_span.clone()));
            }
            if k.output.dtype != t
                && !(matches!(t, DType::I8 | DType::I16 | DType::U8 | DType::U16)
                    && k.output.dtype == DType::I32)
            {
                return Err(self.err(
                    "E017",
                    "matmul output must match inputs or use i32 for narrow integers",
                    k.header_span.clone(),
                ));
            }
            for i in [a, b] {
                if !k.args[i].1.dims.is_empty() && k.args[i].1.dims.len() != 2 {
                    return Err(self.err(
                        "E018",
                        "matmul requires rank two inputs",
                        k.header_span.clone(),
                    ));
                }
            }
            if !k.output.dims.is_empty() && k.output.dims.len() != 2 {
                return Err(self.err(
                    "E019",
                    "matmul requires rank two output",
                    k.header_span.clone(),
                ));
            }
        } else if let Some((a, b, _)) = k.reduction() {
            let t = k.args[a].1.dtype;
            if b.is_some_and(|i| k.args[i].1.dtype != t) {
                return Err(self.err("E020", "dot input types must match", k.header_span.clone()));
            }
            if k.output.dtype != t
                && !(matches!(t, DType::I8 | DType::I16 | DType::U8 | DType::U16)
                    && k.output.dtype == DType::I32)
            {
                return Err(self.err(
                    "E021",
                    "Reduction output must match input or use i32 for narrow integers",
                    k.header_span.clone(),
                ));
            }
            if !k.output.dims.is_empty() {
                return Err(self.err(
                    "E022",
                    "Reduction output must be scalar []",
                    k.header_span.clone(),
                ));
            }
        } else if let Expr::Requantize(a, multiplier, shift, zero) = k.expr.strip_unsafe() {
            if k.args[*a].1.dtype != DType::I32
                || !matches!(k.output.dtype, DType::I8 | DType::U8)
                || !((i32::MIN as i64)..=(i32::MAX as i64)).contains(multiplier)
                || !(0..=62).contains(shift)
                || !(-128..=255).contains(zero)
            {
                return Err(self.err(
                    "E023",
                    "requantize expects i32 input, i8 or u8 output, an i32 multiplier, shift 0 to 62 and an 8 bit zero point",
                    k.header_span.clone(),
                ));
            }
        } else {
            fn check(e: &Expr) -> bool {
                match e {
                    Expr::Matmul(..) | Expr::Sum(..) | Expr::Dot(..) | Expr::Requantize(..) => false,
                    Expr::Neg(x) | Expr::Relu(x) | Expr::Unsafe(x, _) => check(x),
                    Expr::Binary(_, a, b) => check(a) && check(b),
                    _ => true,
                }
            }
            if !check(&k.expr) {
                return Err(self.err(
                    "E024",
                    "matmul must be the result or inside relu",
                    k.header_span.clone(),
                ));
            }
            if k.args.iter().any(|(_, t)| t.dtype != k.output.dtype) {
                return Err(self.err(
                    "E025",
                    "Elementwise input and output types must match",
                    k.header_span.clone(),
                ));
            }
            fn integer_expr(e: &Expr) -> bool {
                match e {
                    Expr::Number(n) => n.fract() == 0.0,
                    Expr::Binary('/', _, _) => false,
                    Expr::Binary(_, a, b) => integer_expr(a) && integer_expr(b),
                    Expr::Neg(x) | Expr::Relu(x) | Expr::Unsafe(x, _) => integer_expr(x),
                    _ => true,
                }
            }
            if !k.output.dtype.float() && !integer_expr(&k.expr) {
                return Err(self.err(
                    "E026",
                    "Integer expressions require whole constants and do not support division",
                    k.header_span.clone(),
                ));
            }
        }
        Ok(k)
    }
}

pub fn parse_with_file(source: &str, file: &str) -> PResult<Kernel> {
    let tokens = tokenize(source, file)?;
    Parser {
        tokens,
        pos: 0,
        args: Vec::new(),
        loop_index: None,
        file,
        source,
    }
    .kernel()
}

#[allow(dead_code)]
pub fn parse(source: &str) -> std::result::Result<Kernel, String> {
    parse_with_file(source, "<input>").map_err(|d| d.render_text(source))
}
