//! Human- and AI-readable diagnostic rendering for compiler and verifier errors.

use serde_json::{json, Map, Value};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
    pub end_col: usize,
}

impl Span {
    pub fn new(line: usize, col: usize, end_col: usize) -> Self {
        Self {
            line: line.max(1),
            col: col.max(1),
            end_col: end_col.max(col.max(1) + 1),
        }
    }

    pub fn line_only(line: usize) -> Self {
        Self::new(line, 1, 2)
    }
}

#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub code: &'static str,
    pub severity: &'static str,
    pub message: String,
    pub file: String,
    pub span: Span,
    pub contract: Option<String>,
    pub counterexample: Option<Map<String, Value>>,
    pub hint: Option<String>,
}

impl Diagnostic {
    pub fn error(code: &'static str, message: impl Into<String>, file: impl Into<String>, span: Span) -> Self {
        Self {
            code,
            severity: "error",
            message: message.into(),
            file: file.into(),
            span,
            contract: None,
            counterexample: None,
            hint: None,
        }
    }

    pub fn with_contract(mut self, contract: impl Into<String>) -> Self {
        self.contract = Some(contract.into());
        self
    }

    pub fn with_counterexample(mut self, model: Map<String, Value>) -> Self {
        self.counterexample = Some(model);
        self
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn to_json(&self) -> Value {
        json!({
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "file": self.file,
            "line": self.span.line,
            "column": self.span.col,
            "end_column": self.span.end_col,
            "contract": self.contract,
            "counterexample": self.counterexample,
            "hint": self.hint,
        })
    }

    pub fn render_text(&self, source: &str) -> String {
        let mut out = String::new();
        out.push_str(&format!("{}[{}]: {}\n", self.severity, self.code, self.message));
        out.push_str(&format!(
            "  --> {}:{}:{}\n",
            self.file, self.span.line, self.span.col
        ));

        let lines: Vec<&str> = source.lines().collect();
        if let Some(line_text) = lines.get(self.span.line.saturating_sub(1)) {
            let line_num = self.span.line.to_string();
            let gutter = " ".repeat(line_num.len());
            out.push_str(&format!(" {gutter} |\n"));
            out.push_str(&format!(" {line_num} | {line_text}\n"));
            let start = self.span.col.saturating_sub(1).min(line_text.len());
            let width = self
                .span
                .end_col
                .saturating_sub(self.span.col)
                .max(1)
                .min(line_text.len().saturating_sub(start).max(1));
            out.push_str(&format!(
                " {gutter} | {}{}\n",
                " ".repeat(start),
                "^".repeat(width)
            ));
        }

        if let Some(contract) = &self.contract {
            out.push_str(&format!("  = contract: {contract}\n"));
        }
        if let Some(model) = &self.counterexample {
            if !model.is_empty() {
                out.push_str("  = counterexample:\n");
                for (name, val) in model {
                    out.push_str(&format!("      {name} = {val}\n"));
                }
            }
        }
        if let Some(hint) = &self.hint {
            out.push_str(&format!("  = help: {hint}\n"));
        }
        out
    }
}
