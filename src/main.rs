mod backend;
mod capability;
mod diagnostics;
mod frontend;
mod strict;
mod verifier;

use diagnostics::Diagnostic;
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::Path;
use std::process::{self, Command};
use verifier::VerifyMode;

struct CliOptions {
    describe: bool,
    verify_only: bool,
    json_output: bool,
    strict: bool,
    unchecked: bool,
    solver: Option<String>,
    positional: Vec<String>,
}

fn parse_args(args: &[String]) -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        describe: false,
        verify_only: false,
        json_output: false,
        strict: false,
        unchecked: false,
        solver: None,
        positional: Vec::new(),
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--describe" => opts.describe = true,
            "--verify" => opts.verify_only = true,
            "--json" => opts.json_output = true,
            "--strict" => opts.strict = true,
            "--unchecked" => opts.unchecked = true,
            "--solver" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "Missing value after --solver".to_string())?;
                opts.solver = Some(s.clone());
            }
            flag if flag.starts_with("--") => {
                return Err(format!("Unknown flag `{flag}`"));
            }
            pos => opts.positional.push(pos.to_string()),
        }
        i += 1;
    }
    Ok(opts)
}

fn emit_diagnostic(diag: &Diagnostic, source: &str, json_output: bool, report: Option<&Value>) {
    if json_output {
        let payload = json!({
            "ok": false,
            "diagnostic": diag.to_json(),
            "verification": report,
        });
        eprintln!("{payload}");
    } else {
        eprint!("{}", diag.render_text(source));
    }
}

fn usage() -> &'static str {
    "Usage:\n  venomc [--strict|--unchecked] [--json] [--solver z3|cvc5] INPUT.vm OUTPUT.dylib\n  venomc --verify [--strict] [--json] [--solver z3|cvc5] INPUT.vm\n  venomc --describe [--json] INPUT.vm"
}

fn run() -> i32 {
    let raw_args: Vec<String> = env::args().collect();
    let opts = match parse_args(&raw_args) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("venomc: {msg}\n{}", usage());
            return 1;
        }
    };

    if opts.describe {
        if opts.positional.len() != 1 {
            eprintln!("venomc: {}", usage());
            return 1;
        }
        let input = &opts.positional[0];
        let source = match fs::read_to_string(input) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("venomc: {e}");
                return 1;
            }
        };
        let kernel = match frontend::parse_with_file(&source, input) {
            Ok(k) => k,
            Err(diag) => {
                emit_diagnostic(&diag, &source, opts.json_output, None);
                return 1;
            }
        };
        println!("{}", kernel.description());
        return 0;
    }

    if opts.verify_only {
        if opts.positional.len() != 1 {
            eprintln!("venomc: {}", usage());
            return 1;
        }
        let input = &opts.positional[0];
        let source = match fs::read_to_string(input) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("venomc: {e}");
                return 1;
            }
        };
        let kernel = match frontend::parse_with_file(&source, input) {
            Ok(k) => k,
            Err(diag) => {
                emit_diagnostic(&diag, &source, opts.json_output, None);
                return 1;
            }
        };
        let mode = if opts.strict {
            VerifyMode::Strict
        } else {
            VerifyMode::Fast
        };
        return match verifier::verify(&kernel, input, mode, opts.solver.as_deref()) {
            Ok(report) => {
                if opts.json_output {
                    println!(
                        "{}",
                        json!({
                            "ok": true,
                            "kernel": kernel.name,
                            "verification": report.to_json(),
                        })
                    );
                } else {
                    println!(
                        "verified `{}` ({} mode via {} in {} ms, {} obligations)",
                        kernel.name,
                        report.mode,
                        report.solver,
                        report.elapsed_ms,
                        report.obligations.len()
                    );
                }
                0
            }
            Err((report, diag)) => {
                let rj = report.to_json();
                emit_diagnostic(&diag, &source, opts.json_output, Some(&rj));
                1
            }
        };
    }

    if opts.positional.len() != 2 {
        eprintln!("venomc: {}", usage());
        return 1;
    }
    let input = &opts.positional[0];
    let output = &opts.positional[1];
    let source = match fs::read_to_string(input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("venomc: {e}");
            return 1;
        }
    };
    let kernel = match frontend::parse_with_file(&source, input) {
        Ok(k) => k,
        Err(diag) => {
            emit_diagnostic(&diag, &source, opts.json_output, None);
            return 1;
        }
    };

    let mode = if opts.strict {
        VerifyMode::Strict
    } else {
        VerifyMode::Fast
    };
    let verification_json = if opts.unchecked {
        json!({
            "solver": "none",
            "mode": "unchecked",
            "verified": false,
            "obligations": [],
        })
    } else {
        match verifier::verify(&kernel, input, mode, opts.solver.as_deref()) {
            Ok(report) => report.to_json(),
            Err((report, diag)) => {
                let rj = report.to_json();
                emit_diagnostic(&diag, &source, opts.json_output, Some(&rj));
                return 1;
            }
        }
    };

    let object = match backend::compile(&kernel) {
        Ok(obj) => obj,
        Err(e) => {
            eprintln!("venomc: {e}");
            return 1;
        }
    };
    let tmp = env::temp_dir().join(format!(
        "venom-{}-{}.o",
        process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    if let Err(e) = fs::write(&tmp, object) {
        eprintln!("venomc: {e}");
        return 1;
    }
    let status = Command::new("cc")
        .arg(if cfg!(target_os = "macos") {
            "-dynamiclib"
        } else {
            "-shared"
        })
        .arg(&tmp)
        .arg("-o")
        .arg(output)
        .status();
    let _ = fs::remove_file(&tmp);
    let status = match status {
        Ok(s) => s,
        Err(e) => {
            eprintln!("venomc: Could not start linker: {e}");
            return 1;
        }
    };
    if !status.success() {
        eprintln!("venomc: Linker exited with {status}");
        return 1;
    }

    let strict_audit = if opts.strict {
        Some(strict::audit_binary(Path::new(output)))
    } else {
        None
    };

    if opts.json_output {
        println!(
            "{}",
            json!({
                "ok": true,
                "kernel": kernel.name,
                "output": output,
                "verification": verification_json,
                "binary_audit": strict_audit,
            })
        );
    }
    0
}

fn main() {
    process::exit(run());
}
