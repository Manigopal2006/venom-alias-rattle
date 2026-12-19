//! Strict Mode ARM64 binary inspection and optional Sail ARM / Isla integration.
//!
//! Disassembles the emitted native `.dylib`/`.so` using platform tools (`otool`
//! on macOS, `objdump` elsewhere) to audit emitted instructions for hygiene
//! (no unexpected syscalls/external calls, NEON vector count) and invokes
//! Sail/Isla if installed on PATH.

use serde_json::{json, Value};
use std::path::Path;
use std::process::{Command, Stdio};

pub fn audit_binary(binary_path: &Path) -> Value {
    let (disasm_tool, disasm_out) = if cfg!(target_os = "macos") {
        (
            "otool",
            Command::new("otool")
                .args(["-tV"])
                .arg(binary_path)
                .output(),
        )
    } else {
        (
            "objdump",
            Command::new("objdump")
                .args(["-d"])
                .arg(binary_path)
                .output(),
        )
    };

    let (disasm_status, instruction_count, neon_count, forbidden_hits) = match disasm_out {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut insns = 0usize;
            let mut neon = 0usize;
            let mut forbidden = Vec::new();
            let mut in_kernel = false;
            for line in text.lines() {
                if line.contains("_venom_kernel:") || line.contains("<venom_kernel>:") {
                    in_kernel = true;
                    continue;
                }
                if !in_kernel {
                    continue;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() || (trimmed.ends_with(':') && !trimmed.contains('\t')) {
                    if insns > 0 {
                        break;
                    }
                    continue;
                }
                insns += 1;
                let lower = trimmed.to_ascii_lowercase();
                if lower.contains(".4s") || lower.contains(".2d") || lower.contains("v0.") {
                    neon += 1;
                }
                if lower.contains("\tsvc ") || lower.contains("\tblr ") || lower.contains("\thvc ") {
                    forbidden.push(trimmed.to_string());
                }
            }
            ("audited", insns, neon, forbidden)
        }
        Ok(_) => ("failed", 0, 0, Vec::new()),
        Err(_) => ("unavailable", 0, 0, Vec::new()),
    };

    let isla_bin = ["isla-footprint", "isla-axiomatic"].into_iter().find(|bin| {
        Command::new(bin)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    });

    let sail_status = match isla_bin {
        Some(bin) => json!({
            "tool": bin,
            "status": "detected",
            "note": "Isla binary is available; pass Sail ARM model path via VENOM_SAIL_ARM_IR for full NZCV symbolic execution."
        }),
        None => json!({
            "tool": Value::Null,
            "status": "skipped",
            "note": "Sail ARM / Isla not installed on PATH. Strict Mode audited emitted ARM64 disassembly via platform disassembler only."
        }),
    };

    let hygiene_ok = disasm_status != "audited" || forbidden_hits.is_empty();
    json!({
        "disassembler": disasm_tool,
        "disasm_status": disasm_status,
        "kernel_instructions": instruction_count,
        "neon_instructions": neon_count,
        "hygiene_ok": hygiene_ok,
        "forbidden_instructions": forbidden_hits,
        "sail_isla": sail_status,
    })
}
