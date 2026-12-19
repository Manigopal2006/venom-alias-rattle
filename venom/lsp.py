"""Language Server Protocol server for Venom, using standard I/O."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from . import _compiler

_HELP = {
    "kernel": "Declares one numerical kernel per file.",
    "fn": "Alias for `kernel` in contract-annotated declarations.",
    "Tensor": "Dependent-shape tensor type syntax: Tensor<f32, [M, K]>.",
    "requires": "Compile-time precondition proved as an assumption in Z3/CVC5.",
    "ensures": "Compile-time postcondition checked against `result` in Z3/CVC5.",
    "invariant": "Inductive loop invariant checked at base case (i = 0) and step (i -> i + 1).",
    "unsafe": "Controlled unsafe expression block governed by SMT bounds and overflow proofs.",
    "result": "Refers to the computed output value inside `ensures` contracts.",
    "is_finite": "Abstract float finiteness predicate for `requires`/`ensures`.",
    "is_nan": "Abstract float NaN predicate for `requires`/`ensures`.",
    "true": "Boolean literal true.",
    "false": "Boolean literal false.",
    "f32": "32 bit floating point values.",
    "f64": "64 bit floating point values.",
    "i8": "Signed 8 bit integers.",
    "i16": "Signed 16 bit integers.",
    "i32": "Signed 32 bit integers.",
    "i64": "Signed 64 bit integers.",
    "u8": "Unsigned 8 bit integers.",
    "u16": "Unsigned 16 bit integers.",
    "u32": "Unsigned 32 bit integers.",
    "relu": "Clamps negative values to zero.",
    "matmul": "Multiplies two rank two arrays.",
    "sum": "Reduces an array to a scalar sum.",
    "dot": "Reduces the elementwise product of two arrays to a scalar.",
    "requantize": "Scales i32 values by an integer multiplier and right shift, adds a zero point and clamps to i8 or u8.",
}
_documents = {}
_verifications = {}


def send(message):
    data = json.dumps({"jsonrpc": "2.0", **message}, separators=(",", ":")).encode()
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
    sys.stdout.buffer.flush()


def receive():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        key, value = line.decode().split(":", 1)
        headers[key.lower()] = value.strip()
    size = int(headers["content-length"])
    return json.loads(sys.stdin.buffer.read(size))


def _diag_from_json(payload, source):
    diag = payload.get("diagnostic") or {}
    lines = source.splitlines()
    line = max(int(diag.get("line", 1)) - 1, 0)
    start_char = max(int(diag.get("column", 1)) - 1, 0)
    end_default = len(lines[line]) if line < len(lines) else start_char + 1
    end_char = max(int(diag.get("end_column", end_default + 1)) - 1, start_char + 1)
    msg = diag.get("message", "Verification failed")
    if diag.get("contract"):
        msg += f"\ncontract: {diag['contract']}"
    if diag.get("counterexample"):
        ce = ", ".join(f"{k}={v}" for k, v in diag["counterexample"].items())
        msg += f"\ncounterexample: {ce}"
    if diag.get("hint"):
        msg += f"\nhint: {diag['hint']}"
    code = diag.get("code", "V001")
    severity = 2 if code in ("V000", "V002") else 1
    return {
        "range": {
            "start": {"line": line, "character": start_char},
            "end": {"line": line, "character": end_char},
        },
        "severity": severity,
        "code": code,
        "source": "venom",
        "message": msg,
    }


def _verify_source(source):
    """Run venomc --verify --json and return (diagnostics, verification_summary)."""
    diagnostics = []
    verification = None
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "document.vm"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run(
                [_compiler(), "--verify", "--json", str(path)],
                capture_output=True,
                text=True,
            )
            if result.returncode:
                parsed = None
                for raw_line in reversed(result.stderr.splitlines()):
                    s = raw_line.strip()
                    if s.startswith("{") and s.endswith("}"):
                        try:
                            parsed = json.loads(s)
                            break
                        except json.JSONDecodeError:
                            pass
                if parsed is not None:
                    diagnostics.append(_diag_from_json(parsed, source))
                    verification = parsed.get("verification")
                else:
                    lines = source.splitlines()
                    line = next((i for i, text in enumerate(lines) if "kernel" in text or re.match(r"^\s*fn\b", text)), 0)
                    end = len(lines[line]) if lines else 0
                    diagnostics.append({
                        "range": {
                            "start": {"line": line, "character": 0},
                            "end": {"line": line, "character": end},
                        },
                        "severity": 1,
                        "source": "venom",
                        "message": result.stderr.strip() or "Compilation failed",
                    })
            else:
                for raw_line in reversed(result.stdout.splitlines()):
                    s = raw_line.strip()
                    if s.startswith("{") and s.endswith("}"):
                        try:
                            verification = json.loads(s).get("verification")
                            break
                        except json.JSONDecodeError:
                            pass
    except (OSError, RuntimeError) as exc:
        diagnostics.append({
            "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 0}},
            "severity": 2,
            "source": "venom",
            "message": str(exc),
        })
    return diagnostics, verification


def diagnose(uri, source):
    diagnostics, verification = _verify_source(source)
    _verifications[uri] = verification
    send({"method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": diagnostics}})


def code_lenses(uri):
    source = _documents.get(uri, "")
    verification = _verifications.get(uri)
    if verification is None:
        return []
    lines = source.splitlines()
    decl_line = next(
        (i for i, text in enumerate(lines) if re.match(r"^\s*(kernel|fn)\b", text)),
        0,
    )
    if verification.get("verified"):
        count = len(verification.get("obligations") or [])
        solver = verification.get("solver", "smt")
        ms = verification.get("elapsed_ms", 0)
        title = f"✔ Verified ({solver}, {count} obligations, {ms} ms)"
    else:
        title = "✘ Verification failed"
    return [{
        "range": {
            "start": {"line": decl_line, "character": 0},
            "end": {"line": decl_line, "character": len(lines[decl_line]) if lines else 0},
        },
        "command": {"title": title, "command": ""},
    }]


def main():
    while (message := receive()) is not None:
        method = message.get("method")
        params = message.get("params") or {}
        result = None
        if method == "initialize":
            result = {
                "capabilities": {
                    "textDocumentSync": 1,
                    "hoverProvider": True,
                    "completionProvider": {"triggerCharacters": []},
                    "codeLensProvider": {"resolveProvider": False},
                },
                "serverInfo": {"name": "venom-lsp", "version": "0.2.0"},
            }
        elif method == "exit":
            break
        elif method == "textDocument/didOpen":
            doc = params["textDocument"]
            _documents[doc["uri"]] = doc["text"]
            diagnose(doc["uri"], doc["text"])
        elif method == "textDocument/didChange":
            uri = params["textDocument"]["uri"]
            source = params["contentChanges"][-1]["text"]
            _documents[uri] = source
            diagnose(uri, source)
        elif method == "textDocument/didClose":
            uri = params["textDocument"]["uri"]
            _documents.pop(uri, None)
            _verifications.pop(uri, None)
            send({"method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": []}})
        elif method == "textDocument/codeLens":
            result = code_lenses(params["textDocument"]["uri"])
        elif method == "textDocument/completion":
            result = [{"label": key, "detail": value} for key, value in _HELP.items()]
        elif method == "textDocument/hover":
            lines = _documents.get(params["textDocument"]["uri"], "").splitlines()
            pos = params["position"]
            if pos["line"] < len(lines):
                for match in re.finditer(r"\b\w+\b", lines[pos["line"]]):
                    if match.start() <= pos["character"] < match.end() and match.group() in _HELP:
                        result = {"contents": _HELP[match.group()]}
                        break
        if "id" in message:
            send({"id": message["id"], "result": result})


if __name__ == "__main__":
    main()
