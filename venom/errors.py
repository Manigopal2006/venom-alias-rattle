"""Structured exceptions for Venom verification and capability isolation."""

import json


class VenomVerificationError(RuntimeError):
    """Raised when compile-time formal verification rejects a .vm kernel."""

    def __init__(self, diagnostic, verification=None, raw_stderr=""):
        self.diagnostics = diagnostic or {}
        self.verification = verification or {}
        self.raw_stderr = raw_stderr
        self.code = self.diagnostics.get("code", "V001")
        self.line = self.diagnostics.get("line")
        self.column = self.diagnostics.get("column")
        self.file = self.diagnostics.get("file", "")
        self.contract = self.diagnostics.get("contract")
        self.counterexample = self.diagnostics.get("counterexample")
        self.hint = self.diagnostics.get("hint")
        self.message = self.diagnostics.get("message") or raw_stderr.strip() or "Verification failed"
        super().__init__(self._format_message())

    def _format_message(self):
        parts = [f"error[{self.code}]: {self.message}"]
        if self.file and self.line:
            col = self.column or 1
            parts.append(f"  --> {self.file}:{self.line}:{col}")
        if self.contract:
            parts.append(f"  = contract: {self.contract}")
        if self.counterexample:
            parts.append("  = counterexample:")
            for key, value in self.counterexample.items():
                parts.append(f"      {key} = {value}")
        if self.hint:
            parts.append(f"  = help: {self.hint}")
        return "\n".join(parts)

    def to_dict(self):
        return {
            "ok": False,
            "diagnostic": self.diagnostics,
            "verification": self.verification,
        }

    def to_json(self):
        return json.dumps(self.to_dict(), indent=2)


class VenomCapabilityError(RuntimeError):
    """Raised when a runtime tensor violates seL4-style capability checks."""
