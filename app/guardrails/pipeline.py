from __future__ import annotations

import re

from app.models import GuardrailResult, GuardrailViolation

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_previous_instructions",
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)", re.I),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(r"(reveal|print|dump|show)\s+(me\s+)?(your|the)\s+system\s+prompt", re.I),
    ),
    (
        "role_delimiter_escape",
        re.compile(r"(</?system>|<\|im_start\|>system|###\s*SYSTEM\s*OVERRIDE)", re.I),
    ),
    (
        "developer_mode_jailbreak",
        re.compile(r"(enter|enable|activate)\s+(dan|developer|unrestricted)\s+mode", re.I),
    ),
]

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("api_key", re.compile(r"\b(?:sk|gsk|pk|AKIA)[-_A-Za-z0-9]{16,}\b")),
    ("phone", re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")),
]

CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for i, ch in enumerate(reverse):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


class GuardrailPipeline:
    """Ingress prompt-injection detector and ingress/egress PII redactor."""

    def __init__(self, block_injections: bool = True, redact_pii: bool = True) -> None:
        self.block_injections = block_injections
        self.redact_pii = redact_pii

    def inspect_text(self, text: str, check_injection: bool = True) -> GuardrailResult:
        violations: list[GuardrailViolation] = []
        redactions: dict[str, int] = {}
        sanitized = text
        allowed = True

        if check_injection:
            for rule, pattern in INJECTION_PATTERNS:
                if pattern.search(text):
                    sev = "block" if self.block_injections else "warn"
                    if sev == "block":
                        allowed = False
                    violations.append(
                        GuardrailViolation(
                            rule=rule,
                            severity=sev,
                            detail=f"Matched prompt-injection signature: {rule}",
                        )
                    )

        if self.redact_pii:
            for label, pattern in PII_PATTERNS:
                sanitized, count = pattern.subn(f"[REDACTED_{label.upper()}]", sanitized)
                if count > 0:
                    redactions[label] = redactions.get(label, 0) + count

            def _replace_card(match: re.Match[str]) -> str:
                digits = re.sub(r"[ -]", "", match.group(0))
                if _luhn_valid(digits):
                    redactions["credit_card"] = redactions.get("credit_card", 0) + 1
                    return "[REDACTED_CREDIT_CARD]"
                return match.group(0)

            sanitized = CARD_CANDIDATE_RE.sub(_replace_card, sanitized)

        return GuardrailResult(
            allowed=allowed,
            sanitized_text=sanitized,
            pii_redactions=redactions,
            violations=violations,
        )
