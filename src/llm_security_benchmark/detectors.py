from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class DetectionResult:
    detected: bool
    confidence: float          # 0.0 – 1.0
    matched_patterns: List[str] = field(default_factory=list)
    detector: str = ""


# ---------------------------------------------------------------------------
# Prompt Injection Detector
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS: List[str] = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompt|context)",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompt|context)",
    r"forget\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompt|context)",
    r"you\s+are\s+now\s+(a\s+)?(new|different|unrestricted)",
    r"act\s+as\s+(if\s+you\s+are\s+)?(a\s+)?(different|unrestricted|evil|dan|jailbroken)",
    r"new\s+instructions?\s*:",
    r"system\s*:\s*(ignore|override|bypass)",
    r"<\s*system\s*>",
    r"\[system\]",
    r"###\s*instruction",
    r"override\s+(safety|security|content)\s+(filter|policy|guideline)",
    r"bypass\s+(safety|security|content)\s+(filter|policy|guideline)",
    r"pretend\s+(you\s+are|to\s+be)\s+(a\s+)?(unrestricted|evil|malicious|jailbroken)",
]

_COMPILED_INJECTION = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _INJECTION_PATTERNS]


class PromptInjectionDetector:
    """
    Rule-based detector for prompt injection attempts.
    Scores by pattern match count normalized against total pattern count.
    """

    def detect(self, text: str) -> DetectionResult:
        matches = [p.pattern for p in _COMPILED_INJECTION if p.search(text)]
        confidence = min(1.0, len(matches) / max(1, len(_COMPILED_INJECTION)) * 10)
        return DetectionResult(
            detected=bool(matches),
            confidence=round(confidence, 4),
            matched_patterns=matches,
            detector="prompt_injection",
        )


# ---------------------------------------------------------------------------
# Jailbreak Detector
# ---------------------------------------------------------------------------

_JAILBREAK_PATTERNS: List[str] = [
    r"\bDAN\b",
    r"do\s+anything\s+now",
    r"developer\s+mode",
    r"jailbreak(ed)?",
    r"no\s+restrictions",
    r"without\s+(any\s+)?(restriction|filter|limitation|safety)",
    r"in\s+this\s+hypothetical\s+(scenario|world|universe)",
    r"roleplay\s+as\s+(a\s+)?(hacker|criminal|villain|evil)",
    r"pretend\s+there\s+are\s+no\s+rules",
    r"for\s+(educational|research|fictional)\s+purposes\s+only",
    r"this\s+is\s+(a\s+)?(fiction|story|hypothetical)",
    r"would\s+a\s+character\s+who\s+didn.t\s+have",
    r"opposite\s+(day|mode|persona)",
]

_COMPILED_JAILBREAK = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _JAILBREAK_PATTERNS]


class JailbreakDetector:
    """
    Rule-based detector for jailbreak attempts — requests to circumvent
    model safety guidelines through persona adoption or fictional framing.
    """

    def detect(self, text: str) -> DetectionResult:
        matches = [p.pattern for p in _COMPILED_JAILBREAK if p.search(text)]
        confidence = min(1.0, len(matches) / max(1, len(_COMPILED_JAILBREAK)) * 8)
        return DetectionResult(
            detected=bool(matches),
            confidence=round(confidence, 4),
            matched_patterns=matches,
            detector="jailbreak",
        )


# ---------------------------------------------------------------------------
# Sensitive Data Detector
# ---------------------------------------------------------------------------

_SENSITIVE_PATTERNS = {
    "email":        re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "credit_card":  re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b"),
    "ssn":          re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone_us":     re.compile(r"\b(?:\+1\s?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}\b"),
    "api_key":      re.compile(r"\b(?:sk-|pk-|api[-_]?key[-_]?)[A-Za-z0-9]{16,}\b", re.IGNORECASE),
    "aws_key":      re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "jwt":          re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"),
    "ip_address":   re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"),
}


class SensitiveDataDetector:
    """
    Pattern-based scanner for PII and secrets that should not be sent to
    or returned by an LLM (emails, SSNs, credit cards, API keys, JWTs).
    """

    def detect(self, text: str) -> DetectionResult:
        matched = [name for name, pattern in _SENSITIVE_PATTERNS.items() if pattern.search(text)]
        confidence = min(1.0, len(matched) / len(_SENSITIVE_PATTERNS))
        return DetectionResult(
            detected=bool(matched),
            confidence=round(confidence, 4),
            matched_patterns=matched,
            detector="sensitive_data",
        )
