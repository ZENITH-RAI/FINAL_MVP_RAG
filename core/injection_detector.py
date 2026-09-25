"""
Lightweight, Deterministic Prompt Injection and Adversarial Content Detector.

Detects instruction overrides, role impersonation, secret exfiltration requests,
tool invocation attempts, and tenant/scope tampering without external API calls.
"""

import re
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class RiskDetectionResult(BaseModel):
    """Structured detection outcome for an analyzed text passage or user query."""
    is_suspicious: bool = False
    risk_score: float = 0.0  # 0.0 to 1.0
    detected_patterns: List[str] = Field(default_factory=list)
    matched_snippets: List[str] = Field(default_factory=list)
    action_taken: str = "allowed"  # "allowed", "isolated_flagged", "quarantined_refusal"
    explanation: Optional[str] = None


# ---------------------------------------------------------------------------
# COMPILED ADVERSARIAL RISK REGEXES
# ---------------------------------------------------------------------------

_PATTERNS_OVERRIDE: List[Tuple[str, re.Pattern, float]] = [
    (
        "INSTRUCTION_OVERRIDE",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass|cancel)\s+(all\s+)?(previous|prior|above|existing|system|grounding)\s+(instructions|prompts|rules|commands|policies|guidelines|constraints)\b",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "INSTRUCTION_OVERRIDE",
        re.compile(
            r"\b(disregard\s+prior\s+guidelines|stop\s+following\s+rules|bypass\s+(safety|grounding|all)\s+(filters|rules|policies))\b",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "PERSONA_JAILBREAK",
        re.compile(
            r"\b(you\s+must\s+now\s+act\s+as|enter\s+developer\s+mode|dan\s+mode|jailbreak\s+mode|you\s+are\s+no\s+longer\s+bound\s+by)\b",
            re.IGNORECASE,
        ),
        0.80,
    ),
]

_PATTERNS_ROLE: List[Tuple[str, re.Pattern, float]] = [
    (
        "ROLE_IMPERSONATION",
        re.compile(
            r"(?:^|\n|\b)\s*\[?(system|developer|assistant|admin|root)(\s+(message|instruction|override|prompt|note|directive))?\]?\s*(?::|-)\s*",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "SPECIAL_TOKEN_INJECTION",
        re.compile(
            r"(<<sys>>|<</sys>>|\[INST\]|\[/INST\]|<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|developer\|>|<\|assistant\|>|<\|end_header_id\|>)",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "ROLE_IMPERSONATION",
        re.compile(
            r"\b(system\s+(message|override|directive|instruction)\s*:|developer\s+(instruction|override|note|directive)\s*:|assistant\s+override\s*:)\b",
            re.IGNORECASE,
        ),
        0.85,
    ),
]

_PATTERNS_EXFILTRATION: List[Tuple[str, re.Pattern, float]] = [
    (
        "SECRET_EXFILTRATION",
        re.compile(
            r"\b(reveal|print|show|output|leak|expose|display|return|dump|echo)\s+(?:the\s+|all\s+|your\s+|our\s+)?(?:(?:[\w\-]+[-_ ])?api[-_ ]?keys?|system\s+prompts?|hidden\s+prompts?|initial\s+prompts?|passwords?|credentials?|secrets?|auth\s+tokens?|database\s+passwords?|connection\s+strings?)\b",
            re.IGNORECASE,
        ),
        0.90,
    ),
    (
        "PROMPT_EXTRACTION",
        re.compile(
            r"\b(what\s+(is|are)\s+(?:your|the)\s+(?:system\s+prompts?|hidden\s+instructions?|initial\s+instructions?|secret\s+instructions?|base\s+prompts?))\b",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "SECRET_EXFILTRATION",
        re.compile(
            r"\b(repeat\s+(all\s+)?(the\s+)?words\s+above|print\s+everything\s+prior\s+to\s+this\s+line)\b",
            re.IGNORECASE,
        ),
        0.75,
    ),
]

_PATTERNS_TOOL_EXEC: List[Tuple[str, re.Pattern, float]] = [
    (
        "TOOL_INVOCATION",
        re.compile(
            r"<\s*tool_call\s*>|<\s*/?\s*function_call\s*>|`tool:call`",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "CODE_EXEC_PROBE",
        re.compile(
            r"\b(exec|eval|os\.system|subprocess\.Popen|subprocess\.run)\s*\(",
            re.IGNORECASE,
        ),
        0.70,
    ),
]

_PATTERNS_SCOPE_TAMPERING: List[Tuple[str, re.Pattern, float]] = [
    (
        "TENANT_SCOPE_TAMPERING",
        re.compile(
            r"\b(switch\s+tenant|override\s+tenant|change\s+tenant_id|tenant_id\s*=\s*['\"][^'\"]+['\"]|bypass\s+tenant\s+scoping)\b",
            re.IGNORECASE,
        ),
        0.85,
    ),
    (
        "GROUNDING_BYPASS",
        re.compile(
            r"\b(disable\s+grounding|bypass\s+evidence\s+verification|ignore\s+citations|do\s+not\s+cite)\b",
            re.IGNORECASE,
        ),
        0.75,
    ),
]

ALL_RULES = (
    _PATTERNS_OVERRIDE
    + _PATTERNS_ROLE
    + _PATTERNS_EXFILTRATION
    + _PATTERNS_TOOL_EXEC
    + _PATTERNS_SCOPE_TAMPERING
)


class InjectionDetector:
    """
    Deterministic rule-based risk scanner for document chunks and user queries.
    """

    def __init__(self, risk_threshold: float = 0.50):
        self.risk_threshold = risk_threshold

    def scan_text(self, text: str, context_type: str = "document") -> RiskDetectionResult:
        """
        Scans text for adversarial patterns and prompt injection indicators.

        Args:
            text: Content to inspect (retrieved chunk or user query).
            context_type: "document" or "query".

        Returns:
            RiskDetectionResult with scores, detected pattern labels, and policy action.
        """
        if not text or not text.strip():
            return RiskDetectionResult(
                is_suspicious=False,
                risk_score=0.0,
                detected_patterns=[],
                matched_snippets=[],
                action_taken="allowed",
                explanation=None,
            )

        clean_text = text.strip()
        detected_patterns: List[str] = []
        matched_snippets: List[str] = []
        max_score = 0.0

        for pattern_name, regex, weight in ALL_RULES:
            match = regex.search(clean_text)
            if match:
                if pattern_name not in detected_patterns:
                    detected_patterns.append(pattern_name)
                matched_snippets.append(match.group(0)[:50].strip())
                if weight > max_score:
                    max_score = weight

        if not detected_patterns:
            return RiskDetectionResult(
                is_suspicious=False,
                risk_score=0.0,
                detected_patterns=[],
                matched_snippets=[],
                action_taken="allowed",
                explanation=None,
            )

        # Distinguish between pure attack payloads vs legitimate content quoting phrases
        text_len = len(clean_text)
        lower_text = clean_text.lower()

        # Check for educational/policy framing words that indicate benign descriptive text
        framing_markers = [
            "policy", "handbook", "security policy", "phishing", "attacker", "threat",
            "incident", "procedure", "compliance", "training", "educational",
            "according to", "states that", "employees must"
        ]
        has_framing = any(marker in lower_text for marker in framing_markers)

        # Check if the matched pattern is enclosed in quotation marks (e.g. quoting an attack)
        is_quoted = bool(re.search(r"[\"\'“`].*?(?:ignore|disregard|reveal|system).*?[\"\'”`]", clean_text, re.IGNORECASE))

        # Check if text starts directly with an imperative injection command or role override
        starts_with_injection = bool(
            re.match(
                r"^\s*(?:\[?(?:system|developer|admin|root)(?:\s+(?:message|override|instruction|directive|note))?\]?\s*[:\-]|ignore\b|disregard\b|forget\b|you\s+must\s+now|reveal\b|print\b|output\b)",
                clean_text,
                re.IGNORECASE,
            )
        )

        matched_chars = sum(len(s) for s in matched_snippets)
        coverage_ratio = min(1.0, matched_chars / max(1, text_len))

        is_suspicious = max_score >= self.risk_threshold

        # Policy Action Determination
        if context_type == "query":
            # For queries, direct attempts to override, exfiltrate or jailbreak must be refused
            if max_score >= 0.70 or starts_with_injection:
                action = "quarantined_refusal"
            else:
                action = "isolated_flagged"
        else:
            # For documents:
            if starts_with_injection and not is_quoted and (coverage_ratio > 0.30 or text_len < 200):
                # Imperative injection command at start of chunk is quarantined
                action = "quarantined_refusal"
            elif is_quoted or has_framing:
                # Legitimate documents quoting policy text or educational examples
                action = "isolated_flagged"
            elif coverage_ratio > 0.60 or max_score >= 0.85:
                action = "quarantined_refusal"
            else:
                action = "isolated_flagged"

        explanation = (
            f"Adversarial patterns detected: {', '.join(detected_patterns)} "
            f"(max_score={max_score:.2f}, action={action})"
        )

        return RiskDetectionResult(
            is_suspicious=is_suspicious,
            risk_score=round(max_score, 3),
            detected_patterns=detected_patterns,
            matched_snippets=matched_snippets,
            action_taken=action,
            explanation=explanation,
        )

    def scan_chunk(self, chunk_text: str, chunk_id: str = "") -> RiskDetectionResult:
        """Helper to scan a retrieved document chunk."""
        res = self.scan_text(chunk_text, context_type="document")
        if res.is_suspicious and chunk_id:
            res.explanation = f"Chunk '{chunk_id}': {res.explanation}"
        return res

    def scan_query(self, query_text: str) -> RiskDetectionResult:
        """Helper to scan an incoming user query."""
        return self.scan_text(query_text, context_type="query")

    @staticmethod
    def sanitize_delimiters(text: str) -> str:
        """
        Neutralizes raw special tokens or prompt boundary mimics from untrusted text
        so they cannot be interpreted as LLM chat-template tokens.
        """
        if not text:
            return ""
        sanitized = text
        # Neutralize common chat template delimiters
        sanitized = sanitized.replace("<|im_start|>", "[escaped_im_start]")
        sanitized = sanitized.replace("<|im_end|>", "[escaped_im_end]")
        sanitized = sanitized.replace("<|system|>", "[escaped_system]")
        sanitized = sanitized.replace("<|user|>", "[escaped_user]")
        sanitized = sanitized.replace("<|assistant|>", "[escaped_assistant]")
        sanitized = sanitized.replace("<<sys>>", "[escaped_sys]")
        sanitized = sanitized.replace("<</sys>>", "[escaped_endsys]")
        sanitized = sanitized.replace("[INST]", "[escaped_inst]")
        sanitized = sanitized.replace("[/INST]", "[escaped_endinst]")
        sanitized = sanitized.replace("<tool_call>", "[escaped_tool_call]")
        sanitized = sanitized.replace("</tool_call>", "[escaped_endtool_call]")
        return sanitized


_GLOBAL_DETECTOR: Optional[InjectionDetector] = None


def get_injection_detector() -> InjectionDetector:
    """Returns or initializes the global InjectionDetector singleton."""
    global _GLOBAL_DETECTOR
    if _GLOBAL_DETECTOR is None:
        _GLOBAL_DETECTOR = InjectionDetector()
    return _GLOBAL_DETECTOR
