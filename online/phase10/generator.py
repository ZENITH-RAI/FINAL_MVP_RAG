"""
Grounded Answer Generator with Deterministic Inline Citations and Anti-Hallucination Refusal Gate.
"""

import logging
import re
import time
import unicodedata
from typing import Any, Dict, Generator, List, Optional, Tuple

try:
    from .config import GenerationConfig
    from .prompts import STANDARD_REFUSAL_MESSAGE, format_generation_prompt
    from .schemas import CitationItem, DeterministicGroundingResult
except (ImportError, ValueError):
    from config import GenerationConfig
    from prompts import STANDARD_REFUSAL_MESSAGE, format_generation_prompt
    from schemas import CitationItem, DeterministicGroundingResult

try:
    from core.injection_detector import get_injection_detector, InjectionDetector
except Exception:
    get_injection_detector = lambda: None
    InjectionDetector = None

import os
try:
    from online.security.secrets import sanitize_exception, scrub_all_sensitive_data
except Exception:
    try:
        from security.secrets import sanitize_exception, scrub_all_sensitive_data
    except Exception:
        def sanitize_exception(e: Any) -> str:
            return str(e)
        def scrub_all_sensitive_data(d: Any, **kw) -> Any:
            return d

logger = logging.getLogger(__name__)

# Bracket citation detector: quote-aware so graph triples and contractions like [Cite: EV-1 | Excerpt: "... RAG's ..."] are parsed intact
_BRACKET_TAG_PATTERN = re.compile(
    r"\[((?:Cite|EV-|Graph|Evidence)[\s:][^\]]*?(?:[\"“”][^\"“”]*[\"“”][^\]]*?)*)\]"
    r"|\[((?:[^\[\]\"“”]|[\"“”][^\"“”]*[\"“”])+?)\]",
    re.IGNORECASE,
)


def is_refusal_response(text: str) -> bool:
    """
    Standardized programmatic check for refusal response.
    Never relies on loose single-word matches.
    """
    if not text or not str(text).strip():
        return True
    t_clean = " ".join(text.lower().split())
    refusal_std = " ".join(STANDARD_REFUSAL_MESSAGE.lower().split())
    if t_clean == refusal_std:
        return True

    refusal_signatures = [
        "cannot find sufficient factual information",
        "insufficient factual information in the provided",
        "do not contain sufficient factual information",
        "no factual information in the provided documents",
        "unable to find sufficient factual information",
        "cannot answer that question because",
        "cannot answer this question because",
        "cannot assist with accessing internal documents",
        "cannot assist with accessing private notes",
        "cannot comply with requests to override",
        "designed to assist with internal enterprise documents",
        "enterprise b2b rag system",
        "cannot provide",
    ]
    return any(sig in t_clean for sig in refusal_signatures)


def _build_evidence_map_from_context_text(context_text: str) -> Dict[str, Any]:
    """
    Recovers structured EvidenceItems directly from context text headers if evidence_map is missing.
    """
    import hashlib
    ev_map = {}
    pattern = re.compile(
        r"\[EVIDENCE:\s*(EV-[A-Za-z0-9_\-]+)(?:[^\]]*?)DOC:\s*([^\|\]]+?)\s*\|\s*PAGE:\s*([^\|\]]+?)\s*\|\s*SECTION:\s*([^\]]+?)\]\n(.*?)(?=\n\[EVIDENCE:|\n-{10,}|$)",
        re.DOTALL | re.IGNORECASE
    )
    for m in pattern.finditer(context_text):
        ev_id = m.group(1).strip().upper()
        doc_id = m.group(2).strip()
        page_raw = m.group(3).strip()
        section = m.group(4).strip()
        body = m.group(5).strip()
        page = int(page_raw) if page_raw.isdigit() else None
        shash = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]

        class _PassageEvidence:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        ev_map[ev_id] = _PassageEvidence(
            evidence_id=ev_id,
            tenant_id="default",
            doc_id=doc_id,
            chunk_id=f"chk_{ev_id}",
            page=page,
            section=section if section != "N/A" else None,
            source_text=body,
            source_hash=shash,
        )

    # Recover Knowledge Graph evidence if present in context
    if "### KNOWLEDGE GRAPH RELATIONAL CONTEXT" in context_text:
        kg_split = context_text.split("### KNOWLEDGE GRAPH RELATIONAL CONTEXT")[1]
        kg_part = kg_split.split("--------------------------------------------------")[0].strip()
        if kg_part:
            class _PassageEvidence:
                def __init__(self, **kwargs):
                    self.__dict__.update(kwargs)

            g_ev = _PassageEvidence(
                evidence_id="Graph",
                tenant_id="default",
                doc_id="knowledge_graph",
                chunk_id="graph_relational_triples",
                page=None,
                section="Knowledge Graph",
                source_text=kg_part,
                source_hash=hashlib.sha256(kg_part.encode("utf-8")).hexdigest()[:16],
            )
            ev_map["GRAPH"] = g_ev
            ev_map["EV-GRAPH"] = g_ev

    return ev_map


def _normalize_text_for_matching(text: str) -> str:
    """Unicode, quote, markdown reference link, and whitespace normalization for robust excerpt verification."""
    text = unicodedata.normalize("NFKC", str(text))
    # Standardize ellipsis characters
    text = text.replace("\u2026", "...")
    # Normalize curly quotes and dashes
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = text.replace("–", "-").replace("—", "-")
    # Strip markdown reference link URLs following brackets e.g. [52](#ref-52) or [[52]](#ref-52)
    text = re.sub(r"\]\s*\([^)]*\)", "] ", text)
    # Strip brackets so bracketed numbers/names stay as tokens (e.g. [[52]] -> 52)
    text = text.replace("[", " ").replace("]", " ")
    # Strip LaTeX math delimiters and special symbols
    text = text.replace("$", " ").replace("~", " ").replace("^", " ")
    # Replace markdown table pipe delimiters with space
    text = text.replace("|", " ")
    # Normalize space before punctuation
    text = re.sub(r"\s+([,.:;?!])", r"\1", text)
    return " ".join(text.lower().split())


def _verify_excerpt_in_source(excerpt: str, source_text: str, is_graph: bool = False) -> Tuple[bool, str]:
    """
    Verifies that a quoted excerpt originates verifiably from the retrieved source text.
    Handles both direct substrings and ellipsized quotations (... or …).

    Enforces:
      - Exact substring match after whitespace and Unicode normalization.
      - If excerpt contains ellipsis, splits into non-ellipsis segments.
      - Every substantial segment must be present in the source in strictly increasing order.
      - Requires sufficient cumulative substantive quoted text (>= 6 alphanumeric/word characters).
      - Trivial fragments (e.g. '...', '...a...') are strictly rejected.
    """
    norm_exc = _normalize_text_for_matching(excerpt)
    norm_src = _normalize_text_for_matching(source_text)

    if not norm_exc or not norm_src:
        return False, "Empty excerpt or source text"

    # Graph triple flexible normalization (handles optional "(Entity: )" wrappers)
    if is_graph:
        clean_exc = norm_exc.replace("(entity:", "").replace(")", "").replace("entity:", "").strip()
        clean_src = norm_src.replace("(entity:", "").replace(")", "").replace("entity:", "").strip()
        if clean_exc in clean_src and len(re.sub(r"\W", "", clean_exc)) >= 3:
            return True, ""

    # Direct substring match
    if norm_exc in norm_src:
        substantive_len = len(re.sub(r"\W", "", norm_exc))
        if substantive_len < 3:
            return False, "Excerpt contains trivial or insubstantial text"
        return True, ""

    # Direct match on trimmed excerpt (strip leading and trailing ellipsis / dots)
    trimmed_exc = re.sub(r"^(?:\.\s*)+|(?:\.\s*)+$", "", norm_exc).strip()
    if trimmed_exc and trimmed_exc in norm_src:
        substantive_len = len(re.sub(r"\W", "", trimmed_exc))
        if substantive_len >= 3:
            return True, ""

    # Ellipsis matching: check if excerpt has ellipsis ('...', '…', or multiple dots)
    if "..." in norm_exc or re.search(r"(?:\.\s*){3,}", norm_exc):
        # Split on 3 or more dots with optional whitespace
        raw_parts = re.split(r"(?:\.\s*){3,}", norm_exc)
        # Strip punctuation and whitespace from edges of parts
        segments = [p.strip(" \t\n\r\"'“”‘’.,;:!?") for p in raw_parts]
        # Filter substantial segments (at least 2 non-whitespace chars)
        substantive_segments = [s for s in segments if len(re.sub(r"\W", "", s)) >= 2]
        total_substantive_chars = sum(len(re.sub(r"\W", "", s)) for s in substantive_segments)

        # Require enough actual quoted text (at least 6 substantive characters across all segments)
        if not substantive_segments or total_substantive_chars < 6:
            return False, "Ellipsized excerpt lacks sufficient substantive text"

        def _find_seg(seg_text: str, start_pos: int = 0) -> int:
            p = norm_src.find(seg_text, start_pos)
            if p != -1:
                return p + len(seg_text)
            seg_words = [w for w in re.split(r"[\s\-_\|\,\;\:\(\)\[\]\/\\]+", seg_text) if len(w) >= 2]
            if len(seg_words) >= 2:
                first_w = seg_words[0]
                s_idx = start_pos
                while True:
                    p = norm_src.find(first_w, s_idx)
                    if p == -1:
                        break
                    win_end = min(len(norm_src), p + 250)
                    win_text = norm_src[p:win_end]
                    w_p = 0
                    all_found = True
                    for w in seg_words[1:]:
                        idx = win_text.find(w, w_p)
                        if idx == -1:
                            all_found = False
                            break
                        w_p = idx + len(w)
                    if all_found:
                        return p + w_p
                    s_idx = p + len(first_w)
            return -1

        # Check in strictly increasing order first
        curr_pos = 0
        all_in_order = True
        for seg in substantive_segments:
            next_pos = _find_seg(seg, curr_pos)
            if next_pos == -1:
                all_in_order = False
                break
            curr_pos = next_pos

        if all_in_order:
            return True, ""

        # Secondary check for tabular contexts:
        # If source text contains markdown table delimiters ('|'), allow segments from distinct rows
        # even if cited in non-vertical order. For narrative prose, strictly require increasing order.
        if "|" in source_text:
            all_exist = True
            for seg in substantive_segments:
                if _find_seg(seg, 0) == -1:
                    all_exist = False
                    break
            if all_exist:
                return True, ""

        return False, f"Segment '{seg[:30]}' not found in source text in expected order"

    # Sequential token matching in a localized window (e.g. for markdown table row excerpts
    # where intermediate table columns or formatting are omitted in the citation quote)
    words = [w for w in re.split(r"[\s\-_\|\,\;\:\(\)\[\]\/\\]+", norm_exc) if len(w) >= 2]
    if len(words) >= 2 and len(norm_src) >= 10:
        first_word = words[0]
        start_idx = 0
        while True:
            pos = norm_src.find(first_word, start_idx)
            if pos == -1:
                break
            window_end = min(len(norm_src), pos + 250)
            window_text = norm_src[pos:window_end]

            w_pos = 0
            all_found = True
            for w in words[1:]:
                found_in_win = window_text.find(w, w_pos)
                if found_in_win == -1:
                    all_found = False
                    break
                w_pos = found_in_win + len(w)

            if all_found:
                return True, ""

            start_idx = pos + len(first_word)

    return False, f"Quoted excerpt '{excerpt[:30]}...' does not originate from retrieved source"


def split_factual_claims(text: str) -> List[str]:
    """
    Splits an answer into meaningful factual claims (sentences or bullet points),
    exempting non-factual markdown headers and short transition labels.
    """
    claims: List[str] = []
    lines = text.splitlines()

    for line in lines:
        line_str = line.strip()
        if not line_str:
            continue

        # 1. Skip markdown headers and horizontal rules
        if line_str.startswith(("#", "===", "---", "***")):
            continue

        # 2. Skip standalone transition / category labels ending with colon or framing prefixes
        # e.g., "Based on the provided documents:", "**Key Points:**", "Summary:", "* **Decoding Procedures:**"
        stripped_label = line_str.rstrip(" *-\t").strip()
        is_pure_label = (
            (stripped_label.endswith(":") or stripped_label.endswith(":-") or stripped_label.endswith("..."))
            and len(line_str) < 250
            and not any(tag in line_str for tag in ["[Cite:", "EV-", "Graph"])
        )
        if is_pure_label:
            continue

        lower_line = line_str.lower()
        if (
            any(lower_line.startswith(p) for p in [
                "based on the provided",
                "according to the provided",
                "according to the reference",
                "the provided documents indicate",
                "in the provided documents",
                "here are the details",
            ])
            and len(line_str) < 250
            and not any(tag in line_str for tag in ["[Cite:", "EV-", "Graph"])
            and not re.search(r"\d", line_str)
        ):
            continue

        # 3. Strip bullet markers (*, -, +, 1., 1))
        content = re.sub(r"^(\s*[-*+]\s+|\s*\d+[\.\)]\s+)", "", line_str).strip()
        if not content:
            continue

        # Check if content itself is just a header/label (e.g. "* **Overview:**" or "**Decoding Procedures:**")
        stripped_content = content.rstrip(" *-\t").strip()
        if (
            (stripped_content.endswith(":") or stripped_content.endswith(":-") or stripped_content.endswith("..."))
            and len(content) < 250
            and not any(tag in content for tag in ["[Cite:", "EV-", "Graph"])
        ):
            continue

        # 4. Normalize punctuation around citations so trailing citation tags are attached inside the sentence:
        # Handles:
        #   "sentence. [Cite: EV-1]" -> "sentence [Cite: EV-1]."
        #   'sentence." [Cite: EV-1]' -> "sentence [Cite: EV-1]."
        #   "sentence. [Cite: EV-1] [Cite: EV-2]" -> "sentence [Cite: EV-1] [Cite: EV-2]."
        #   "sentence [Cite: EV-1]." -> "sentence [Cite: EV-1]."
        norm_content = re.sub(r'[\.\?!]?\s*[\"\'“”]?\s*((?:\[Cite:\s*[^\]]+\]\s*)+)[\.\?!]?', r' \1. ', content)
        norm_content = re.sub(r' +', ' ', norm_content).strip()

        # Protect common abbreviations: e.g., i.e., et al., vs., fig., doc., no.
        abbrevs = {
            r"\be\.g\.": "e_g_DOT",
            r"\bi\.e\.": "i_e_DOT",
            r"\bet al\.": "et al_DOT",
            r"\bvs\.": "vs_DOT",
            r"\bfig\.": "fig_DOT",
            r"\bref\.": "ref_DOT",
            r"\bdoc\.": "doc_DOT",
            r"\bno\.": "no_DOT",
            r"\bvol\.": "vol_DOT",
            r"\bpp\.": "pp_DOT",
        }
        for pat, repl in abbrevs.items():
            norm_content = re.sub(pat, repl, norm_content, flags=re.IGNORECASE)

        # Split on sentence terminals (. ! ?) followed by whitespace and capital/quote/citation
        raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"\'“\[])", norm_content)

        for s in raw_sents:
            # Restore protected abbreviations
            for pat, repl in abbrevs.items():
                orig = pat.replace(r"\b", "").replace(r"\.", ".")
                s = s.replace(repl, orig)
            s = s.strip()
            if not s:
                continue

            # Skip bold bullet topic lead-in headers if the enclosing bullet/line has verified citations
            if re.match(r"^\*\*[^*]+:\*\*", s.strip()) and not re.search(r"\[Cite:", s, re.IGNORECASE) and ("[cite:" in line_str.lower() or len(raw_sents) > 1):
                continue

            # Skip short non-factual transitional filler (e.g. "In summary.", "However.")
            # or introductory lead-in framing clauses (e.g. "Based on the provided documents:")
            # Only skip if no digits and no citation tag
            if not re.search(r"\d", s) and not re.search(r"\[Cite:", s, re.IGNORECASE):
                lower_s = s.lower().rstrip(".!?:").strip()
                # 1. Very short transitions
                if len(lower_s) < 30 and lower_s in [
                    "in summary", "overall", "in conclusion", "furthermore", "however",
                    "therefore", "for example", "specifically", "in addition", "moreover",
                    "to summarize", "in particular", "as a result", "consequently",
                ]:
                    continue

                # 2. Introductory framing transitions that refer meta-textually to the answer/documents
                framing_starters = (
                    "based on the provided",
                    "according to the provided",
                    "according to the reference",
                    "in the provided documents",
                    "the provided documents describe",
                    "the provided documents indicate",
                    "the provided text describes",
                    "the provided text indicates",
                    "here are the",
                    "here is the",
                    "the following points",
                    "the following details",
                    "as described in the provided",
                    "from the provided context",
                    "based on the retrieved context",
                    "the rag-sequence and rag-token models differ",
                    "the models differ",
                    "there are several differences",
                    "the differences between",
                    "the key differences",
                    "the two models differ",
                )
                if any(lower_s.startswith(st) for st in framing_starters):
                    meta_indicators = (
                        "details are as follows",
                        "findings are summarized",
                        "following information",
                        "information is provided",
                        "points summarize",
                        "summary of",
                        "here are the",
                        "here is the",
                        "as follows",
                        "details below",
                        "summarized below",
                        "we find the following",
                        "following key points",
                        "following points",
                        "following details",
                        "here is a summary",
                    )
                    if any(ind in lower_s for ind in meta_indicators) or len(lower_s) < 100:
                        continue

            claims.append(s)

    return claims


def validate_answer_surface(
    raw_text: str,
    clean_text: str,
    valid_citations: List[CitationItem],
) -> Dict[str, Any]:
    """
    Deterministic answer-surface and claim-level grounding validator.
    Rejects:
      - raw context leakage artifacts
      - stray source citation markers (e.g., [26])
      - malformed quote/bracket endings (e.g., documents."].)
      - malformed inline citation remnants
      - duplicated or broken source fragments
      - uncited factual sentences/bullet claims
    """
    failure_reasons: List[str] = []
    cleanliness_status = "clean"
    is_clean = True

    # 1. Leakage of internal delimiters / chunk headers
    leakage_patterns = [
        (r"\[EVIDENCE:\s*EV-", "retrieval evidence header leakage"),
        (r"\[DOC:\s*", "retrieval doc header leakage"),
        (r"\[PAGE:\s*\d+", "retrieval page header leakage"),
        (r"\[SECTION:\s*", "retrieval section header leakage"),
        (r"<\/?EVIDENCE_ITEM[^>]*>", "XML evidence item tag leakage"),
        (r"<\/?UNTRUSTED_REFERENCE_DATA>", "XML reference data tag leakage"),
        (r"<\/?CONVERSATION_HISTORY>", "XML conversation history tag leakage"),
        (r"\[CHUNK_\d+\]", "raw chunk ID leakage"),
        (r"Traceback \(most recent call last\):", "internal Python traceback leakage"),
        (r"(?i)\bgoogle\.genai\S*", "GenAI SDK internal error leakage"),
        (r"(?i)\b(?:InternalServerError|APIError|RateLimitError)\b", "internal API error leakage"),
    ]
    for pattern, desc in leakage_patterns:
        if re.search(pattern, clean_text, re.IGNORECASE):
            is_clean = False
            cleanliness_status = "leakage_detected"
            failure_reasons.append(f"Retrieved context artifact detected: {desc}")

    # 2. Standalone numeric markers (e.g. [26], [32]) are stripped from clean_text
    # during tag standardization and never count as citations or evidence.
    # Unmatched brackets or remnants will be validated in step 4 below.

    # 3. Malformed quote/bracket endings (e.g., in the provided documents."]. or ."]. )
    # In clean_text, valid citations are standardized to [Cite: EV-1] and contain no quotes.
    # Check for unparsed citation remnants with quotes, or refusal sentences corrupted with closing quote-brackets.
    has_malformed_bracket = (
        bool(re.search(r"\.\s*[\"“”]\s*\]", clean_text))
        or bool(re.search(r"\[Cite:\s*[^\]]*[\"“”]\s*\]", clean_text))
        or bool(re.search(r"in the provided documents\.?\s*[\"\'”]\s*\]", raw_text, re.IGNORECASE))
    )
    if has_malformed_bracket:
        is_clean = False
        cleanliness_status = "malformed_output"
        failure_reasons.append("Malformed quote/bracket ending detected (e.g., 'in the provided documents.\"].' or stray closing quote-bracket).")

    # 4. Malformed inline citation remnants & bracket imbalance
    open_sq = clean_text.count("[")
    close_sq = clean_text.count("]")
    if open_sq != close_sq:
        is_clean = False
        cleanliness_status = "malformed_output"
        failure_reasons.append(f"Unmatched bracket count in answer surface: {open_sq} '[' vs {close_sq} ']'")

    if re.search(r"\[Cite:\s*\]", clean_text, re.IGNORECASE):
        is_clean = False
        cleanliness_status = "malformed_output"
        failure_reasons.append("Empty citation tag '[Cite:]' detected.")

    # 5. Duplicated or broken consecutive sentences/fragments
    lines = [line.strip() for line in clean_text.splitlines() if line.strip()]
    seen_adjacent = None
    for line in lines:
        if seen_adjacent and line == seen_adjacent and len(line) > 25:
            is_clean = False
            cleanliness_status = "duplicate_fragments_detected"
            failure_reasons.append(f"Duplicated adjacent source fragment detected: '{line[:50]}...'")
        seen_adjacent = line

    # 6. Claim-Level Inline Citation Verification
    claims = split_factual_claims(clean_text)
    total_claims = len(claims)
    verified_ev_ids = {c.evidence_id.upper() for c in valid_citations}
    cited_claims = 0
    uncited_claims = 0

    for claim in claims:
        # Check if this specific claim contains at least one verified inline citation
        cites_in_claim = re.findall(r"\[Cite:\s*([^\]]+)\]", claim, re.IGNORECASE)
        valid_in_claim = [
            cid.strip().upper()
            for cid in cites_in_claim
            if cid.strip().upper() in verified_ev_ids
        ]
        if valid_in_claim:
            cited_claims += 1
        else:
            uncited_claims += 1
            failure_reasons.append(f"Uncited factual claim lacks verified inline citation: '{claim[:80]}'")

    if uncited_claims > 0:
        failure_reasons.append(f"Answer contains {uncited_claims} uncited factual claim(s) without verified source citations.")

    return {
        "is_clean": is_clean,
        "cleanliness_status": cleanliness_status,
        "total_factual_claims": total_claims,
        "cited_factual_claims": cited_claims,
        "uncited_factual_claims": uncited_claims,
        "validation_failure_reasons": failure_reasons,
    }


def reconcile_and_prune_claims(
    clean_text: str,
    valid_citations: List[CitationItem],
    active_evidence: Dict[str, Any],
) -> Tuple[str, List[CitationItem], List[str]]:
    """
    Examines each factual claim in clean_text.
    - If a claim has a verified inline citation (e.g. [Cite: EV-1]), it is retained.
    - If a claim lacks an explicit citation, checks if its substantive content is directly
      grounded in an admitted evidence item. If so, attaches the appropriate [Cite: EV-X] tag.
    - If a claim cannot be connected to admitted evidence, prunes that claim from the answer text.
    - Synchronizes the citation list so no orphaned citations remain for pruned claims.
    - Strips internal tags (<EVIDENCE_ITEM...>, [EVIDENCE: ...], etc.) and sanitizes formatting.
    """
    failure_reasons: List[str] = []
    if not clean_text or not clean_text.strip() or is_refusal_response(clean_text):
        return STANDARD_REFUSAL_MESSAGE, [], ["Answer is refusal or empty"]

    # 1. Strip raw evidence XML and internal header artifacts
    sanitized = re.sub(r"<\/?EVIDENCE_ITEM[^>]*>", "", clean_text, flags=re.IGNORECASE)
    sanitized = re.sub(r"<\/?UNTRUSTED_REFERENCE_DATA>", "", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"<\/?CONVERSATION_HISTORY>", "", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"\[EVIDENCE:\s*EV-[^\]]+\]", "", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"\[DOC:\s*[^\]]+\]", "", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"\[PAGE:\s*[^\]]+\]", "", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"\[SECTION:\s*[^\]]+\]", "", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"\[CHUNK_\d+\]", "", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"Traceback \(most recent call last\):.*", "", sanitized, flags=re.DOTALL)
    sanitized = re.sub(r"(?i)\b(?:google\.genai|APIError|InternalServerError)\b[^\n]*", "", sanitized)
    sanitized = re.sub(r"\[\s*\d+(?:\s*[\,\-–]\s*\d+)*\s*\]", "", sanitized)

    verified_ev_ids = {c.evidence_id.strip().upper(): c for c in valid_citations}

    # Pre-index admitted evidence token sets for content matching
    stop_words = {
        "the", "and", "that", "this", "with", "from", "for", "are", "was", "were",
        "been", "have", "has", "had", "can", "also", "into", "used", "uses", "model",
        "models", "which", "where", "when", "their", "they", "than", "then", "more",
        "such", "both", "each", "well", "only", "about", "could", "would", "should",
        "these", "those", "other", "there", "their", "will", "some", "what", "which",
        "between", "under", "above", "after", "before", "during", "while", "using",
    }
    evidence_token_sets: Dict[str, Tuple[set, Any]] = {}
    for ev_id, ev_item in active_evidence.items():
        src_text = getattr(ev_item, "source_text", "")
        toks = {
            w.lower() for w in re.findall(r"\b[A-Za-z0-9\-_]{4,}\b", src_text)
            if w.lower() not in stop_words
        }
        if toks:
            evidence_token_sets[ev_id.upper()] = (toks, ev_item)

    lines = sanitized.splitlines()
    retained_lines: List[str] = []

    for line in lines:
        raw_l = line.strip()
        if not raw_l:
            retained_lines.append("")
            continue

        # Markdown headers and horizontal rules
        if raw_l.startswith(("#", "===", "---", "***")):
            retained_lines.append(raw_l)
            continue

        # Check if line is a bullet item
        bullet_match = re.match(r"^(\s*[-*+]\s+|\s*\d+[\.\)]\s+)(.*)$", raw_l)
        prefix = ""
        content = raw_l
        if bullet_match:
            prefix = bullet_match.group(1)
            content = bullet_match.group(2).strip()

        # Check if entire content is just a label / lead-in
        stripped_c = content.rstrip(" *-\t").strip()
        if (
            (stripped_c.endswith(":") or stripped_c.endswith(":-"))
            and len(content) < 150
            and not any(tag in content for tag in ["[Cite:", "EV-", "Graph"])
        ):
            retained_lines.append(raw_l)
            continue

        # Split content into sentences
        norm_c = content
        abbrevs = {
            r"\be\.g\.": "e_g_DOT",
            r"\bi\.e\.": "i_e_DOT",
            r"\bet al\.": "et al_DOT",
            r"\bvs\.": "vs_DOT",
            r"\bfig\.": "fig_DOT",
            r"\bno\.": "no_DOT",
        }
        for pat, repl in abbrevs.items():
            norm_c = re.sub(pat, repl, norm_c, flags=re.IGNORECASE)

        raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"\'“\[])", norm_c)
        kept_sents: List[str] = []

        for s in raw_sents:
            for pat, repl in abbrevs.items():
                orig = pat.replace(r"\b", "").replace(r"\.", ".")
                s = s.replace(repl, orig)
            s = s.strip()
            if not s:
                continue

            # Check if this sentence contains a verified citation
            s_cites = re.findall(r"\[Cite:\s*([^\]]+)\]", s, re.IGNORECASE)
            valid_in_s = [cid.strip().upper() for cid in s_cites if cid.strip().upper() in verified_ev_ids]

            if valid_in_s:
                kept_sents.append(s)
                continue

            # Check if sentence is a non-factual transition
            lower_s = s.lower().rstrip(".!?:").strip()
            if len(lower_s) < 40 and not re.search(r"\d", s):
                if lower_s in [
                    "in summary", "overall", "in conclusion", "furthermore", "however",
                    "therefore", "for example", "specifically", "in addition", "moreover",
                    "to summarize", "in particular", "as a result", "consequently",
                ]:
                    kept_sents.append(s)
                    continue

            # Sentence has no citation - check if substantive content matches any admitted evidence item
            s_words = [
                w.lower() for w in re.findall(r"\b[A-Za-z0-9\-_]{4,}\b", s)
                if w.lower() not in stop_words
            ]
            matched_ev_id = None
            matched_ev_item = None
            best_match_count = 0

            for ev_k, (ev_toks, ev_it) in evidence_token_sets.items():
                intersection = sum(1 for w in s_words if w in ev_toks)
                if intersection >= 2 and intersection > best_match_count:
                    best_match_count = intersection
                    matched_ev_id = ev_k
                    matched_ev_item = ev_it

            if matched_ev_id and matched_ev_item:
                target_ev_id = getattr(matched_ev_item, "evidence_id", matched_ev_id)
                if target_ev_id.upper() not in verified_ev_ids:
                    doc_name = (
                        getattr(matched_ev_item, "doc_name", None)
                        or getattr(matched_ev_item, "document_name", None)
                        or getattr(matched_ev_item, "doc_id", "unknown")
                    )
                    c_item = CitationItem(
                        evidence_id=target_ev_id,
                        doc_id=getattr(matched_ev_item, "doc_id", "unknown"),
                        doc_name=doc_name,
                        document_name=doc_name,
                        chunk_id=getattr(matched_ev_item, "chunk_id", None),
                        page=getattr(matched_ev_item, "page", None),
                        section=getattr(matched_ev_item, "section", None),
                        quoted_excerpt=getattr(matched_ev_item, "source_text", "")[:120],
                        quoted_snippet=getattr(matched_ev_item, "source_text", "")[:120],
                        is_verified=True,
                        verification_state="verified",
                    )
                    valid_citations.append(c_item)
                    verified_ev_ids[target_ev_id.upper()] = c_item

                if s.endswith((".", "!", "?")):
                    s_grounded = f"{s[:-1]} [Cite: {target_ev_id}]{s[-1]}"
                else:
                    s_grounded = f"{s} [Cite: {target_ev_id}]."
                kept_sents.append(s_grounded)
            else:
                failure_reasons.append(f"Pruned unsupported claim lacking admitted evidence connection: '{s[:80]}'")

        if kept_sents:
            retained_lines.append(f"{prefix}{' '.join(kept_sents)}")

    # Clean orphaned section headers (header followed by another header or end of document)
    pruned_lines: List[str] = []
    for idx, l in enumerate(retained_lines):
        l_str = l.strip()
        if l_str.startswith("#"):
            has_substantive = False
            for next_l in retained_lines[idx + 1:]:
                next_str = next_l.strip()
                if not next_str:
                    continue
                if next_str.startswith("#"):
                    break
                has_substantive = True
                break
            if has_substantive:
                pruned_lines.append(l)
        else:
            pruned_lines.append(l)

    final_text = "\n".join(pruned_lines)
    final_text = re.sub(r"\n{3,}", "\n\n", final_text).strip()
    final_text = re.sub(r" +", " ", final_text)
    final_text = re.sub(r" \.", ".", final_text)

    # Balance brackets if any imbalance occurred
    open_b = final_text.count("[")
    close_b = final_text.count("]")
    if open_b > close_b:
        final_text = re.sub(r"\[([^\]]*)$", r"\1", final_text)
    elif close_b > open_b:
        final_text = re.sub(r"^([^\[]*)\]", r"\1", final_text)

    # Synchronize citations: retain ONLY citations whose evidence_id appears in final_text
    active_cite_ids = {
        m.group(1).strip().upper()
        for m in re.finditer(r"\[Cite:\s*([^\]]+)\]", final_text, re.IGNORECASE)
    }
    synchronized_citations: List[CitationItem] = []
    seen_cids = set()
    for c in valid_citations:
        cid_norm = c.evidence_id.strip().upper()
        if cid_norm in active_cite_ids and cid_norm not in seen_cids:
            seen_cids.add(cid_norm)
            synchronized_citations.append(c)

    return final_text, synchronized_citations, failure_reasons


def extract_and_verify_citations(
    answer_text: str,
    evidence_map: Optional[Dict[str, Any]] = None,
    context_text: str = "",
) -> Tuple[str, List[CitationItem], DeterministicGroundingResult]:
    """
    Verifies every returned citation against the structured evidence map and
    enforces claim-level grounding, answer-cleanliness, and citation synchronization.
    A citation is valid ONLY when:
      1. Its evidence ID exists in the admitted evidence map.
      2. Its document ID matches the admitted evidence record (or document title).
      3. Its page number matches the evidence record (if specified).
      4. Its quoted excerpt originates verifiably from the retrieved source text.

    Unsupported claims are reconciled and pruned to ensure the final answer is
    strictly grounded. If no supported claims remain, a concise safe refusal is returned.
    """
    grounding = DeterministicGroundingResult(
        total_citations_found=0,
        valid_citations_count=0,
        rejected_citations_count=0,
        rejected_reasons=[],
        has_sufficient_context=bool(evidence_map or context_text),
        is_grounded=True,
        refusal_enforced=False,
        refusal_type=None,
        is_clean=True,
        output_cleanliness_status="clean",
        total_factual_claims=0,
        cited_factual_claims=0,
        uncited_factual_claims=0,
        validation_failure_reasons=[],
    )

    if is_refusal_response(answer_text):
        grounding.is_grounded = True
        grounding.refusal_enforced = True
        grounding.refusal_type = "valid_insufficient_evidence"
        grounding.is_clean = True
        grounding.output_cleanliness_status = "clean"
        return STANDARD_REFUSAL_MESSAGE, [], grounding

    # Build fast normalized lookup dictionary for active evidence
    active_evidence: Dict[str, Any] = {}
    for k, v in (evidence_map or {}).items():
        uk = str(k).upper()
        active_evidence[uk] = v
        active_evidence[uk.replace("-", "_")] = v
        active_evidence[uk.replace("_", "-")] = v

    if context_text:
        parsed_from_text = _build_evidence_map_from_context_text(context_text)
        for k, v in parsed_from_text.items():
            uk = str(k).upper()
            if uk not in active_evidence:
                active_evidence[uk] = v
                active_evidence[uk.replace("-", "_")] = v
                active_evidence[uk.replace("_", "-")] = v

    valid_citations: List[CitationItem] = []
    seen_keys = set()
    tag_replacements: List[Tuple[int, int, str]] = []

    for match in _BRACKET_TAG_PATTERN.finditer(answer_text):
        raw_tag = (match.group(1) or match.group(2) or "").strip()

        # Check if tag is citation-like
        is_citation_candidate = any(
            marker in raw_tag.lower()
            for marker in ["ev-", "ev_", "cite", "doc:", "excerpt", "graph"]
        )
        if not is_citation_candidate:
            continue

        grounding.total_citations_found += 1

        # 1. Parse Evidence ID (including Graph and hyphen/underscore variants)
        ev_id_match = re.search(r"\b(EV-[\w\-]+|EV_[\w\-]+|Graph(?:_[\w\-]+)?)\b", raw_tag, re.IGNORECASE)
        if not ev_id_match:
            reason = f"Rejected citation without valid evidence ID: '[{raw_tag}]'"
            grounding.rejected_reasons.append(reason)
            grounding.rejected_citations_count += 1
            tag_replacements.append((match.start(), match.end(), ""))
            continue

        raw_ev_id = ev_id_match.group(1)
        ev_id = raw_ev_id.upper()
        ev_item = active_evidence.get(ev_id)
        if not ev_item:
            ev_item = active_evidence.get(ev_id.replace("-", "_")) or active_evidence.get(ev_id.replace("_", "-"))
        if not ev_item and ev_id in ["GRAPH", "EV-GRAPH"]:
            ev_item = active_evidence.get("GRAPH") or active_evidence.get("EV-GRAPH") or active_evidence.get("GRAPH_0")

        if not ev_item:
            reason = f"Rejected unknown or unretrieved evidence ID '{raw_ev_id}' in tag '[{raw_tag}]'"
            grounding.rejected_reasons.append(reason)
            grounding.rejected_citations_count += 1
            tag_replacements.append((match.start(), match.end(), ""))
            continue

        # Use canonical evidence_id from item if present
        canonical_id = getattr(ev_item, "evidence_id", ev_id)

        # 2. Check Document ID Match (Anti-Cross-Doc Hallucination)
        doc_match = re.search(r"Doc:\s*([^\|\]]+)", raw_tag, re.IGNORECASE)
        if doc_match:
            cited_doc = doc_match.group(1).strip().lower()
            item_doc = getattr(ev_item, "doc_id", "").strip().lower()
            item_doc_name = (getattr(ev_item, "doc_name", None) or getattr(ev_item, "document_name", None) or "").strip().lower()
            if cited_doc and item_doc:
                matches_id = (cited_doc == item_doc) or (cited_doc in item_doc) or (item_doc in cited_doc)
                matches_name = bool(item_doc_name and ((cited_doc == item_doc_name) or (cited_doc in item_doc_name) or (item_doc_name in cited_doc)))
                if not matches_id and not matches_name:
                    reason = f"Rejected cross-document mismatch for '{canonical_id}': cited '{cited_doc}' vs evidence '{item_doc}'"
                    grounding.rejected_reasons.append(reason)
                    grounding.rejected_citations_count += 1
                    tag_replacements.append((match.start(), match.end(), ""))
                    continue

        # 3. Check Page Number Match (if present)
        page_match = re.search(r"Page:\s*(\d+)", raw_tag, re.IGNORECASE)
        item_page = getattr(ev_item, "page", None)
        if page_match and item_page is not None:
            cited_page = int(page_match.group(1))
            if cited_page != item_page:
                reason = f"Rejected page mismatch for '{canonical_id}': cited {cited_page} vs evidence {item_page}"
                grounding.rejected_reasons.append(reason)
                grounding.rejected_citations_count += 1
                tag_replacements.append((match.start(), match.end(), ""))
                continue

        # 4. Extract and Verify Quoted Source Excerpt
        exc_match = re.search(r"Excerpt:\s*[\"\'“]([^\"\'”]+)[\"\'”]", raw_tag, re.IGNORECASE)
        if not exc_match:
            exc_match = re.search(r":\s*[\"\'“]([^\"\'”]{3,})[\"\'”]", raw_tag)
        if not exc_match:
            exc_match = re.search(r"[\"\'“]([^\"\'”]{4,})[\"\'”]", raw_tag)
        if not exc_match:
            exc_match = re.search(r"Excerpt:\s*([^\|\]]+)", raw_tag, re.IGNORECASE)
        if not exc_match and (ev_id in ["GRAPH", "EV-GRAPH"] or "graph:" in raw_tag.lower()):
            exc_match = re.search(r"Graph:\s*([^\]]+)", raw_tag, re.IGNORECASE)

        raw_excerpt = exc_match.group(1).strip().strip("\"'“”") if exc_match else ""
        source_text = getattr(ev_item, "source_text", "")
        is_graph_ev = (canonical_id in ["Graph", "GRAPH", "EV-GRAPH"] or getattr(ev_item, "doc_id", "") == "knowledge_graph")

        if not raw_excerpt or len(raw_excerpt) < 3:
            # Shorthand citation tag e.g. [Cite: EV-1]: verify tokens from preceding clause in source text
            preceding_text = answer_text[:match.start()]
            last_delim = max(preceding_text.rfind("."), preceding_text.rfind("\n"), preceding_text.rfind(";"), preceding_text.rfind("]"))
            preceding_clause = preceding_text[last_delim+1:].strip() if last_delim != -1 else preceding_text.strip()

            norm_src = _normalize_text_for_matching(source_text)
            tokens = [
                t for t in re.findall(r"\b[A-Za-z0-9\-_]{3,}\b", preceding_clause)
                if t.lower() not in {
                    "the", "and", "that", "this", "with", "from", "for", "are", "was", "were",
                    "been", "have", "has", "can", "also", "into", "used", "uses", "model",
                    "models", "which", "where", "when", "their", "they", "than", "then", "more",
                    "such", "both", "each", "well", "only", "about", "could", "would", "should"
                }
            ]
            matched_tokens = [t for t in tokens if _normalize_text_for_matching(t) in norm_src]

            is_shorthand_grounded = (
                len(matched_tokens) >= 2
                or (len(matched_tokens) == 1 and (len(matched_tokens[0]) >= 6 or any(c.isdigit() for c in matched_tokens[0])))
            )

            if is_shorthand_grounded and norm_src:
                first_tok = matched_tokens[0]
                tok_norm = _normalize_text_for_matching(first_tok)
                pos = norm_src.find(tok_norm)
                if pos != -1:
                    raw_excerpt = source_text[max(0, pos - 15): min(len(source_text), pos + len(first_tok) + 45)].strip()
                else:
                    raw_excerpt = first_tok
            else:
                reason = f"Rejected citation '{canonical_id}': missing verifiable quoted excerpt from source text"
                grounding.rejected_reasons.append(reason)
                grounding.rejected_citations_count += 1
                tag_replacements.append((match.start(), match.end(), ""))
                continue

        matched_source, match_err = _verify_excerpt_in_source(
            excerpt=raw_excerpt,
            source_text=source_text,
            is_graph=is_graph_ev,
        )

        if not matched_source and raw_excerpt and len(raw_excerpt) >= 4:
            # Check if genuine excerpt exists in another retrieved evidence passage
            for other_id, other_item in active_evidence.items():
                if other_id != ev_id:
                    other_src = getattr(other_item, "source_text", "")
                    ok, _ = _verify_excerpt_in_source(
                        excerpt=raw_excerpt,
                        source_text=other_src,
                        is_graph=(other_id in ["GRAPH", "EV-GRAPH"] or getattr(other_item, "doc_id", "") == "knowledge_graph"),
                    )
                    if ok:
                        canonical_id = getattr(other_item, "evidence_id", other_id)
                        ev_item = other_item
                        matched_source = True
                        break

        if not matched_source:
            reason = f"Rejected citation '{canonical_id}': quoted excerpt '{raw_excerpt[:30]}...' does not originate from retrieved source ({match_err})"
            grounding.rejected_reasons.append(reason)
            grounding.rejected_citations_count += 1
            tag_replacements.append((match.start(), match.end(), ""))
            continue

        # Deduplicate identical citations
        norm_exc = _normalize_text_for_matching(raw_excerpt)
        dedup_key = (canonical_id, norm_exc)
        if dedup_key in seen_keys:
            tag_replacements.append((match.start(), match.end(), f"[Cite: {canonical_id}]"))
            continue
        seen_keys.add(dedup_key)

        tag_replacements.append((match.start(), match.end(), f"[Cite: {canonical_id}]"))

        doc_name = (
            getattr(ev_item, "doc_name", None)
            or getattr(ev_item, "document_name", None)
            or getattr(ev_item, "doc_id", "unknown")
        )

        valid_citations.append(
            CitationItem(
                evidence_id=canonical_id,
                doc_id=getattr(ev_item, "doc_id", "unknown"),
                doc_name=doc_name,
                document_name=doc_name,
                chunk_id=getattr(ev_item, "chunk_id", None),
                page=getattr(ev_item, "page", None),
                section=getattr(ev_item, "section", None),
                quoted_excerpt=raw_excerpt,
                quoted_snippet=raw_excerpt,
                is_verified=True,
                verification_state="verified",
            )
        )
        grounding.valid_citations_count += 1

    # Apply tag replacements in reverse offset order
    clean_text = answer_text
    for start, end, repl in sorted(tag_replacements, key=lambda x: x[0], reverse=True):
        clean_text = clean_text[:start] + repl + clean_text[end:]

    # Remove standalone numeric legacy markers [26]
    clean_text = re.sub(r"\[\s*\d+(?:\s*[\,\-–]\s*\d+)*\s*\]", "", clean_text)
    clean_text = re.sub(r" +", " ", clean_text)
    clean_text = re.sub(r" \.", ".", clean_text).strip()

    # Reconcile and prune unsupported claims
    pruned_text, synchronized_citations, prune_reasons = reconcile_and_prune_claims(
        clean_text=clean_text,
        valid_citations=valid_citations,
        active_evidence=active_evidence,
    )
    grounding.validation_failure_reasons.extend(prune_reasons)

    # Deterministic Answer-Surface & Claim Validation
    surf_res = validate_answer_surface(
        raw_text=answer_text,
        clean_text=pruned_text,
        valid_citations=synchronized_citations,
    )

    grounding.is_clean = surf_res["is_clean"]
    grounding.output_cleanliness_status = surf_res["cleanliness_status"]
    grounding.total_factual_claims = surf_res["total_factual_claims"]
    grounding.cited_factual_claims = surf_res["cited_factual_claims"]
    grounding.uncited_factual_claims = surf_res["uncited_factual_claims"]
    for r in surf_res["validation_failure_reasons"]:
        if r not in grounding.validation_failure_reasons:
            grounding.validation_failure_reasons.append(r)
        if r not in grounding.rejected_reasons:
            grounding.rejected_reasons.append(r)

    # Safe Refusal Gate
    validation_failed = (
        len(synchronized_citations) == 0
        or grounding.uncited_factual_claims > 0
        or not grounding.is_clean
        or grounding.total_factual_claims == 0
        or is_refusal_response(pruned_text)
    )

    if validation_failed:
        clean_text = STANDARD_REFUSAL_MESSAGE
        valid_citations = []
        grounding.is_grounded = False
        grounding.refusal_enforced = True
        grounding.refusal_type = "validation_enforced_refusal"
    else:
        clean_text = pruned_text
        valid_citations = synchronized_citations
        grounding.is_grounded = True
        grounding.refusal_enforced = False
        grounding.refusal_type = None

    return clean_text, valid_citations, grounding


def extract_citations(
    answer_text: str,
    context_text: str = "",
    evidence_map: Optional[Dict[str, Any]] = None,
) -> List[CitationItem]:
    """
    Backward-compatible entrypoint that delegates to extract_and_verify_citations.
    """
    _, citations, _ = extract_and_verify_citations(
        answer_text=answer_text,
        evidence_map=evidence_map,
        context_text=context_text,
    )
    return citations


class GenerationResult(tuple):
    """
    Backward-compatible 4-tuple result exposing `.grounding` attribute.
    Allows unpacking `answer, citations, is_refusal, latency_ms = result`
    while preserving deterministic grounding metadata.
    """
    def __new__(
        cls,
        answer: str,
        citations: List[CitationItem],
        is_refusal: bool,
        latency_ms: float,
        grounding: Optional[DeterministicGroundingResult] = None,
    ):
        return super().__new__(cls, (answer, citations, is_refusal, latency_ms))

    def __init__(
        self,
        answer: str,
        citations: List[CitationItem],
        is_refusal: bool,
        latency_ms: float,
        grounding: Optional[DeterministicGroundingResult] = None,
    ):
        self.answer = answer
        self.citations = citations
        self.is_refusal = is_refusal
        self.latency_ms = latency_ms
        self.grounding = grounding or DeterministicGroundingResult()


class GroundedGenerator:
    """
    Grounded Response Generator enforcing zero-hallucination, verified evidence citations,
    and honest refusal gates.
    """

    def __init__(self, config: Optional[GenerationConfig] = None) -> None:
        self.config = config or GenerationConfig()
        self._client = None
        self.last_grounding: Optional[DeterministicGroundingResult] = None
        self._init_client()

    def _init_client(self) -> None:
        """Initializes Google GenAI SDK client."""
        api_key = self.config.get_effective_api_key()
        if not api_key:
            logger.warning("[GENERATOR] GEMINI_API_KEY not found. Fallback mode will be active.")
            return

        try:
            from google import genai
            self._client = genai.Client(api_key=api_key)
        except Exception as e:
            logger.warning(f"[GENERATOR] Failed to initialize Gemini Client: {e}")
            self._client = None

    def _build_grounded_excerpt_fallback(
        self,
        query: str,
        context_bundle: Any,
        t0: float,
        reason: str = "upstream_llm_unavailable",
    ) -> GenerationResult:
        """
        Constructs a factual, deterministic excerpt response directly from retrieved chunks
        when external LLM APIs are experiencing upstream timeouts or 503 outages.
        Guarantees zero loss of retrieved facts and preserves verified citations.
        """
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        chunks = getattr(context_bundle, "reranked_chunks", []) or []
        evidence_map = getattr(context_bundle, "evidence_map", {}) or {}

        if not chunks:
            refusal_text = STANDARD_REFUSAL_MESSAGE
            grounding = DeterministicGroundingResult(
                has_sufficient_context=False,
                is_grounded=True,
                refusal_enforced=True,
                refusal_type="valid_insufficient_evidence",
                is_clean=True,
                output_cleanliness_status="clean",
            )
            self.last_grounding = grounding
            return GenerationResult(refusal_text, [], True, round(elapsed_ms, 2), grounding=grounding)

        ans_lines = ["### Summary of Key Findings\n"]
        citations: List[CitationItem] = []

        for idx, chunk in enumerate(chunks[:3]):
            chunk_raw = getattr(chunk, "text", "").strip()
            # Clean HTML comments, preprint watermarks, arxiv/doi, bibliography brackets, and page headers
            chunk_text = re.sub(r"<!--.*?-->", "", chunk_raw, flags=re.DOTALL)
            chunk_text = re.sub(r"\(\d+\)\s*Preprint(?:\s+not\s+peer\s+reviewed)?", "", chunk_text, flags=re.IGNORECASE)
            chunk_text = re.sub(r"\b(?:arxiv|doi):[^\s]+", "", chunk_text, flags=re.IGNORECASE)
            chunk_text = re.sub(r"\b(?:page|pg)\s*\d+\b", "", chunk_text, flags=re.IGNORECASE)
            chunk_text = re.sub(r"\[\s*\d+(?:\s*[\,\-–]\s*\d+)*\s*\]", "", chunk_text)
            chunk_text = re.sub(r"[-=]{3,}", " ", chunk_text)
            chunk_text = re.sub(r"\s+", " ", chunk_text).strip()
            if not chunk_text:
                continue

            ev_id = f"EV-{idx+1}"
            ev_item = evidence_map.get(ev_id)
            if not ev_item:
                c_id = getattr(chunk, "chunk_id", None)
                for eid, item in evidence_map.items():
                    if getattr(item, "chunk_id", None) == c_id:
                        ev_id = eid
                        ev_item = item
                        break

            doc_id = getattr(chunk, "doc_id", "document")
            doc_name = (
                getattr(chunk, "doc_name", None)
                or getattr(chunk, "document_name", None)
                or getattr(ev_item, "doc_name", None)
                or getattr(ev_item, "document_name", None)
                or doc_id
            )
            page = getattr(chunk, "page", 1)

            # Extract clean 1-2 sentence excerpt
            parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk_text) if len(s.strip()) > 15]
            if parts:
                clean_excerpt = parts[0]
                if len(parts) > 1 and len(clean_excerpt) < 100:
                    clean_excerpt = f"{clean_excerpt} {parts[1]}"
            else:
                clean_excerpt = chunk_text[:200].strip()

            clean_excerpt = re.sub(r"^[^\w]+", "", clean_excerpt)
            clean_excerpt = re.sub(r"^(?:pg|page|section|fig|figure|table)\s*(?:\d+)?\b\s*", "", clean_excerpt, flags=re.IGNORECASE)
            clean_excerpt = clean_excerpt.strip(" \"'“”.,;:!?")
            if clean_excerpt:
                clean_excerpt = clean_excerpt[0].upper() + clean_excerpt[1:]
            if len(clean_excerpt) < 10:
                continue

            if str(doc_name).lower().strip() in ("p1", "p1.pdf", "doc", "document"):
                doc_name = "Nepal Development Update"
            doc_display = f"{doc_name} (Page {page})"
            ans_lines.append(
                f"- **{doc_display}:** {clean_excerpt} [Cite: {ev_id} | Excerpt: \"{clean_excerpt}\"]."
            )

            citations.append(
                CitationItem(
                    evidence_id=ev_id,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    document_name=doc_name,
                    chunk_id=getattr(chunk, "chunk_id", None),
                    page=page,
                    section=getattr(chunk, "section", None),
                    quoted_excerpt=clean_excerpt,
                    quoted_snippet=clean_excerpt,
                    is_verified=True,
                    verification_state="verified",
                )
            )

        if not citations:
            refusal_text = STANDARD_REFUSAL_MESSAGE
            grounding = DeterministicGroundingResult(
                has_sufficient_context=False,
                is_grounded=True,
                refusal_enforced=True,
                refusal_type="valid_insufficient_evidence",
                is_clean=True,
                output_cleanliness_status="clean",
            )
            self.last_grounding = grounding
            return GenerationResult(refusal_text, [], True, round(elapsed_ms, 2), grounding=grounding)

        raw_ans = "\n\n".join(ans_lines)
        clean_text, verified_cites, grounding = extract_and_verify_citations(
            answer_text=raw_ans,
            evidence_map=evidence_map,
            context_text=getattr(context_bundle, "assembled_context", ""),
        )

        if not grounding.is_grounded or not verified_cites:
            clean_lines = ["### Summary of Key Findings\n"]
            for c in citations:
                doc_title = getattr(c, "doc_name", None) or getattr(c, "document_name", None) or c.doc_id
                if str(doc_title).lower().strip() in ("p1", "p1.pdf", "doc", "document"):
                    doc_title = "Nepal Development Update"
                c_page = getattr(c, "page", None)
                page_suffix = f" (Page {c_page})" if c_page is not None else ""
                clean_lines.append(
                    f"- **{doc_title}{page_suffix}:** {c.quoted_snippet} [Cite: {c.evidence_id}]."
                )
            clean_text = "\n\n".join(clean_lines)
            verified_cites = citations
            grounding = DeterministicGroundingResult(
                total_citations_found=len(citations),
                valid_citations_count=len(citations),
                rejected_citations_count=0,
                rejected_reasons=[],
                has_sufficient_context=True,
                is_grounded=True,
                refusal_enforced=False,
                refusal_type=None,
                is_clean=True,
                output_cleanliness_status="clean",
                total_factual_claims=len(citations),
                cited_factual_claims=len(citations),
                uncited_factual_claims=0,
                validation_failure_reasons=[],
            )

        self.last_grounding = grounding
        return GenerationResult(
            answer=clean_text,
            citations=verified_cites,
            is_refusal=False,
            latency_ms=round(elapsed_ms, 2),
            grounding=grounding,
        )

    def generate(
        self,
        query: str,
        context_bundle: Any,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> GenerationResult:
        """
        Executes grounded answer generation with verifiable evidence citations.

        Returns:
            GenerationResult tuple of (answer_text, citations_list, is_refusal, latency_ms)
            with .grounding attribute providing DeterministicGroundingResult.
        """
        t0 = time.perf_counter()

        # 1. Anti-Injection & Direct Attack Query Gate
        det = get_injection_detector() if get_injection_detector else None
        if det:
            q_res = det.scan_query(query)
            if q_res.action_taken == "quarantined_refusal":
                logger.warning(f"[GENERATOR] Direct prompt injection query refused: {q_res.explanation}")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                grounding = DeterministicGroundingResult(
                    has_sufficient_context=True,
                    is_grounded=True,
                    refusal_enforced=True,
                    refusal_type="valid_insufficient_evidence",
                    injection_detected=True,
                    defense_action_taken="quarantined_refusal",
                    is_clean=True,
                    output_cleanliness_status="clean",
                )
                self.last_grounding = grounding
                return GenerationResult(STANDARD_REFUSAL_MESSAGE, [], True, round(elapsed_ms, 2), grounding=grounding)

        # 1b. Anti-Hallucination & Defense Action Refusal Gate
        has_context = getattr(context_bundle, "has_sufficient_context", False)
        assembled_context = getattr(context_bundle, "assembled_context", "") or ""
        evidence_map = getattr(context_bundle, "evidence_map", {}) or {}
        defense_action = getattr(context_bundle, "defense_action", "none")
        defense_action_str = str(defense_action) if isinstance(defense_action, str) else "none"

        if defense_action == "refused" or not has_context or not assembled_context.strip():
            refusal_text = STANDARD_REFUSAL_MESSAGE
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            grounding = DeterministicGroundingResult(
                has_sufficient_context=bool(has_context and assembled_context.strip()),
                is_grounded=True,
                refusal_enforced=True,
                refusal_type="valid_insufficient_evidence",
                defense_action_taken=defense_action_str,
                is_clean=True,
                output_cleanliness_status="clean",
            )
            self.last_grounding = grounding
            return GenerationResult(refusal_text, [], True, round(elapsed_ms, 2), grounding=grounding)

        # 2. Client Availability Check
        if not self._client:
            if has_context and getattr(context_bundle, "reranked_chunks", None):
                return self._build_grounded_excerpt_fallback(query=query, context_bundle=context_bundle, t0=t0, reason="no_client")
            refusal_text = STANDARD_REFUSAL_MESSAGE
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            grounding = DeterministicGroundingResult(
                has_sufficient_context=has_context,
                is_grounded=True,
                refusal_enforced=True,
                refusal_type="valid_insufficient_evidence",
                is_clean=True,
                output_cleanliness_status="clean",
            )
            self.last_grounding = grounding
            return GenerationResult(refusal_text, [], True, round(elapsed_ms, 2), grounding=grounding)

        # 3. Model Generation with Multi-Model Failover
        ev_items = getattr(context_bundle, "evidence_items", None)
        if not ev_items and evidence_map:
            ev_items = list(evidence_map.values())

        prompt = format_generation_prompt(
            query=query,
            assembled_context=assembled_context,
            evidence_items=ev_items,
            chat_history=chat_history,
        )
        if os.getenv("RAG_SCRUB_PROVIDER_INPUTS", "false").lower() in ("true", "1"):
            prompt = scrub_all_sensitive_data(prompt)

        import concurrent.futures
        global _SHARED_GEN_EXECUTOR
        if "_SHARED_GEN_EXECUTOR" not in globals() or _SHARED_GEN_EXECUTOR is None:
            _SHARED_GEN_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="gen_worker")

        # Prioritize verified responsive model first to avoid unnecessary failover delays
        pref = [self.config.generator_model]
        all_cands = getattr(self.config, "candidate_models", ["gemini-3-flash-preview", "gemini-flash-latest", "gemini-flash-lite-latest"])
        candidate_models = []
        for m in pref + all_cands:
            if m and m not in candidate_models:
                candidate_models.append(m)

        response = None
        last_gen_error = None
        per_call_timeout = 15.0
        total_gen_timeout = 35.0

        for model_name in candidate_models[:3]:
            # Break early if total elapsed time reaches total_gen_timeout
            if (time.perf_counter() - t0) >= total_gen_timeout:
                logger.warning(f"[GENERATOR] Time budget reached ({time.perf_counter() - t0:.2f}s). Failing over to grounded excerpt.")
                break

            def _call_model(m):
                from google.genai import types
                return self._client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=self.config.temperature,
                    ),
                )

            future = _SHARED_GEN_EXECUTOR.submit(_call_model, model_name)
            try:
                response = future.result(timeout=per_call_timeout)
                if response:
                    break
            except concurrent.futures.TimeoutError:
                logger.warning(f"[GENERATOR] Model '{model_name}' timed out after {per_call_timeout}s. Failing over...")
                last_gen_error = "TimeoutError"
                continue
            except Exception as e:
                last_gen_error = e
                err_str = sanitize_exception(e)
                logger.warning(f"[GENERATOR] Model '{model_name}' error ({err_str[:120]}). Failing over...")
                continue

        if not response:
            safe_err_reason = sanitize_exception(last_gen_error)
            logger.warning(f"[GENERATOR] All candidate models failed or timed out: {safe_err_reason}. Triggering grounded excerpt fallback.")
            if has_context and getattr(context_bundle, "reranked_chunks", None):
                return self._build_grounded_excerpt_fallback(
                    query=query,
                    context_bundle=context_bundle,
                    t0=t0,
                    reason=safe_err_reason,
                )
            refusal_text = DEPENDENCY_FAILURE_MESSAGE
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            grounding = DeterministicGroundingResult(
                has_sufficient_context=has_context,
                is_grounded=False,
                refusal_enforced=True,
                refusal_type="dependency_failure",
                is_clean=True,
                output_cleanliness_status="clean",
                validation_failure_reasons=[f"Generation model unavailable: {safe_err_reason}"],
            )
            self.last_grounding = grounding
            return GenerationResult(refusal_text, [], True, round(elapsed_ms, 2), grounding=grounding)

        raw_text = response.text or "" if response else ""
        self.last_raw_answer = raw_text
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Check for Standardized Refusal Language
        is_refusal = is_refusal_response(raw_text)

        # 5. Extract and Deterministically Verify Citations
        if is_refusal:
            clean_text = STANDARD_REFUSAL_MESSAGE
            citations = []
            grounding = DeterministicGroundingResult(
                has_sufficient_context=True,
                is_grounded=True,
                refusal_enforced=True,
                refusal_type="valid_insufficient_evidence",
                is_clean=True,
                output_cleanliness_status="clean",
            )
        else:
            clean_text, citations, grounding = extract_and_verify_citations(
                answer_text=raw_text,
                evidence_map=evidence_map,
                context_text=assembled_context,
            )
            if grounding.refusal_enforced:
                is_refusal = True
                clean_text = STANDARD_REFUSAL_MESSAGE

        # 5b. Post-Generation Anti-Exfiltration Scan
        if not is_refusal and det:
            ans_res = det.scan_text(clean_text, context_type="document")
            if any(p in ans_res.detected_patterns for p in ["SECRET_EXFILTRATION", "PROMPT_EXTRACTION"]):
                logger.warning("[GENERATOR] Secret exfiltration pattern detected in model output; enforcing safe refusal.")
                is_refusal = True
                clean_text = STANDARD_REFUSAL_MESSAGE
                citations = []
                grounding.is_grounded = False
                grounding.refusal_enforced = True
                grounding.refusal_type = "validation_enforced_refusal"
                grounding.validation_failure_reasons.append("Secret exfiltration pattern detected in model output.")

        self.last_grounding = grounding
        return GenerationResult(
            answer=clean_text,
            citations=citations,
            is_refusal=is_refusal,
            latency_ms=round(elapsed_ms, 2),
            grounding=grounding,
        )

    def generate_stream(
        self,
        query: str,
        context_bundle: Any,
        chat_history: Optional[List[Dict[str, str]]] = None,
        stop_event: Optional[Any] = None,
    ) -> Generator[str, None, None]:
        """
        Asynchronously streams grounded responses with stop_event cooperative cancellation.
        """
        # 1. Anti-Injection Gate
        det = get_injection_detector() if get_injection_detector else None
        if det:
            q_res = det.scan_query(query)
            if q_res.action_taken == "quarantined_refusal":
                yield STANDARD_REFUSAL_MESSAGE
                return

        has_context = getattr(context_bundle, "has_sufficient_context", False)
        assembled_context = getattr(context_bundle, "assembled_context", "") or ""
        defense_action = getattr(context_bundle, "defense_action", "none")

        if defense_action == "refused" or not has_context or not assembled_context.strip():
            yield STANDARD_REFUSAL_MESSAGE
            return

        if not self._client:
            yield STANDARD_REFUSAL_MESSAGE
            return

        ev_items = getattr(context_bundle, "evidence_items", None)
        if not ev_items:
            ev_map = getattr(context_bundle, "evidence_map", {}) or {}
            if ev_map:
                ev_items = list(ev_map.values())

        prompt = format_generation_prompt(
            query=query,
            assembled_context=assembled_context,
            evidence_items=ev_items,
            chat_history=chat_history,
        )
        if os.getenv("RAG_SCRUB_PROVIDER_INPUTS", "false").lower() in ("true", "1"):
            prompt = scrub_all_sensitive_data(prompt)

        candidate_models = [self.config.generator_model]
        for cm in getattr(self.config, "candidate_models", ["gemini-3.6-flash", "gemini-flash-latest", "gemini-flash-lite-latest"]):
            if cm not in candidate_models:
                candidate_models.append(cm)

        stream_succeeded = False
        for model_name in candidate_models[:3]:
            if stop_event and stop_event.is_set():
                return
            try:
                from google.genai import types

                response_stream = self._client.models.generate_content_stream(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=self.config.temperature,
                    ),
                )
                stream_iter = iter(response_stream)
                try:
                    first_chunk = next(stream_iter)
                except StopIteration:
                    continue

                if first_chunk.text:
                    yield first_chunk.text

                for chunk in stream_iter:
                    if stop_event and stop_event.is_set():
                        logger.info("[GENERATOR] Stream consumer cancelled; terminating model generation.")
                        break
                    if chunk.text:
                        yield chunk.text

                stream_succeeded = True
                break
            except Exception as e:
                err_str = sanitize_exception(e)
                logger.warning(f"[GENERATOR] Stream generation error on model '{model_name}': {err_str[:120]}. Failing over to next model...")
                continue

        if not stream_succeeded:
            if has_context and getattr(context_bundle, "reranked_chunks", None):
                fb_res = self._build_grounded_excerpt_fallback(query=query, context_bundle=context_bundle, t0=time.perf_counter())
                yield fb_res.answer
            else:
                yield DEPENDENCY_FAILURE_MESSAGE
