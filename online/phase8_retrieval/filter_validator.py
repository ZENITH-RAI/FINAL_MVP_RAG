"""
Metadata filter validator and sanitizer for Phase 8 Hybrid Retrieval.
Prevents malformed LLM filters from starving retrieval or crashing queries.
"""

import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def sanitize_string_field(value: Any, max_len: int = 256) -> Optional[str]:
    """Cleans a string filter value, stripping whitespace and control characters."""
    if value is None:
        return None
    val_str = str(value).strip()
    if not val_str:
        return None
    # Strip null bytes and control characters
    cleaned = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", val_str)
    cleaned = cleaned[:max_len].strip()
    return cleaned if cleaned else None


def validate_metadata_filters(
    raw_filters: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Validates, sanitizes, and normalizes metadata filter inputs.
    Drops malformed or impossible values while preserving legitimate filters.
    """
    if not raw_filters or not isinstance(raw_filters, dict):
        return {}

    validated: Dict[str, Any] = {}

    # 1. Tenant ID (Mandatory when present)
    if "tenant_id" in raw_filters and raw_filters["tenant_id"]:
        t_id = sanitize_string_field(raw_filters["tenant_id"], max_len=128)
        if t_id:
            validated["tenant_id"] = t_id

    # 2. Document ID
    if "doc_id" in raw_filters and raw_filters["doc_id"]:
        d_id = sanitize_string_field(raw_filters["doc_id"], max_len=256)
        if d_id and len(d_id) > 1:
            validated["doc_id"] = d_id

    # 3. Page Number (must be positive integer >= 1)
    if "page" in raw_filters and raw_filters["page"] is not None:
        try:
            page_int = int(raw_filters["page"])
            if page_int >= 1:
                validated["page"] = page_int
            else:
                logger.debug(f"[FILTER_VALIDATION] Dropping invalid page filter {page_int} (must be >= 1)")
        except (ValueError, TypeError):
            logger.debug(f"[FILTER_VALIDATION] Dropping non-integer page filter '{raw_filters['page']}'")

    # 4. Has Table Flag (Boolean)
    if "has_table" in raw_filters and raw_filters["has_table"] is not None:
        val = raw_filters["has_table"]
        if isinstance(val, bool):
            validated["has_table"] = val
        elif isinstance(val, str):
            validated["has_table"] = val.lower() in ("true", "1", "yes")

    # 5. Section / Heading filter
    if "section" in raw_filters and raw_filters["section"]:
        sec_str = sanitize_string_field(raw_filters["section"], max_len=256)
        if sec_str and len(sec_str) >= 2:
            validated["section"] = sec_str

    return validated


def has_optional_filters(filters: Optional[Dict[str, Any]]) -> bool:
    """Returns True if any non-tenant filter (doc_id, page, section, has_table) is active."""
    if not filters:
        return False
    return any(k != "tenant_id" for k in filters.keys())


def relax_optional_filters(filters: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Returns a filter dictionary with all optional metadata filters removed,
    keeping tenant_id strictly intact for tenant isolation.
    """
    if not filters:
        return {}
    if "tenant_id" in filters:
        return {"tenant_id": filters["tenant_id"]}
    return {}
