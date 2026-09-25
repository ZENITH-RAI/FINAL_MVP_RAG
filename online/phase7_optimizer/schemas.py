"""
Strongly typed data contracts and Pydantic schemas for Query Understanding and Optimization.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

IntentType = Literal["RETRIEVAL_REQUIRED", "CHITCHAT", "OUT_OF_SCOPE"]


class MetadataFilters(BaseModel):
    """
    Extracted metadata filters for SQL / Vector pre-filtering.
    Corresponds to available metadata fields extracted during offline ingestion.
    """
    doc_id: Optional[str] = Field(
        default=None,
        description="Document filename or stem, e.g. 'attention_is_all_you_need', 'rag_paper_2005.11401'"
    )
    page: Optional[int] = Field(
        default=None,
        description="1-based page number within the document"
    )
    has_table: Optional[bool] = Field(
        default=None,
        description="Whether the user explicitly requests tabular data or numbers from a table"
    )
    section: Optional[str] = Field(
        default=None,
        description="Explicit section or heading name, e.g. 'Architecture', 'Results', 'Conclusion'"
    )

    def to_sql_filters(self, tenant_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Converts active filters into an SQL-ready dictionary,
        safely enforcing strict allowlist, bounds validation, and tenant isolation.
        """
        import re
        filters: Dict[str, Any] = {}

        # Tenant isolation: tenant_id is strictly governed by caller context
        if tenant_id and str(tenant_id).strip():
            clean_tenant = re.sub(r"[^\w\-]", "", str(tenant_id).strip())[:128]
            if clean_tenant:
                filters["tenant_id"] = clean_tenant

        # Validate doc_id: alphanumeric, hyphen, underscore, period; reject traversal
        if self.doc_id is not None:
            raw_doc = str(self.doc_id).strip()
            if ".." not in raw_doc and "/" not in raw_doc and "\\" not in raw_doc:
                clean_doc = re.sub(r"[^\w\-\.]", "", raw_doc)[:128]
                if clean_doc:
                    filters["doc_id"] = clean_doc

        # Validate page: positive integer <= 100,000
        if self.page is not None:
            try:
                page_int = int(self.page)
                if 1 <= page_int <= 100000:
                    filters["page"] = page_int
            except (ValueError, TypeError):
                pass

        # Validate has_table: boolean only (only filter when explicitly True to avoid excluding tables)
        if self.has_table is True or (isinstance(self.has_table, str) and self.has_table.lower() in ("true", "1", "yes")):
            filters["has_table"] = True

        # Validate section: safe string <= 128 characters
        if self.section is not None:
            clean_sec = re.sub(r"[\x00-\x1f\x7f-\x9f;]", "", str(self.section).strip())[:128]
            if clean_sec:
                filters["section"] = clean_sec

        return filters


class RawOptimizerOutput(BaseModel):
    """
    Direct structured output model enforced during LLM generation.
    """
    intent: IntentType = Field(
        ...,
        description="Routing category: RETRIEVAL_REQUIRED, CHITCHAT, or OUT_OF_SCOPE"
    )
    direct_response: Optional[str] = Field(
        default=None,
        description="Direct conversational answer for CHITCHAT or refusal for OUT_OF_SCOPE. None for RETRIEVAL_REQUIRED."
    )
    rewritten_query: str = Field(
        ...,
        description="Self-contained, fully resolved search query with no vague pronouns"
    )
    sub_queries: List[str] = Field(
        default_factory=list,
        description="Decomposed atomic search queries. Exactly 1 for simple queries, 2-3 for compound queries, empty for chitchat/out_of_scope."
    )
    metadata_filters: MetadataFilters = Field(
        default_factory=MetadataFilters,
        description="Extracted document metadata filters"
    )
    target_entities: List[str] = Field(
        default_factory=list,
        description="Key named entities, persons, organizations, systems, or concepts extracted from user query for Graph traversal"
    )


class OptimizedQueryBundle(BaseModel):
    """
    Official contract output returned to downstream online retrieval components.
    """
    tenant_id: str = Field(..., description="Target tenant ID strictly governing downstream retrieval isolation")
    intent: str
    direct_response: Optional[str] = None
    original_query: Optional[str] = Field(default=None, description="Original verbatim user query text before any rewrites")
    rewritten_query: str
    sub_queries: List[str]
    metadata_filters: Dict[str, Any]
    target_entities: List[str] = Field(default_factory=list)
    latency_ms: float

    def is_retrieval_required(self) -> bool:
        """Returns True if the query should proceed to vector/hybrid search."""
        return self.intent == "RETRIEVAL_REQUIRED"

    def is_short_circuit(self) -> bool:
        """Returns True if retrieval and generation can be completely bypassed."""
        return self.intent in ("CHITCHAT", "OUT_OF_SCOPE")
