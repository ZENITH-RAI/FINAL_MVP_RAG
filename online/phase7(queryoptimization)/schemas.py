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
        safely incorporating multi-tenant isolation.
        """
        filters: Dict[str, Any] = {}
        if tenant_id:
            filters["tenant_id"] = tenant_id
        if self.doc_id is not None:
            filters["doc_id"] = self.doc_id
        if self.page is not None:
            filters["page"] = self.page
        if self.has_table is not None:
            filters["has_table"] = self.has_table
        if self.section is not None:
            filters["section"] = self.section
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


class OptimizedQueryBundle(BaseModel):
    """
    Official contract output returned to downstream online retrieval components.
    """
    intent: str
    direct_response: Optional[str] = None
    rewritten_query: str
    sub_queries: List[str]
    metadata_filters: Dict[str, Any]
    latency_ms: float

    def is_retrieval_required(self) -> bool:
        """Returns True if the query should proceed to vector/hybrid search."""
        return self.intent == "RETRIEVAL_REQUIRED"

    def is_short_circuit(self) -> bool:
        """Returns True if retrieval and generation can be completely bypassed."""
        return self.intent in ("CHITCHAT", "OUT_OF_SCOPE")
