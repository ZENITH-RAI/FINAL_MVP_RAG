# Online RAG Architecture Guides

Welcome to the documentation and learning resources for the **Enterprise B2B Online RAG Platform** (Phases 7–10).

## Available Guides

1. **[ONLINE_RAG_MASTER_GUIDE.md](ONLINE_RAG_MASTER_GUIDE.md)**:
   - Complete architectural breakdown and technical reference manual.
   - Comprehensive deep-dive into:
     - **Phase 7**: Query Understanding, Rewriting, Intent Routing, and Metadata Filter Extraction.
     - **Phase 8**: Enterprise Hybrid Retrieval (Dense HNSW + Sparse `tsvector` + Reciprocal Rank Fusion $k=60$).
     - **Phase 9**: Local Cross-Encoder Reranking (`FlashRank` / ONNX) and Dynamic Context Token Budgeting ($\le 2500$ tokens).
     - **Phase 10**: Grounded Generation, Deterministic Citations, and Automated RAG Triad Evaluation (Faithfulness $\ge 0.90$, Answer Relevance $\ge 0.85$, Context Relevance $\ge 0.40$).
   - End-to-end code integration walkthrough and production operational checklist.

## Quick Phase Navigation

- **Central Control Center**: [`../controller`](../controller)
- **Phase 7 Implementation**: [`../phase7(queryoptimization)`](../phase7(queryoptimization))
- **Phase 8 Implementation**: [`../phase8(hybridretrieval)`](../phase8(hybridretrieval))
- **Phase 9 Implementation**: [`../phase9(crossencoderre-contextbudg)`](../phase9(crossencoderre-contextbudg))
- **Phase 10 Implementation**: [`../phase10`](../phase10)

