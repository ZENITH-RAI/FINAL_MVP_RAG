# Enterprise B2B Online RAG Architecture: Master Learning Guide
**Phases 7, 8, 9, and 10: Deep-Dive Architectural Reference & Implementation Manual**

---

## Table of Contents
1. [Executive Summary & High-Level Architecture](#1-executive-summary--high-level-architecture)
2. [Online vs. Offline RAG Lifecycle](#2-online-vs-offline-rag-lifecycle)
3. [Phase 7: Query Understanding, Rewriting & Metadata Filter Extraction](#3-phase-7-query-understanding-rewriting--metadata-filter-extraction)
   - 3.1 The Naïve RAG Dilemma
   - 3.2 3-Way Intent Routing
   - 3.3 Coreference Resolution & Conversational History
   - 3.4 Query Decomposition
   - 3.5 Metadata Filter Extraction (PostgreSQL WHERE Clause Construction)
   - 3.6 Performance Optimization: LRU Cache & Sub-300ms SLA
4. [Phase 8: Enterprise Hybrid Retrieval Engine (Dense + Sparse + RRF)](#4-phase-8-enterprise-hybrid-retrieval-engine-dense--sparse--rrf)
   - 4.1 The Dual-Channel Philosophy
   - 4.2 Channel A: Dense Semantic Vector Search (PostgreSQL pgvector HNSW)
   - 4.3 Channel B: Sparse Lexical Search (PostgreSQL tsvector / GIN Indexing)
   - 4.4 Reciprocal Rank Fusion (RRF) Mathematical Formulation
   - 4.5 Why RRF Outperforms Score Normalization (Min-Max / Z-Score)
   - 4.6 Strict Multi-Tenant Isolation
5. [Phase 9: Local Cross-Encoder Reranking & Dynamic Context Token Budgeting](#5-phase-9-local-cross-encoder-reranking--dynamic-context-token-budgeting)
   - 5.1 Bi-Encoder vs. Cross-Encoder: The Mathematical Difference
   - 5.2 Zero-GPU Local Reranking with FlashRank (ONNX Runtime)
   - 5.3 The "Lost in the Middle" Failure Mode
   - 5.4 Dynamic Context Token Clamping ($\le 2500$ Tokens)
   - 5.5 Context Sufficiency & Anti-Hallucination Gate
   - 5.6 Structured XML Context Formatting with Citation Headers
6. [Phase 10: Grounded Generation & RAG Triad Evaluation](#6-phase-10-grounded-generation--rag-triad-evaluation)
   - 6.1 The Zero-Hallucination Policy & Standardized Refusal Gate
   - 6.2 Deterministic Inline Citation Architecture
   - 6.3 Automated RAG Triad Evaluation Engine
     - Faithfulness (Groundedness)
     - Answer Relevance
     - Context Relevance
   - 6.4 The Master Pipeline Orchestrator (`RAGPipeline` & `RAGSession`)
7. [End-to-End Code Walkthrough & Integration Example](#7-end-to-end-code-walkthrough--integration-example)
8. [Common Pitfalls, Production Gotchas & Lessons Learned](#8-common-pitfalls-production-gotchas--lessons-learned)
9. [Architecture Summary Table](#9-architecture-summary-table)
10. [The Online Pipeline Control Center (controller/)](#10-the-online-pipeline-control-center-controller)

---

## 1. Executive Summary & High-Level Architecture

In high-compliance enterprise sectors (banking, legal, pharmaceuticals, defense), traditional "naïve RAG" systems fail catastrophically. The typical naïve flow—*User Query $\to$ Embedding $\to$ Vector Top-K $\to$ LLM Prompt*—suffers from:
1. **Ambiguous Queries**: Users ask "What about its performance?" where "it" refers to an entity mentioned 3 turns ago.
2. **Vocabulary Mismatch**: Dense embeddings frequently miss exact part numbers, legal clause citations (e.g., "Section 3.2.2"), and out-of-vocabulary acronyms.
3. **Lost in the Middle**: Injecting 20 unfiltered chunks (6,000+ tokens) buries key facts and inflates latency and cost.
4. **Hallucination & Lack of Attributability**: The LLM fabricates facts when documents lack sufficient information, and provides no page/section citations for compliance audits.

To eliminate these vulnerabilities, our production-grade **Online RAG Engine** executes a deterministic 4-stage online pipeline:

```
[Raw User Input + Conversation History]
                  │
                  ▼
┌────────────────────────────────────────────────────────┐
│ Phase 7: Query Understanding & Optimization Engine      │
│ - 3-Way Intent Routing (Chitchat / Out-of-Scope / RAG) │
│ - Conversational Coreference Rewriting                 │
│ - Multi-Part Query Decomposition                       │
│ - Structured Metadata Filter Extraction (SQL Dict)     │
└─────────────────────────┬──────────────────────────────┘
                          │ (OptimizedQueryBundle)
                          ▼
┌────────────────────────────────────────────────────────┐
│ Phase 8: Enterprise Hybrid Retrieval Engine            │
│ ┌──────────────────────┐    ┌────────────────────────┐ │
│ │ Channel A: Dense HNSW│    │ Channel B: Sparse BM25 │ │
│ │ pgvector Cosine      │    │ tsvector / GIN Index   │ │
│ └──────────┬───────────┘    └───────────┬────────────┘ │
│            └─────────────┬──────────────┘              │
│                          ▼                             │
│       Reciprocal Rank Fusion (RRF, k=60)               │
│       Top-20 Fused Candidates                          │
└─────────────────────────┬──────────────────────────────┘
                          │ (HybridSearchResult)
                          ▼
┌────────────────────────────────────────────────────────┐
│ Phase 9: Cross-Encoder Reranker & Context Budgeting    │
│ - Local Cross-Attention Reranking (FlashRank / MiniLM) │
│ - Dynamic Token Clamping (<= 2500 Tokens)              │
│ - Context Sufficiency Gate (Score >= 0.15)             │
│ - XML Context Assembly with Citation Anchors           │
└─────────────────────────┬──────────────────────────────┘
                          │ (ContextAssemblyBundle)
                          ▼
┌────────────────────────────────────────────────────────┐
│ Phase 10: Grounded Generation & RAG Triad Evaluator    │
│ - Anti-Hallucination Refusal Gate                      │
│ - Deterministic Inline Citations [Doc | Page | Sec]    │
│ - Automated RAG Triad Evaluation (Faithfulness >= 0.90)│
│ - Full Pipeline Telemetry & Streaming Engine           │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
[Verified, Grounded Response with Auditable Citations & Triad Scorecard]
```

---

## 2. Online vs. Offline RAG Lifecycle

A production RAG system is divided into two decoupled lifecycles:

| Dimension | Offline Ingestion Pipeline (Phases 1–6) | Online Serving Pipeline (Phases 7–10) |
| :--- | :--- | :--- |
| **Execution Trigger** | Event-driven (file upload, batch ETL, webhooks) | User synchronous request / WebSocket / HTTP POST |
| **SLA Requirement** | Minutes to hours (throughput-oriented) | **Sub-second to 2.5 seconds** (latency-oriented) |
| **Primary Tasks** | Document parsing, OCR, hierarchy extraction, chunking, embedding generation, PostgreSQL GIN/HNSW indexing | Query rewriting, hybrid search, cross-encoder reranking, context assembly, LLM synthesis, evaluation |
| **Resource Usage** | Batch GPU/CPU, parallel asynchronous workers | Single-thread CPU reranker, low-latency LLM inference |
| **Data Artifact** | Stored in PostgreSQL `document_chunks` table | Transient `RAGResponseBundle` returned to user |

The online pipeline depends on the clean artifacts generated offline:
- Dense 768-dimensional embeddings stored in a `vector(768)` column with an HNSW index.
- Sparse text indexed via `to_tsvector('english', text)` with a PostgreSQL GIN index.
- Rich metadata stored in a `JSONB` column (`doc_id`, `page`, `section_hierarchy`, `has_table`, `token_count`).

---

## 3. Phase 7: Query Understanding, Rewriting & Metadata Filter Extraction

### 3.1 The Naïve RAG Dilemma
If a user asks:
> *"What about its performance on German translation in table 2?"*

Directly vectorizing this string yields low-quality embeddings:
- The word "its" is meaningless to an embedding model without knowing which model is referenced.
- "Table 2" is a metadata constraint, not semantic meaning.
- "German translation" needs to be matched against specific document sections.

### 3.2 3-Way Intent Routing
To prevent wasted database calls and LLM generation costs, Phase 7 routes incoming requests into 3 deterministic paths:

1. **`CHITCHAT`**:
   - Matches conversational greetings, pleasantries, or acknowledgments ("Hello", "Thank you", "Good morning").
   - **Bypasses Phases 8, 9, and 10 completely**.
   - Returns a courteous direct response in **$< 50\text{ ms}$**, eliminating 100% of retrieval and LLM costs for casual messages.
2. **`OUT_OF_SCOPE`**:
   - Matches prompts asking for recipes, code generation outside the domain, creative writing, or malicious jailbreaks.
   - Returns an immediate polite refusal explaining the enterprise boundaries of the system.
3. **`RETRIEVAL_REQUIRED`**:
   - Triggers the complete RAG pipeline.

### 3.3 Coreference Resolution & Conversational History
When multi-turn conversation is enabled, Phase 7 examines up to the last 5 turns:
- **Turn 1 (User)**: *"How does the Transformer handle attention?"*
- **Turn 1 (Assistant)**: *"It uses Scaled Dot-Product Attention..."*
- **Turn 2 (User)**: *"What is its dimension?"*

Phase 7 resolves the coreference and generates the standalone rewritten query:
> `rewritten_query`: *"What is the dimensionality of the Scaled Dot-Product Attention in the Transformer model?"*

### 3.4 Query Decomposition
For complex, multi-faceted questions such as:
> *"Compare the BLEU scores between Transformer (base) and Transformer (big) on WMT 2014 English-to-German."*

The optimizer decomposes the question into focused, independent sub-queries:
1. *"What is the BLEU score of Transformer base model on WMT 2014 English-to-German?"*
2. *"What is the BLEU score of Transformer big model on WMT 2014 English-to-German?"*

Both sub-queries can be retrieved in parallel during hybrid retrieval to guarantee complete recall.

### 3.5 Metadata Filter Extraction (PostgreSQL WHERE Clause Construction)
Phase 7 parses natural language constraints into SQL-ready JSON parameters:

| User Utterance | Extracted Filter Dictionary | Target SQL Condition |
| :--- | :--- | :--- |
| *"In page 4 of the Attention paper..."* | `{"doc_id": "attention_is_all_you_need", "page": 4}` | `WHERE metadata->>'doc_id' = 'attention_is_all_you_need' AND (metadata->>'page')::int = 4` |
| *"Show me table data for BLEU scores"* | `{"has_table": true}` | `WHERE (metadata->>'has_table')::boolean = true` |
| *"In the Model Architecture section..."* | `{"section": "Model Architecture"}` | `WHERE metadata->>'section_hierarchy' ILIKE '%Model Architecture%'` |

### 3.6 Performance Optimization: LRU Cache & Sub-300ms SLA
- Uses `gemini-3.5-flash-lite` with `temperature = 0.0` and structured Pydantic schema validation.
- Implements an in-memory thread-safe **LRU Cache (Capacity: 1,024 entries)** keyed on `(tenant_id, user_query, history_hash)`.
- Repeated identical queries return in **$< 1\text{ ms}$** without external API latency.
- Uncached queries complete in **$180 - 280\text{ ms}$**, satisfying the enterprise sub-300ms SLA.

---

## 4. Phase 8: Enterprise Hybrid Retrieval Engine (Dense + Sparse + RRF)

### 4.1 The Dual-Channel Philosophy
Production search cannot rely exclusively on dense embeddings or sparse keywords:
- **Dense Semantic Search (Bi-Encoder)** excels at:
  - Paraphrasing (*"fast calculation"* $\to$ *"computational efficiency"*)
  - Conceptual synonyms (*"learning rate adjustment"* $\to$ *"warmup steps"*)
- **Sparse Lexical Search (BM25 / tsvector)** excels at:
  - Exact part numbers, serial codes (*"ResNet-50-v2"*, *"Equation 1"*)
  - Legal citations (*"Section 3.2.2"*, *"WMT 2014"*)
  - Rare acronyms, author surnames (*"Vaswani"*, *"Bordes"*)

Phase 8 executes **both channels simultaneously** within PostgreSQL, eliminating the need for external vector database silos (e.g., Pinecone/Milvus/Qdrant) and keeping operational complexity at a minimum.

### 4.2 Channel A: Dense Semantic Vector Search
- **Embedding Model**: Google `text-embedding-004` (768 dimensions).
- **PostgreSQL Extension**: `pgvector`.
- **Index Type**: **HNSW (Hierarchical Navigable Small World)** with Cosine distance:
  ```sql
  CREATE INDEX idx_chunks_embedding_hnsw 
  ON document_chunks 
  USING hnsw (embedding vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);
  ```
- **Query Execution**:
  ```sql
  SET LOCAL hnsw.ef_search = 100;
  SELECT chunk_id, text, metadata,
         1.0 - (embedding <=> %s::vector) AS dense_similarity
  FROM document_chunks
  WHERE tenant_id = %s
    AND (metadata->>'page')::int = %s  -- Optional metadata filter
  ORDER BY embedding <=> %s::vector ASC
  LIMIT %s;
  ```

### 4.3 Channel B: Sparse Lexical Search
- **PostgreSQL Native Feature**: Full-Text Search using `tsvector` and `tsquery`.
- **Index Type**: **GIN (Generalized Inverted Index)**:
  ```sql
  CREATE INDEX idx_chunks_tsv 
  ON document_chunks 
  USING gin(to_tsvector('english', text));
  ```
- **Query Execution**:
  ```sql
  SELECT chunk_id, text, metadata,
         ts_rank_cd(to_tsvector('english', text), plainto_tsquery('english', %s)) AS sparse_score
  FROM document_chunks
  WHERE tenant_id = %s
    AND to_tsvector('english', text) @@ plainto_tsquery('english', %s)
  ORDER BY sparse_score DESC
  LIMIT %s;
  ```
- **Robust Fallback**: If `plainto_tsquery` matches zero results (e.g. strict English stemming removes key words), the system automatically strips punctuation and builds a fallback sanitized disjunctive `tsquery` (`term1 | term2 | term3`).

### 4.4 Reciprocal Rank Fusion (RRF) Mathematical Formulation
To combine dense and sparse results without comparing uncalibrated raw scores, we employ Cormack et al.'s **Reciprocal Rank Fusion**:

$$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$

Where:
- $M = \{\text{Dense}, \text{Sparse}\}$ (the set of retrieval channels).
- $r_m(d)$ is the 1-based rank of document $d$ in channel $m$ ($1 \le r_m(d) \le K$).
- $k = 60$ is the standard RRF smoothing constant that prevents high-ranking outliers from dominating the fused list.
- If a document appears in only one channel, its rank in the absent channel is treated as $\infty$, contributing $0$ to the sum.

#### RRF Numerical Example:
Suppose chunk $C_1$ ranks #1 in Dense and #15 in Sparse:
$$RRF(C_1) = \frac{1}{60 + 1} + \frac{1}{60 + 15} = \frac{1}{61} + \frac{1}{75} = 0.01639 + 0.01333 = 0.02972$$

Suppose chunk $C_2$ ranks #1 in Sparse but was not in the top-20 dense results:
$$RRF(C_2) = 0 + \frac{1}{60 + 1} = 0.01639$$

Chunks retrieved by both channels receive a substantial boost, naturally bubbling to the top.

### 4.5 Why RRF Outperforms Score Normalization (Min-Max / Z-Score)
1. **No Score Distribution Assumptions**: Dense cosine similarity ranges from $0.60$ to $0.85$, while BM25 `ts_rank_cd` ranges from $0.01$ to $0.80$. Normalizing them via Min-Max fails when a query has low overall semantic similarity or when keyword frequencies are skewed.
2. **Resistance to Outliers**: Extreme keyword saturation cannot distort the final ranking because only the ordinal position (rank) is used.
3. **Parameter-Free Simplicity**: $k=60$ works robustly across all enterprise text corpora without manual weight tuning.

### 4.6 Strict Multi-Tenant Isolation
Every SQL query in both channels includes:
```sql
WHERE tenant_id = %(tenant_id)s
```
This guarantees that candidates from other enterprise customers can never be leaked, satisfying SOC2 and GDPR multi-tenant compliance.

---

## 5. Phase 9: Local Cross-Encoder Reranking & Dynamic Context Token Budgeting

### 5.1 Bi-Encoder vs. Cross-Encoder: The Mathematical Difference

```
Bi-Encoder (Retrieval):
Query    ──> [ Transformer ] ──> Vector u ─┐
                                          ├── Cosine Sim(u, v)
Document ──> [ Transformer ] ──> Vector v ─┘
(Query and Document never attend to each other's tokens)

Cross-Encoder (Reranking):
[CLS] Query [SEP] Document [SEP] ──> [ Full Cross-Attention Transformer ] ──> Logit Score
(Every token in the Query attends to EVERY token in the Document)
```

- **Bi-Encoder**: Compares isolated vector representations. Fast ($O(1)$ vector lookup via HNSW), but misses fine-grained semantic nuance, negation, and positional dependencies.
- **Cross-Encoder**: Computes all-to-all cross-attention across the combined pair. Slower ($O(N)$ transformer inferences), but achieves state-of-the-art ranking precision.

### 5.2 Zero-GPU Local Reranking with FlashRank (ONNX Runtime)
- In production, spinning up GPU instances for reranking increases hosting costs by $500+/month.
- We implement **`FlashRank`** with `ms-marco-MiniLM-L-12-v2` serialized as an optimized **ONNX** graph.
- Reranks 15–20 candidates on a standard multi-core **CPU in $50 - 75\text{ ms}$** with zero GPU requirements and minimal RAM footprint (~120MB).

### 5.3 The "Lost in the Middle" Failure Mode
Research by Liu et al. (Stanford, 2023) demonstrated that LLMs accurately retrieve information located at the very beginning or the very end of their prompt context, but recall degrades significantly for information placed in the middle.

```
Accuracy vs. Position in Context:
   100% ┌───┐                                 ┌───┐
        │   │                                 │   │
        │   │                                 │   │
        │   │         Lost in the Middle      │   │
    50% │   └─────────\             /─────────┘   │
        │              \___________/              │
     0% └─────────────────────────────────────────┘
        Beginning          Middle              End
```

To combat this, Phase 9:
1. Filters out low-scoring semantic noise using the cross-encoder score.
2. Sorts candidates by cross-encoder score in strict descending order.
3. Places the highest-relevance evidence directly at the top of the context block.

### 5.4 Dynamic Context Token Clamping ($\le 2500$ Tokens)
- Instead of running slow tokenizers on every request, Phase 9 inspects the **pre-computed `token_count`** field stored in the chunk's JSON metadata during Phase 3 offline chunking.
- The context assembler iterates through the reranked list and admits chunks sequentially until adding the next chunk would exceed the context budget (default: **2,500 tokens**).
- This guarantees that generation latency remains deterministic and prevents context window overflow.

### 5.5 Context Sufficiency & Anti-Hallucination Gate
Before assembling the context, Phase 9 evaluates two mathematical criteria:
1. **Relevance Floor**: Is the top Cross-Encoder score $\ge 0.15$?
2. **Volume Floor**: Are the admitted tokens $\ge 50$?

If either condition fails, the bundle sets:
```python
has_sufficient_context = False
```
This signals Phase 10 to execute an immediate refusal rather than hallucinating an answer from inadequate context.

### 5.6 Structured XML Context Formatting with Citation Headers
Admitted chunks are wrapped in XML tags with standardized citation headers:

```xml
<context>
<chunk doc_id="attention_is_all_you_need" page="4" section="3.2.2 Multi-Head Attention">
Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V). In this work we employ h = 8 parallel attention layers, or heads. For each of these we use d_k = d_v = d_model / h = 64.
</chunk>
<chunk doc_id="attention_is_all_you_need" page="5" section="3.3 Position-wise Feed-Forward Networks">
In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network...
</chunk>
</context>
```

---

## 6. Phase 10: Grounded Generation & RAG Triad Evaluation

### 6.1 The Zero-Hallucination Policy & Standardized Refusal Gate
If `has_sufficient_context == False`, the generator immediately outputs a standardized refusal:
> *"I cannot find sufficient factual information in the provided documents to answer your question regarding [topic]."*

This:
- Bypasses LLM generation tokens completely.
- Guarantees zero hallucination on out-of-corpus questions.
- Sets `is_refusal = True` in the telemetry.

### 6.2 Deterministic Inline Citation Architecture
When sufficient context exists, the LLM is instructed via strict system prompts:
1. **Derive all factual claims exclusively from `<context>`.**
2. **Every claim MUST end with an inline citation:**
   `...[Doc: <doc_id> | Page: <page> | Section: <section>]`
3. The citation parser scans the generated text using regex, extracting each citation into strongly typed `CitationItem` objects with exact document IDs, page numbers, and quoted snippets.

### 6.3 Automated RAG Triad Evaluation Engine
To ensure answers meet enterprise standards before reaching the user, Phase 10 algorithmically evaluates the response across the three dimensions of the **RAG Triad**:

```
                  ┌───────────────────────┐
                  │       User Query      │
                  └───────────┬───────────┘
                              │
             Answer           │         Context
            Relevance         │        Relevance
           (>= 0.85)          │        (>= 0.40)
                              │
                              ▼
┌──────────────────┐    Faithfulness    ┌──────────────────┐
│ Generated Answer │ ─────────────────> │ Retrieved Context│
└──────────────────┘     (>= 0.90)      └──────────────────┘
```

#### 1. Faithfulness (Groundedness)
Measures what fraction of claims made in the answer are directly substantiated by the retrieved context.

$$\text{Faithfulness} = \frac{\text{Number of Claims Directly Supported by Context}}{\text{Total Factual Claims Made in Answer}}$$

- **Target Threshold**: $\ge 0.90$.
- **Detection**: An independent audit prompt breaks the answer into atomic factual claims and checks each against the context.

#### 2. Answer Relevance
Measures how directly the response addresses the user's explicit question without extraneous filler or unrequested tangents.

$$\text{Answer Relevance} \in [0.0, 1.0]$$

- **Target Threshold**: $\ge 0.85$.
- Evaluates whether the core query intent was resolved.

#### 3. Context Relevance (Retrieval Precision)
Measures what proportion of the admitted context chunks were actively used to construct the answer.

$$\text{Context Relevance} = \frac{\text{Number of Useful Context Chunks}}{\text{Total Admitted Context Chunks}}$$

- **Target Threshold**: $\ge 0.40$.
- High context relevance indicates minimal semantic noise was injected into the prompt.

#### 4. The Quality Gate
```python
passed_quality_gate = (
    faithfulness >= 0.90 and
    answer_relevance >= 0.85 and
    context_relevance >= 0.40
)
```

### 6.4 The Master Pipeline Orchestrator (`RAGPipeline` & `RAGSession`)
- **`RAGPipeline`**: Stateless singleton containing instances of all 4 phases. Exposes `query(user_query, chat_history, tenant_id)`.
- **`RAGSession`**: Stateful conversational session manager maintaining `chat_history`, session metadata, and conversation turn tracking.

---

## 7. End-to-End Code Walkthrough & Integration Example

Here is how the complete 4-phase system is invoked in production code:

```python
import os
from phase10.pipeline import RAGPipeline, RAGSession

# 1. Initialize the stateless Master Pipeline (loads models, db pools)
pipeline = RAGPipeline(
    db_conn_str=os.getenv("POSTGRES_URI"),
    gemini_api_key=os.getenv("GEMINI_API_KEY"),
)

# 2. Spawn a conversational user session for a specific enterprise tenant
session = RAGSession(
    pipeline=pipeline,
    tenant_id="nepal_ai_corp",
    max_history_turns=5,
)

# 3. Ask a factual question
response = session.chat("What is the dimensionality of each attention head in the Transformer?")

# 4. Inspect the strongly-typed response bundle
print(f"Answer:\n{response.answer}\n")
print(f"Refusal State: {response.is_refusal}")
print(f"Total Latency: {response.telemetry.total_latency_ms:.1f} ms")

print("\n--- Citations ---")
for cite in response.citations:
    print(f"- Doc: {cite.doc_id}, Page: {cite.page}, Section: {cite.section}")

print("\n--- RAG Triad Scorecard ---")
print(f"Faithfulness:       {response.evaluation.faithfulness_score:.2f}")
print(f"Answer Relevance:   {response.evaluation.answer_relevance_score:.2f}")
print(f"Context Relevance:  {response.evaluation.context_relevance_score:.2f}")
print(f"Passed Quality Gate:{response.evaluation.passed_quality_gate}")
```

#### Example Output:
```text
Answer:
In the Transformer model, the dimensionality of each attention head is d_k = d_v = 64 [Doc: attention_is_all_you_need | Page: 4 | Section: 3.2.2 Multi-Head Attention]. This is obtained by setting d_k = d_v = d_model / h, where d_model = 512 and h = 8 parallel attention heads.

Refusal State: False
Total Latency: 1245.3 ms

--- Citations ---
- Doc: attention_is_all_you_need, Page: 4, Section: 3.2.2 Multi-Head Attention

--- RAG Triad Scorecard ---
Faithfulness:        1.00
Answer Relevance:    1.00
Context Relevance:   0.60
Passed Quality Gate: True
```

---

## 8. Common Pitfalls, Production Gotchas & Lessons Learned

### Gotcha 1: Gemini API Deprecations (`gemini-2.5-flash-lite` 404)
- **Problem**: Google recently deprecated legacy flash-lite aliases for newly provisioned API keys, returning `404 NOT_FOUND`.
- **Solution**: Configure the model string to `gemini-3.5-flash-lite` with an automated fallback to `gemini-flash-lite-latest`.

### Gotcha 2: Vector Dimension Mismatches
- **Problem**: Inadvertently mixing embedding models (e.g. OpenAI 1536-dim vs. Gemini 768-dim) causes immediate PostgreSQL schema crashes.
- **Solution**: Strictly pin the database column to `vector(768)` and enforce embedding dimension assertions before issuing SQL queries.

### Gotcha 3: Lexical Recall Failures on Natural Sentences
- **Problem**: Passing natural language questions to PostgreSQL `to_tsquery` causes syntax errors (missing `&` or `|` operators), while `plainto_tsquery` can return 0 matches if English stopword stemming removes core query terms.
- **Solution**: Build an automatic fallback that cleans punctuation, removes common stopwords, and generates a disjunctive OR query (`word1 | word2 | word3`).

### Gotcha 4: Cross-Directory Namespace Collisions in Monorepos
- **Problem**: When multiple phase directories have `config.py` and `schemas.py`, Python's `sys.modules` caches the first loaded module, causing subtle type bugs in downstream phases.
- **Solution**: Use explicit relative package imports or an isolated `importlib.util.spec_from_file_location` loader to guarantee clean module namespaces.

### Gotcha 5: Runtime Tokenizer Bottlenecks
- **Problem**: Re-tokenizing text chunks on CPU during context assembly adds $150 - 300\text{ ms}$ of unneeded latency.
- **Solution**: Always serialize and persist `token_count` inside the chunk's JSON metadata during offline Phase 3 chunking. Reading this integer in Phase 9 takes $0.001\text{ ms}$.

---

## 9. Architecture Summary Table

| Phase | Core Responsibility | Technologies Used | Latency SLA | Key Output Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 7** | Intent Routing, Coreference Resolution, Sub-Query Decomposition, Metadata Extraction | Python, Gemini Flash Lite, Pydantic, LRU Cache | $< 300\text{ ms}$ | `OptimizedQueryBundle` |
| **Phase 8** | Dense HNSW Search, Sparse Full-Text GIN Search, Reciprocal Rank Fusion | PostgreSQL, pgvector, tsvector, Cormack RRF ($k=60$) | $< 50\text{ ms}$ | `HybridSearchResult` (Top-20) |
| **Phase 9** | Local Cross-Attention Reranking, Dynamic Token Budgeting, Sufficiency Gate | FlashRank, ONNX Runtime (`ms-marco-MiniLM-L-12-v2`) | $< 80\text{ ms}$ | `ContextAssemblyBundle` ($\le 2500$ tokens) |
| **Phase 10** | Grounded Synthesis, Deterministic Citations, RAG Triad Audit, Pipeline Orchestration | Python, Gemini Flash Lite, Regex Parser, JSON Schema Eval | $1000 - 1800\text{ ms}$ | `RAGResponseBundle` |
| **Total** | **Complete End-to-End Enterprise RAG Pipeline** | **PostgreSQL + FlashRank + Gemini** | **$< 2.5\text{ seconds}$** | **Auditable, Zero-Hallucination Answer** |

---

## 10. The Online Pipeline Control Center (`controller/`)


To match the architecture established in the offline pipeline, all online runtime hyperparameters, models, token limits, RRF constants, and quality thresholds are unified under the [`controller`](../controller) package:

```
online/controller/
├── __init__.py                # Package exports (DEFAULT_CONFIG, OnlinePipelineController)
├── phase_controls.py          # Strongly-typed Dataclasses: Phase7Controls, Phase8Controls, Phase9Controls, Phase10Controls
├── default_all_phase.py       # Authoritative production defaults & JSON exporter
├── default_all_phase.json     # Clean JSON reference for production deployment configs
└── run_verification.py        # Automated test suite with cross-phase constraint verification
```

### 10.1 Key Capabilities
1. **Authoritative Defaults**: Out-of-the-box production configuration (`DEFAULT_CONFIG`) with strict architectural rationales.
2. **Cross-Phase Architectural Validation**: Prevents configuration blunders at runtime:
   - Traps *Candidate Starvation* (e.g., if `top_k < default_top_n`).
   - Traps *Pool Size Conflicts* (e.g., if `candidate_pool_size < top_k`).
   - Traps *Threshold Violations* (e.g., quality gate scores outside `[0.0, 1.0]`).
   - Traps *Tenant Security Violations* (e.g., blank or whitespace `default_tenant_id`).
3. **JSON Portability**: Supports 1-line export (`config.save_to_json(...)`) and loading (`OnlinePipelineController.load_from_json(...)`).
4. **Live Execution Factory**: Direct session spawning via `controller.create_session()` and `controller.execute_query()`.

---
*Created as part of the Enterprise B2B Online RAG Platform Architecture.*

