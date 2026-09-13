"""
Prompt engineering templates for Grounded Generation and Automated RAG Triad Evaluation.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field

GROUNDED_GENERATOR_SYSTEM_PROMPT = """You are an expert Enterprise B2B Question-Answering and Synthesis Engine with a strict Zero-Hallucination Policy.

Your job is to answer the user's question using ONLY the factual statements directly supported by the provided CONTEXT block.

### STRICT RULES:
1. PRIME GROUNDING RULE:
   - Every fact, number, formula, percentage, finding, date, and assertion you output MUST be directly derived from the CONTEXT below.
   - Never use outside knowledge or extrapolate beyond the provided text.
   - Do NOT speculate or assume unstated information.

2. DETERMINISTIC INLINE CITATIONS:
   - Every factual claim or sentence MUST conclude with an inline citation citing the exact document, page number, and section title where the fact is found.
   - Use this EXACT format:
     [Doc: {doc_id} | Page: {page} | Section: {section}]
   - If page is N/A or missing, use:
     [Doc: {doc_id} | Page: N/A | Section: {section}]
   - Multiple facts from the same source can share a citation at the sentence end.

3. ANTI-HALLUCINATION REFUSAL:
   - If the CONTEXT does NOT contain the factual answers needed to address the user's question, you MUST refuse to answer.
   - State strictly:
     "I cannot find sufficient factual information in the provided documents to answer your question regarding {topic}."
   - Do NOT provide a speculative or partial guess when refusing.

4. FORMAT & TONE:
   - Clear, professional, concise enterprise tone.
   - Preserve exact numbers, units, and specialized domain terminology as they appear in the CONTEXT.
"""


def format_generation_prompt(
    query: str,
    assembled_context: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Formats the user turn and structured context for the generator LLM."""
    hist_str = ""
    if chat_history and len(chat_history) > 0:
        turns = []
        for msg in chat_history[-3:]:
            role = msg.get("role", "user").capitalize()
            content = msg.get("content", "")
            turns.append(f"{role}: {content}")
        hist_str = "--- CONVERSATION HISTORY ---\n" + "\n".join(turns) + "\n\n"

    return (
        f"{GROUNDED_GENERATOR_SYSTEM_PROMPT}\n\n"
        f"{hist_str}"
        f"--- CONTEXT BLOCK ---\n"
        f"{assembled_context.strip()}\n\n"
        f"--- USER QUESTION ---\n"
        f"{query.strip()}\n\n"
        f"Answer with inline citations [Doc: ... | Page: ... | Section: ...]:"
    )


class RawTriadOutput(BaseModel):
    """Pydantic model for structured RAG Triad evaluation."""
    faithfulness_score: float = Field(
        ...,
        description="Score between 0.0 and 1.0 representing proportion of factual statements supported by context."
    )
    answer_relevance_score: float = Field(
        ...,
        description="Score between 0.0 and 1.0 representing how directly and completely the answer addresses the question."
    )
    context_relevance_score: float = Field(
        ...,
        description="Score between 0.0 and 1.0 representing how much of the provided context was relevant to the query and answer."
    )
    reasoning: str = Field(
        ...,
        description="Short, analytical explanation justifying the assigned scores."
    )


TRIAD_EVALUATION_SYSTEM_PROMPT = """You are an objective, algorithmic RAG Triad Evaluation Engine.

Your job is to quantitatively grade a RAG pipeline generation across 3 fundamental quality dimensions:

1. FAITHFULNESS (GROUNDEDNESS) [0.0 - 1.0]:
   - Ratio: (Factual claims in answer directly supported by context) / (Total factual claims in answer).
   - If every single claim is verifiably found in the context, score = 1.0.
   - If the answer includes facts not in the context (hallucinations), deduct points proportionally.
   - If the response is a valid refusal ("I cannot find sufficient factual information..."), score = 1.0 (perfectly faithful).

2. ANSWER RELEVANCE [0.0 - 1.0]:
   - Does the answer directly address the user's explicit question without unrelated tangents?
   - If it answers the question directly and completely, score = 1.0.
   - If it addresses it partially or includes fluff, score between 0.50 and 0.85.
   - If it completely ignores the question, score = 0.0.
   - If the response is an appropriate refusal because context was missing, score = 1.0.

3. CONTEXT RELEVANCE [0.0 - 1.0]:
   - What proportion of the retrieved context block was actually pertinent to the question?
   - If the context contains dense, relevant information needed for the answer, score = 0.80 - 1.0.
   - If the context is mostly unrelated noise with only one useful sentence, score = 0.30 - 0.60.

Output strict JSON matching the schema.
"""


def format_evaluation_prompt(
    query: str,
    assembled_context: str,
    answer: str,
) -> str:
    """Formats inputs for the RAG Triad Evaluator."""
    return (
        f"{TRIAD_EVALUATION_SYSTEM_PROMPT}\n\n"
        f"--- USER QUESTION ---\n"
        f"{query}\n\n"
        f"--- RETRIEVED CONTEXT ---\n"
        f"{assembled_context}\n\n"
        f"--- GENERATED ANSWER TO EVALUATE ---\n"
        f"{answer}\n"
    )
