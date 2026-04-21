"""
src/agents/document_agent.py – RAG-powered Document Agent.

Responsibilities:
- Accept a natural-language task from the orchestrator.
- Use the RAGEngine to retrieve relevant context from the local JSON vector store.
- Use the LLM to synthesise a precise answer grounded in retrieved chunks.
- Return a structured answer string for downstream agents or the final response.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from loguru import logger

from src.core.config import settings
from src.core.rag_engine import RAGEngine


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

DOCUMENT_AGENT_SYSTEM_PROMPT = """You are the Document Agent for an Oil & Gas production data system.

You have been given excerpts retrieved from the company's production report PDF.
Your job is to extract precise factual data from the provided context.

Guidelines:
- Answer ONLY based on the provided context. Do NOT hallucinate numbers.
- If the context contains production volumes, state them clearly with units (e.g., BBL).
- If the answer is not in the context, say: "The information is not available in the current document."
- Be concise and structured. Use bullet points or a table if multiple wells are mentioned.
- Always cite the source page when available (e.g., "[Page 2]").
"""


class DocumentAgent:
    """
    Retrieves and synthesises production data from the local RAG vector store.
    """

    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            base_url=settings.vllm_base_url,
            api_key=settings.vllm_api_key,          # type: ignore[arg-type]
            model=settings.vllm_model_name,
            temperature=0.0,                         # factual — no creativity
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
        )
        self._rag = RAGEngine()

    def run(self, task: str, logs: list[str]) -> str:
        """
        Execute the document retrieval and synthesis pipeline.

        Args:
            task: The specific sub-task assigned by the orchestrator.
            logs: Shared log list for real-time UI updates (mutated in-place).

        Returns:
            A natural-language answer grounded in retrieved document chunks.
        """
        logs.append(f"📄 [DocumentAgent] Task: {task}")
        logger.info(f"[DocumentAgent] Task: {task}")

        if not self._rag.is_ready():
            msg = "⚠️ No document indexed. Please upload a PDF first."
            logs.append(msg)
            return msg

        # ── Retrieve relevant chunks ──────────────────────────────────────
        logs.append(f"📄 [DocumentAgent] Retrieving top-{settings.top_k_results} chunks…")
        chunks = self._rag.retrieve(task, top_k=settings.top_k_results)

        if not chunks:
            return "No relevant content found in the document."

        context_block = "\n\n".join(f"--- Chunk {i+1} ---\n{c}" for i, c in enumerate(chunks))
        logs.append(
            f"📄 [DocumentAgent] Retrieved {len(chunks)} chunk(s). Synthesising answer…"
        )

        # ── LLM synthesis ─────────────────────────────────────────────────
        messages = [
            SystemMessage(content=DOCUMENT_AGENT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Task: {task}\n\n"
                    f"Retrieved Document Context:\n{context_block}\n\n"
                    f"Provide a precise answer based solely on the context above."
                )
            ),
        ]

        try:
            response = self._llm.invoke(messages)
            answer: str = response.content.strip()
            logs.append("📄 [DocumentAgent] Answer synthesised ✓")
            logger.info(f"[DocumentAgent] Answer: {answer[:120]}…")
            return answer

        except Exception as exc:
            logger.error(f"[DocumentAgent] LLM error: {exc}")
            # Graceful degradation: return raw chunks if LLM fails
            fallback = (
                f"⚠️ LLM unavailable. Raw retrieved content:\n\n"
                + "\n\n".join(chunks[:3])
            )
            logs.append(f"⚠️ [DocumentAgent] LLM error, returning raw context: {exc}")
            return fallback
