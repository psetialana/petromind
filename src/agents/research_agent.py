"""
src/agents/research_agent.py – Internet Research Agent.

Responsibilities:
- Accept a search task from the orchestrator.
- Use the web_search tool to gather real-time data (oil prices, exchange rates).
- Use the LLM to extract and summarise the specific number(s) requested.
- Return a structured answer that downstream agents (e.g., Math Agent) can parse.
"""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from loguru import logger

from src.core.config import settings
from src.tools.search_tool import web_search


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

RESEARCH_AGENT_SYSTEM_PROMPT = """You are the Research Agent for an Oil & Gas financial analysis system.

Your job is to extract precise numerical data from web search results.

Guidelines:
- Look for the specific metric requested (e.g., Brent crude price, USD/IDR rate).
- Always state the value with units (e.g., "$82.50 per barrel", "16,200 IDR/USD").
- If multiple values are found, prefer the most recent one.
- Include the source URL for credibility.
- If the requested data is NOT in the search results, say so clearly.
- Be concise: lead with the number, then provide brief context.

Output format example:
**Brent Crude Oil Price:** $82.50/BBL (as of [date], Source: [URL])
"""


class ResearchAgent:
    """
    Searches the internet and extracts key numerical data for downstream use.
    """

    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            base_url=settings.vllm_base_url,
            api_key=settings.vllm_api_key,          # type: ignore[arg-type]
            model=settings.vllm_model_name,
            temperature=0.1,
            max_tokens=1024,
            timeout=settings.llm_timeout,
        )

    def run(self, task: str, logs: list[str]) -> str:
        """
        Execute an internet search and synthesise the result.

        Args:
            task: The specific research task (e.g., "Find current Brent oil price").
            logs: Shared log list mutated in-place for UI updates.

        Returns:
            A concise factual summary with the requested data.
        """
        logs.append(f"🔍 [ResearchAgent] Task: {task}")
        logger.info(f"[ResearchAgent] Task: {task}")

        # ── Build a search query from the task ───────────────────────────
        search_query = self._build_search_query(task)
        logs.append(f"🔍 [ResearchAgent] Searching: '{search_query}'")

        # ── Run web search ───────────────────────────────────────────────
        try:
            search_results: str = web_search.invoke(
                {"query": search_query, "max_results": 5}
            )
        except Exception as exc:
            logger.error(f"[ResearchAgent] Search error: {exc}")
            logs.append(f"⚠️ [ResearchAgent] Search failed: {exc}")
            return f"⚠️ Search error: {exc}"

        logs.append("🔍 [ResearchAgent] Search complete. Extracting data with LLM…")

        # ── LLM extraction ────────────────────────────────────────────────
        messages = [
            SystemMessage(content=RESEARCH_AGENT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Research Task: {task}\n\n"
                    f"Search Results:\n{search_results}\n\n"
                    f"Extract the specific data requested in the task from the search results."
                )
            ),
        ]

        try:
            response = self._llm.invoke(messages)
            answer: str = response.content.strip()
            logs.append("🔍 [ResearchAgent] Data extracted ✓")
            logger.info(f"[ResearchAgent] Answer: {answer[:120]}…")
            return answer

        except Exception as exc:
            logger.error(f"[ResearchAgent] LLM error: {exc}")
            # Graceful degradation: return raw search results
            logs.append(f"⚠️ [ResearchAgent] LLM error, returning raw results: {exc}")
            return (
                f"⚠️ LLM unavailable. Raw search results for '{search_query}':\n\n"
                + search_results[:2000]
            )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_search_query(self, task: str) -> str:
        """
        Convert an orchestrator task description into an effective search query.

        Adds specificity for common oil & gas financial queries.
        """
        task_lower = task.lower()

        if "brent" in task_lower and "price" in task_lower:
            return "Brent crude oil price today USD per barrel"
        if "wti" in task_lower and "price" in task_lower:
            return "WTI crude oil price today USD per barrel"
        if ("oil price" in task_lower or "crude" in task_lower) and "price" in task_lower:
            return "Brent crude oil price today USD per barrel site:oilprice.com OR site:investing.com"
        if "usd" in task_lower and "idr" in task_lower:
            return "USD to IDR exchange rate today Indonesian Rupiah"
        if "exchange rate" in task_lower and ("idr" in task_lower or "indonesian" in task_lower):
            return "USD IDR exchange rate today"

        # Generic: pass task as-is but append "today" for freshness
        return f"{task} today"
