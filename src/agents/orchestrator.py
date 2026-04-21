"""
src/agents/orchestrator.py – Planning / Orchestrator Agent.

Responsibilities:
- Analyse the user's query and classify its intent.
- Generate a step-by-step execution plan indicating which agents to invoke.
- Return a structured plan that the LangGraph graph uses to route tasks.

The orchestrator does NOT directly call other agents; it produces a plan
that the graph executor follows, keeping concerns cleanly separated.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from loguru import logger

from src.core.config import settings


# ---------------------------------------------------------------------------
# LLM factory (shared across agents, each agent instantiates its own)
# ---------------------------------------------------------------------------


def _build_llm(temperature: float | None = None) -> ChatOpenAI:
    """Construct an OpenAI-compatible ChatOpenAI client pointing at vLLM."""
    return ChatOpenAI(
        base_url=settings.vllm_base_url,
        api_key=settings.vllm_api_key,         # type: ignore[arg-type]
        model=settings.vllm_model_name,
        temperature=temperature if temperature is not None else settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout,
    )


# ---------------------------------------------------------------------------
# Orchestrator Agent
# ---------------------------------------------------------------------------

ORCHESTRATOR_SYSTEM_PROMPT = """You are the Orchestrator Agent for an Oil & Gas AI assistant.

Your job is to analyse the user's query and determine an execution plan.

Available agents:
- DOCUMENT_AGENT: Retrieves information from the uploaded PDF production report using RAG.
- CURRENCY_AGENT: Fetches real-time exchange rates (USD to IDR, etc.).
- MATH_AGENT: Performs mathematical calculations (revenue, totals, unit conversions).

Instructions:
1. Classify the user intent.
2. Output a JSON plan as a list of steps. Each step is a dict:
   {"step": <int>, "agent": "<AGENT_NAME>", "task": "<clear task description>"}
3. Order steps logically (data retrieval before calculations).
4. If the query only needs one agent, return a single-step plan.
5. ONLY output the JSON list. No prose, no markdown code fences.

Example for a revenue query:
[
  {"step": 1, "agent": "DOCUMENT_AGENT", "task": "Extract total oil production (BBL) for all wells from the document"},
  {"step": 2, "agent": "RESEARCH_AGENT", "task": "Find the current Brent crude oil price in USD per barrel"},
  {"step": 3, "agent": "CURRENCY_AGENT", "task": "Find the current USD to IDR exchange rate"},
  {"step": 4, "agent": "MATH_AGENT", "task": "Calculate total revenue in IDR using: Total Production × Oil Price × Exchange Rate"}
]"""


class OrchestratorAgent:
    """
    Parses user intent and produces a structured multi-step execution plan.
    """

    def __init__(self) -> None:
        self._llm = _build_llm(temperature=0.0)

    def plan(self, query: str, logs: list[str]) -> list[dict[str, Any]]:
        """
        Analyse *query* and return a list of step dicts.

        Falls back to a simple DOCUMENT_AGENT plan on LLM errors.
        """
        logs.append(f"🧠 [Orchestrator] Analysing query: {query[:80]}…")
        logger.info(f"[Orchestrator] Planning for: {query[:80]}")

        messages = [
            SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT),
            HumanMessage(content=f"User Query: {query}"),
        ]

        try:
            response = self._llm.invoke(messages)
            raw = response.content.strip()
            logger.debug(f"[Orchestrator] Raw plan: {raw}")

            import json
            plan = json.loads(raw)
            if not isinstance(plan, list):
                raise ValueError("Plan is not a list")

            logs.append(f"📋 [Orchestrator] Plan: {len(plan)} step(s)")
            for step in plan:
                logs.append(
                    f"  Step {step.get('step', '?')}: "
                    f"[{step.get('agent', '?')}] {step.get('task', '')}"
                )
            return plan

        except Exception as exc:
            logger.warning(f"[Orchestrator] Planning error ({exc}), using fallback.")
            logs.append(f"⚠️ [Orchestrator] Using fallback plan (error: {exc})")
            return _fallback_plan(query)


def _fallback_plan(query: str) -> list[dict[str, Any]]:
    """
    Heuristic-based fallback plan when the LLM is unavailable.

    Checks for keywords to decide which agents are needed.
    """
    q_lower = query.lower()

    needs_doc = any(k in q_lower for k in ["well", "production", "bbl", "barrel", "document", "pdf", "report"])
    needs_research = any(k in q_lower for k in ["price", "brent", "wti", "oil", "current"])
    needs_currency = any(k in q_lower for k in ["rate", "exchange", "kurs", "usd", "idr", "rupiah", "dollar"])
    needs_math = any(k in q_lower for k in ["revenue", "total", "calculate", "compute", "sum", "result"])

    plan: list[dict[str, Any]] = []
    step = 1

    if needs_doc:
        plan.append({"step": step, "agent": "DOCUMENT_AGENT", "task": f"Find relevant production data for: {query}"})
        step += 1
    if needs_research:
        plan.append({"step": step, "agent": "RESEARCH_AGENT", "task": f"Search real-time pricing data for: {query}"})
        step += 1
    if needs_currency:
        plan.append({"step": step, "agent": "CURRENCY_AGENT", "task": f"Fetch exchange rates for: {query}"})
        step += 1
    if needs_math:
        plan.append({"step": step, "agent": "MATH_AGENT", "task": f"Calculate: {query}"})
        step += 1

    if not plan:
        # Default: ask the document agent
        plan.append({"step": 1, "agent": "DOCUMENT_AGENT", "task": query})

    return plan
