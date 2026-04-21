"""
src/graph.py – LangGraph Orchestration Graph.

Defines the AgentState TypedDict and the full StateGraph that wires:
  user query → Orchestrator → [Document / Research / Math] → Final Answer

Graph topology:
  START
    └─▶ orchestrate       (OrchestratorAgent.plan)
          └─▶ execute_plan (dispatches steps to agents sequentially)
                └─▶ synthesise    (composes final answer from all agent outputs)
                      └─▶ END

The graph uses a simple "sequential step runner" node so that the orchestrator's
plan is executed in order without needing a dynamic loop (LangGraph-compatible).
"""

from __future__ import annotations

from typing import Annotated, Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from loguru import logger
from typing_extensions import TypedDict

from src.agents.document_agent import DocumentAgent
from src.agents.math_agent import MathAgent
from src.agents.orchestrator import OrchestratorAgent
from src.agents.research_agent import ResearchAgent
from src.agents.currency_agent import CurrencyAgent
from src.core.config import settings


# ---------------------------------------------------------------------------
# Shared state definition
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """
    The single shared state object that flows through the entire graph.

    All nodes read from and write to this state dict.
    LangGraph merges node outputs back into the state automatically.
    """

    query: str                        # Original user query
    plan: list[dict[str, Any]]        # Orchestrator step list
    document_context: str             # Accumulated RAG output
    search_results: list[str]         # Accumulated research outputs
    exchange_rates: list[str]         # Accumulated currency data
    math_result: Optional[str]        # Output from Math Agent
    final_answer: str                 # Composed final response
    agent_logs: list[str]             # Real-time execution trace for UI
    error: Optional[str]              # Error message if any node fails


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------


def _node_orchestrate(state: AgentState) -> dict[str, Any]:
    """
    Node 1 – ORCHESTRATOR
    Generates the multi-step execution plan from the user query.
    """
    logs: list[str] = list(state["agent_logs"])
    try:
        orchestrator = OrchestratorAgent()
        plan = orchestrator.plan(state["query"], logs)
        return {"plan": plan, "agent_logs": logs}
    except Exception as exc:
        logger.error(f"[Graph] Orchestrator node failed: {exc}")
        logs.append(f"❌ Orchestrator error: {exc}")
        return {
            "plan": [{"step": 1, "agent": "DOCUMENT_AGENT", "task": state["query"]}],
            "agent_logs": logs,
            "error": str(exc),
        }


def _node_execute_plan(state: AgentState) -> dict[str, Any]:
    """
    Node 2 – PLAN EXECUTOR
    Iterates through the orchestrator's plan and dispatches each step
    to the appropriate agent (Document, Research, or Math).

    Accumulates all outputs into the shared state.
    """
    logs: list[str] = list(state["agent_logs"])
    plan: list[dict[str, Any]] = state["plan"]
    doc_context: str = state["document_context"]
    search_results: list[str] = list(state["search_results"])
    exchange_rates: list[str] = list(state.get("exchange_rates", []))
    math_result: Optional[str] = state["math_result"]

    # Lazy-instantiate agents once per graph invocation
    doc_agent = DocumentAgent()
    research_agent = ResearchAgent()
    math_agent = MathAgent()
    currency_agent = CurrencyAgent()

    logs.append(f"⚙️ [Graph] Executing {len(plan)} step(s)…")

    for step in plan:
        step_num = step.get("step", "?")
        agent_name = step.get("agent", "").upper()
        task = step.get("task", state["query"])
        logs.append(f"━━ Step {step_num}: {agent_name} ━━")

        try:
            if agent_name == "DOCUMENT_AGENT":
                result = doc_agent.run(task, logs)
                # Append to accumulated context
                doc_context = (
                    doc_context + f"\n\n[Step {step_num} – Document Agent]\n{result}"
                    if doc_context
                    else f"[Step {step_num} – Document Agent]\n{result}"
                )

            elif agent_name == "RESEARCH_AGENT":
                result = research_agent.run(task, logs)
                search_results.append(f"[Step {step_num} – Research Agent]\n{result}")

            elif agent_name == "MATH_AGENT":
                math_result = math_agent.run(
                    task,
                    doc_context,
                    search_results,
                    logs,
                )

            elif agent_name == "CURRENCY_AGENT":
                result = currency_agent.run(task, logs)
                exchange_rates.append(f"[Step {step_num} – Currency Agent]\n{result}")

            else:
                logs.append(f"⚠️ [Graph] Unknown agent '{agent_name}' in plan, skipping.")

        except Exception as exc:
            logger.error(f"[Graph] Step {step_num} ({agent_name}) failed: {exc}")
            logs.append(f"❌ Step {step_num} error: {exc}")

    return {
        "document_context": doc_context,
        "search_results": search_results,
        "exchange_rates": exchange_rates,
        "math_result": math_result,
        "agent_logs": logs,
    }


def _node_synthesise(state: AgentState) -> dict[str, Any]:
    """
    Node 3 – SYNTHESISER
    Composes a final, coherent answer from all agent outputs.

    If Math Agent produced a result, that becomes the primary answer.
    Otherwise the LLM is used to synthesise from document + research context.
    """
    logs: list[str] = list(state["agent_logs"])
    logs.append("✍️ [Synthesiser] Composing final answer…")

    # Fast path: if Math Agent produced output, use it directly
    if state["math_result"]:
        logs.append("✅ [Synthesiser] Using Math Agent result as final answer.")
        return {
            "final_answer": state["math_result"],
            "agent_logs": logs,
        }

    # Build context from available agent outputs
    context_parts: list[str] = []
    if state["document_context"]:
        context_parts.append(f"**From Production Report:**\n{state['document_context']}")
    if state["search_results"]:
        context_parts.append("**From Internet Research:**\n" + "\n\n".join(state["search_results"]))
    if state.get("exchange_rates"):
        context_parts.append("**From Currency Exchange:**\n" + "\n\n".join(state["exchange_rates"]))

    if not context_parts:
        return {
            "final_answer": "I was unable to find relevant information to answer your query.",
            "agent_logs": logs,
        }

    combined_context = "\n\n---\n\n".join(context_parts)

    # Use LLM for synthesis
    try:
        llm = ChatOpenAI(
            base_url=settings.vllm_base_url,
            api_key=settings.vllm_api_key,   # type: ignore[arg-type]
            model=settings.vllm_model_name,
            temperature=0.2,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
        )

        messages = [
            SystemMessage(
                content=(
                    "You are a senior Oil & Gas analyst. "
                    "Compose a clear, well-structured final answer to the user's query "
                    "using only the provided agent outputs. "
                    "Do not hallucinate data. Be precise with numbers and units."
                )
            ),
            HumanMessage(
                content=(
                    f"User Query: {state['query']}\n\n"
                    f"Agent Outputs:\n{combined_context}\n\n"
                    f"Write the final answer:"
                )
            ),
        ]

        response = llm.invoke(messages)
        final = response.content.strip()
        logs.append("✅ [Synthesiser] Final answer composed.")
        return {"final_answer": final, "agent_logs": logs}

    except Exception as exc:
        logger.error(f"[Graph] Synthesiser LLM error: {exc}")
        logs.append(f"⚠️ [Synthesiser] LLM error, returning raw context: {exc}")
        return {
            "final_answer": combined_context,
            "agent_logs": logs,
        }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph() -> StateGraph:
    """
    Construct and compile the LangGraph StateGraph.

    Returns:
        A compiled graph ready to be invoked with an AgentState.
    """
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("orchestrate", _node_orchestrate)
    graph.add_node("execute_plan", _node_execute_plan)
    graph.add_node("synthesise", _node_synthesise)

    # Define edges
    graph.add_edge(START, "orchestrate")
    graph.add_edge("orchestrate", "execute_plan")
    graph.add_edge("execute_plan", "synthesise")
    graph.add_edge("synthesise", END)

    compiled = graph.compile()
    logger.info("[Graph] LangGraph compiled successfully.")
    return compiled
