"""
src/agents/math_agent.py – Mathematical Computation Agent.

Responsibilities:
- Parse numerical values from the outputs of the Document and Research agents.
- Execute revenue calculations using the calculator tool.
- Return a fully formatted, human-readable financial summary.
- Handle unit parsing (e.g., "16,200 IDR/USD", "$82.50/bbl").
"""

from __future__ import annotations

import re
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from loguru import logger

from src.core.config import settings
from src.tools.calculator_tool import arithmetic_calculator, calculate_oil_revenue


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

MATH_AGENT_SYSTEM_PROMPT = """You are the Math Agent for an Oil & Gas revenue analysis system.

You receive:
1. Document context: production data (volumes in BBL) from a production report.
2. Research context: real-time oil price (USD/BBL) and exchange rate (IDR/USD).

Your job:
1. Extract the key numbers from the context (Total Production in BBL, Oil Price in USD/BBL, Exchange Rate in IDR/USD).
2. Call the calculate_oil_revenue tool with the extracted values.
3. Present the final result clearly.

If values cannot be extracted, state clearly which data is missing.
Always show your work: list the values before calculating.
"""


class MathAgent:
    """
    Parses multi-source context and computes oil revenue using calculator tools.
    """

    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            base_url=settings.vllm_base_url,
            api_key=settings.vllm_api_key,          # type: ignore[arg-type]
            model=settings.vllm_model_name,
            temperature=0.0,                          # deterministic math
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout,
        ).bind_tools([calculate_oil_revenue, arithmetic_calculator])

    def run(
        self,
        task: str,
        document_context: str,
        search_results: list[str],
        logs: list[str],
    ) -> str:
        """
        Perform the revenue calculation using all collected context.

        Args:
            task:             The math sub-task description from the orchestrator.
            document_context: Aggregated output from the Document Agent.
            search_results:  List of outputs from the Research Agent.
            logs:            Shared log list mutated for UI updates.

        Returns:
            A formatted revenue calculation result.
        """
        logs.append(f"🔢 [MathAgent] Task: {task}")
        logger.info(f"[MathAgent] Starting calculation task: {task}")

        combined_research = "\n\n".join(search_results) if search_results else ""

        # ── Try LLM-driven tool calling first ────────────────────────────
        try:
            result = self._llm_tool_call(task, document_context, combined_research, logs)
            if result:
                return result
        except Exception as exc:
            logger.warning(f"[MathAgent] LLM tool call failed: {exc}")
            logs.append(f"⚠️ [MathAgent] LLM tool call failed, using regex extraction: {exc}")

        # ── Fallback: regex-based number extraction ───────────────────────
        return self._regex_fallback(task, document_context, combined_research, logs)

    # ------------------------------------------------------------------
    # LLM-driven tool calling path
    # ------------------------------------------------------------------

    def _llm_tool_call(
        self,
        task: str,
        doc_ctx: str,
        research_ctx: str,
        logs: list[str],
    ) -> Optional[str]:
        """Attempt LLM tool-calling for calculation."""
        from langchain_core.messages import ToolMessage

        messages = [
            SystemMessage(content=MATH_AGENT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Task: {task}\n\n"
                    f"Document Context (production data):\n{doc_ctx}\n\n"
                    f"Research Context (prices & rates):\n{research_ctx}\n\n"
                    "Extract the numbers and call the calculate_oil_revenue tool."
                )
            ),
        ]

        response = self._llm.invoke(messages)

        # Process tool calls if any
        if not hasattr(response, "tool_calls") or not response.tool_calls:
            # No tool call — return LLM text directly
            logs.append("🔢 [MathAgent] LLM answered without tool call.")
            return response.content.strip() if response.content else None

        tool_results: list[str] = []
        messages.append(response)  # type: ignore[arg-type]

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            logs.append(f"🔢 [MathAgent] Calling tool: {tool_name}({tool_args})")
            logger.info(f"[MathAgent] Tool call: {tool_name}({tool_args})")

            if tool_name == "calculate_oil_revenue":
                result = calculate_oil_revenue.invoke(tool_args)
            elif tool_name == "arithmetic_calculator":
                result = arithmetic_calculator.invoke(tool_args)
            else:
                result = f"Unknown tool: {tool_name}"

            tool_results.append(str(result))
            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_id)
            )

        # Final LLM response incorporating tool results
        final_response = self._llm.invoke(messages)
        logs.append("🔢 [MathAgent] Calculation complete ✓")
        return final_response.content.strip()

    # ------------------------------------------------------------------
    # Regex-based fallback path
    # ------------------------------------------------------------------

    def _regex_fallback(
        self,
        task: str,
        doc_ctx: str,
        research_ctx: str,
        logs: list[str],
    ) -> str:
        """
        Extract numbers with regex and call the calculator tool directly.

        This path runs without an LLM, so it works even if vLLM is down.
        """
        logs.append("🔢 [MathAgent] Extracting numbers via regex fallback…")
        full_text = f"{doc_ctx}\n\n{research_ctx}"

        production = _extract_production(full_text)
        oil_price = _extract_oil_price(full_text)
        exchange_rate = _extract_exchange_rate(full_text)

        missing: list[str] = []
        if production is None:
            missing.append("Total Production (BBL)")
        if oil_price is None:
            missing.append("Oil Price (USD/BBL)")
        if exchange_rate is None:
            missing.append("USD/IDR Exchange Rate")

        if missing:
            msg = (
                f"⚠️ **Math Agent** could not extract the following values "
                f"from context:\n- " + "\n- ".join(missing) + "\n\n"
                f"Please ensure:\n"
                f"1. A PDF with production volumes is uploaded.\n"
                f"2. The Research Agent successfully retrieved oil prices and exchange rates."
            )
            logs.append(f"⚠️ [MathAgent] Missing: {missing}")
            return msg

        logs.append(
            f"🔢 [MathAgent] Extracted — Production: {production} BBL, "
            f"Price: ${oil_price}/BBL, Rate: {exchange_rate} IDR/USD"
        )

        result = calculate_oil_revenue.invoke(
            {
                "total_production_bbl": production,
                "oil_price_usd_per_bbl": oil_price,
                "usd_idr_exchange_rate": exchange_rate,
            }
        )
        logs.append("🔢 [MathAgent] Revenue calculated ✓")
        return str(result)


# ---------------------------------------------------------------------------
# Regex extraction helpers
# ---------------------------------------------------------------------------


def _extract_production(text: str) -> Optional[float]:
    """Extract total oil production in BBL from text."""
    patterns = [
        # e.g. "1,234 BBL" or "1234 barrels" or "total: 5,000 BBL"
        r"(?:total\s+(?:production|volume)?[:\s]+)?(\d[\d,\.]+)\s*(?:BBL|barrels?|barrel)",
        r"(?:production|volume)[:\s]+(\d[\d,\.]+)\s*(?:BBL|barrels?)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            nums = [_parse_number(m) for m in matches]
            valid = [n for n in nums if n is not None and n > 0]
            if valid:
                return sum(valid) if len(valid) > 1 else valid[0]
    return None


def _extract_oil_price(text: str) -> Optional[float]:
    """Extract oil price in USD per barrel from text."""
    patterns = [
        # e.g. "$82.50/BBL" or "82.50 USD per barrel" or "price: $75"
        r"\$\s*(\d+(?:[,\.]\d+)?)\s*(?:/\s*(?:BBL|barrel))?",
        r"(\d+(?:[,\.]\d+)?)\s*USD\s*(?:per\s*)?(?:BBL|barrel)",
        r"(?:price|brent|wti)[:\s]+\$?\s*(\d+(?:[,\.]\d+)?)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            for m in matches:
                val = _parse_number(m)
                # Sanity: oil price typically 20-300 USD/BBL
                if val and 20 < val < 300:
                    return val
    return None


def _extract_exchange_rate(text: str) -> Optional[float]:
    """Extract USD/IDR exchange rate from text."""
    patterns = [
        # e.g. "16,200 IDR/USD" or "1 USD = 16500 IDR"
        r"(\d[\d,\.]+)\s*IDR\s*/\s*USD",
        r"USD\s*/\s*IDR[:\s]+(\d[\d,\.]+)",
        r"1\s*USD\s*=\s*(?:Rp\.?\s*)?(\d[\d,\.]+)\s*(?:IDR|Rupiah)?",
        r"(?:Rp\.?\s*)?(\d[\d,\.]+)\s*(?:IDR|Rupiah)\s*(?:per|/)\s*(?:1\s*)?USD",
        r"exchange\s+rate[:\s]+(\d[\d,\.]+)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            for m in matches:
                val = _parse_number(m)
                # Sanity: IDR typically 14,000–20,000 per USD
                if val and 10_000 < val < 25_000:
                    return val
    return None


def _parse_number(s: str) -> Optional[float]:
    """Parse a number string that may contain commas."""
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None
