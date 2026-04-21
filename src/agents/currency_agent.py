"""
src/agents/currency_agent.py – Currency Exchange Agent.

Responsibilities:
- Fetch specific currency exchange rates (e.g., USD to IDR).
- Help other agents (like Math Agent) with currency conversions.
- Provide a clear, natural language summary of the requested rate.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from loguru import logger

from src.core.config import settings
from src.tools.currency_tool import get_exchange_rate


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

CURRENCY_AGENT_SYSTEM_PROMPT = """You are the Currency Agent for an Oil & Gas financial system.

Your job is to provide accurate, up-to-date currency exchange rates and help with conversions.

Guidelines:
- Extract the base and target currencies from the task (e.g., "USD to IDR").
- Use the `get_exchange_rate` tool to fetch the actual data.
- Always state the conversion rate clearly (e.g., "1 USD = 16,200 IDR").
- If the user asks for a conversion of a specific amount, calculate it if possible.
- Be concise and factual.

Output format example:
**USD to IDR Exchange Rate:** 1 USD = 16,250.00 IDR (Source: ExchangeRate-API)
"""


class CurrencyAgent:
    """
    Agent dedicated to handling currency-related tasks and queries.
    """

    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            base_url=settings.vllm_base_url,
            api_key=settings.vllm_api_key,          # type: ignore[arg-type]
            model=settings.vllm_model_name,
            temperature=0.1,
            max_tokens=512,
            timeout=settings.llm_timeout,
        )

    def run(self, task: str, logs: list[str]) -> str:
        """
        Processes a currency-related task.

        Args:
            task: The task description (e.g., "What is the USD to IDR rate today?").
            logs: Shared log list for UI updates.
        """
        logs.append(f"💱 [CurrencyAgent] Task: {task}")
        logger.info(f"[CurrencyAgent] Task: {task}")

        # ── Step 1: Use LLM to extract currency codes (if not obvious) ────
        # For simplicity in this demo, let's assume we can also just pass the task to the tool 
        # but the tool expects base/target. Let's use the LLM to call the tool or extract params.
        
        # In a real LangChain implementation we might use tool-calling. 
        # Here we follow the project's manual tool invocation pattern.

        messages = [
            SystemMessage(content=CURRENCY_AGENT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Task: {task}\n\n"
                    "Extract the base and target currency codes. "
                    "If the task asks for 'USD to IDR', base is USD, target is IDR. "
                    "Respond ONLY with: BASE_CODE, TARGET_CODE"
                )
            ),
        ]

        try:
            response = self._llm.invoke(messages)
            codes = response.content.strip().split(",")
            base = codes[0].strip().upper() if len(codes) > 0 else "USD"
            target = codes[1].strip().upper() if len(codes) > 1 else "IDR"
            
            logs.append(f"💱 [CurrencyAgent] Fetching rate: {base} ➔ {target}")
            
            result = get_exchange_rate.invoke({"base_currency": base, "target_currency": target})
            
            logs.append("💱 [CurrencyAgent] Rate retrieved ✓")
            return str(result)

        except Exception as exc:
            logger.error(f"[CurrencyAgent] Error: {exc}")
            logs.append(f"⚠️ [CurrencyAgent] Failed: {exc}")
            return f"⚠️ Currency Agent error: {exc}"
