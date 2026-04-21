"""
src/tools/currency_tool.py – Tool for fetching real-time currency exchange rates.

Uses a free public API (exchangerate-api.com) to get rates relative to a base currency.
"""

from __future__ import annotations

from typing import Any, Optional

import httpx
from langchain_core.tools import tool
from loguru import logger
from pydantic import BaseModel, Field

from src.core.config import settings


# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------


class CurrencyExchangeInput(BaseModel):
    """Input schema for the currency exchange tool."""

    base_currency: str = Field(
        default="USD",
        description="The source currency code (e.g., USD, EUR, IDR).",
    )
    target_currency: Optional[str] = Field(
        default=None,
        description="The destination currency code (e.g., IDR). If omitted, returns all rates.",
    )


# ---------------------------------------------------------------------------
# Tool implementation
# ---------------------------------------------------------------------------


@tool("get_exchange_rate", args_schema=CurrencyExchangeInput)
def get_exchange_rate(base_currency: str = "USD", target_currency: Optional[str] = None) -> str:
    """
    Fetch real-time currency exchange rates.

    Use this tool when you need to:
    - Convert USD to IDR (Indonesian Rupiah)
    - Check the current price of a commodity in a specific currency
    - Perform financial calculations involving different currencies

    Args:
        base_currency: The currency to convert from (default is USD).
        target_currency: The currency to convert to (e.g., IDR).

    Returns:
        A formatted string with the exchange rate information.
    """
    base_currency = base_currency.upper()
    url = f"{settings.currency_api_url}/{base_currency}"
    
    logger.info(f"[CurrencyTool] Fetching rates for {base_currency} from {url}")

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url)
            response.raise_for_status()
            data: dict[str, Any] = response.json()

        rates: dict[str, float] = data.get("rates", {})
        date = data.get("date", "unknown date")

        if not rates:
            return f"❌ No exchange rates found for base currency: {base_currency}"

        if target_currency:
            target_currency = target_currency.upper()
            rate = rates.get(target_currency)
            if rate:
                return (
                    f"💹 **Exchange Rate:** 1 {base_currency} = {rate:,.2f} {target_currency}\n"
                    f"*As of {date} (Source: ExchangeRate-API)*"
                )
            else:
                return f"❌ Currency '{target_currency}' not found in rates for {base_currency}."

        # Return a summary of major currencies if no target specified
        major = ["IDR", "EUR", "GBP", "JPY", "SGD"]
        summary_parts = [f"💹 **1 {base_currency} exchange rates (as of {date}):**"]
        for m in major:
            if m in rates:
                summary_parts.append(f"- {m}: {rates[m]:,.2f}")
        
        return "\n".join(summary_parts) + "\n\n*Source: ExchangeRate-API*"

    except httpx.HTTPStatusError as exc:
        logger.error(f"[CurrencyTool] HTTP error: {exc.response.status_code}")
        return f"❌ API error: Unable to fetch rates for {base_currency} (HTTP {exc.response.status_code})."
    except Exception as exc:
        logger.error(f"[CurrencyTool] Unexpected error: {exc}")
        return f"❌ Error fetching exchange rates: {exc}"
