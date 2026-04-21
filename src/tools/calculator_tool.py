"""
src/tools/calculator_tool.py – Math computation tool for the Math Agent.

Provides a safe, structured calculator that can handle:
- Arithmetic expressions (sum, product, percentage)
- Oil & gas specific revenue calculations:
    Revenue = Total Production (BBL) × Oil Price (USD/BBL) × Exchange Rate (IDR/USD)

All operations are pure Python (no eval) to prevent injection attacks.
"""

from __future__ import annotations

import math
import operator
from typing import Any, Union

from langchain_core.tools import tool
from loguru import logger
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Input schemas (used by LangChain tool for argument validation)
# ---------------------------------------------------------------------------


class RevenueInput(BaseModel):
    """Input schema for the oil revenue calculator."""

    total_production_bbl: float = Field(
        ...,
        description="Total oil production in barrels (BBL) across all wells.",
        gt=0,
    )
    oil_price_usd_per_bbl: float = Field(
        ...,
        description="Current oil price in USD per barrel.",
        gt=0,
    )
    usd_idr_exchange_rate: float = Field(
        ...,
        description="Current USD to IDR exchange rate (how many IDR per 1 USD).",
        gt=0,
    )


class ArithmeticInput(BaseModel):
    """Input schema for generic arithmetic operations."""

    operation: str = Field(
        ...,
        description=(
            "Operation to perform: 'add', 'subtract', 'multiply', 'divide', "
            "'sum', 'percentage', 'power', 'sqrt'."
        ),
    )
    values: list[float] = Field(
        ...,
        description="List of numeric values to operate on.",
        min_length=1,
    )
    percentage_of: float | None = Field(
        default=None,
        description="Denominator when operation is 'percentage'.",
    )


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


@tool("calculate_oil_revenue", args_schema=RevenueInput)
def calculate_oil_revenue(
    total_production_bbl: float,
    oil_price_usd_per_bbl: float,
    usd_idr_exchange_rate: float,
) -> str:
    """
    Calculate total oil revenue in both USD and IDR.

    Formula:
        Revenue (USD) = Total Production (BBL) × Oil Price (USD/BBL)
        Revenue (IDR) = Revenue (USD) × Exchange Rate (IDR/USD)

    Returns a formatted human-readable summary.
    """
    logger.info(
        f"[MathTool] Revenue calc — production={total_production_bbl} BBL, "
        f"price=${oil_price_usd_per_bbl}/BBL, rate={usd_idr_exchange_rate} IDR/USD"
    )

    revenue_usd = total_production_bbl * oil_price_usd_per_bbl
    revenue_idr = revenue_usd * usd_idr_exchange_rate

    result = (
        f"📊 **Oil Revenue Calculation**\n\n"
        f"| Parameter                | Value                          |\n"
        f"|--------------------------|--------------------------------|\n"
        f"| Total Production         | {total_production_bbl:,.2f} BBL          |\n"
        f"| Oil Price                | ${oil_price_usd_per_bbl:,.2f} / BBL          |\n"
        f"| USD/IDR Exchange Rate    | Rp {usd_idr_exchange_rate:,.2f} / USD          |\n"
        f"| **Revenue (USD)**        | **${revenue_usd:,.2f}**             |\n"
        f"| **Revenue (IDR)**        | **Rp {revenue_idr:,.2f}**      |\n\n"
        f"Formula: {total_production_bbl:,.2f} BBL × ${oil_price_usd_per_bbl:,.2f} × "
        f"Rp {usd_idr_exchange_rate:,.2f} = **Rp {revenue_idr:,.2f}**"
    )
    logger.info(f"[MathTool] Revenue (USD): {revenue_usd:.2f}, Revenue (IDR): {revenue_idr:.2f}")
    return result


@tool("arithmetic_calculator", args_schema=ArithmeticInput)
def arithmetic_calculator(
    operation: str,
    values: list[float],
    percentage_of: float | None = None,
) -> str:
    """
    Perform basic arithmetic on a list of numbers.

    Supported operations:
    - add / sum: Returns the sum of all values.
    - subtract:  Sequentially subtracts values[1:] from values[0].
    - multiply:  Returns the product of all values.
    - divide:    Sequentially divides values[0] by values[1:].
    - percentage: Returns (values[0] / percentage_of) * 100.
    - power:     Returns values[0] ^ values[1].
    - sqrt:      Returns the square root of values[0].

    Returns a human-readable result string.
    """
    op = operation.lower().strip()
    logger.info(f"[MathTool] arithmetic op={op}, values={values}")

    _OPS: dict[str, Any] = {
        "add":  lambda v: sum(v),
        "sum":  lambda v: sum(v),
        "subtract": lambda v: v[0] - sum(v[1:]),
        "multiply": lambda v: math.prod(v),
        "divide": _safe_divide,
        "power": lambda v: v[0] ** v[1] if len(v) >= 2 else (_ for _ in ()).throw(  # type: ignore[misc]
            ValueError("power requires 2 values")
        ),
        "sqrt":  lambda v: math.sqrt(v[0]),
        "percentage": lambda v: (v[0] / percentage_of * 100) if percentage_of else v[0] / v[1] * 100,
    }

    if op not in _OPS:
        return f"❌ Unknown operation '{operation}'. Supported: {list(_OPS.keys())}"

    try:
        result_val: float = _OPS[op](values)
        return (
            f"✅ **{operation.capitalize()}** of {values} = **{result_val:,.6g}**"
        )
    except ZeroDivisionError:
        return "❌ Division by zero error."
    except Exception as exc:
        return f"❌ Calculation error: {exc}"


def _safe_divide(values: list[float]) -> float:
    """Divide values[0] by values[1], values[2], … sequentially."""
    result = values[0]
    for divisor in values[1:]:
        if divisor == 0:
            raise ZeroDivisionError("Cannot divide by zero.")
        result = operator.truediv(result, divisor)
    return result
