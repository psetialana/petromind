"""
src/tools/search_tool.py – Internet search tool for the Research Agent.

Strategy:
- Primary: DuckDuckGo (no API key required, free, reliable).
- Fallback: Tavily (if TAVILY_API_KEY is set in environment).

Returns structured text results the Research Agent can reason over.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool
from loguru import logger
from pydantic import BaseModel, Field

from src.core.config import settings


# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------


class WebSearchInput(BaseModel):
    """Input schema for the web search tool."""

    query: str = Field(
        ...,
        description=(
            "The search query to look up. Be specific and include relevant "
            "keywords such as commodity names, dates, or units."
        ),
        min_length=3,
    )
    max_results: int = Field(
        default=5,
        description="Maximum number of search results to return.",
        ge=1,
        le=10,
    )


# ---------------------------------------------------------------------------
# Tool implementation
# ---------------------------------------------------------------------------


@tool("web_search", args_schema=WebSearchInput)
def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the internet for real-time information.

    Use this tool to find:
    - Current oil prices (Brent Crude, WTI)
    - Currency exchange rates (USD/IDR, etc.)
    - Latest news about oil production or markets

    Returns a formatted list of search result snippets.
    """
    logger.info(f"[SearchTool] Searching: '{query}' (max={max_results})")

    # Prefer Tavily if API key is available
    if settings.tavily_api_key:
        return _search_tavily(query, max_results)
    return _search_duckduckgo(query, max_results)


# ---------------------------------------------------------------------------
# Backend implementations
# ---------------------------------------------------------------------------


def _search_duckduckgo(query: str, max_results: int) -> str:
    """Use DuckDuckGo for free internet search."""
    try:
        from duckduckgo_search import DDGS

        results: list[str] = []
        with DDGS() as ddgs:
            for r in ddgs.text(
                query,
                max_results=max_results,
                safesearch="off",
            ):
                title = r.get("title", "No title")
                body = r.get("body", "No snippet available")
                href = r.get("href", "")
                results.append(f"**{title}**\n{body}\n🔗 {href}")

        if not results:
            return f"No results found for: {query}"

        formatted = "\n\n---\n\n".join(results)
        logger.info(f"[SearchTool] DuckDuckGo returned {len(results)} results")
        return (
            f"🔍 **Web Search Results for:** `{query}`\n\n"
            f"{formatted}\n\n"
            f"*Source: DuckDuckGo (real-time)*"
        )

    except ImportError:
        logger.error("duckduckgo-search package not installed.")
        return "❌ Search backend not available. Install 'duckduckgo-search'."
    except Exception as exc:
        logger.error(f"[SearchTool] DuckDuckGo error: {exc}")
        return f"❌ Search error: {exc}"


def _search_tavily(query: str, max_results: int) -> str:
    """Use Tavily API for higher-quality AI-optimised search."""
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults

        tavily = TavilySearchResults(
            max_results=max_results,
            tavily_api_key=settings.tavily_api_key,  # type: ignore[arg-type]
        )
        raw_results = tavily.invoke({"query": query})

        if not raw_results:
            return f"No Tavily results for: {query}"

        parts: list[str] = []
        for item in raw_results:
            title = item.get("title", "No title")
            content = item.get("content", "")
            url = item.get("url", "")
            parts.append(f"**{title}**\n{content}\n🔗 {url}")

        formatted = "\n\n---\n\n".join(parts)
        logger.info(f"[SearchTool] Tavily returned {len(raw_results)} results")
        return (
            f"🔍 **Tavily Search Results for:** `{query}`\n\n"
            f"{formatted}\n\n"
            f"*Source: Tavily Search API (real-time)*"
        )

    except Exception as exc:
        logger.warning(f"[SearchTool] Tavily failed, falling back to DDG: {exc}")
        return _search_duckduckgo(query, max_results)
