"""
news_agent.py
-------------
Fetches top news headlines for a company using NewsAPI (newsapi.org).
Returns structured article summaries (title, description, source, URL, publishedAt)
as context for the multi-agent orchestrator.

API docs: https://newsapi.org/docs/endpoints/top-headlines
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.tools import BaseTool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

NEWS_API_KEY  = os.getenv("NEWS_API_KEY", "")
NEWS_BASE_URL = "https://newsapi.org/v2"
MAX_ARTICLES  = 10


# ---------------------------------------------------------------------------
# NewsAPI client
# ---------------------------------------------------------------------------

class NewsAPIClient:
    """Thin wrapper around newsapi.org REST endpoints."""

    def __init__(self, api_key: str = NEWS_API_KEY) -> None:
        if not api_key:
            raise ValueError(
                "NEWS_API_KEY is not set. "
                "Register at https://newsapi.org/register and add it to .env"
            )
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({"X-Api-Key": self.api_key})

    def get_top_headlines(
        self,
        query: str,
        language: str = "en",
        page_size: int = MAX_ARTICLES,
    ) -> List[Dict[str, Any]]:
        """
        /v2/top-headlines — fetches breaking news for a query (company name or ticker).
        Falls back to /v2/everything for broader coverage if headlines return < 3 results.
        """
        params = {
            "q":        query,
            "language": language,
            "pageSize": page_size,
        }
        resp = self.session.get(f"{NEWS_BASE_URL}/top-headlines", params=params, timeout=15)
        resp.raise_for_status()
        articles = resp.json().get("articles", [])

        # Fallback: search everything (last 7 days) for more coverage
        if len(articles) < 3:
            logger.info("top-headlines returned %d results for '%s' — falling back to /everything", len(articles), query)
            articles = self._get_everything(query, language, page_size)

        return articles

    def _get_everything(
        self,
        query: str,
        language: str = "en",
        page_size: int = MAX_ARTICLES,
    ) -> List[Dict[str, Any]]:
        """/v2/everything — broader search over the past 7 days."""
        from_date = (datetime.utcnow() - timedelta(days=7)).strftime("%Y-%m-%d")
        params = {
            "q":        query,
            "language": language,
            "pageSize": page_size,
            "from":     from_date,
            "sortBy":   "publishedAt",
        }
        resp = self.session.get(f"{NEWS_BASE_URL}/everything", params=params, timeout=15)
        resp.raise_for_status()
        return resp.json().get("articles", [])


# ---------------------------------------------------------------------------
# Formatter
# ---------------------------------------------------------------------------

def format_news_summary(
    articles: List[Dict[str, Any]],
    company: str,
) -> str:
    """
    Converts a list of NewsAPI article dicts into a clean, structured
    text block the LLM orchestrator can reason over.
    Includes: headline, source, published date, description, URL.
    """
    if not articles:
        return f"No recent news found for '{company}'."

    lines = [
        f"=== Latest News: {company} ===",
        f"  ({len(articles)} articles retrieved)\n",
    ]

    for i, article in enumerate(articles, start=1):
        title       = article.get("title") or "No title"
        source      = (article.get("source") or {}).get("name", "Unknown")
        published   = (article.get("publishedAt") or "")[:10]
        description = article.get("description") or "No description available."
        url         = article.get("url") or ""

        # Truncate very long descriptions
        if len(description) > 400:
            description = description[:397] + "..."

        lines += [
            f"[{i}] {title}",
            f"     Source    : {source}",
            f"     Published : {published}",
            f"     Summary   : {description}",
            f"     URL       : {url}",
            "",
        ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LangChain Tool
# ---------------------------------------------------------------------------

class NewsQueryInput(BaseModel):
    company: str = Field(
        ...,
        description=(
            "Company name or ticker to search news for. "
            "Use the full company name for best results, e.g. 'Tesla' or 'Netflix'. "
            "Ticker symbols like 'TSLA' also work."
        )
    )
    max_articles: int = Field(
        default=5,
        description="Maximum number of news articles to return (1–10)."
    )


class NewsQueryTool(BaseTool):
    """
    LangChain tool — fetches top news headlines for a company via NewsAPI.
    Returns structured article summaries with title, source, date, description, and URL.
    """
    name: str = "get_company_news"
    description: str = (
        "Fetches the latest news headlines and article summaries for a given company or stock ticker. "
        "Returns top articles with title, source, publication date, description, and URL. "
        "Use this to get recent market sentiment, announcements, or events affecting a stock."
    )
    args_schema: type[BaseModel] = NewsQueryInput

    def _run(self, company: str, max_articles: int = 5) -> str:
        if not company.strip():
            return "[NewsQueryTool] Error: company name cannot be empty."
        try:
            client   = NewsAPIClient()
            articles = client.get_top_headlines(
                query=company.strip(),
                page_size=min(max(max_articles, 1), 10),
            )
            return format_news_summary(articles, company)
        except ValueError as e:
            return f"[NewsQueryTool] Configuration error: {e}"
        except requests.HTTPError as e:
            return f"[NewsQueryTool] API error: {e}"
        except Exception as e:
            logger.exception("NewsQueryTool error for '%s'", company)
            return f"[NewsQueryTool] Unexpected error: {e}"

    async def _arun(self, company: str, max_articles: int = 5) -> str:
        return self._run(company, max_articles)


# ---------------------------------------------------------------------------
# Stand-alone News Agent (LangGraph)
# ---------------------------------------------------------------------------

NEWS_AGENT_SYSTEM_PROMPT = (
    "You are a financial news analyst for a wealth management firm.\n\n"
    "When asked about news for a company:\n"
    "1. Use get_company_news to fetch the latest headlines.\n"
    "2. Summarize the key themes and sentiment (positive / negative / neutral).\n"
    "3. Highlight any material events: earnings surprises, product launches, "
    "regulatory actions, executive changes, lawsuits, or macro events.\n"
    "4. Note which articles are most impactful and why.\n"
    "5. Do NOT issue a buy/sell/hold recommendation — that is the orchestrator's job."
)


def build_news_agent(
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> Any:
    """Returns a LangGraph CompiledGraph wrapping NewsQueryTool."""
    llm   = ChatOpenAI(model=model_name, temperature=temperature)
    tools = [NewsQueryTool()]
    return create_react_agent(model=llm, tools=tools, prompt=NEWS_AGENT_SYSTEM_PROMPT)


class NewsAgent:
    """
    Convenience wrapper — same invoke({"input": "..."}) interface
    as StockAgent and SECAgent so the orchestrator call is uniform.
    """
    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.0):
        self._graph = build_news_agent(model_name=model_name, temperature=temperature)

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        query    = inputs.get("input", "")
        messages = inputs.get("messages", [HumanMessage(content=query)])
        result   = self._graph.invoke({"messages": messages})
        return {"output": result["messages"][-1].content, "messages": result["messages"]}


# ---------------------------------------------------------------------------
# Quick test  →  python agents/news_agent.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    company = "Tesla"
    print(f"\n[1] Fetching raw news for '{company}'...")
    client   = NewsAPIClient()
    articles = client.get_top_headlines(company)
    print(format_news_summary(articles, company))

    if os.getenv("OPENAI_API_KEY"):
        print(f"\n[2] Testing NewsAgent (LangGraph)...")
        agent  = NewsAgent()
        result = agent.invoke({"input": f"What is the latest news on {company}?"})
        print("\n=== Agent Response ===")
        print(result["output"])