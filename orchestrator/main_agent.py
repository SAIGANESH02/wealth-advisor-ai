"""
main_agent.py
-------------
Multi-agent orchestrator for the Wealth Advisor AI system.

Responsibilities:
  - Routes user queries to the right specialist agents (Stock, SEC, News)
  - Aggregates their outputs into a unified, actionable response
  - Provides buy / sell / hold recommendations when asked
  - Maintains per-user conversation history in SQLite via LangGraph checkpointing

Agents called:
  StockAgent  → real-time price, fundamentals, analyst ratings  (yfinance)
  SECAgent    → SEC 10-K/10-Q/8-K filings, semantic search, citations (sec-api.io + FAISS)
  NewsAgent   → latest headlines and sentiment  (newsapi.org)

LangChain/LangGraph >= 1.x compatible (no AgentExecutor).
"""

from __future__ import annotations

import logging
import os
import sqlite3
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain.tools import BaseTool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
# from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.memory import MemorySaver


# Specialist tools — orchestrator owns all of them directly
from agents.stock_agent import StockQuoteTool
from agents.sec_agent   import SECIngestTool, SECQueryTool
from agents.news_agent  import NewsQueryTool

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
SQLITE_DB_PATH = os.getenv("CONV_HISTORY_DB", "./conv_history.db")
DEFAULT_MODEL  = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
DEFAULT_TEMP   = float(os.getenv("OPENAI_TEMPERATURE", "0.0"))


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

ORCHESTRATOR_SYSTEM_PROMPT = """You are a senior wealth management advisor AI assistant.

You have access to four specialist tools:

1. get_stock_quote      — Real-time price, P/E, market cap, analyst consensus, 52-week range,
                          30-day return, volatility, and financial health metrics.

2. sec_ingest_filings   — Downloads and indexes SEC filings (10-K annual, 10-Q quarterly,
                          8-K current events) for a ticker into a searchable vector store.
                          Call this FIRST for a new ticker before querying SEC filings.

3. sec_query_filings    — Semantic search over indexed SEC filings. Returns relevant excerpts
                          WITH CITATIONS (form type, filing date, accession number, URL).
                          Use for: revenue, earnings, risk factors, debt, guidance, events.

4. get_company_news     — Latest news headlines and article summaries for a company.
                          Use for: market sentiment, recent events, announcements.

Routing rules:
- "Should I buy/sell/hold [TICKER]?"               -> use ALL FOUR tools, then synthesize
- "Stock price / metrics for [TICKER]?"            -> get_stock_quote only
- "What does [TICKER] annual/quarterly report say?" -> sec_ingest + sec_query
- "Latest news on [COMPANY]?"                      -> get_company_news only
- General stock question                            -> stock + news minimum

When making a BUY / SELL / HOLD recommendation structure your answer as:
  📈 BULL CASE   — key positives from stock data, SEC filings, and news
  📉 BEAR CASE   — key risks and negatives
  📊 VERDICT     — BUY / SELL / HOLD with confidence: Low / Medium / High
  📎 CITATIONS   — reference at least one SEC filing excerpt when available
  ⚠️  DISCLAIMER  — "This is AI-generated analysis, NOT financial advice.
                    Consult a licensed financial advisor before investing."

You remember the full conversation with this user. If they say "that stock" or 
"same company", refer back to prior messages for context.
"""


# ---------------------------------------------------------------------------
# Conversation history — SQLite (UI display layer)
# ---------------------------------------------------------------------------

class ConversationStore:
    """
    Stores human/assistant messages per user_id in SQLite.
    LangGraph's SqliteSaver handles agent state checkpointing separately.
    This table is used by the Chainlit UI to display history.
    """

    def __init__(self, db_path: str = SQLITE_DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id   TEXT NOT NULL,
                    role      TEXT NOT NULL,
                    content   TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def save(self, user_id: str, role: str, content: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO conversation_history (user_id, role, content) VALUES (?,?,?)",
                (user_id, role, content),
            )
            conn.commit()

    def get_history(self, user_id: str, limit: int = 20) -> List[Dict[str, str]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """SELECT role, content FROM conversation_history
                   WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?""",
                (user_id, limit),
            ).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    def clear(self, user_id: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM conversation_history WHERE user_id = ?", (user_id,))
            conn.commit()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class WealthAdvisorOrchestrator:
    """
    Central multi-agent orchestrator.

    Example:
        orch = WealthAdvisorOrchestrator()
        print(orch.chat(user_id="u1", message="Should I buy TSLA?"))
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMP,
    ) -> None:
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set in .env")

        self.conv_store   = ConversationStore()
        # self.checkpointer = SqliteSaver.from_conn_string(SQLITE_DB_PATH)
        self.checkpointer = MemorySaver()

        tools = [
            StockQuoteTool(),
            SECIngestTool(),
            SECQueryTool(),
            NewsQueryTool(),
        ]

        llm = ChatOpenAI(model=model_name, temperature=temperature)

        # LangGraph react agent with SQLite checkpointing for conversation memory
        self.graph = create_react_agent(
            model=llm,
            tools=tools,
            prompt=ORCHESTRATOR_SYSTEM_PROMPT,
            checkpointer=self.checkpointer,
        )

    def chat(self, user_id: str, message: str) -> str:
        """
        Process a user message and return the advisor's response.
        Conversation state is persisted automatically via thread_id.
        """
        self.conv_store.save(user_id, "human", message)

        config = {"configurable": {"thread_id": user_id}}
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config,
        )

        response = result["messages"][-1].content
        self.conv_store.save(user_id, "assistant", response)
        return response

    def get_history(self, user_id: str) -> List[Dict[str, str]]:
        return self.conv_store.get_history(user_id)

    def clear_history(self, user_id: str) -> None:
        self.conv_store.clear(user_id)


# ---------------------------------------------------------------------------
# CLI test  →  python orchestrator/main_agent.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n=== Wealth Advisor Orchestrator — CLI Test ===\n")
    orch    = WealthAdvisorOrchestrator()
    user_id = "cli_test_user"

    for q in ["Should I buy TSLA?", "What is the latest news on Netflix?"]:
        print(f"👤 {q}")
        print(f"🤖 {orch.chat(user_id, q)}")
        print("─" * 60)