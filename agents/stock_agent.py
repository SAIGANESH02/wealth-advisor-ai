"""
stock_agent.py
--------------
Fetches real-time and historical stock data using yfinance (free, no API key needed).
Exposes a LangChain Tool so the orchestrator (main_agent) can call it on demand.

yfinance docs: https://ranaroussi.github.io/yfinance/reference/

Key yfinance APIs used:
  - Ticker.fast_info               → lightweight real-time price snapshot
  - Ticker.info                    → full fundamentals (P/E, market cap, sector, etc.)
  - Ticker.history()               → OHLCV price history
  - Ticker.get_history_metadata()  → exchange / timezone / trading period metadata
  - Ticker.recommendations_summary → analyst buy/sell/hold consensus counts
  - Ticker.analyst_price_targets   → 12-month low / mean / high / median targets
  - Ticker.upgrades_downgrades     → recent firm rating actions
  - Ticker.earnings_dates          → upcoming earnings calendar

LangChain compatibility:
  - LangChain >= 1.x removed AgentExecutor and create_openai_tools_agent.
  - This file uses LangGraph's create_react_agent (the modern replacement).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

import yfinance as yf
import pandas as pd
from dotenv import load_dotenv

# LangChain / LangGraph — compatible with langchain >= 1.0
from langchain.tools import BaseTool, tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent          # replaces AgentExecutor
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")


# ---------------------------------------------------------------------------
# Core yfinance data-fetching logic
# ---------------------------------------------------------------------------

class YFinanceStockClient:
    """
    Wraps yfinance.Ticker and aggregates all data points relevant to
    wealth-management advisors into a single clean Python dict.
    """

    def __init__(self, ticker: str) -> None:
        self.ticker_symbol = ticker.upper().strip()
        self._ticker = yf.Ticker(self.ticker_symbol)

    def get_full_snapshot(self) -> Dict[str, Any]:
        return {
            "ticker":        self.ticker_symbol,
            "fast_info":     self._get_fast_info(),
            "fundamentals":  self._get_fundamentals(),
            "history_meta":  self._get_history_metadata(),
            "price_history": self._get_price_history(days=30),
            "analyst":       self._get_analyst_data(),
            "earnings":      self._get_earnings_info(),
        }

    def _get_fast_info(self) -> Dict[str, Any]:
        """Ticker.fast_info — lightweight real-time snapshot."""
        try:
            fi = self._ticker.fast_info
            return {
                "last_price":     _safe(fi, "lastPrice"),
                "open":           _safe(fi, "open"),
                "day_high":       _safe(fi, "dayHigh"),
                "day_low":        _safe(fi, "dayLow"),
                "previous_close": _safe(fi, "previousClose"),
                "volume":         _safe(fi, "volume"),
                "market_cap":     _safe(fi, "marketCap"),
                "52_week_high":   _safe(fi, "fiftyTwoWeekHigh"),
                "52_week_low":    _safe(fi, "fiftyTwoWeekLow"),
                "currency":       _safe(fi, "currency"),
                "exchange":       _safe(fi, "exchange"),
                "timezone":       _safe(fi, "timezone"),
                "shares":         _safe(fi, "shares"),
            }
        except Exception as e:
            logger.warning("fast_info failed for %s: %s", self.ticker_symbol, e)
            return {}

    def _get_fundamentals(self) -> Dict[str, Any]:
        """Ticker.info — full company profile and valuation metrics."""
        try:
            info = self._ticker.info
            return {
                "company_name":              info.get("longName"),
                "sector":                    info.get("sector"),
                "industry":                  info.get("industry"),
                "country":                   info.get("country"),
                "website":                   info.get("website"),
                "employees":                 info.get("fullTimeEmployees"),
                "business_summary":          (info.get("longBusinessSummary") or "")[:500],
                "pe_trailing":               info.get("trailingPE"),
                "pe_forward":                info.get("forwardPE"),
                "peg_ratio":                 info.get("pegRatio"),
                "price_to_book":             info.get("priceToBook"),
                "price_to_sales":            info.get("priceToSalesTrailing12Months"),
                "ev_to_ebitda":              info.get("enterpriseToEbitda"),
                "ev_to_revenue":             info.get("enterpriseToRevenue"),
                "profit_margins":            info.get("profitMargins"),
                "operating_margins":         info.get("operatingMargins"),
                "return_on_equity":          info.get("returnOnEquity"),
                "return_on_assets":          info.get("returnOnAssets"),
                "revenue_growth":            info.get("revenueGrowth"),
                "earnings_growth":           info.get("earningsGrowth"),
                "earnings_quarterly_growth": info.get("earningsQuarterlyGrowth"),
                "total_cash":                info.get("totalCash"),
                "total_debt":                info.get("totalDebt"),
                "debt_to_equity":            info.get("debtToEquity"),
                "current_ratio":             info.get("currentRatio"),
                "free_cashflow":             info.get("freeCashflow"),
                "beta":                      info.get("beta"),
                "dividend_yield":            info.get("dividendYield"),
                "payout_ratio":              info.get("payoutRatio"),
                "short_ratio":               info.get("shortRatio"),
                "short_percent_float":       info.get("shortPercentOfFloat"),
            }
        except Exception as e:
            logger.warning("info fetch failed for %s: %s", self.ticker_symbol, e)
            return {}

    def _get_history_metadata(self) -> Dict[str, Any]:
        """Ticker.get_history_metadata() — exchange and trading session metadata."""
        try:
            meta = self._ticker.get_history_metadata()
            return {
                "currency":             meta.get("currency"),
                "exchange_name":        meta.get("exchangeName"),
                "instrument_type":      meta.get("instrumentType"),
                "first_trade_date":     meta.get("firstTradeDate"),
                "regular_market_time":  meta.get("regularMarketTime"),
                "timezone":             meta.get("exchangeTimezoneName"),
                "data_granularity":     meta.get("dataGranularity"),
                "valid_ranges":         meta.get("validRanges", []),
                "regular_market_price": meta.get("regularMarketPrice"),
                "chart_previous_close": meta.get("chartPreviousClose"),
            }
        except Exception as e:
            logger.warning("get_history_metadata failed for %s: %s", self.ticker_symbol, e)
            return {}

    def _get_price_history(self, days: int = 30) -> Dict[str, Any]:
        """Ticker.history() — OHLCV data summarised into key stats."""
        try:
            period_map = {7: "5d", 30: "1mo", 90: "3mo", 180: "6mo", 365: "1y"}
            period = period_map.get(days, "1mo")
            hist: pd.DataFrame = self._ticker.history(period=period, auto_adjust=True)
            if hist.empty:
                return {"error": "No price history available"}
            close = hist["Close"]
            return {
                "period":                period,
                "start_date":            str(hist.index[0].date()),
                "end_date":              str(hist.index[-1].date()),
                "start_price":           round(float(close.iloc[0]), 4),
                "end_price":             round(float(close.iloc[-1]), 4),
                "period_return_pct":     round((float(close.iloc[-1]) / float(close.iloc[0]) - 1) * 100, 2),
                "period_high":           round(float(hist["High"].max()), 4),
                "period_low":            round(float(hist["Low"].min()), 4),
                "avg_daily_volume":      int(hist["Volume"].mean()),
                "annualised_volatility": round(float(close.pct_change().std() * (252 ** 0.5) * 100), 2),
            }
        except Exception as e:
            logger.warning("history fetch failed for %s: %s", self.ticker_symbol, e)
            return {"error": str(e)}

    def _get_analyst_data(self) -> Dict[str, Any]:
        """Analyst consensus, price targets, and recent rating changes."""
        result: Dict[str, Any] = {}
        try:
            rec = self._ticker.recommendations_summary
            if rec is not None and not rec.empty:
                latest = rec.iloc[0].to_dict()
                result["consensus"] = {
                    "period":      latest.get("period"),
                    "strong_buy":  int(latest.get("strongBuy", 0)),
                    "buy":         int(latest.get("buy", 0)),
                    "hold":        int(latest.get("hold", 0)),
                    "sell":        int(latest.get("sell", 0)),
                    "strong_sell": int(latest.get("strongSell", 0)),
                }
        except Exception as e:
            logger.warning("recommendations_summary failed for %s: %s", self.ticker_symbol, e)

        try:
            pt = self._ticker.analyst_price_targets
            if pt is not None:
                result["price_targets"] = {
                    "current": _safe(pt, "current"),
                    "low":     _safe(pt, "low"),
                    "high":    _safe(pt, "high"),
                    "mean":    _safe(pt, "mean"),
                    "median":  _safe(pt, "median"),
                }
        except Exception as e:
            logger.warning("analyst_price_targets failed for %s: %s", self.ticker_symbol, e)

        try:
            ud = self._ticker.upgrades_downgrades
            if ud is not None and not ud.empty:
                recent = ud.head(5).reset_index()
                result["recent_ratings"] = recent[
                    ["GradeDate", "Firm", "ToGrade", "FromGrade", "Action"]
                ].to_dict(orient="records")
        except Exception as e:
            logger.warning("upgrades_downgrades failed for %s: %s", self.ticker_symbol, e)

        return result

    def _get_earnings_info(self) -> Dict[str, Any]:
        """Ticker.earnings_dates — next earnings date and EPS estimate."""
        try:
            ed = self._ticker.earnings_dates
            if ed is None or ed.empty:
                return {}
            upcoming = ed[ed.index > pd.Timestamp.now(tz="UTC")].head(1)
            if not upcoming.empty:
                return {
                    "next_earnings_date": str(upcoming.index[0].date()),
                    "eps_estimate":       upcoming.iloc[0].get("EPS Estimate"),
                }
            return {}
        except Exception as e:
            logger.warning("earnings_dates failed for %s: %s", self.ticker_symbol, e)
            return {}


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _safe(obj: Any, attr: str) -> Any:
    try:
        return getattr(obj, attr) if hasattr(obj, attr) else obj[attr]
    except Exception:
        return None


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        return f"{round(float(val) * 100, 2)}%"
    except Exception:
        return str(val)


def _fmt_large(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        v = float(val)
        if abs(v) >= 1e12: return f"${v/1e12:.2f}T"
        if abs(v) >= 1e9:  return f"${v/1e9:.2f}B"
        if abs(v) >= 1e6:  return f"${v/1e6:.2f}M"
        return f"${v:,.0f}"
    except Exception:
        return str(val)


# ---------------------------------------------------------------------------
# Human-readable formatter
# ---------------------------------------------------------------------------

def format_stock_summary(snapshot: Dict[str, Any]) -> str:
    ticker  = snapshot.get("ticker", "N/A")
    fi      = snapshot.get("fast_info", {})
    fun     = snapshot.get("fundamentals", {})
    hist    = snapshot.get("price_history", {})
    meta    = snapshot.get("history_meta", {})
    analyst = snapshot.get("analyst", {})
    earn    = snapshot.get("earnings", {})

    last, prev = fi.get("last_price"), fi.get("previous_close")
    if last and prev and prev != 0:
        chg_str = f"{round(last - prev, 4):+.4f} ({round((last/prev - 1)*100, 2):+.2f}%)"
    else:
        chg_str = "N/A"

    cons  = analyst.get("consensus", {})
    total = sum(cons.get(k, 0) for k in ("strong_buy","buy","hold","sell","strong_sell"))
    consensus_str = (
        f"StrongBuy={cons.get('strong_buy',0)}, Buy={cons.get('buy',0)}, "
        f"Hold={cons.get('hold',0)}, Sell={cons.get('sell',0)}, "
        f"StrongSell={cons.get('strong_sell',0)}  [n={total}]"
    ) if cons else "N/A"

    pt = analyst.get("price_targets", {})
    target_str = (
        f"Mean={pt.get('mean')}, Low={pt.get('low')}, "
        f"High={pt.get('high')}, Median={pt.get('median')}"
    ) if pt else "N/A"

    ratings     = analyst.get("recent_ratings", [])
    ratings_str = "\n".join(
        f"  {r.get('GradeDate','')}: {r.get('Firm','')}: "
        f"{r.get('FromGrade','?')} → {r.get('ToGrade','?')} ({r.get('Action','')})"
        for r in ratings
    ) or "  N/A"

    vol_str     = f"{fi.get('volume'):,}"     if isinstance(fi.get("volume"), (int,float))       else "N/A"
    avg_vol_str = f"{hist.get('avg_daily_volume'):,}" if isinstance(hist.get("avg_daily_volume"), int) else "N/A"

    sep = "=" * 56
    return "\n".join([
        sep,
        f"  {fun.get('company_name', ticker)} ({ticker})",
        f"  {meta.get('exchange_name','')}  |  {fun.get('sector','N/A')}  |  {fun.get('industry','N/A')}",
        sep,
        "",
        "── PRICE ──────────────────────────────────────────────",
        f"  Current Price        : {last}  {fi.get('currency','USD')}",
        f"  Day Change           : {chg_str}",
        f"  Day High / Low       : {fi.get('day_high')} / {fi.get('day_low')}",
        f"  52-Week High / Low   : {fi.get('52_week_high')} / {fi.get('52_week_low')}",
        f"  Volume               : {vol_str}",
        f"  Market Cap           : {_fmt_large(fi.get('market_cap'))}",
        "",
        f"── {hist.get('period','1mo').upper()} PRICE HISTORY ────────────────────────────────",
        f"  {hist.get('start_date')} → {hist.get('end_date')}",
        f"  Period Return        : {hist.get('period_return_pct')}%",
        f"  Period High / Low    : {hist.get('period_high')} / {hist.get('period_low')}",
        f"  Annualised Volatility: {hist.get('annualised_volatility')}%",
        f"  Avg Daily Volume     : {avg_vol_str}",
        "",
        "── VALUATION ───────────────────────────────────────────",
        f"  P/E Trailing / Fwd   : {fun.get('pe_trailing')} / {fun.get('pe_forward')}",
        f"  PEG Ratio            : {fun.get('peg_ratio')}",
        f"  Price / Book         : {fun.get('price_to_book')}",
        f"  Price / Sales (TTM)  : {fun.get('price_to_sales')}",
        f"  EV / EBITDA          : {fun.get('ev_to_ebitda')}",
        f"  EV / Revenue         : {fun.get('ev_to_revenue')}",
        "",
        "── PROFITABILITY & GROWTH ──────────────────────────────",
        f"  Profit Margin        : {_fmt_pct(fun.get('profit_margins'))}",
        f"  Operating Margin     : {_fmt_pct(fun.get('operating_margins'))}",
        f"  ROE / ROA            : {_fmt_pct(fun.get('return_on_equity'))} / {_fmt_pct(fun.get('return_on_assets'))}",
        f"  Revenue Growth       : {_fmt_pct(fun.get('revenue_growth'))}",
        f"  Earnings Growth      : {_fmt_pct(fun.get('earnings_growth'))}",
        "",
        "── FINANCIAL HEALTH ────────────────────────────────────",
        f"  Total Cash           : {_fmt_large(fun.get('total_cash'))}",
        f"  Total Debt           : {_fmt_large(fun.get('total_debt'))}",
        f"  Debt / Equity        : {fun.get('debt_to_equity')}",
        f"  Current Ratio        : {fun.get('current_ratio')}",
        f"  Free Cash Flow       : {_fmt_large(fun.get('free_cashflow'))}",
        f"  Beta                 : {fun.get('beta')}",
        f"  Short % of Float     : {_fmt_pct(fun.get('short_percent_float'))}",
        f"  Dividend Yield       : {_fmt_pct(fun.get('dividend_yield'))}",
        "",
        "── ANALYST RATINGS ─────────────────────────────────────",
        f"  Consensus            : {consensus_str}",
        f"  12M Price Targets    : {target_str}",
        "  Recent Rating Actions:",
        ratings_str,
        "",
        "── EARNINGS ────────────────────────────────────────────",
        f"  Next Earnings Date   : {earn.get('next_earnings_date', 'N/A')}",
        f"  EPS Estimate         : {earn.get('eps_estimate', 'N/A')}",
        "",
        "── BUSINESS SUMMARY ────────────────────────────────────",
        f"  {fun.get('business_summary', 'N/A')}",
        sep,
    ])


# ---------------------------------------------------------------------------
# LangChain Tool  (works with all langchain versions)
# ---------------------------------------------------------------------------

class StockQuoteInput(BaseModel):
    ticker: str = Field(
        ...,
        description="Stock ticker symbol, e.g. 'TSLA', 'AAPL', 'NFLX'."
    )


class StockQuoteTool(BaseTool):
    """
    LangChain BaseTool — wraps YFinanceStockClient.
    Compatible with langchain >= 0.2 and >= 1.x (LangGraph).
    No external API key required.
    """
    name: str = "get_stock_quote"
    description: str = (
        "Retrieves real-time stock data for a given ticker symbol using yfinance. "
        "Returns: current price, day change, 52-week range, market cap, P/E ratios, "
        "analyst buy/sell/hold consensus, 12-month price targets, recent rating changes, "
        "30-day return & volatility, financial health metrics, and a business summary. "
        "Input: ticker symbol string, e.g. 'TSLA'."
    )
    args_schema: type[BaseModel] = StockQuoteInput

    def _run(self, ticker: str) -> str:
        ticker = ticker.strip().upper()
        if not ticker:
            return "[StockQuoteTool] Error: ticker symbol cannot be empty."
        try:
            client   = YFinanceStockClient(ticker)
            snapshot = client.get_full_snapshot()
            if not snapshot.get("fast_info", {}).get("last_price"):
                return (
                    f"[StockQuoteTool] No data found for '{ticker}'. "
                    "Please verify the ticker symbol is correct (e.g. 'TSLA', 'AAPL')."
                )
            return format_stock_summary(snapshot)
        except Exception as e:
            logger.exception("Error in StockQuoteTool for %s", ticker)
            return f"[StockQuoteTool] Error fetching '{ticker}': {e}"

    async def _arun(self, ticker: str) -> str:
        return self._run(ticker)


# @tool decorator version — simpler alternative
@tool
def get_stock_quote_simple(ticker: str) -> str:
    """
    Fetches a comprehensive stock snapshot using yfinance (no API key needed).
    Returns price, fundamentals, analyst consensus, and 30-day history stats.
    """
    try:
        client   = YFinanceStockClient(ticker.strip().upper())
        snapshot = client.get_full_snapshot()
        return format_stock_summary(snapshot)
    except Exception as e:
        return f"Error fetching stock data for '{ticker}': {e}"


# ---------------------------------------------------------------------------
# Stock Agent builder  —  LangGraph create_react_agent (langchain >= 1.x)
#
# WHY THE CHANGE:
#   langchain < 1.0  → AgentExecutor + create_openai_tools_agent
#   langchain >= 1.0 → both removed; use langgraph.prebuilt.create_react_agent
#
# create_react_agent returns a CompiledGraph (not AgentExecutor).
# Call it with:  agent.invoke({"messages": [HumanMessage(content="...")]})
# ---------------------------------------------------------------------------

STOCK_AGENT_SYSTEM_PROMPT = (
    "You are a professional financial research assistant for a wealth management firm.\n\n"
    "When asked about a stock:\n"
    "1. Use the get_stock_quote tool to retrieve the latest data.\n"
    "2. Interpret key signals: price momentum, valuation vs sector norms, "
    "analyst consensus, short interest, financial health.\n"
    "3. Surface notable red flags or positive catalysts visible in the data.\n"
    "4. Summarize clearly and precisely for a wealth management advisor.\n"
    "5. Do NOT issue a final buy/sell/hold decision — that is the orchestrator's "
    "job after combining your output with SEC filings and news."
)


def build_stock_agent(
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> Any:
    """
    Returns a LangGraph CompiledGraph that wraps StockQuoteTool.
    Compatible with langchain >= 1.x  (LangGraph replaces AgentExecutor).

    Usage:
        agent  = build_stock_agent()
        result = agent.invoke({"messages": [HumanMessage(content="Analyse TSLA")]})
        print(result["messages"][-1].content)
    """
    llm   = ChatOpenAI(model=model_name, temperature=temperature)
    tools = [StockQuoteTool()]

    # create_react_agent accepts an optional system prompt string directly
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=STOCK_AGENT_SYSTEM_PROMPT,   # system prompt injected automatically
    )
    return agent


# ---------------------------------------------------------------------------
# Convenience wrapper — keeps the same .invoke({"input": "..."}) interface
# so the orchestrator doesn't need to change its call signature.
# ---------------------------------------------------------------------------

class StockAgent:
    """
    Thin wrapper around the LangGraph agent that provides a simple
    dict-in / dict-out interface identical to the old AgentExecutor.

        agent = StockAgent()
        result = agent.invoke({"input": "Analyse TSLA"})
        print(result["output"])
    """

    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.0):
        self._graph = build_stock_agent(model_name=model_name, temperature=temperature)

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        query    = inputs.get("input", "")
        messages = inputs.get("messages", [HumanMessage(content=query)])
        result   = self._graph.invoke({"messages": messages})
        output   = result["messages"][-1].content
        return {"output": output, "messages": result["messages"]}


# ---------------------------------------------------------------------------
# Quick manual test  →  python agents/stock_agent.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # ── Test 1: raw yfinance data (no LLM / API key needed) ──────────────
    print("\n[1] Testing YFinanceStockClient directly...")
    client   = YFinanceStockClient("TSLA")
    snapshot = client.get_full_snapshot()
    print(format_stock_summary(snapshot))

    # ── Test 2: LangGraph agent (needs OPENAI_API_KEY) ────────────────────
    if os.getenv("OPENAI_API_KEY"):
        print("\n[2] Testing StockAgent (LangGraph)...")
        agent  = StockAgent()
        result = agent.invoke({"input": "Analyse TSLA stock for me."})
        print("\n=== Agent Response ===")
        print(result["output"])
    else:
        print("\n[2] Skipping agent test — set OPENAI_API_KEY to enable.")