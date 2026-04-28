# Wealth Advisor AI

An AI-powered multi-agent system that automates stock research by aggregating real-time market data, SEC filings, and news to deliver structured buy/sell/hold recommendations with citations.

## Problem

Financial advisors and investors spend hours manually gathering data from multiple sources — stock quotes, SEC filings, news articles — before making investment decisions. This project automates that research pipeline using specialized AI agents that each handle a domain, then synthesizes their findings into an actionable recommendation.

## Architecture

```
User Query ("Should I buy TSLA?")
         │
         ▼
┌─────────────────────────────┐
│   Orchestrator Agent        │
│   (LangGraph + GPT-4o)     │
│   Routes queries, synthe-  │
│   sizes recommendations    │
└──────┬──────┬──────┬───────┘
       │      │      │
       ▼      ▼      ▼
┌──────────┐ ┌──────────┐ ┌──────────┐
│  Stock   │ │   SEC    │ │   News   │
│  Agent   │ │  Agent   │ │  Agent   │
│          │ │          │ │          │
│ yfinance │ │ sec-api  │ │ newsapi  │
│ (free)   │ │ + FAISS  │ │          │
└──────────┘ └──────────┘ └──────────┘
```

The **Orchestrator** analyzes the user's query and routes it to the appropriate specialist agents. For full investment recommendations, it calls all three agents in parallel and synthesizes their outputs into a structured response.

## Features

- **Multi-agent orchestration** — LangChain + LangGraph coordinate three specialist agents with intelligent query routing
- **Real-time stock data** — Price, P/E ratios, analyst consensus, 52-week range, volatility, and financial health metrics via yfinance (no API key needed)
- **SEC filing analysis** — Downloads 10-K, 10-Q, and 8-K filings, chunks them, and builds a FAISS vector index for semantic search with citations
- **News aggregation** — Latest headlines and sentiment from newsapi.org
- **Structured recommendations** — Bull case, bear case, verdict (BUY/SELL/HOLD with confidence level), citations, and disclaimer
- **Conversational memory** — Per-user conversation history persisted in SQLite so the advisor remembers context across messages
- **Web chat UI** — Chainlit-based interface with streaming responses

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Framework | LangChain, LangGraph |
| LLM | OpenAI GPT-4o |
| Stock Data | yfinance |
| SEC Filings | sec-api.io + FAISS + OpenAI Embeddings |
| News | newsapi.org |
| Chat UI | Chainlit |
| Memory | SQLite + LangGraph Checkpointing |
| PDF Parsing | pdfplumber |

## Project Structure

```
wealth-advisor-ai/
├── agents/
│   ├── stock_agent.py        # Real-time quotes, fundamentals, analyst ratings
│   ├── sec_agent.py          # SEC filing search, FAISS indexing, citations
│   └── news_agent.py         # News headlines and sentiment
├── orchestrator/
│   └── main_agent.py         # Multi-agent router and recommendation engine
├── ui/
│   └── app.py                # Chainlit web interface
├── utils/
│   ├── pdf_parser.py         # PDF text extraction
│   └── summarizer.py         # Text summarization utilities
├── tests/                    # Test suite
├── requirements.txt
├── setup_env.sh              # Automated environment setup
└── .env.example              # API key template
```

## Setup

### Prerequisites

- Python 3.10+
- API keys for: [OpenAI](https://platform.openai.com/), [SEC API](https://sec-api.io/), [News API](https://newsapi.org/)

### Installation

```bash
# Clone the repository
git clone https://github.com/SAIGANESH02/wealth-advisor-ai.git
cd wealth-advisor-ai

# Run the setup script (creates venv, installs dependencies, verifies imports)
chmod +x setup_env.sh
./setup_env.sh

# Configure your API keys
cp .env.example .env
# Edit .env and add your keys
```

### Running the App

```bash
source .venv/bin/activate
chainlit run ui/app.py
```

The chat interface will open at `http://localhost:8000`.

## Usage Examples

| Query | What Happens |
|-------|-------------|
| "Should I buy TSLA?" | All three agents run — stock metrics, SEC filings, and news are synthesized into a structured BUY/SELL/HOLD recommendation |
| "What's Apple's P/E ratio?" | Stock agent returns real-time fundamentals |
| "What does Netflix's 10-K say about revenue?" | SEC agent downloads and searches the annual report with cited excerpts |
| "Latest news on Amazon" | News agent returns recent headlines with sources |

### Sample Output Structure

```
📈 BULL CASE — Strong analyst consensus, revenue growth in latest 10-K
📉 BEAR CASE — High P/E relative to sector, regulatory risks in recent 8-K
📊 VERDICT  — HOLD (Medium Confidence)
📎 CITATIONS — 10-K filed 2024-02-01: "Revenue increased 15% YoY..."
⚠️ DISCLAIMER — This is AI-generated analysis, NOT financial advice.
```

## License

This project is for educational and demonstration purposes.
