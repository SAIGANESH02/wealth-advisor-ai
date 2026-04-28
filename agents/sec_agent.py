"""
sec_agent.py
------------
Fetches SEC filings (10-K annual, 10-Q quarterly, 8-K current) for a given
ticker using the sec-api.io REST API, downloads the PDF/text content, parses
it, stores chunks in a FAISS vector store, and answers questions with
semantic search + citation (chunk source, page, URL).

Flow:
  1. QueryApi  → find the N most-recent filings of each type for a ticker
  2. RenderApi → get a PDF/HTML render URL for each filing
  3. Download  → fetch the raw bytes / text
  4. Parse     → extract text with pdfplumber (PDF) or BeautifulSoup (HTML)
  5. Chunk     → split into overlapping chunks with metadata
  6. Embed     → OpenAI embeddings → FAISS index (persisted per ticker)
  7. Query     → semantic search → return top-k chunks with citations

LangChain compatibility: langchain >= 1.x  (LangGraph, no AgentExecutor)
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# LangChain / LangGraph
from langchain.tools import BaseTool
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.prebuilt import create_react_agent

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEC_API_KEY      = os.getenv("SEC_API_KEY", "")
FAISS_STORE_DIR  = Path(os.getenv("FAISS_STORE_DIR", "./faiss_store/sec"))
CHUNK_SIZE       = 1000        # characters per chunk
CHUNK_OVERLAP    = 150         # overlap between chunks
TOP_K_RESULTS    = 5           # chunks returned per query
FILING_TYPES     = {
    "annual":      "10-K",
    "quarterly":   "10-Q",
    "current":     "8-K",
}
MAX_FILINGS_PER_TYPE = 2       # how many recent filings to ingest per type

SEC_QUERY_URL    = "https://api.sec-api.io"
SEC_RENDER_URL   = "https://api.sec-api.io/filing-reader"


# ---------------------------------------------------------------------------
# 1. SEC API helpers — Query + Render
# ---------------------------------------------------------------------------

class SECApiClient:
    """Thin wrapper around sec-api.io REST endpoints."""

    def __init__(self, api_key: str = SEC_API_KEY) -> None:
        if not api_key:
            raise ValueError(
                "SEC_API_KEY is not set. "
                "Get a free key at https://sec-api.io and add it to .env"
            )
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({"Authorization": self.api_key})

    # ------------------------------------------------------------------
    # Query API — find filings by ticker + form type
    # ------------------------------------------------------------------

    def search_filings(
        self,
        ticker: str,
        form_type: str,
        limit: int = MAX_FILINGS_PER_TYPE,
    ) -> List[Dict[str, Any]]:
        """
        Uses the EFTS full-text search API to find the most-recent filings
        for a given ticker and SEC form type (10-K, 10-Q, 8-K).

        Returns a list of filing metadata dicts including:
          - id, accessionNo, filedAt, formType, ticker, companyName
          - linkToFilingDetails, linkToHtmlAnnualReport, documentFormatFiles
        """
        payload = {
            "query": {
                "query_string": {
                    "query": f"ticker:{ticker.upper()} AND formType:\"{form_type}\""
                }
            },
            "from": "0",
            "size": str(limit),
            "sort": [{"filedAt": {"order": "desc"}}],
        }
        resp = self.session.post(
            f"{SEC_QUERY_URL}?token={self.api_key}",
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        filings = data.get("filings", data.get("hits", {}).get("hits", []))
        # Normalise both response shapes
        results = []
        for f in filings:
            src = f.get("_source", f)   # EFTS wraps in _source
            results.append(src)
        logger.info("Found %d %s filings for %s", len(results), form_type, ticker)
        return results

    # ------------------------------------------------------------------
    # Render API — get a readable PDF/text URL for a filing
    # ------------------------------------------------------------------

    def get_filing_document_url(self, filing: Dict[str, Any]) -> Optional[str]:
        """
        Extracts the best readable document URL from a filing record.
        Priority: linkToHtmlAnnualReport → first .htm document → filing index.
        """
        # Direct HTML link (10-K, 10-Q often have this)
        if filing.get("linkToHtmlAnnualReport"):
            return filing["linkToHtmlAnnualReport"]

        # Walk documentFormatFiles looking for the primary document
        for doc in filing.get("documentFormatFiles", []):
            doc_type = (doc.get("type") or "").upper()
            doc_url  = doc.get("documentUrl") or doc.get("url", "")
            if doc_type in ("10-K", "10-Q", "8-K", "10-K/A", "10-Q/A"):
                return doc_url
            if doc_url.endswith(".htm") or doc_url.endswith(".html"):
                return doc_url

        # Fall back to the filing details page
        return filing.get("linkToFilingDetails")

    def download_document(self, url: str) -> Tuple[bytes, str]:
        """
        Downloads a document from SEC EDGAR.
        Returns (raw_bytes, content_type).
        """
        # Append API token for sec-api.io rendered URLs
        sep = "&" if "?" in url else "?"
        fetch_url = f"{url}{sep}token={self.api_key}" if "sec-api.io" in url else url

        resp = requests.get(fetch_url, timeout=60, headers={
            "User-Agent": "WealthAdvisorBot contact@example.com"
        })
        resp.raise_for_status()
        return resp.content, resp.headers.get("Content-Type", "")


# ---------------------------------------------------------------------------
# 2. Document parsing
# ---------------------------------------------------------------------------

class DocumentParser:
    """Extracts plain text from PDF bytes or HTML/text bytes."""

    @staticmethod
    def parse(raw_bytes: bytes, content_type: str, url: str) -> str:
        """Auto-detect format and extract text."""
        ct = content_type.lower()
        if "pdf" in ct or url.lower().endswith(".pdf"):
            return DocumentParser._parse_pdf(raw_bytes)
        else:
            return DocumentParser._parse_html(raw_bytes)

    @staticmethod
    def _parse_pdf(raw_bytes: bytes) -> str:
        text_parts = []
        try:
            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    text_parts.append(page_text)
        except Exception as e:
            logger.warning("PDF parse error: %s", e)
        return "\n".join(text_parts)

    @staticmethod
    def _parse_html(raw_bytes: bytes) -> str:
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(raw_bytes, "html.parser")
            # Remove script / style tags
            for tag in soup(["script", "style", "header", "footer", "nav"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
            # Collapse excessive whitespace
            text = re.sub(r"\n{3,}", "\n\n", text)
            text = re.sub(r"[ \t]{2,}", " ", text)
            return text.strip()
        except Exception as e:
            logger.warning("HTML parse error: %s", e)
            return raw_bytes.decode("utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# 3. Chunker — splits text and attaches rich metadata for citations
# ---------------------------------------------------------------------------

def chunk_document(
    text: str,
    metadata: Dict[str, Any],
) -> List[Document]:
    """
    Splits text into overlapping chunks.
    Each Document carries citation metadata:
      ticker, form_type, filed_at, accession_no, company_name, source_url, chunk_index
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    docs = []
    for i, chunk in enumerate(chunks):
        if len(chunk.strip()) < 50:   # skip near-empty chunks
            continue
        doc_meta = {**metadata, "chunk_index": i, "total_chunks": len(chunks)}
        docs.append(Document(page_content=chunk, metadata=doc_meta))
    logger.info("Chunked into %d documents (metadata: %s)", len(docs), metadata.get("form_type"))
    return docs


# ---------------------------------------------------------------------------
# 4. FAISS Vector Store manager
# ---------------------------------------------------------------------------

class SECVectorStore:
    """
    Manages a per-ticker FAISS index.
    Persists to disk so re-runs skip re-ingestion.
    """

    def __init__(self, ticker: str) -> None:
        self.ticker     = ticker.upper()
        self.store_path = FAISS_STORE_DIR / self.ticker
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self._store: Optional[FAISS] = None

    def _index_exists(self) -> bool:
        return (self.store_path / "index.faiss").exists()

    def load(self) -> bool:
        """Load existing index from disk. Returns True if successful."""
        if self._index_exists():
            self._store = FAISS.load_local(
                str(self.store_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info("Loaded existing FAISS index for %s", self.ticker)
            return True
        return False

    def build(self, documents: List[Document]) -> None:
        """Build a new FAISS index from documents and persist it."""
        if not documents:
            raise ValueError("No documents to index.")
        self.store_path.mkdir(parents=True, exist_ok=True)

        if self._store is None:
            self._store = FAISS.from_documents(documents, self.embeddings)
        else:
            self._store.add_documents(documents)

        self._store.save_local(str(self.store_path))
        logger.info("Built & saved FAISS index for %s (%d docs)", self.ticker, len(documents))

    def similarity_search(
        self, query: str, k: int = TOP_K_RESULTS
    ) -> List[Tuple[Document, float]]:
        """Returns (document, score) pairs — lower score = more similar."""
        if self._store is None:
            raise RuntimeError("Vector store not loaded. Call load() or build() first.")
        return self._store.similarity_search_with_score(query, k=k)


# ---------------------------------------------------------------------------
# 5. High-level SEC Agent logic
# ---------------------------------------------------------------------------

class SECFilingAgent:
    """
    Orchestrates filing discovery → download → parse → embed → query.
    """

    def __init__(self) -> None:
        self.client = SECApiClient()
        self.parser = DocumentParser()

    def ingest_filings(
        self,
        ticker: str,
        filing_types: Optional[List[str]] = None,
        force_refresh: bool = False,
    ) -> SECVectorStore:
        """
        Downloads, parses, and indexes filings for a ticker.
        Skips ingestion if a cached FAISS index already exists (unless force_refresh).

        filing_types: subset of ["10-K", "10-Q", "8-K"] — defaults to all three
        """
        ticker      = ticker.upper()
        store       = SECVectorStore(ticker)
        filing_types = filing_types or list(FILING_TYPES.values())

        # Use cached index if available
        if not force_refresh and store.load():
            logger.info("Using cached SEC index for %s", ticker)
            return store

        all_documents: List[Document] = []

        for form_type in filing_types:
            try:
                filings = self.client.search_filings(ticker, form_type)
            except Exception as e:
                logger.error("Failed to search %s filings for %s: %s", form_type, ticker, e)
                continue

            for filing in filings:
                url = self.client.get_filing_document_url(filing)
                if not url:
                    logger.warning("No document URL for %s filing %s", form_type, filing.get("accessionNo"))
                    continue

                try:
                    logger.info("Downloading %s %s: %s", ticker, form_type, url)
                    raw_bytes, content_type = self.client.download_document(url)
                    text = self.parser.parse(raw_bytes, content_type, url)

                    if not text.strip():
                        logger.warning("Empty text extracted from %s", url)
                        continue

                    metadata = {
                        "ticker":       ticker,
                        "form_type":    form_type,
                        "filed_at":     filing.get("filedAt", ""),
                        "accession_no": filing.get("accessionNo", ""),
                        "company_name": filing.get("companyName", ticker),
                        "source_url":   url,
                    }
                    docs = chunk_document(text, metadata)
                    all_documents.extend(docs)
                    time.sleep(0.5)   # be polite to EDGAR

                except Exception as e:
                    logger.error("Failed to process %s %s filing: %s", ticker, form_type, e)
                    continue

        if not all_documents:
            raise RuntimeError(
                f"No SEC filing content could be extracted for '{ticker}'. "
                "Check your SEC_API_KEY and that the ticker is valid."
            )

        store.build(all_documents)
        return store

    def query(
        self,
        store: SECVectorStore,
        question: str,
        k: int = TOP_K_RESULTS,
    ) -> str:
        """
        Semantic search over the indexed filings.
        Returns a formatted answer with inline citations.
        """
        results = store.similarity_search(question, k=k)
        if not results:
            return "No relevant information found in SEC filings."

        # Build context blocks with citations
        context_blocks = []
        citation_list  = []

        for rank, (doc, score) in enumerate(results, start=1):
            m         = doc.metadata
            cite_tag  = f"[{rank}]"
            context_blocks.append(
                f"{cite_tag} {doc.page_content}"
            )
            citation_list.append(
                f"{cite_tag} {m.get('form_type','')} filed {m.get('filed_at','')[:10]} "
                f"| {m.get('company_name','')} | Chunk {m.get('chunk_index','')+1}/{m.get('total_chunks','')} "
                f"| Accession: {m.get('accession_no','')} "
                f"| URL: {m.get('source_url','')}"
            )

        context_text   = "\n\n".join(context_blocks)
        citations_text = "\n".join(citation_list)

        return (
            f"=== SEC Filing Context ===\n\n"
            f"{context_text}\n\n"
            f"=== Citations ===\n"
            f"{citations_text}"
        )


# ---------------------------------------------------------------------------
# 6. LangChain Tool wrappers
# ---------------------------------------------------------------------------

class SECIngestInput(BaseModel):
    ticker: str = Field(..., description="Stock ticker, e.g. 'TSLA'")
    filing_types: Optional[List[str]] = Field(
        default=None,
        description="List of SEC form types to ingest: '10-K', '10-Q', '8-K'. Defaults to all three."
    )
    force_refresh: bool = Field(
        default=False,
        description="Set True to re-download even if a cached index exists."
    )


class SECQueryInput(BaseModel):
    ticker: str = Field(..., description="Stock ticker, e.g. 'TSLA'")
    question: str = Field(..., description="Question to answer from SEC filings.")
    filing_types: Optional[List[str]] = Field(
        default=None,
        description="Restrict search to specific form types: '10-K', '10-Q', '8-K'."
    )


class SECIngestTool(BaseTool):
    """Downloads and indexes SEC filings for a ticker into FAISS."""
    name: str = "sec_ingest_filings"
    description: str = (
        "Downloads and indexes SEC filings (10-K annual, 10-Q quarterly, 8-K current) "
        "for a given ticker into a FAISS vector store. "
        "Must be called before sec_query_filings for a new ticker. "
        "Returns a summary of what was ingested."
    )
    args_schema: type[BaseModel] = SECIngestInput

    def _run(
        self,
        ticker: str,
        filing_types: Optional[List[str]] = None,
        force_refresh: bool = False,
    ) -> str:
        try:
            agent = SECFilingAgent()
            store = agent.ingest_filings(
                ticker=ticker,
                filing_types=filing_types,
                force_refresh=force_refresh,
            )
            types_str = ", ".join(filing_types or list(FILING_TYPES.values()))
            return (
                f"✅ SEC filings ingested for {ticker.upper()}.\n"
                f"Filing types: {types_str}\n"
                f"Index stored at: {store.store_path}\n"
                "You can now query with sec_query_filings."
            )
        except Exception as e:
            logger.exception("SECIngestTool error for %s", ticker)
            return f"[SECIngestTool] Error ingesting filings for '{ticker}': {e}"

    async def _arun(self, ticker: str, filing_types=None, force_refresh=False) -> str:
        return self._run(ticker, filing_types, force_refresh)


class SECQueryTool(BaseTool):
    """Queries indexed SEC filings with semantic search and returns cited context."""
    name: str = "sec_query_filings"
    description: str = (
        "Answers questions from indexed SEC filings (10-K, 10-Q, 8-K) using semantic search. "
        "Returns relevant text excerpts with citations (form type, filing date, accession number, URL). "
        "Call sec_ingest_filings first if filings have not been indexed yet for this ticker. "
        "Good for questions about revenue, earnings, risk factors, business strategy, guidance."
    )
    args_schema: type[BaseModel] = SECQueryInput

    def _run(
        self,
        ticker: str,
        question: str,
        filing_types: Optional[List[str]] = None,
    ) -> str:
        try:
            store = SECVectorStore(ticker.upper())
            if not store.load():
                # Auto-ingest if no index found
                logger.info("No index found for %s — auto-ingesting...", ticker)
                agent = SECFilingAgent()
                store = agent.ingest_filings(ticker=ticker, filing_types=filing_types)

            agent = SECFilingAgent()
            return agent.query(store, question)

        except Exception as e:
            logger.exception("SECQueryTool error for %s", ticker)
            return f"[SECQueryTool] Error querying SEC filings for '{ticker}': {e}"

    async def _arun(self, ticker: str, question: str, filing_types=None) -> str:
        return self._run(ticker, question, filing_types)


# ---------------------------------------------------------------------------
# 7. Stand-alone SEC Agent (LangGraph)
# ---------------------------------------------------------------------------

SEC_AGENT_SYSTEM_PROMPT = (
    "You are a financial analyst specializing in SEC regulatory filings.\n\n"
    "You have access to tools that fetch and search SEC filings (10-K annual reports, "
    "10-Q quarterly reports, 8-K current reports) for any publicly traded company.\n\n"
    "Guidelines:\n"
    "1. For a new ticker, first call sec_ingest_filings to download and index the filings.\n"
    "2. Then use sec_query_filings to answer the user's specific question.\n"
    "3. Always include the citations returned by the tool in your answer.\n"
    "4. Focus on: revenue trends, earnings, profit margins, debt levels, risk factors, "
    "management guidance, and material events (8-K).\n"
    "5. Do NOT issue buy/sell/hold — that is the orchestrator's job."
)


def build_sec_agent(
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> Any:
    """Returns a LangGraph CompiledGraph wrapping the two SEC tools."""
    llm   = ChatOpenAI(model=model_name, temperature=temperature)
    tools = [SECIngestTool(), SECQueryTool()]
    return create_react_agent(model=llm, tools=tools, prompt=SEC_AGENT_SYSTEM_PROMPT)


class SECAgent:
    """
    Convenience wrapper — same invoke({"input": "..."}) interface
    as StockAgent so the orchestrator call is uniform.
    """
    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.0):
        self._graph = build_sec_agent(model_name=model_name, temperature=temperature)

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        query    = inputs.get("input", "")
        messages = inputs.get("messages", [HumanMessage(content=query)])
        result   = self._graph.invoke({"messages": messages})
        return {"output": result["messages"][-1].content, "messages": result["messages"]}


# ---------------------------------------------------------------------------
# Quick test  →  python agents/sec_agent.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ticker   = "TSLA"
    question = "What are the main risk factors mentioned in the latest annual report?"

    print(f"\n[1] Ingesting SEC filings for {ticker}...")
    agent = SECFilingAgent()
    store = agent.ingest_filings(ticker, filing_types=["10-K"])

    print(f"\n[2] Querying: {question}")
    answer = agent.query(store, question)
    print(answer)

    if os.getenv("OPENAI_API_KEY"):
        print("\n[3] Testing LangGraph SEC Agent...")
        bot    = SECAgent()
        result = bot.invoke({"input": f"What does {ticker}'s latest 10-K say about revenue and risk factors?"})
        print("\n=== Agent Response ===")
        print(result["output"])