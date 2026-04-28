"""
app.py  —  Chainlit chat interface for the Wealth Advisor AI
-------------------------------------------------------------
Run with:
    chainlit run ui/app.py --watch

Features:
  - Text question box (Chainlit's default input)
  - Per-session conversation memory (LangGraph + SQLite)
  - Streaming token output
  - /clear  command to reset conversation history
  - Loading indicator while agents run
  - Source citations surfaced from SEC filings
"""

from __future__ import annotations

import os
import sys
import logging

# Make project root importable when running `chainlit run ui/app.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chainlit as cl
from dotenv import load_dotenv
from orchestrator.main_agent import WealthAdvisorOrchestrator

load_dotenv()
logger = logging.getLogger(__name__)

# Single shared orchestrator instance (stateless graph, state lives in SQLite)
_orchestrator: WealthAdvisorOrchestrator | None = None


def get_orchestrator() -> WealthAdvisorOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = WealthAdvisorOrchestrator()
    return _orchestrator


# ---------------------------------------------------------------------------
# Chainlit lifecycle hooks
# ---------------------------------------------------------------------------

@cl.on_chat_start
async def on_chat_start():
    """Called once when a new chat session begins."""
    session_id = cl.context.session.id
    cl.user_session.set("user_id", session_id)

    await cl.Message(
        content=(
            "👋 **Welcome to Wealth Advisor AI**\n\n"
            "I can help you with:\n"
            "- 📈 **Stock analysis** — *'Analyse TSLA'*\n"
            "- 📄 **SEC filings** — *'What does Apple's 10-K say about revenue?'*\n"
            "- 📰 **Latest news** — *'What's the latest news on Netflix?'*\n"
            "- 💡 **Investment advice** — *'Should I buy NVDA?'*\n\n"
            "Type `/clear` to reset the conversation history.\n\n"
            "⚠️ *AI-generated analysis only — not financial advice.*"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Called on every user message."""
    user_id = cl.user_session.get("user_id")
    text    = message.content.strip()

    # ── Handle /clear command ─────────────────────────────────────────────
    if text.lower() == "/clear":
        get_orchestrator().clear_history(user_id)
        await cl.Message(content="🗑️ Conversation history cleared.").send()
        return

    # ── Show thinking indicator ───────────────────────────────────────────
    async with cl.Step(name="🔍 Researching...", type="tool") as step:
        step.input = text

        try:
            orch     = get_orchestrator()
            response = orch.chat(user_id=user_id, message=text)
            step.output = "Research complete."

        except Exception as e:
            logger.exception("Orchestrator error")
            step.output = f"Error: {e}"
            await cl.Message(
                content=f"❌ Something went wrong: {e}\n\nPlease try again."
            ).send()
            return

    # ── Send the response ─────────────────────────────────────────────────
    await cl.Message(content=response).send()


@cl.on_chat_end
async def on_chat_end():
    """Called when the user closes the chat."""
    logger.info("Session ended: %s", cl.user_session.get("user_id"))