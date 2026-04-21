"""
app.py – Streamlit Entry Point for the Oil & Gas Multi-Agent System.

This module handles:
- Page layout and configuration
- PDF file upload and processing pipeline trigger
- Chat interface that dispatches queries to the multi-agent graph
- Real-time streaming of agent progress updates
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import streamlit as st
from loguru import logger

from src.core.config import settings
from src.core.rag_engine import RAGEngine
from src.graph import build_graph, AgentState


# ---------------------------------------------------------------------------
# Page configuration (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PetroMind – Oil & Gas AI Assistant",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Custom CSS for premium UI styling
# ---------------------------------------------------------------------------
def _inject_css() -> None:
    """Inject custom CSS for branded, premium look."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        /* ── Gradient header ── */
        .petromind-header {
            background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
            padding: 2rem 2.5rem;
            border-radius: 16px;
            margin-bottom: 1.5rem;
            color: white;
            box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        }
        .petromind-header h1 { font-size: 2.2rem; font-weight: 700; margin: 0; }
        .petromind-header p  { font-size: 1rem; opacity: 0.8; margin: 0.5rem 0 0 0; }

        /* ── Agent status badges ── */
        .agent-badge {
            display: inline-flex; align-items: center; gap: 6px;
            padding: 4px 12px; border-radius: 20px; font-size: 0.78rem;
            font-weight: 600; margin: 3px 3px;
        }
        .badge-orchestrator { background: #1e3a5f; color: #60a5fa; border: 1px solid #3b82f6; }
        .badge-document     { background: #1a3a2a; color: #4ade80; border: 1px solid #22c55e; }
        .badge-research     { background: #3a1a2a; color: #f472b6; border: 1px solid #ec4899; }
        .badge-math         { background: #2a1a3a; color: #c084fc; border: 1px solid #a855f7; }

        /* ── Chat bubbles ── */
        .chat-user {
            background: linear-gradient(135deg, #1e3a5f, #2563eb);
            color: white; padding: 0.9rem 1.2rem; border-radius: 18px 18px 4px 18px;
            margin: 0.5rem 0; max-width: 80%; float: right; clear: both;
            box-shadow: 0 4px 15px rgba(37,99,235,0.3);
        }
        .chat-assistant {
            background: linear-gradient(135deg, #1a2a1a, #14532d);
            color: #d1fae5; padding: 0.9rem 1.2rem; border-radius: 18px 18px 18px 4px;
            margin: 0.5rem 0; max-width: 90%; float: left; clear: both;
            box-shadow: 0 4px 15px rgba(0,0,0,0.25);
        }

        /* ── Upload area ── */
        .upload-container {
            border: 2px dashed #3b82f6; border-radius: 12px;
            padding: 1.5rem; text-align: center;
            background: rgba(59,130,246,0.05);
            transition: border-color 0.3s;
        }

        /* ── Status box ── */
        .status-box {
            background: #0d1b2a; border-left: 4px solid #3b82f6;
            padding: 0.75rem 1rem; border-radius: 0 8px 8px 0;
            font-family: 'Courier New', monospace; font-size: 0.82rem;
            color: #93c5fd; margin: 0.4rem 0;
        }

        /* Hide Streamlit branding */
        #MainMenu { visibility: hidden; }
        footer     { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    """Initialise all Streamlit session-state variables."""
    defaults: dict = {
        "chat_history": [],          # List[dict] with role/content
        "vector_store_ready": False,
        "processing_pdf": False,
        "agent_logs": [],            # Live logs from graph execution
        "uploaded_filename": None,
        "graph": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# PDF processing helpers
# ---------------------------------------------------------------------------
def _process_uploaded_pdf(uploaded_file) -> bool:
    """
    Extract, chunk, embed, and store the uploaded PDF.

    Returns True on success, False on failure.
    """
    target_dir = Path(settings.upload_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = target_dir / uploaded_file.name
    pdf_path.write_bytes(uploaded_file.getbuffer())
    logger.info(f"PDF saved to {pdf_path}")

    try:
        rag = RAGEngine()
        rag.process_pdf(str(pdf_path))
        logger.info("PDF processed and vector store updated.")
        return True
    except Exception as exc:
        logger.error(f"PDF processing failed: {exc}")
        st.error(f"❌ PDF processing error: {exc}")
        return False


# ---------------------------------------------------------------------------
# Agent graph execution
# ---------------------------------------------------------------------------
def _run_agent_graph(user_query: str) -> dict:
    """
    Invoke the LangGraph multi-agent pipeline synchronously.

    Returns the final AgentState as a dict.
    """
    if st.session_state.graph is None:
        st.session_state.graph = build_graph()

    graph = st.session_state.graph
    initial_state: AgentState = {
        "query": user_query,
        "plan": [],
        "document_context": "",
        "search_results": [],
        "math_result": None,
        "final_answer": "",
        "agent_logs": [],
        "error": None,
    }

    result = graph.invoke(initial_state)
    return result


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def _render_sidebar() -> None:
    """Render the left-side panel with upload and system info."""
    with st.sidebar:
        st.markdown("### 🛢️ PetroMind Control Panel")
        st.divider()

        # ── PDF Upload ───────────────────────────────────────────────────
        st.markdown("#### 📄 Upload Production Report (PDF)")
        uploaded_file = st.file_uploader(
            label="Drop PDF here",
            type=["pdf"],
            help="Upload an oil & gas production report to build the knowledge base.",
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            is_new = uploaded_file.name != st.session_state.uploaded_filename
            if is_new:
                st.session_state.processing_pdf = True
                st.session_state.vector_store_ready = False
                st.session_state.uploaded_filename = uploaded_file.name

                with st.spinner(f"⚙️ Processing **{uploaded_file.name}**…"):
                    progress_bar = st.progress(0, text="Extracting text…")
                    time.sleep(0.3)
                    progress_bar.progress(30, text="Generating embeddings…")
                    success = _process_uploaded_pdf(uploaded_file)
                    progress_bar.progress(80, text="Saving vector store…")
                    time.sleep(0.2)
                    progress_bar.progress(100, text="Done!")

                if success:
                    st.session_state.vector_store_ready = True
                    st.session_state.processing_pdf = False
                    st.success(f"✅ **{uploaded_file.name}** indexed successfully!")
                    st.balloons()
                else:
                    st.session_state.processing_pdf = False

        # ── Vector store status ──────────────────────────────────────────
        st.divider()
        st.markdown("#### 📊 System Status")
        vs_path = Path(settings.vector_store_path)
        if st.session_state.vector_store_ready or vs_path.exists():
            st.success("🟢 Vector Store: **Active**")
        else:
            st.warning("🟡 Vector Store: **Empty** — Upload a PDF first.")

        # Show chunk count if available
        if vs_path.exists():
            try:
                with open(vs_path) as f:
                    data = json.load(f)
                chunk_count = len(data.get("chunks", []))
                st.info(f"📦 {chunk_count} chunks indexed")
                st.caption(f"📁 Source: `{data.get('source_file', 'unknown')}`")
            except Exception:
                pass

        st.divider()

        # ── Agent legend ─────────────────────────────────────────────────
        st.markdown("#### 🤖 Active Agents")
        st.markdown(
            """
            <span class='agent-badge badge-orchestrator'>🧠 Orchestrator</span>
            <span class='agent-badge badge-document'>📄 Document</span>
            <span class='agent-badge badge-research'>🔍 Research</span>
            <span class='agent-badge badge-math'>🔢 Math</span>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("#### ⚙️ Configuration")
        st.code(
            f"Model : {settings.vllm_model_name}\n"
            f"Embed : {settings.embedding_model.split('/')[-1]}\n"
            f"Chunks: size={settings.chunk_size}, overlap={settings.chunk_overlap}\n"
            f"Top-K : {settings.top_k_results}",
            language="text",
        )

        # ── Clear chat ───────────────────────────────────────────────────
        st.divider()
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.agent_logs = []
            st.rerun()


# ---------------------------------------------------------------------------
# Main chat interface
# ---------------------------------------------------------------------------
def _render_chat() -> None:
    """Render the main chat column with history and input."""
    st.markdown(
        """
        <div class='petromind-header'>
            <h1>🛢️ PetroMind – Oil & Gas AI Assistant</h1>
            <p>Multi-Agent RAG system powered by vLLM · LangGraph · Sentence Transformers</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Chat history ─────────────────────────────────────────────────────
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"], avatar="🧑‍💼" if message["role"] == "user" else "🤖"):
                st.markdown(message["content"])
                if message["role"] == "assistant" and message.get("logs"):
                    with st.expander("🔍 Agent Execution Trace", expanded=False):
                        for log in message["logs"]:
                            st.markdown(
                                f"<div class='status-box'>{log}</div>",
                                unsafe_allow_html=True,
                            )

    # ── Sample questions ─────────────────────────────────────────────────
    if not st.session_state.chat_history:
        st.markdown("#### 💡 Try asking:")
        cols = st.columns(3)
        sample_questions = [
            "What is the oil production of Well A?",
            "What is the current global Brent oil price?",
            "What is the total revenue from all oil wells in IDR?",
        ]
        for col, question in zip(cols, sample_questions):
            with col:
                if st.button(question, use_container_width=True, key=f"sample_{question[:20]}"):
                    st.session_state._prefill_query = question
                    st.rerun()

    # ── Chat input ───────────────────────────────────────────────────────
    prefill = getattr(st.session_state, "_prefill_query", "")
    if prefill:
        del st.session_state._prefill_query

    user_input = st.chat_input(
        placeholder="Ask about production data, oil prices, or revenue calculations…",
    )
    # Allow sample button to prefill
    if prefill and not user_input:
        user_input = prefill

    if user_input:
        _handle_user_query(user_input)


def _handle_user_query(user_input: str) -> None:
    """Process a user query through the multi-agent pipeline."""
    # Append user message
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(user_input)

    # Run agent graph with live progress
    with st.chat_message("assistant", avatar="🤖"):
        status_placeholder = st.empty()
        answer_placeholder = st.empty()

        # ── Live status updates ───────────────────────────────────────
        status_placeholder.markdown(
            "<div class='status-box'>🔄 Dispatching query to orchestrator…</div>",
            unsafe_allow_html=True,
        )

        try:
            with st.spinner("🤖 Agents working…"):
                result = _run_agent_graph(user_input)

            logs: list[str] = result.get("agent_logs", [])
            final_answer: str = result.get("final_answer", "")
            error: str | None = result.get("error")

            if error:
                status_placeholder.error(f"❌ Agent Error: {error}")
                answer_placeholder.markdown(
                    f"Sorry, I encountered an error: `{error}`"
                )
                response_content = f"Error: {error}"
            else:
                status_placeholder.empty()
                answer_placeholder.markdown(final_answer)

                # Show agent logs in expander
                if logs:
                    with st.expander("🔍 Agent Execution Trace", expanded=False):
                        for log in logs:
                            st.markdown(
                                f"<div class='status-box'>{log}</div>",
                                unsafe_allow_html=True,
                            )
                response_content = final_answer

        except Exception as exc:
            logger.exception("Unhandled error during agent graph execution")
            status_placeholder.empty()
            error_msg = f"❌ System error: {exc}"
            answer_placeholder.error(error_msg)
            response_content = error_msg
            logs = []

    # Persist in history
    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": response_content,
            "logs": logs,
        }
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Main Streamlit application entry point."""
    _inject_css()
    _init_session_state()

    col_sidebar, col_main = st.columns([1, 3])

    with col_sidebar:
        _render_sidebar()

    with col_main:
        _render_chat()


if __name__ == "__main__":
    main()
