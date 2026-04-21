# PetroMind – Oil & Gas Multi-Agent AI System

A production-ready Multi-Agent System for the Oil & Gas industry built with **LangGraph**, **vLLM**, **Sentence Transformers**, and **Streamlit**.

---

## 🏗️ Architecture

```
User → Streamlit UI (app.py)
         └─▶ LangGraph Graph (src/graph.py)
               ├─▶ OrchestratorAgent → generates step-by-step plan
               ├─▶ DocumentAgent    → RAG on uploaded PDF (vector_store.json)
               ├─▶ ResearchAgent    → DuckDuckGo/Tavily internet search
               └─▶ MathAgent        → Revenue calculations (BBL × Price × Rate)
```

## 📂 Directory Structure

```
demo-agentic_ai/
├── app.py                          # Streamlit entry point
├── pyproject.toml                  # uv dependency manifest
├── Dockerfile                      # Multi-stage build (uv builder + slim runtime)
├── docker-compose.yml              # Single-service compose with volumes
├── .env.example                    # Environment variable template
├── .gitignore
├── scripts/
│   └── generate_demo_pdf.py        # Demo PDF generator
├── data/                           # Runtime data (gitignored)
│   ├── uploads/                    # Uploaded PDFs
│   └── vector_store.json           # Flat-file vector store
└── src/
    ├── graph.py                    # LangGraph StateGraph
    ├── core/
    │   ├── config.py               # Pydantic-settings configuration
    │   └── rag_engine.py           # PDF extraction + embedding + retrieval
    ├── agents/
    │   ├── orchestrator.py         # Planning agent
    │   ├── document_agent.py       # RAG agent
    │   ├── research_agent.py       # Web search agent
    │   └── math_agent.py           # Calculator agent
    └── tools/
        ├── calculator_tool.py      # LangChain revenue & arithmetic tools
        └── search_tool.py          # DuckDuckGo / Tavily search tool
```

---

## 🚀 Quick Start (Local with uv)

### 1. Prerequisites
- Python 3.11+
- [uv](https://github.com/astral-sh/uv) installed
- A running vLLM instance (or any OpenAI-compatible API)

### 2. Setup

```bash
# Clone / enter the project
cd demo-agentic_ai

# Install dependencies
uv sync

# Copy and configure environment
cp .env.example .env
# Edit .env with your vLLM URL, API key, and model name

# (Optional) Generate a sample PDF for testing
uv run python scripts/generate_demo_pdf.py
```

### 3. Run

```bash
uv run streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🐳 Quick Start (Docker)

```bash
# Build and run
docker compose up --build -d

# View logs
docker compose logs -f

# Stop
docker compose down
```

The app will be available at [http://localhost:8501](http://localhost:8501).

---

## ⚙️ Configuration

All settings are controlled via environment variables (see `.env.example`):

| Variable | Description | Default |
|---|---|---|
| `VLLM_BASE_URL` | vLLM API endpoint | `http://localhost:7009/v1` |
| `VLLM_API_KEY` | API key for vLLM | `not-needed` |
| `VLLM_MODEL_NAME` | Model name served by vLLM | `default-model` |
| `EMBEDDING_MODEL` | HuggingFace embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| `CHUNK_SIZE` | PDF chunk size (chars) | `512` |
| `CHUNK_OVERLAP` | Chunk overlap (chars) | `64` |
| `TOP_K_RESULTS` | RAG retrieval top-K | `5` |
| `TAVILY_API_KEY` | Tavily API key (optional) | *(uses DuckDuckGo by default)* |

---

## 🧪 Demo Workflow

1. **Upload** `data/demo_production_report.pdf` using the sidebar.
2. Wait for the embedding progress bar to complete.
3. Try these three queries in order:
   - *"What is the oil production of Well A?"*
   - *"What is the current global Brent oil price?"*
   - *"What is the total revenue from all oil wells in IDR?"*

For query 3, the system will:
1. 📄 **Document Agent** → extracts production volumes (Well A + B + C = 12,500 BBL)
2. 🔍 **Research Agent** → searches for current Brent price
3. 🔍 **Research Agent** → searches for USD/IDR exchange rate
4. 🔢 **Math Agent** → calculates: 12,500 × Price × Rate = Revenue in IDR

---

## 🔧 Development

```bash
# Lint
uv run ruff check src/ app.py

# Type check
uv run mypy src/ app.py

# Tests (when added)
uv run pytest
```

---

## 📄 License

Internal use — Pertamina EP AI Team. All rights reserved.
