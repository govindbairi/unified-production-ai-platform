# End-to-End Unified AI Platform (Days 1–7 Finale)

A complete, containerized AI engineering server built with **Python**, **FastAPI**, **LangGraph**, and **Docker** that unifies all six production patterns from the 7-day Build-in-Public engineering series into a single request pipeline.

## How All 7 Days Connect in One Pipeline

| Day | Module | Role in This Platform |
| :--- | :--- | :--- |
| **Day 1** | **Hybrid RAG Search** | Combines Dense Vector similarity + BM25 keyword search with Reciprocal Rank Fusion (RRF) so exact error/policy codes (`E-104`, `POL-14`) and semantic intent are both retrieved. |
| **Day 2** | **Structured Triage Gate** | Scores request confidence using Pydantic validation; routes ambiguous queries (`< 0.85`) safely to a Human-in-the-Loop (HITL) queue. |
| **Day 3** | **LangGraph Multi-Agent Workflow** | Orchestrates Retrieval, Synthesis, and Evaluation agents via a stateful `StateGraph` backed by SQLite checkpoint persistence. |
| **Day 4** | **AI Gateway (Cache & Guardrails)** | Blocks prompt injection attacks, redacts emails/phone numbers (PII), and serves repeated queries from a cosine-similarity semantic cache (`>= 0.90`). |
| **Day 5** | **Live Faithfulness Scorer** | Verifies that every generated answer stays grounded in the retrieved context before returning it to the user. |
| **Day 6** | **Docker & Observability** | Packages the entire service in a non-root `python:3.11-slim` Docker container with `/health` probes and `/metrics` telemetry. |
| **Day 7** | **Unified Platform Integration** | Connects all layers end-to-end under a single `/v1/ask` REST API. |

## Architecture Flow
```text
Client Request (POST /v1/ask)
             │
             ▼
┌─────────────────────────┐
│  1. AI Gateway (Day 4)  │ ──► Blocks prompt injection & redacts PII
│  & Semantic Cache       │ ──► Returns immediately on Cache Hit (>= 0.90)
└────────────┬────────────┘
             │ (Cache Miss)
             ▼
┌─────────────────────────┐
│  2. Triage Gate (Day 2) │ ──► Confidence < 0.85? Routes to Human Review
└────────────┬────────────┘
             │ (Confidence >= 0.85)
             ▼
┌──────────────────────────────────────────────────────────┐
│  3. LangGraph Multi-Agent Pipeline + SQLite (Day 3)      │
│                                                          │
│  [Hybrid RAG Agent (Day 1)] ──► [Synthesis Agent]        │
│                                        │                 │
│                                        ▼                 │
│                          [Faithfulness Scorer (Day 5)]   │
└────────────────────────────┬─────────────────────────────┘
                             │
                             ▼
      Grounded JSON Response + /health & /metrics (Day 6)
```

## Project Structure
```text
unified-production-ai-platform/
├── app.py               # Complete unified FastAPI + LangGraph + Hybrid RAG + Gateway server
├── Dockerfile           # Slim, non-root production container with built-in HEALTHCHECK
├── docker-compose.yml   # Single-command container orchestration and environment variables
├── requirements.txt     # Python dependencies (fastapi, uvicorn, pydantic, numpy, langgraph)
├── .gitignore           # Ignores cache, virtual environments, and generated SQLite files
└── README.md            # Complete platform documentation and setup guide
```

## Prerequisites
- **Option A (Recommended):** Docker & Docker Compose
- **Option B (Local Python):** Python 3.10 or higher & `pip`

## Installation & Quickstart

### Option A: Run with Docker (Recommended)
```bash
git clone [https://github.com/](https://github.com/)<your-username>/unified-production-ai-platform.git
cd unified-production-ai-platform
docker compose up --build -d
```

### Option B: Run Locally with Python
```bash
git clone [https://github.com/](https://github.com/)<your-username>/unified-production-ai-platform.git
cd unified-production-ai-platform

# Create & activate virtual environment
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
python app.py
```

## Testing the Complete Pipeline

### 1. Automated End-to-End Query (PII Redaction + Triage + Hybrid RAG + Faithfulness Check)
```bash
curl -X POST "[http://127.0.0.1:8000/v1/ask](http://127.0.0.1:8000/v1/ask)" \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I fix error E-104? Contact me at dev@company.com"}'
```
- Masks `dev@company.com` to `[REDACTED_EMAIL]`, matches `kb_001` via Hybrid RAG, scores faithfulness, and caches the result.

### 2. Repeated Query (Semantic Cache Hit)
```bash
curl -X POST "[http://127.0.0.1:8000/v1/ask](http://127.0.0.1:8000/v1/ask)" \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I fix error E-104?"}'
```
- Returns instantly with `"cache_hit": true` and `"route_status": "SERVED_FROM_SEMANTIC_CACHE"`.

### 3. Ambiguous Query (Human-in-the-Loop Triage)
```bash
curl -X POST "[http://127.0.0.1:8000/v1/ask](http://127.0.0.1:8000/v1/ask)" \
  -H "Content-Type: application/json" \
  -d '{"query": "Help please"}'
```
- Triggers `"route_status": "ROUTED_TO_HUMAN_REVIEW_QUEUE"` because confidence is below `0.85`.

### 4. Check Server Health & Live Metrics
```bash
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
curl [http://127.0.0.1:8000/metrics](http://127.0.0.1:8000/metrics)
```

## Tech Stack
- **Language:** Python 3.11
- **API & Validation:** FastAPI, Uvicorn, Pydantic v2
- **Agent Orchestration & Persistence:** LangGraph (`StateGraph`), SQLite Checkpointer
- **Retrieval & Evaluation:** Dense Vectors + BM25 + RRF, Cosine Similarity Cache, Token Faithfulness Scorer
- **Deployment:** Docker & Docker Compose
