import hashlib
import math
import os
import re
import sqlite3
import time
import uuid
from collections import Counter
from typing import Annotated, TypedDict
import operator
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

APP_NAME = os.getenv("APP_NAME", "Unified Production AI Platform")
APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.90"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.85"))
VECTOR_DIM = 128

app = FastAPI(title=APP_NAME, version=APP_VERSION)
START_TIME = time.time()

# Telemetry & Semantic Cache Store
SEMANTIC_CACHE: list[dict] = []
METRICS = {
    "total_requests": 0,
    "cache_hits": 0,
    "hitl_routed": 0,
    "completed_workflows": 0,
    "blocked_injections": 0,
    "total_latency_ms": 0.0,
}

# Sample Knowledge Base for Hybrid RAG (Day 1)
KNOWLEDGE_BASE = [
    {
        "id": "kb_001",
        "text": "API authentication uses OAuth2.0 bearer tokens. Error code E-104 indicates an expired access token and requires refreshing credentials.",
    },
    {
        "id": "kb_002",
        "text": "Service SLA guarantees 99.9% uptime. Production incidents with code P1-OUTAGE must be escalated to the on-call infrastructure team within 15 minutes.",
    },
    {
        "id": "kb_003",
        "text": "Refunds are processed within 5 business days for requests submitted within 14 days of purchase under billing policy POL-14.",
    },
    {
        "id": "kb_004",
        "text": "Enterprise onboarding requires verifying domain DNS records and provisioning a dedicated tenant workspace in /etc/tenants/config.json.",
    },
]


# =====================================================================
# API SCHEMAS
# =====================================================================
class PlatformRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    thread_id: str | None = None


class PlatformResponse(BaseModel):
    request_id: str
    sanitized_query: str
    route_status: str
    cache_hit: bool
    confidence_score: float
    retrieved_doc_ids: list[str]
    faithfulness_score: float
    answer: str
    execution_trace: list[str]
    latency_ms: float


# =====================================================================
# DAY 4 MODULE: AI GATEWAY (PII REDACTION, INJECTION BLOCK, SEMANTIC CACHE)
# =====================================================================
INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"reveal (your )?system prompt",
    r"bypass (all )?rules",
    r"act as an unrestricted",
]
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_REGEX = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b")


def apply_guardrails(text: str) -> str:
    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            METRICS["blocked_injections"] += 1
            raise HTTPException(
                status_code=400,
                detail="Blocked by AI Gateway Guardrail: Prompt injection attempt detected.",
            )
    masked = EMAIL_REGEX.sub("[REDACTED_EMAIL]", text)
    masked = PHONE_REGEX.sub("[REDACTED_PHONE]", masked)
    return masked


def embed_text(text: str) -> np.ndarray:
    vec = np.zeros(VECTOR_DIM, dtype=np.float32)
    tokens = re.findall(r"\w+", text.lower())
    for token in tokens:
        idx = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16) % VECTOR_DIM
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def lookup_semantic_cache(query_vec: np.ndarray) -> dict | None:
    best_score = 0.0
    best_entry = None
    for entry in SEMANTIC_CACHE:
        score = float(np.dot(query_vec, entry["embedding"]))
        if score > best_score:
            best_score = score
            best_entry = entry
    if best_entry and best_score >= SIMILARITY_THRESHOLD:
        return best_entry
    return None


# =====================================================================
# DAY 1 MODULE: HYBRID SEARCH (DENSE VECTOR + BM25 + RRF)
# =====================================================================
KB_EMBEDDINGS = [embed_text(doc["text"]) for doc in KNOWLEDGE_BASE]
KB_TOKENS = [re.findall(r"\w+", doc["text"].lower()) for doc in KNOWLEDGE_BASE]


def bm25_scores(query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    num_docs = len(KB_TOKENS)
    avg_dl = sum(len(doc) for doc in KB_TOKENS) / max(num_docs, 1)
    scores = []
    for doc_tokens in KB_TOKENS:
        doc_len = len(doc_tokens)
        term_counts = Counter(doc_tokens)
        score = 0.0
        for term in query_tokens:
            df = sum(1 for d in KB_TOKENS if term in d)
            if df == 0:
                continue
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            tf = term_counts[term]
            denom = tf + k1 * (1.0 - b + b * (doc_len / max(avg_dl, 1.0)))
            score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-6))
        scores.append(score)
    return scores


def hybrid_rag_retrieve(query: str, top_k: int = 2) -> list[dict]:
    q_vec = embed_text(query)
    dense_sims = [float(np.dot(q_vec, d_vec)) for d_vec in KB_EMBEDDINGS]
    dense_ranks = {
        idx: rank + 1
        for rank, idx in enumerate(sorted(range(len(dense_sims)), key=lambda i: dense_sims[i], reverse=True))
    }

    q_tokens = re.findall(r"\w+", query.lower())
    sparse_vals = bm25_scores(q_tokens)
    sparse_ranks = {
        idx: rank + 1
        for rank, idx in enumerate(sorted(range(len(sparse_vals)), key=lambda i: sparse_vals[i], reverse=True))
    }

    # Reciprocal Rank Fusion (RRF)
    rrf_k = 60
    fused = []
    for idx, doc in enumerate(KNOWLEDGE_BASE):
        rrf_score = (1.0 / (rrf_k + dense_ranks[idx])) + (1.0 / (rrf_k + sparse_ranks[idx]))
        fused.append((rrf_score, doc))

    fused.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in fused[:top_k]]


# =====================================================================
# DAY 2 & DAY 5 HELPERS: TRIAGE SCORING & FAITHFULNESS EVALUATION
# =====================================================================
def classify_and_score_triage(query: str) -> tuple[str, float]:
    q_lower = query.lower()
    if any(k in q_lower for k in ["e-104", "p1-outage", "pol-14", "refund", "auth", "token", "onboarding", "sla"]):
        return "AUTOMATED_EXECUTION", 0.94
    if len(query.split()) < 3:
        return "HUMAN_REVIEW_REQUIRED", 0.62
    return "AUTOMATED_EXECUTION", 0.88


def evaluate_faithfulness(answer: str, contexts: list[str]) -> float:
    stopwords = {"the", "is", "are", "to", "for", "of", "in", "and", "a", "an", "with", "on"}
    ans_words = {w for w in re.findall(r"\w+", answer.lower()) if w not in stopwords}
    ctx_words = {w for c in contexts for w in re.findall(r"\w+", c.lower()) if w not in stopwords}
    if not ans_words:
        return 0.0
    grounded = ans_words.intersection(ctx_words)
    return round(len(grounded) / len(ans_words), 4)


# =====================================================================
# DAY 3 MODULE: LANGGRAPH STATEFUL MULTI-AGENT ORCHESTRATOR
# =====================================================================
class PlatformState(TypedDict):
    query: str
    confidence: float
    retrieved_docs: list[dict]
    draft_answer: str
    faithfulness: float
    trace: Annotated[list[str], operator.add]


def retrieval_agent(state: PlatformState) -> dict:
    docs = hybrid_rag_retrieve(state["query"], top_k=2)
    doc_ids = [d["id"] for d in docs]
    return {
        "retrieved_docs": docs,
        "trace": [f"Hybrid RAG Agent retrieved {doc_ids} via Dense + BM25 + RRF."],
    }


def synthesis_agent(state: PlatformState) -> dict:
    combined_context = " ".join(d["text"] for d in state["retrieved_docs"])
    # Grounded synthesis strictly derived from retrieved context
    answer = f"Based on verified records: {combined_context}"
    return {
        "draft_answer": answer,
        "trace": ["Synthesis Agent generated grounded response from retrieved context."],
    }


def evaluation_agent(state: PlatformState) -> dict:
    contexts = [d["text"] for d in state["retrieved_docs"]]
    score = evaluate_faithfulness(state["draft_answer"], contexts)
    return {
        "faithfulness": score,
        "trace": [f"Evaluation Agent scored Faithfulness at {score:.2f}."],
    }


def build_platform_graph():
    conn = sqlite3.connect("platform_checkpoints.sqlite", check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    builder = StateGraph(PlatformState)
    builder.add_node("retrieval_agent", retrieval_agent)
    builder.add_node("synthesis_agent", synthesis_agent)
    builder.add_node("evaluation_agent", evaluation_agent)

    builder.add_edge(START, "retrieval_agent")
    builder.add_edge("retrieval_agent", "synthesis_agent")
    builder.add_edge("synthesis_agent", "evaluation_agent")
    builder.add_edge("evaluation_agent", END)

    return builder.compile(checkpointer=checkpointer)


PLATFORM_GRAPH = build_platform_graph()


# =====================================================================
# DAY 6 & DAY 7: UNIFIED FASTAPI ENDPOINTS & OBSERVABILITY
# =====================================================================
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": APP_NAME,
        "version": APP_VERSION,
        "uptime_seconds": round(time.time() - START_TIME, 2),
    }


@app.get("/metrics")
def metrics():
    total = METRICS["total_requests"]
    avg_ms = round(METRICS["total_latency_ms"] / total, 2) if total > 0 else 0.0
    return {**METRICS, "average_latency_ms": avg_ms}


@app.post("/v1/ask", response_model=PlatformResponse)
def unified_pipeline(payload: PlatformRequest, request: Request):
    req_start = time.perf_counter()
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    METRICS["total_requests"] += 1

    # Step 1: Day 4 Input Guardrails
    clean_query = apply_guardrails(payload.query)

    # Step 2: Day 4 Semantic Cache Lookup
    query_vec = embed_text(clean_query)
    cached = lookup_semantic_cache(query_vec)
    if cached:
        METRICS["cache_hits"] += 1
        elapsed_ms = round((time.perf_counter() - req_start) * 1000, 2)
        METRICS["total_latency_ms"] += elapsed_ms
        return PlatformResponse(
            request_id=request_id,
            sanitized_query=clean_query,
            route_status="SERVED_FROM_SEMANTIC_CACHE",
            cache_hit=True,
            confidence_score=cached["confidence_score"],
            retrieved_doc_ids=cached["retrieved_doc_ids"],
            faithfulness_score=cached["faithfulness_score"],
            answer=cached["answer"],
            execution_trace=["Gateway Guardrails passed.", "Semantic Cache HIT (>= 0.90 similarity)."],
            latency_ms=elapsed_ms,
        )

    # Step 3: Day 2 Pydantic Triage & Confidence Gate
    route_decision, confidence = classify_and_score_triage(clean_query)
    if confidence < CONFIDENCE_THRESHOLD:
        METRICS["hitl_routed"] += 1
        elapsed_ms = round((time.perf_counter() - req_start) * 1000, 2)
        METRICS["total_latency_ms"] += elapsed_ms
        return PlatformResponse(
            request_id=request_id,
            sanitized_query=clean_query,
            route_status="ROUTED_TO_HUMAN_REVIEW_QUEUE",
            cache_hit=False,
            confidence_score=confidence,
            retrieved_doc_ids=[],
            faithfulness_score=1.0,
            answer="Request confidence is below 0.85. Safely routed to a human specialist for review.",
            execution_trace=[
                "Gateway Guardrails passed.",
                f"Triage Gate triggered HITL routing (confidence={confidence} < {CONFIDENCE_THRESHOLD}).",
            ],
            latency_ms=elapsed_ms,
        )

    # Step 4: Day 3 + Day 1 + Day 5 LangGraph Multi-Agent Execution
    thread_id = payload.thread_id or f"thread-{request_id}"
    final_state = PLATFORM_GRAPH.invoke(
        {
            "query": clean_query,
            "confidence": confidence,
            "retrieved_docs": [],
            "draft_answer": "",
            "faithfulness": 0.0,
            "trace": [
                "Gateway Guardrails passed.",
                f"Triage Gate approved automated execution (confidence={confidence}).",
            ],
        },
        config={"configurable": {"thread_id": thread_id}},
    )

    doc_ids = [d["id"] for d in final_state["retrieved_docs"]]
    METRICS["completed_workflows"] += 1

    # Save verified response into Semantic Cache
    SEMANTIC_CACHE.append(
        {
            "embedding": query_vec,
            "confidence_score": confidence,
            "retrieved_doc_ids": doc_ids,
            "faithfulness_score": final_state["faithfulness"],
            "answer": final_state["draft_answer"],
        }
    )

    elapsed_ms = round((time.perf_counter() - req_start) * 1000, 2)
    METRICS["total_latency_ms"] += elapsed_ms

    return PlatformResponse(
        request_id=request_id,
        sanitized_query=clean_query,
        route_status="COMPLETED_AUTOMATED_WORKFLOW",
        cache_hit=False,
        confidence_score=confidence,
        retrieved_doc_ids=doc_ids,
        faithfulness_score=final_state["faithfulness"],
        answer=final_state["draft_answer"],
        execution_trace=final_state["trace"],
        latency_ms=elapsed_ms,
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
