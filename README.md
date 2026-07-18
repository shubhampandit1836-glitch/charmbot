# 🤖 Enterprise-Grade LangGraph AI Agent

An asynchronous, stateful, and production-ready AI agent architecture built with **LangGraph** and **FastAPI**. This project demonstrates advanced LLM orchestration, custom memory management, and hybrid retrieval-augmented generation (RAG) designed for reliability and cost-efficiency.

## 🚀 Key Architectural Features

* **Stateful Multi-Agent Orchestration:** Utilizes LangGraph to create a directed acyclic graph (DAG) for deterministic tool routing and agent reasoning.
* **Persistent Asynchronous Memory:** Implements a custom `PersistentAsyncSqliteSaver` to ensure thread-safe, non-blocking conversational history and state persistence across server restarts without RAM bloat.
* **Hybrid Context Retrieval (RAG):** Combines Dense Vector Search (FAISS) with Sparse Keyword Search (BM25) to eliminate contextual hallucinations and strictly ground the model's responses.
* **Inline Stream Scrubbing:** A hardened FastAPI server interface that streams tokens asynchronously while actively intercepting and filtering out raw internal JSON tool-call metadata before it hits the frontend.
* **Security & Observability:** Integrated guardrail nodes to intercept prompt injections, coupled with full LangSmith tracing for latency, token mapping, and execution path observability.
* **Optimized Containerization:** Deployed via a multi-stage Dockerfile leveraging `uv` for lightning-fast dependency resolution and a minimal footprint.

## 🛠️ Tech Stack

* **Core AI Framework:** LangChain, LangGraph
* **Backend:** FastAPI, Uvicorn, Python 3.11+
* **Database / State Management:** SQLite (Asyncio/aiosqlite)
* **Vector Store & Search:** FAISS, BM25
* **Package Management & Deployment:** `uv`, Docker

## ⚙️ Local Setup & Installation

This project is fully dockerized for a clean, reproducible environment.

### 1. Clone the repository
```bash
git clone [https://github.com/shubhampandit1836-glitch/charmbot.git](https://github.com/shubhampandit1836-glitch/charmbot.git)
cd charmbot
