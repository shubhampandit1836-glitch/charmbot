from __future__ import annotations

import os
import json
import sqlite3
import tempfile
import threading
import logging
import shutil
import aiosqlite
from typing import Annotated, Any, Dict, List, Optional, TypedDict, Literal, Tuple, Sequence

import requests
from dotenv import load_dotenv
from pydantic import SecretStr

from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool, InjectedToolArg
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.base import BaseCheckpointSaver, Checkpoint, CheckpointMetadata, CheckpointTuple, ChannelVersions
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Setup Production-Grade Structured Logging
logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "module": "%(module)s", "message": "%(message)s"}'
)
logger = logging.getLogger("charmbot.backend")

load_dotenv()

# Configuration / Environment Validation
api_key = os.getenv("OPENROUTER_API_KEY", "")
secret_api_key = SecretStr(api_key) if api_key else None
EMBEDDING_MODEL = os.getenv("OPENROUTER_EMBEDDING_MODEL", "nvidia/llama-nemotron-embed-vl-1b-v2:free")
ALPHAVANTAGE_API_KEY = os.getenv("ALPHAVANTAGE_API_KEY", "demo")
DEFAULT_MODEL_CHOICE = "Groq: Llama 3.3 70B (Versatile)"

FAISS_STORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faiss_store")
os.makedirs(FAISS_STORE_DIR, exist_ok=True)

_ACTIVE_RUNNING_MODELS: Dict[str, str] = {}
_LOCK = threading.Lock()

def get_active_model(thread_id: str) -> str:
    return _ACTIVE_RUNNING_MODELS.get(str(thread_id), "Idle")

# --- Global Architectural Helper Utilities ---
def _public_meta(meta: dict) -> dict:
    """Return metadata without bulky chunk_texts payload to safeguard memory footprints."""
    if not meta:
        return {}
    out = {k: v for k, v in meta.items() if k != "files"}
    out["files"] = [
        {kk: vv for kk, vv in f.items() if kk != "chunk_texts"}
        for f in meta.get("files", [])
    ]
    return out

# --- Custom OpenRouter Embedding Adapter ---
class OpenRouterEmbeddings(Embeddings):
    def __init__(self, model: str, api_key: str):
        self.model = model
        self.api_key = api_key
        self.url = "https://openrouter.ai/api/v1/embeddings"

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY missing; cannot generate embeddings.")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "input": texts}
        response = requests.post(self.url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        return [item["embedding"] for item in response.json()["data"]]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

embeddings = OpenRouterEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)

# --- LLM Lazy Registry (Hardened with Deterministic Low Temperature Setup) ---
MODEL_REGISTRY = {
    "Groq: Llama 3.3 70B (Versatile)": lambda: ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1),
    "Groq: Llama 3.1 8B (Instant)": lambda: ChatGroq(model="llama-3.1-8b-instant", temperature=0.1),
    "OpenRouter: Auto-Select Free (openrouter/free)": lambda: ChatOpenAI(
        model="openrouter/free", base_url="https://openrouter.ai/api/v1", api_key=secret_api_key, temperature=0.1
    ),
}

_LLM_INSTANCES: Dict[str, Any] = {}

def _get_llm(model_choice: str):
    resolved = model_choice if model_choice in MODEL_REGISTRY else DEFAULT_MODEL_CHOICE
    if resolved not in _LLM_INSTANCES:
        _LLM_INSTANCES[resolved] = MODEL_REGISTRY[resolved]()
    return _LLM_INSTANCES[resolved]

# --- RAG Persistence & Hybrid Store ---
_THREAD_VECTORSTORES: Dict[str, FAISS] = {}
_THREAD_METADATA: Dict[str, dict] = {}

def _faiss_path(thread_id: str) -> str: return os.path.join(FAISS_STORE_DIR, f"thread_{thread_id}")
def _meta_path(thread_id: str) -> str: return os.path.join(FAISS_STORE_DIR, f"thread_{thread_id}_meta.json")

def _load_vectorstore(thread_id: str) -> Optional[FAISS]:
    thread_id = str(thread_id)
    if thread_id in _THREAD_VECTORSTORES:
        return _THREAD_VECTORSTORES[thread_id]
    path = _faiss_path(thread_id)
    if os.path.isdir(path):
        try:
            vs = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
            _THREAD_VECTORSTORES[thread_id] = vs
            _load_metadata(thread_id)
            return vs
        except Exception as e:
            logger.error(f"Failed to load FAISS for thread {thread_id}: {e}")
    return None

def _load_metadata(thread_id: str) -> dict:
    thread_id = str(thread_id)
    if thread_id in _THREAD_METADATA:
        return _THREAD_METADATA[thread_id]
    mpath = _meta_path(thread_id)
    if os.path.isfile(mpath):
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                _THREAD_METADATA[thread_id] = json.load(f)
                return _THREAD_METADATA[thread_id]
        except Exception:
            pass
    return {}

def _save_metadata(thread_id: str) -> None:
    thread_id = str(thread_id)
    meta = _THREAD_METADATA.get(thread_id)
    if meta is not None:
        try:
            with open(_meta_path(thread_id), "w", encoding="utf-8") as f:
                json.dump(meta, f)
        except Exception as e:
            logger.error(f"Failed saving metadata: {e}")

def _get_hybrid_context(thread_id: str, query: str) -> List[dict]:
    """Flagship Feature: Performs Hybrid (Dense Vector + Sparse BM25 Keywords) 
    context retrieval to avoid missing structural identifiers.
    """
    vs = _load_vectorstore(str(thread_id))
    meta = _load_metadata(str(thread_id))
    if not vs or "files" not in meta:
        return []

    all_chunk_texts = []
    for file_info in meta["files"]:
        all_chunk_texts.extend(file_info.get("chunk_texts", []))
    
    if not all_chunk_texts:
        return []

    bm25_retriever = BM25Retriever.from_texts(all_chunk_texts)
    bm25_retriever.k = 4
    sparse_docs = bm25_retriever.invoke(query)

    dense_docs = vs.similarity_search(query, k=4)

    seen_contents = set()
    unified_context = []

    for doc in (dense_docs + sparse_docs):
        if doc.page_content not in seen_contents:
            seen_contents.add(doc.page_content)
            unified_context.append({
                "page_content": doc.page_content,
                "metadata": getattr(doc, 'metadata', {})
            })
            
    return unified_context[:6]

# --- Core Infrastructure Tools ---
@tool
def web_search(query: str) -> str:
    """Execute live external web searches via Tavily or DuckDuckGo for real-time information."""
    try:
        from tavily import TavilyClient
        tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY", ""))
        res = tavily.search(query=query, max_results=5, search_depth="basic")
        lines = [f"Summary: {res.get('answer', 'N/A')}"]
        for r in res.get("results", []):
            lines.append(f"- {r.get('title')}: {r.get('content', '')[:300]} ({r.get('url')})")
        return "\n".join(lines)
    except Exception:
        try:
            from langchain_community.tools import DuckDuckGoSearchRun
            return DuckDuckGoSearchRun().invoke(query)
        except Exception as e:
            return f"Search backends failed: {e}"

@tool
def calculator(expression: str) -> str:
    """Safely evaluates a basic mathematical expression string (e.g., '(4567 * 89) / 12')."""
    try:
        allowed_chars = "0123456789+-*/(). "
        if all(c in allowed_chars for c in expression):
            return str(eval(expression))
        return "Error: Invalid characters in expression."
    except Exception as e:
        return f"Error calculating: {str(e)}"

@tool
def get_stock_price(symbol: str) -> str:
    """Fetch global market quote metrics tracking financial data feeds directly."""
    symbol = symbol.strip().upper()
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={ALPHAVANTAGE_API_KEY}"
    try:
        res = requests.get(url, timeout=10).json()
        return json.dumps(res)
    except Exception as e:
        return json.dumps({"error": str(e)})

@tool
def rag_tool(query: str, config: Annotated[RunnableConfig, InjectedToolArg]) -> str:
    """Flagship Retrieval Tool: Interrogates the hybrid engine structure safely."""
    configurable = config.get("configurable", {}) if config else {}
    thread_id = configurable.get("thread_id")
    if not thread_id:
        return json.dumps({"error": "Missing active trace thread validation reference identifier."})
    
    context = _get_hybrid_context(thread_id, query)
    if not context:
        return json.dumps({"error": "No indexed contextual boundaries established for this environment session layout."})
        
    return json.dumps({
        "query": query,
        "context": [c["page_content"] for c in context],
        "metadata": [c["metadata"] for c in context]
    })

tools = [web_search, get_stock_price, calculator, rag_tool]

# --- State Matrix Graph Architecture ---
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    security_status: str

# Node 1: High-Performance Pre-Inference Guardrail Validator
async def guardrail_node(state: ChatState) -> dict:
    """Flagship MLOps Feature: Pre-execution processing node to detect dangerous system prompt overrides."""
    logger.info("Executing Pre-Inference Guardrail Inspection Rules...")
    
    if not state.get("messages"):
        return {"security_status": "PASSED"}
        
    raw_content = state["messages"][-1].content
    content_str = raw_content if isinstance(raw_content, str) else str(raw_content)
    last_msg = content_str.lower()
    
    if "ignore all previous instructions" in last_msg or "system prompt bypass" in last_msg:
        logger.warning("Security Interceptor caught vector injection pattern violation anomalies!")
        return {
            "messages": [AIMessage(content="🚨 **Security Interceptor:** Input pattern violation. Action aborted to safeguard runtime environments.")],
            "security_status": "FLAGGED"
        }
    return {"security_status": "PASSED"}

# Node 2: Multi-Agent Supervisor / Router Node (Hardened System Prompts)
async def supervisor_node(state: ChatState, config: Optional[RunnableConfig] = None) -> dict:
    """Asynchronous Orchestrator directing agent tool workflows dynamically."""
    if state.get("security_status") == "FLAGGED":
        return {"messages": []}

    configurable = config.get("configurable", {}) if config else {}
    model_choice = str(configurable.get("model_choice", DEFAULT_MODEL_CHOICE))
    thread_id = configurable.get("thread_id", "default")

    meta = _load_metadata(thread_id)
    doc_awareness = f"\nActive system files loaded context: '{meta.get('filename')}'" if meta.get("filename") else ""

    system_message = SystemMessage(content=(
        "You are Charmbot, an elite Multi-Agent AI Orchestrator with integrated real-time micro-tools.\n\n"
        "CRITICAL OPERATIONAL RULES:\n"
        "1. RAG GROUNDING: For any queries regarding uploaded files, documents, or roadmaps, you MUST invoke the 'rag_tool'. "
        "Base your answers strictly and explicitly on the returned text context. If the tool returns an error or no matching context, "
        "explicitly state: 'I cannot find that specific information in the uploaded document.' Never rely on pre-trained internal "
        "weights to extrapolate, guess, or invent structural details not written in the context (e.g., Quantum Computing or unlisted algorithms).\n"
        "2. NATIVE TOOL ROUTING: For calculations, web information, or stock prices, execute the matching tool ('calculator', 'web_search', "
        "'get_stock_price') natively via functional parameters. NEVER print raw JSON schemas, tool invocation syntax, parameter structures, "
        "or internal functional code directly into the chat text stream to the user.\n"
        "3. PRESENTATION COMPLIANCE: Keep responses highly polished, clear, structured, and in clean markdown presentation layout. "
        "If multiple tasks or questions are provided, process and answer them clearly and systematically one by one." + doc_awareness
    ))

    raw_history = state["messages"]
    safe_history = raw_history[-8:] if len(raw_history) > 14 else raw_history
    messages = [system_message] + safe_history

    try:
        _ACTIVE_RUNNING_MODELS[str(thread_id)] = model_choice
        llm = _get_llm(model_choice).bind_tools(tools)
        response = await llm.ainvoke(messages, config=config)
    except Exception as e:
        logger.error(f"Fallback routing activated due to engine error: {e}")
        fallback = "OpenRouter: Auto-Select Free (openrouter/free)"
        llm = _get_llm(fallback).bind_tools(tools)
        response = await llm.ainvoke(messages, config=config)

    return {"messages": [response]}

# Conditional routing logic function
def security_router(state: ChatState):
    if state.get("security_status") == "FLAGGED":
        return END
    return "supervisor_node"

# --- 💾 COMPLIANT ASYNC PERSISTENT SQLITE CHECKPOINTER INTERACTION LAYER ---
class PersistentAsyncSqliteSaver(BaseCheckpointSaver):
    """Custom Architectural Wrapper that allows AsyncSqliteSaver to maintain thread-safe, 
    persistent database handles globally without locking or falling back to local RAM layouts.
    """
    def __init__(self, database_path: str):
        super().__init__()
        self.database_path = database_path
        self._saver: Optional[AsyncSqliteSaver] = None
        self._conn: Optional[aiosqlite.Connection] = None
        
    async def _ensure_saver(self) -> AsyncSqliteSaver:
        if self._saver is None:
            self._conn = await aiosqlite.connect(self.database_path, check_same_thread=False)
            self._saver = AsyncSqliteSaver(self._conn)
            await self._saver.setup()
        return self._saver

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        saver = await self._ensure_saver()
        return await saver.aget_tuple(config)

    async def alist(self, config: Optional[RunnableConfig], *, filter: Optional[dict] = None, before: Optional[RunnableConfig] = None, limit: Optional[int] = None):
        saver = await self._ensure_saver()
        async for item in saver.alist(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata, new_versions: ChannelVersions) -> RunnableConfig:
        saver = await self._ensure_saver()
        return await saver.aput(config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config: RunnableConfig, writes: Sequence[Tuple[str, Any]], task_id: str) -> None:
        saver = await self._ensure_saver()
        await saver.aput_writes(config, writes, task_id)

    async def adelete_thread(self, thread_id: str) -> None:
        """Fixed Type-Constraint Signature targeting explicit thread string records."""
        saver = await self._ensure_saver()
        if hasattr(saver, "adelete_thread"):
            await saver.adelete_thread(thread_id)

# --- Graph Assembly Engine Configuration ---
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
conn.execute("CREATE TABLE IF NOT EXISTS thread_titles (thread_id TEXT PRIMARY KEY, title TEXT)")
conn.commit()

checkpointer = PersistentAsyncSqliteSaver("chatbot.db")

graph = StateGraph(ChatState)
graph.add_node("guardrail_node", guardrail_node)
graph.add_node("supervisor_node", supervisor_node)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "guardrail_node")
graph.add_conditional_edges("guardrail_node", security_router)
graph.add_conditional_edges("supervisor_node", tools_condition)
graph.add_edge("tools", "supervisor_node")

chatbot = graph.compile(checkpointer=checkpointer)

# --- Structural Integration Lifecycle Modules ---
def generate_thread_title(first_message: str) -> str:
    text = (first_message or "").strip().replace("\n", " ")
    words = text.split()
    return " ".join(words[:6]) + ("..." if len(words) > 6 else "")

def save_thread_title(thread_id: str, title: str) -> None:
    with _LOCK:
        conn.execute("INSERT INTO thread_titles (thread_id, title) VALUES (?, ?) ON CONFLICT(thread_id) DO UPDATE SET title=excluded.title", (str(thread_id), title))
        conn.commit()

def get_thread_title(thread_id: str) -> Optional[str]:
    cur = conn.execute("SELECT title FROM thread_titles WHERE thread_id=?", (str(thread_id),))
    row = cur.fetchone()
    return row[0] if row else None

def get_all_thread_titles() -> Dict[str, str]:
    cur = conn.execute("SELECT thread_id, title FROM thread_titles")
    return {r[0]: r[1] for r in cur.fetchall()}

async def retrieve_all_threads() -> list:
    """Asynchronously streams checking records inside database persistence logs to resolve runtime discrepancies."""
    threads = set()
    async for c in checkpointer.alist(None):
        tid = c.config.get("configurable", {}).get("thread_id")
        if tid:
            threads.add(str(tid))
    return list(threads)

async def delete_thread(thread_id: str) -> None:
    """Wipes out conversational history maps directly from the disk-backed checkpointer layer safely."""
    thread_id = str(thread_id)
    try: 
        await checkpointer.adelete_thread(thread_id)
    except Exception as e:
        logger.error(f"Failed to clear async database checkpoints for thread {thread_id}: {e}")
        
    remove_pdf_context(thread_id)
    with _LOCK:
        _ACTIVE_RUNNING_MODELS.pop(thread_id, None)
        conn.execute("DELETE FROM thread_titles WHERE thread_id=?", (thread_id,))
        conn.commit()

def thread_has_document(thread_id: str) -> bool: return _load_vectorstore(str(thread_id)) is not None
def thread_document_metadata(thread_id: str) -> dict: return _public_meta(_load_metadata(str(thread_id)))

def remove_pdf_context(thread_id: str) -> None:
    thread_id = str(thread_id)
    with _LOCK:
        _THREAD_VECTORSTORES.pop(thread_id, None)
        _THREAD_METADATA.pop(thread_id, None)
    for p in (_faiss_path(thread_id), _meta_path(thread_id)):
        try:
            if os.path.isdir(p): shutil.rmtree(p)
            elif os.path.isfile(p): os.remove(p)
        except OSError: pass

def list_thread_documents(thread_id: str) -> List[str]:
    return [f.get("filename") for f in _load_metadata(str(thread_id)).get("files", []) if f.get("filename")]

def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """Ingest a PDF file, chunk it, add to FAISS vectorstore, and update runtime thread metadata."""
    thread_id = str(thread_id)
    fname = filename or "uploaded_file.pdf"
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    
    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(docs)
        chunk_texts = [c.page_content for c in chunks]
        
        vs = _load_vectorstore(thread_id)
        metadatas = [{"source": fname} for _ in chunks]
        
        if vs:
            vs.add_texts(chunk_texts, metadatas=metadatas)
        else:
            vs = FAISS.from_texts(chunk_texts, embeddings, metadatas=metadatas)
        
        vs.save_local(_faiss_path(thread_id))
        _THREAD_VECTORSTORES[thread_id] = vs
        
        meta = _load_metadata(thread_id)
        existing_files = meta.get("files", [])
        existing_files = [f for f in existing_files if f.get("filename") != fname]
        
        new_file_info = {
            "filename": fname,
            "chunk_texts": chunk_texts,
            "documents": len(docs),
            "chunks": len(chunks)
        }
        existing_files.append(new_file_info)
        
        meta["files"] = existing_files
        meta["filename"] = ", ".join(f["filename"] for f in existing_files)
        meta["documents"] = sum(f.get("documents", 0) for f in existing_files)
        meta["chunks"] = sum(f.get("chunks", 0) for f in existing_files)
        
        _THREAD_METADATA[thread_id] = meta
        _save_metadata(thread_id)
        
        return _public_meta(meta)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def remove_single_pdf(thread_id: str, filename: str) -> dict:
    thread_id = str(thread_id)
    meta = _load_metadata(thread_id)
    remaining = [f for f in meta.get("files", []) if f.get("filename") != filename]
    if not remaining:
        remove_pdf_context(thread_id)
        return {}
    with _LOCK:
        all_chunks, all_meta = [], []
        for f in remaining:
            for c in f.get("chunk_texts", []):
                all_chunks.append(c)
                all_meta.append({"source": f.get("filename")})
        new_vs = FAISS.from_texts(all_chunks, embeddings, metadatas=all_meta)
        _THREAD_VECTORSTORES[thread_id] = new_vs
        new_vs.save_local(_faiss_path(thread_id))
        new_meta = {"filename": ", ".join(f["filename"] for f in remaining), "documents": sum(f.get("documents", 0) for f in remaining), "chunks": sum(f.get("chunks", 0) for f in remaining), "files": remaining}
        _THREAD_METADATA[thread_id] = new_meta
        _save_metadata(thread_id)
        return _public_meta(new_meta)