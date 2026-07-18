from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
import logging
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

import langraph_rag_backend as backend

app = FastAPI(title="Charmbot Production API Server Engine")
logger = logging.getLogger("charmbot.api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    thread_id: str
    message: str
    model_choice: str = backend.DEFAULT_MODEL_CHOICE

def _extract_text(content) -> str:
    if isinstance(content, str): return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str): parts.append(block)
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""

# ========================================================
# 🌐 FRONTEND UI ROUTES (Safe Flat-File Serving)
# ========================================================

@app.get("/")
async def serve_ui():
    """Serves the main frontend chatbot web interface"""
    return FileResponse("index.html")

@app.get("/index.js")
async def serve_js():
    """Serves the frontend script logic"""
    return FileResponse("index.js")

@app.get("/index.css")
async def serve_css():
    """Serves the styling layout"""
    return FileResponse("index.css")

@app.get("/health")
def health_check():
    """System health validation diagnostic endpoint"""
    return {"status": "online", "architecture": "async_multi_agent"}

# ========================================================
# 🤖 BACKEND API ENDPOINTS
# ========================================================

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    """Flagship Feature: Asynchronous streaming agent communication layer."""
    try:
        existing_title = backend.get_thread_title(req.thread_id)
        if not existing_title:
            generated_title = backend.generate_thread_title(req.message)
            backend.save_thread_title(req.thread_id, generated_title)
    except Exception as e:
        logger.error(f"Async Title execution skipped: {e}")

    async def event_stream():
        config = RunnableConfig(
            configurable={"thread_id": req.thread_id, "model_choice": req.model_choice}
        )
        try:
            # High Performance Async Graph Streaming Iterator Pass
            async for chunk, meta in backend.chatbot.astream(
                {
                    "messages": [HumanMessage(content=req.message)],
                    "security_status": ""  # Satisfies TypedDict constraint
                }, 
                config=config, 
                stream_mode="messages"
            ):
                if isinstance(chunk, ToolMessage):
                    yield json.dumps({"type": "tool", "name": chunk.name}) + "\n"
                elif isinstance(chunk, AIMessage):
                    # 🛡️ Structural Guardrail: Check if chunk contains tool_calls configurations natively
                    if hasattr(chunk, "tool_calls") and chunk.tool_calls:
                        continue
                    if hasattr(chunk, "additional_kwargs") and "tool_calls" in chunk.additional_kwargs:
                        continue
                    
                    text = _extract_text(chunk.content)
                    
                    # 🛡️ Inline Parser Defense: Catch text that explicitly mimics raw structural JSON parameters
                    stripped_text = text.strip()
                    if stripped_text.startswith("{") and ("operation" in stripped_text or "symbol" in stripped_text or "query" in stripped_text):
                        continue
                        
                    if text:
                        yield json.dumps({"type": "content", "content": text}) + "\n"
        except Exception as e:
            logger.error(f"Streaming execution fault occurred: {e}")
            yield json.dumps({"type": "error", "content": str(e)}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")

@app.post("/threads/{thread_id}/log_removal")
async def log_removal_endpoint(thread_id: str, filename: str = Form(...)):
    """Logs file removal states directly into the asynchronous checkpointer engine."""
    config = RunnableConfig(configurable={"thread_id": thread_id})
    removal_note = f"[System Alert: User removed '{filename}'. Erase related tokens from direct local execution memories.]"
    await backend.chatbot.aupdate_state(config, {"messages": [SystemMessage(content=removal_note)]})
    return {"status": "logged"}

@app.post("/upload_pdf")
async def upload_pdf_endpoint(thread_id: str = Form(...), file: UploadFile = File(...)):
    contents = await file.read()
    return backend.ingest_pdf(contents, thread_id=thread_id, filename=file.filename)

@app.get("/threads")
async def get_threads():
    """Asynchronously fetches persisted database threads to safely avoid execution locking."""
    return {"threads": await backend.retrieve_all_threads(), "titles": backend.get_all_thread_titles()}

@app.get("/threads/{thread_id}/history")
async def get_history(thread_id: str):
    """Asynchronously interrogates LangGraph checkpoint state history loops."""
    state = await backend.chatbot.aget_state(config=RunnableConfig(configurable={"thread_id": thread_id}))
    msgs = state.values.get("messages", []) if state.values else []
    history = [
        {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content}
        for m in msgs if isinstance(m, (HumanMessage, AIMessage)) and isinstance(m.content, str) and m.content.strip()
    ]
    return {"history": history}

@app.get("/threads/{thread_id}/metadata")
def get_metadata(thread_id: str):
    return {
        "documents": backend.list_thread_documents(thread_id),
        "metadata": backend.thread_document_metadata(thread_id),
        "active_model": backend.get_active_model(thread_id)
    }

@app.delete("/threads/{thread_id}")
async def delete_thread_endpoint(thread_id: str):
    """Asynchronously purges structural graph runtime history mappings from the database file."""
    await backend.delete_thread(thread_id)
    return {"status": "deleted"}

@app.delete("/threads/{thread_id}/pdf/{filename}")
def remove_pdf_endpoint(thread_id: str, filename: str):
    return {"status": "removed", "new_metadata": backend.remove_single_pdf(thread_id, filename)}

# ========================================================
# 🚀 DIRECT LOCAL APPLICATION RUNNER
# ========================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)