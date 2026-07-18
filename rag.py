import uuid
import requests
import json
import streamlit as st

# When deploying, you'll change this to your Render URL (e.g., "https://charmbot-api.onrender.com")
API_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL_CHOICE = "Groq: Llama 3.3 70B (Versatile)"
MODEL_REGISTRY_KEYS = [
    "Groq: Llama 3.3 70B (Versatile)", 
    "Groq: Llama 3.1 8B (Instant)", 
    "OpenRouter: Auto-Select Free (openrouter/free)"
]

# ============================================================
# Page config & Styles (Keep your existing CSS here)
# ============================================================
st.set_page_config(page_title="Charmbot", page_icon="🤖", layout="wide", initial_sidebar_state="expanded")

# ... (Keep your CSS styling block here) ...

# ============================================================
# Helpers
# ============================================================
def generate_thread_id() -> str:
    return str(uuid.uuid4())

def _new_blank_thread() -> str:
    tid = generate_thread_id()
    st.session_state.thread_id = tid
    st.session_state.message_history = []
    st.session_state.staged_pdfs = {}
    st.session_state.last_failed_prompt = None
    return tid

def current_thread_has_messages() -> bool:
    return len(st.session_state.get("message_history", [])) > 0

# ============================================================
# Session init
# ============================================================
if "thread_id" not in st.session_state: st.session_state.thread_id = generate_thread_id()
if "message_history" not in st.session_state: st.session_state.message_history = []
if "staged_pdfs" not in st.session_state: st.session_state.staged_pdfs = {}
if "model_choice" not in st.session_state: st.session_state.model_choice = DEFAULT_MODEL_CHOICE
if "last_failed_prompt" not in st.session_state: st.session_state.last_failed_prompt = None
if "uploader_key" not in st.session_state: st.session_state.uploader_key = 0
if "pending_prompt" not in st.session_state: st.session_state.pending_prompt = None
if "stop_flag" not in st.session_state: st.session_state.stop_flag = False

thread_key = str(st.session_state.thread_id)

# Fetch current API data
try:
    threads_data = requests.get(f"{API_URL}/threads").json()
    known_threads = threads_data.get("threads", [])
    titles = threads_data.get("titles", {})
except:
    known_threads = []
    titles = {}

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("### 🤖 Charmbot")
    st.divider()

    if st.button("➕ New Chat", use_container_width=True):
        if current_thread_has_messages():
            _new_blank_thread()
            st.rerun()
        else:
            st.toast("Send at least one message before starting a new chat.", icon="💬")

    st.markdown("#### My Chats")
    ordered = list(reversed(known_threads))

    hist_box = st.container(height=380)
    with hist_box:
        if not ordered:
            st.caption("No conversations yet.")
        for tid in ordered:
            title = titles.get(tid) or "Untitled Chat"
            c1, c2 = st.columns([5, 1])
            with c1:
                if st.button(title, key=f"open-{tid}", use_container_width=True):
                    st.session_state.thread_id = tid
                    # Fetch history from API
                    hist_res = requests.get(f"{API_URL}/threads/{tid}/history").json()
                    st.session_state.message_history = hist_res.get("history", [])
                    
                    # Fetch meta from API
                    meta_res = requests.get(f"{API_URL}/threads/{tid}/metadata").json()
                    docs = meta_res.get("documents", [])
                    meta = meta_res.get("metadata", {})
                    st.session_state.staged_pdfs = {meta.get("filename"): meta} if docs else {}
                    st.session_state.last_failed_prompt = None
                    st.rerun()
            with c2:
                if st.button("🗑", key=f"del-{tid}", help="Delete chat"):
                    requests.delete(f"{API_URL}/threads/{tid}")
                    if tid == thread_key:
                        _new_blank_thread()
                    st.rerun()

# ============================================================
# CHAT AREA
# ============================================================
chat_container = st.container()
with chat_container:
    for idx, message in enumerate(st.session_state.message_history):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# ============================================================
# Core generation logic via API Call
# ============================================================
def run_generation(prompt: str):
    st.session_state.message_history.append({"role": "user", "content": prompt})
    with chat_container:
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            steps_box = st.container()
            answer_placeholder = st.empty()
            full_answer = ""
            tool_steps = []

            try:
                # API Streaming Request
                response = requests.post(
                    f"{API_URL}/chat", 
                    json={"thread_id": thread_key, "message": prompt, "model_choice": st.session_state.model_choice},
                    stream=True
                )
                
                for line in response.iter_lines():
                    if st.session_state.get("stop_flag"):
                        break
                    if line:
                        data = json.loads(line.decode('utf-8'))
                        if data["type"] == "tool":
                            label = {
                                "web_search": "🔎 Searching the web…",
                                "rag_tool": "📄 Reading your PDF…",
                                "get_stock_price": "📈 Fetching stock price…",
                                "calculator": "🧮 Calculating…"
                            }.get(data["name"], f"🔧 Using {data['name']}…")
                            
                            if label not in tool_steps:
                                tool_steps.append(label)
                                with steps_box:
                                    st.markdown(f"<div class='model-step'>{label}</div>", unsafe_allow_html=True)
                        elif data["type"] == "content":
                            full_answer += data["content"]
                            answer_placeholder.markdown(full_answer + "▌")
                        elif data["type"] == "error":
                            answer_placeholder.error(f"Error: {data['content']}")

                answer_placeholder.markdown(full_answer if full_answer else "_(stopped)_")
            except Exception as e:
                answer_placeholder.error(f"Connection failed: {e}")

    if full_answer.strip():
        st.session_state.message_history.append({"role": "assistant", "content": full_answer})
        st.session_state.last_failed_prompt = None
    else:
        st.session_state.last_failed_prompt = prompt

    st.session_state.stop_flag = False

# ============================================================
# INPUT SECTION
# ============================================================
# PDF status chips
if st.session_state.staged_pdfs:
    chips = st.container()
    with chips:
        st.markdown("**Indexed documents (ready):**")
        cols = st.columns(max(1, min(4, len(st.session_state.staged_pdfs))))
        for i, (fname, meta) in enumerate(list(st.session_state.staged_pdfs.items())):
            with cols[i % len(cols)]:
                cc1, cc2 = st.columns([4, 1])
                with cc1:
                    st.markdown(f"<span class='pdf-chip'>✅ {fname}</span>", unsafe_allow_html=True)
                with cc2:
                    if st.button("✕", key=f"rmpdf-{fname}", help=f"Remove {fname}"):
                        res = requests.delete(f"{API_URL}/threads/{thread_key}/pdf/{fname}").json()
                        st.session_state.staged_pdfs.pop(fname, None)
                        st.rerun()

ctrl1, ctrl2 = st.columns([1, 1])
with ctrl1:
    st.session_state.model_choice = st.selectbox(
        "Model", options=MODEL_REGISTRY_KEYS, label_visibility="collapsed"
    )
with ctrl2:
    uploaded = st.file_uploader(
        "📎 Attach PDF (optional)", type=["pdf"], accept_multiple_files=True,
        key=f"uploader-{st.session_state.uploader_key}", label_visibility="collapsed"
    )

if uploaded:
    for f in uploaded:
        if f.name not in st.session_state.staged_pdfs:
            with st.status(f"Indexing `{f.name}`…", expanded=False) as box:
                files = {"file": (f.name, f.getvalue(), "application/pdf")}
                data = {"thread_id": thread_key}
                res = requests.post(f"{API_URL}/upload_pdf", files=files, data=data).json()
                
                if res.get("error"):
                    box.update(label=f"❌ {f.name}: {res['error']}", state="error")
                else:
                    st.session_state.staged_pdfs[f.name] = res
                    box.update(label=f"✅ {f.name} indexed", state="complete")

prompt = st.chat_input("Ask about your document or use tools…")

if st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if prompt:
    run_generation(prompt)
    st.rerun()