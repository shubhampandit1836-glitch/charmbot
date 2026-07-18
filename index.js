const API_URL = window.location.origin; // Dynamically binds to your unified FastAPI server instance
let currentThreadId = generateUUID();
let stagedPdfs = {};
let lastFailedPrompt = null;
let messageHistory = [];

window.bgJobs = {};

const chatHistory = document.getElementById('chat-history');
const chatInput = document.getElementById('chat-input');
const pdfUpload = document.getElementById('pdf-upload');
const pdfChips = document.getElementById('pdf-chips');
const threadList = document.getElementById('thread-list');
const sendBtn = document.getElementById('send-btn');
const stopBtn = document.getElementById('stop-btn');
const activeModelCaption = document.getElementById('active-model-caption');
const failedTray = document.getElementById('failed-prompt-tray');
const failedPreview = document.getElementById('failed-prompt-preview');

window.onload = () => {
    applyThemeUI();
    loadSidebar();
    
    // Safety Fallback: Ensure the enter-key handler is bound to the input element
    if (chatInput) {
        chatInput.addEventListener('keydown', handleEnter);
    }
};

// ---- Theme (light / dark) --------------------------------------------------
function currentTheme() {
    return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
}

function applyThemeUI() {
    const theme = currentTheme();
    const btn = document.getElementById('theme-toggle-btn');
    if (btn) btn.innerText = theme === 'dark' ? '☀️' : '🌙';
    document.documentElement.style.colorScheme = theme;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', theme === 'dark' ? '#4338ca' : '#4f46e5');
}

function toggleTheme() {
    const next = currentTheme() === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('charmbot-theme', next); } catch (e) {}
    applyThemeUI();
}

function generateUUID() {
    return crypto.randomUUID();
}

function showToast(msg) {
    const container = document.getElementById('toast-container');
    if (!container) return;
    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.innerText = msg;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 3000);
}

function isMobileViewport() {
    return window.matchMedia('(max-width: 768px)').matches;
}

function toggleSidebarLayout() {
    if (isMobileViewport()) {
        document.body.classList.toggle('sidebar-mobile-open');
    } else {
        document.body.classList.toggle('sidebar-collapsed');
    }
}

function closeMobileSidebar() {
    document.body.classList.remove('sidebar-mobile-open');
}

window.matchMedia('(max-width: 768px)').addEventListener('change', (e) => {
    if (e.matches) {
        document.body.classList.remove('sidebar-collapsed');
    } else {
        document.body.classList.remove('sidebar-mobile-open');
    }
});

function executeNewChatReset() {
    closeMobileSidebar();
    if (messageHistory.length > 0) {
        currentThreadId = generateUUID();
        messageHistory = [];
        stagedPdfs = {};
        lastFailedPrompt = null;
        chatHistory.innerHTML = "";
        if (failedTray) failedTray.classList.add('hidden');
        renderPdfChips();
        updateActiveModelDisplay("Idle");
        setInputLocked(false); // Fix: Explicitly unlock inputs for the new idle thread
        loadSidebar();
        showToast("✨ Started a new conversation thread.");
    } else {
        showToast("💬 Send at least one message before starting a new chat.");
    }
}

async function loadSidebar() {
    try {
        const res = await fetch(`${API_URL}/threads`);
        const data = await res.json();
        if (!threadList) return;
        threadList.innerHTML = "";

        data.threads.reverse().forEach(tid => {
            const title = data.titles[tid] || "Untitled Chat";
            const isCurrent = tid === currentThreadId;
            const streamingIndicator = (window.bgJobs[tid] && window.bgJobs[tid].running) ? " ⏳" : "";

            const div = document.createElement('div');
            div.className = `thread-item ${isCurrent ? 'active-thread' : ''}`;
            div.innerHTML = `
                <span class="thread-title" role="button" tabindex="0" onclick="switchThread('${tid}')" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();switchThread('${tid}')}">${title}${streamingIndicator}</span>
                <button class="delete-btn" aria-label="Delete chat" title="Delete chat" onclick="deleteThread('${tid}', event)">🗑</button>
            `;
            threadList.appendChild(div);
        });
    } catch (err) {
        console.error("Failed syncing side historical indices:", err);
    }
}

async function switchThread(tid) {
    closeMobileSidebar();
    currentThreadId = tid;
    chatHistory.innerHTML = "";
    stagedPdfs = {};
    if (failedTray) failedTray.classList.add('hidden');

    try {
        const histRes = await fetch(`${API_URL}/threads/${tid}/history`);
        const histData = await histRes.json();
        messageHistory = histData.history || [];

        const metaRes = await fetch(`${API_URL}/threads/${tid}/metadata`);
        const metaData = await metaRes.json();
        updateActiveModelDisplay(metaData.active_model || "Idle");

        if (metaData.metadata && metaData.metadata.filename) {
            metaData.metadata.filename.split(',').forEach(n => stagedPdfs[n.trim()] = true);
        }
        renderPdfChips();
    } catch (err) {
        console.error("Error running thread metadata synchronization payload:", err);
    }

    messageHistory.forEach(msg => {
        appendMessageBlock(msg.role, msg.content);
    });

    if (window.bgJobs[tid]) {
        const job = window.bgJobs[tid];

        const chainContainer = document.createElement('div');
        chainContainer.className = 'chain-container';
        chatHistory.appendChild(chainContainer);
        job.chainSteps.forEach(step => appendChainStepNode(chainContainer, step));

        if (job.running) {
            window.activeAssistantBox = appendMessageBlock('assistant', job.fullAnswer);
            appendLoadingIndicatorNode();
            setInputLocked(true);
        } else {
            if (job.fullAnswer.trim() === "") displayFailurePanel(job.prompt);
            setInputLocked(false);
        }
    } else {
        setInputLocked(false);
    }

    loadSidebar();
}

async function deleteThread(tid, event) {
    event.stopPropagation();
    if (window.bgJobs[tid] && window.bgJobs[tid].running) {
        window.bgJobs[tid].controller.abort();
    }
    await fetch(`${API_URL}/threads/${tid}`, { method: 'DELETE' });
    if (tid === currentThreadId) {
        currentThreadId = generateUUID();
        messageHistory = [];
        stagedPdfs = {};
        lastFailedPrompt = null;
        chatHistory.innerHTML = "";
        if (failedTray) failedTray.classList.add('hidden');
        renderPdfChips();
        updateActiveModelDisplay("Idle");
    }
    loadSidebar();
}

function updateActiveModelDisplay(modelName) {
    if (activeModelCaption) {
        activeModelCaption.innerText = `Active model: ${modelName}`;
    }
}

if (pdfUpload) {
    pdfUpload.addEventListener('change', async (e) => {
        const files = Array.from(e.target.files);
        if (files.length === 0) return;

        // Fix: Guard to block modifications only if the current thread is generating
        if (isThreadRunning(currentThreadId)) {
            showToast("⏳ Cannot upload files while this thread is generating a response.");
            pdfUpload.value = "";
            return;
        }

        chatInput.disabled = true;
        sendBtn.disabled = true;
        pdfUpload.disabled = true;
        pdfUpload.parentElement.classList.add('disabled-state');
        const originalPlaceholder = chatInput.placeholder;
        chatInput.placeholder = "Please wait, indexing document...";

        for (const file of files) {
            if (stagedPdfs[file.name]) continue;

            const chipId = `uploading-${generateUUID().substring(0, 6)}`;
            const tempChip = document.createElement('div');
            tempChip.className = 'pdf-chip';
            tempChip.id = chipId;
            tempChip.innerHTML = `⏳ Indexing ${file.name}...`;
            if (pdfChips) pdfChips.appendChild(tempChip);

            const formData = new FormData();
            formData.append('file', file);
            formData.append('thread_id', currentThreadId);

            try {
                const res = await fetch(`${API_URL}/upload_pdf`, { method: 'POST', body: formData });
                const data = await res.json();
                
                const targetElement = document.getElementById(chipId);
                if (targetElement) targetElement.remove();

                if (!data.error) {
                    stagedPdfs[file.name] = true;
                    showToast(`✅ Indexed successfully: ${file.name}`);
                } else {
                    showToast(`❌ Parse exception: ${data.error}`);
                }
            } catch (err) {
                const targetElement = document.getElementById(chipId);
                if (targetElement) targetElement.remove();
                showToast(`❌ Target system binary ingest failure error.`);
            }
        }

        pdfUpload.disabled = false;
        pdfUpload.parentElement.classList.remove('disabled-state');
        if (isThreadRunning(currentThreadId)) {
            setInputLocked(true);
        } else {
            chatInput.disabled = false;
            sendBtn.disabled = false;
            chatInput.placeholder = originalPlaceholder;
        }

        pdfUpload.value = "";
        renderPdfChips();
    });
}

function renderPdfChips() {
    if (!pdfChips) return;
    pdfChips.innerHTML = "";
    Object.keys(stagedPdfs).forEach(fname => {
        const chip = document.createElement('div');
        chip.className = 'pdf-chip';
        chip.innerHTML = `✅ ${fname} <span class="rm-pdf" onclick="removeIndexedPdf('${fname}')">✕</span>`;
        pdfChips.appendChild(chip);
    });
}

async function removeIndexedPdf(fname) {
    // Fix: Guard to block deletions only if the current thread is generating
    if (isThreadRunning(currentThreadId)) {
        showToast("⏳ Cannot delete files while this thread is generating a response.");
        return;
    }
    try {
        await fetch(`${API_URL}/threads/${currentThreadId}/pdf/${fname}`, { method: 'DELETE' });
        
        const formData = new FormData();
        formData.append('filename', fname);
        await fetch(`${API_URL}/threads/${currentThreadId}/log_removal`, {
            method: 'POST',
            body: formData
        });

        delete stagedPdfs[fname];
        renderPdfChips();
        showToast(`Logged removal of document reference context: ${fname}`);
        
        switchThread(currentThreadId);
    } catch (err) {
        console.error("Error logging context deletion:", err);
    }
}

function appendChainStepNode(containerElement, textLabel) {
    const step = document.createElement('div');
    step.className = 'chain-step';
    step.innerText = textLabel;
    containerElement.appendChild(step);
    chatHistory.scrollTop = chatHistory.scrollHeight;
}

function appendLoadingIndicatorNode() {
    removeLoadingIndicatorNode();
    const loader = document.createElement('div');
    loader.className = 'loading-indicator';
    loader.id = 'live-pulsing-loading-indicator';
    loader.innerHTML = `AI Is Thinking <span class="pulse-dot"></span><span class="pulse-dot"></span><span class="pulse-dot"></span>`;
    chatHistory.appendChild(loader);
    chatHistory.scrollTop = chatHistory.scrollHeight;
}

function removeLoadingIndicatorNode() {
    const existingLoader = document.getElementById('live-pulsing-loading-indicator');
    if (existingLoader) existingLoader.remove();
}

function appendMessageBlock(role, content) {
    const wrapper = document.createElement('div');
    wrapper.className = `message-wrapper ${role}-wrap`;

    const msgDiv = document.createElement('div');
    msgDiv.className = `message msg-${role}`;
    msgDiv.innerHTML = content.replace(/\n/g, '<br>');
    wrapper.appendChild(msgDiv);

    if (role === 'assistant') {
        const copyBtn = document.createElement('button');
        copyBtn.className = 'copy-btn';
        copyBtn.innerText = '📋 Copy Response';
        copyBtn.onclick = () => {
            navigator.clipboard.writeText(msgDiv.innerText);
            copyBtn.innerText = '✅ Copied!';
            setTimeout(() => copyBtn.innerText = '📋 Copy Response', 2000);
        };
        wrapper.appendChild(copyBtn);
    }

    chatHistory.appendChild(wrapper);
    chatHistory.scrollTop = chatHistory.scrollHeight;
    return msgDiv;
}

function isThreadRunning(tid) {
    return !!(window.bgJobs[tid] && window.bgJobs[tid].running);
}

function setInputLocked(locked) {
    if (locked) {
        chatInput.value = "";
        chatInput.disabled = true;
        chatInput.blur();
        sendBtn.disabled = true;
        sendBtn.classList.add('hidden');
        if (stopBtn) stopBtn.classList.remove('hidden');
        chatInput.placeholder = "Generating response… press Stop to interrupt.";
    } else {
        chatInput.disabled = false;
        sendBtn.disabled = false;
        sendBtn.classList.remove('hidden');
        if (stopBtn) stopBtn.classList.add('hidden');
        chatInput.placeholder = "Ask about your document or use tools...";
    }
}

function toggleConsoleInputState(isStreaming) {
    setInputLocked(isStreaming);
}

function handleEnter(e) {
    if (e.key !== 'Enter') return;
    if (isThreadRunning(currentThreadId)) return;
    sendMessage();
}

function abortActiveStream() {
    if (window.bgJobs[currentThreadId] && window.bgJobs[currentThreadId].running) {
        window.bgJobs[currentThreadId].controller.abort();
    }
}

function displayFailurePanel(failedPromptText) {
    lastFailedPrompt = failedPromptText;
    if (failedPreview) failedPreview.innerText = failedPromptText;
    if (failedTray) failedTray.classList.remove('hidden');
}

function executePromptRetry() {
    if (!lastFailedPrompt) return;
    chatInput.value = lastFailedPrompt;
    if (failedTray) failedTray.classList.add('hidden');
    lastFailedPrompt = null;
    sendMessage();
}

function executePromptEdit() {
    if (!lastFailedPrompt) return;
    chatInput.value = lastFailedPrompt;
    if (failedTray) failedTray.classList.add('hidden');
    lastFailedPrompt = null;
    chatInput.focus();
}

async function sendMessage() {
    if (isThreadRunning(currentThreadId)) {
        showToast("⏳ Wait for the current response or press Stop first.");
        return;
    }

    const prompt = chatInput.value.trim();
    if (!prompt) return;

    chatInput.value = "";
    if (failedTray) failedTray.classList.add('hidden');

    messageHistory.push({ role: 'user', content: prompt });
    appendMessageBlock('user', prompt);

    const modelChoiceElement = document.getElementById('model-choice');
    const modelSelected = modelChoiceElement ? modelChoiceElement.value : "default";
    updateActiveModelDisplay(modelSelected);

    const chainContainer = document.createElement('div');
    chainContainer.className = 'chain-container';
    chatHistory.appendChild(chainContainer);

    appendChainStepNode(chainContainer, `🤖 Target Engine Connected: ${modelSelected}`);
    appendChainStepNode(chainContainer, `⚡ Consulting base weight matrices parameters...`);

    const controller = new AbortController();
    const jobID = currentThreadId;

    window.bgJobs[jobID] = {
        controller: controller,
        running: true,
        messages: [...messageHistory],
        chainSteps: [`🤖 Target Engine Connected: ${modelSelected}`, `⚡ Consulting base weight matrices parameters...`],
        fullAnswer: "",
        prompt: prompt
    };

    if (jobID === currentThreadId) {
        toggleConsoleInputState(true);
        window.activeAssistantBox = appendMessageBlock('assistant', "...");
        appendLoadingIndicatorNode();
    }

    loadSidebar();

    try {
        const response = await fetch(`${API_URL}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                thread_id: jobID,
                message: prompt,
                model_choice: modelSelected
            }),
            signal: controller.signal
        });

        if (jobID === currentThreadId) window.activeAssistantBox.innerHTML = "";

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let lineBuffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            lineBuffer += decoder.decode(value, { stream: true });
            const lines = lineBuffer.split('\n');
            lineBuffer = lines.pop();

            for (const line of lines) {
                if (!line.trim()) continue;
                let data;
                try {
                    data = JSON.parse(line);
                } catch (parseErr) {
                    continue;
                }

                if (data.type === 'tool') {
                    const label = {
                        "web_search": "🔎 Action Trace: Running Tavily live web search queries indices...",
                        "rag_tool": "📄 Action Trace: Fetching matching text fragments from FAISS database...",
                        "get_stock_price": "📈 Action Trace: Interrogating active market equity data systems...",
                        "calculator": "🧮 Action Trace: Processing targeted precision calculation rules..."
                    }[data.name] || `🔧 Action Trace: Calling custom tool parameters block: [${data.name}]`;

                    if (!window.bgJobs[jobID].chainSteps.includes(label)) {
                        window.bgJobs[jobID].chainSteps.push(label);
                        if (jobID === currentThreadId) {
                            appendChainStepNode(chainContainer, label);
                        }
                    }
                } 
                else if (data.type === 'content') {
                    window.bgJobs[jobID].fullAnswer += data.content;
                    if (jobID === currentThreadId) {
                        window.activeAssistantBox.innerHTML = window.bgJobs[jobID].fullAnswer.replace(/\n/g, '<br>') + "▌";
                        chatHistory.scrollTop = chatHistory.scrollHeight;
                    }
                }
                else if (data.type === 'error') {
                    window.bgJobs[jobID].fullAnswer += `\n⚠️ ${data.content}`;
                    if (jobID === currentThreadId) {
                        window.activeAssistantBox.innerHTML = window.bgJobs[jobID].fullAnswer.replace(/\n/g, '<br>');
                        chatHistory.scrollTop = chatHistory.scrollHeight;
                    }
                }
            }
        }

        window.bgJobs[jobID].running = false;

        if (window.bgJobs[jobID].fullAnswer.trim() === "") {
            if (jobID === currentThreadId) {
                window.activeAssistantBox.parentElement.remove();
                removeLoadingIndicatorNode();
                displayFailurePanel(prompt);
            }
        } else if (jobID === currentThreadId) {
            messageHistory.push({ role: 'assistant', content: window.bgJobs[jobID].fullAnswer });
            removeLoadingIndicatorNode();
            window.activeAssistantBox.innerHTML = window.bgJobs[jobID].fullAnswer.replace(/\n/g, '<br>');
        }

    } catch (err) {
        console.warn("Aborted active lifecycle query response pipeline context stream catch handled:", err);
        if (window.bgJobs[jobID]) {
            window.bgJobs[jobID].running = false;
            if (jobID === currentThreadId) {
                removeLoadingIndicatorNode();
                if (window.bgJobs[jobID].fullAnswer.trim() === "") {
                    if (window.activeAssistantBox && window.activeAssistantBox.parentElement) {
                        window.activeAssistantBox.parentElement.remove();
                    }
                } else {
                    window.activeAssistantBox.innerHTML = window.bgJobs[jobID].fullAnswer.replace(/\n/g, '<br>');
                    messageHistory.push({ role: 'assistant', content: window.bgJobs[jobID].fullAnswer });
                }
                displayFailurePanel(prompt);
            }
        }
    }

    if (jobID === currentThreadId) {
        toggleConsoleInputState(false);
    }
    loadSidebar();
}