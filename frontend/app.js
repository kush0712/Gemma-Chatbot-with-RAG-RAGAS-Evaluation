/**
 * app.js
 * BarPal — Local-First Legal Counsel Frontend
 * Handles: upload polling, document library & active filter, SSE streaming chat,
 * copy actions, slide-over source inspection, and RAGAS evaluation.
 */

const API = window.location.origin;

// ── DOM References ────────────────────────────────────────────────────────────
const sidebar          = document.getElementById('sidebar');
const sidebarToggle    = document.getElementById('sidebarToggle');
const topbarMenu       = document.getElementById('topbarMenu');
const topbarModel      = document.getElementById('topbarModel');
const themeToggle      = document.getElementById('themeToggle');
const newChatBtn       = document.getElementById('newChatBtn');
const uploadZone       = document.getElementById('uploadZone');
const fileInput        = document.getElementById('fileInput');
const browseBtn        = document.getElementById('browseBtn');
const uploadProgress   = document.getElementById('uploadProgress');
const progressBar      = document.getElementById('progressBar');
const progressText     = document.getElementById('progressText');
const docList          = document.getElementById('docList');
const docCount         = document.getElementById('docCount');
const docFilter        = document.getElementById('docFilter');
const chatArea         = document.getElementById('chatArea');
const welcomeScreen    = document.getElementById('welcomeScreen');
const questionInput    = document.getElementById('questionInput');
const sendBtn          = document.getElementById('sendBtn');
const clearChatBtn     = document.getElementById('clearChatBtn');
const statusDot        = document.getElementById('statusDot');
const statusText       = document.getElementById('statusText');
const toast            = document.getElementById('toast');

// Slide-over Source Drawer
const sourceModal      = document.getElementById('sourceModal');
const sourceModalTitle = document.getElementById('sourceModalTitle');
const sourceModalMeta  = document.getElementById('sourceModalMeta');
const sourceModalBody  = document.getElementById('sourceModalBody');
const sourceModalClose = document.getElementById('sourceModalClose');

// Evaluation
const tabChat          = document.getElementById('tabChat');
const tabEval          = document.getElementById('tabEval');
const panelChat        = document.getElementById('panelChat');
const panelEval        = document.getElementById('panelEval');
const evalScopeNote    = document.getElementById('evalScopeNote');
const evalQuestion     = document.getElementById('evalQuestion');
const evalBtn          = document.getElementById('evalBtn');
const evalResults      = document.getElementById('evalResults');
const evalLoading      = document.getElementById('evalLoading');
const metricCards      = document.getElementById('metricCards');
const overallPct       = document.getElementById('overallPct');
const ringProgress     = document.getElementById('ringProgress');
const evalAnswerBox    = document.getElementById('evalAnswerBox');
const evalSources      = document.getElementById('evalSources');

// ── State ─────────────────────────────────────────────────────────────────────
let documents      = [];
let chatHistory    = [];
let conversationId = createUuid();
let isLoading      = false;
let toastTimeout   = null;

function createUuid() {
  if (window.crypto && typeof window.crypto.randomUUID === 'function') {
    return window.crypto.randomUUID();
  }
  return 'conv-' + Date.now() + '-' + Math.random().toString(36).slice(2, 10);
}

// ── Init ──────────────────────────────────────────────────────────────────────
(async function init() {
  setupEventListeners();
  updateSendState();
  await checkHealth();
  await fetchDocuments();
})();

function updateSendState() {
  sendBtn.disabled = isLoading || !questionInput.value.trim();
}

// ── Health Check ──────────────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const res = await fetch(`${API}/health`);
    if (!res.ok) throw new Error('Non-OK response');
    const data = await res.json();

    if (data.ollama) {
      const llm = data.ollama.llm_model || 'gemma4:12b';
      if (topbarModel) {
        topbarModel.textContent = `BarPal · ${llm}`;
      }
      if (!data.ollama.reachable) {
        statusDot.className = 'status-dot warn';
        statusText.textContent = 'Ollama offline';
        showToast('Ollama is not running. Start it with `ollama serve`.', 'error', 6000);
      } else if (!data.ollama.llm_ready || !data.ollama.embed_ready) {
        statusDot.className = 'status-dot warn';
        statusText.textContent = 'Local models missing';
        if (data.ollama.message) showToast(data.ollama.message, 'error', 7000);
      } else {
        statusDot.className = 'status-dot online';
        statusText.textContent = `Local · ${llm}`;
      }
    } else {
      statusDot.className = 'status-dot online';
      statusText.textContent = 'Connected';
    }
  } catch {
    statusDot.className   = 'status-dot offline';
    statusText.textContent = 'Server offline';
    showToast('Could not reach BarPal server.', 'error', 5000);
  }
}

// ── Event Listeners ───────────────────────────────────────────────────────────
function setupEventListeners() {
  sidebarToggle.addEventListener('click', () => {
    sidebar.classList.toggle('collapsed');
  });
  topbarMenu.addEventListener('click', () => {
    if (window.innerWidth <= 768) {
      sidebar.classList.toggle('mobile-open');
    } else {
      sidebar.classList.toggle('collapsed');
    }
  });

  tabChat.addEventListener('click', () => switchTab('chat'));
  tabEval.addEventListener('click', () => switchTab('eval'));

  browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  uploadZone.addEventListener('click', () => fileInput.click());
  uploadZone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });

  uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
  });
  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
  uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) handleFileUpload(file);
  });

  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) handleFileUpload(fileInput.files[0]);
  });

  docFilter.addEventListener('change', () => {
    renderDocumentLibrary();
    syncEvalScopeNote();
  });

  sendBtn.addEventListener('click', handleSend);
  questionInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });

  questionInput.addEventListener('input', () => {
    questionInput.style.height = 'auto';
    questionInput.style.height = Math.min(questionInput.scrollHeight, 180) + 'px';
    updateSendState();
  });

  document.querySelectorAll('.example-card').forEach(card => {
    card.addEventListener('click', () => {
      questionInput.value = card.dataset.q;
      questionInput.dispatchEvent(new Event('input'));
      questionInput.focus();
    });
  });

  newChatBtn.addEventListener('click', startNewConversation);
  clearChatBtn.addEventListener('click', startNewConversation);

  if (themeToggle) {
    themeToggle.addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = next;
      localStorage.setItem('barpal-theme', next);
    });
  }

  evalBtn.addEventListener('click', handleEvaluation);
  evalQuestion.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleEvaluation();
    }
  });

  sourceModalClose.addEventListener('click', closeSourceModal);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !sourceModal.classList.contains('hidden')) {
      closeSourceModal();
    }
  });
}

async function startNewConversation() {
  const oldId = conversationId;
  conversationId = createUuid();
  chatHistory = [];
  chatArea.querySelectorAll('.message').forEach(m => m.remove());
  welcomeScreen.classList.remove('hidden');
  switchTab('chat');
  sidebar.classList.remove('mobile-open');
  questionInput.focus();
  try {
    await fetch(`${API}/conversations/${encodeURIComponent(oldId)}`, { method: 'DELETE' });
  } catch (_) {}
}

function syncEvalScopeNote() {
  if (!evalScopeNote) return;
  const selected = documents.find(d => d.doc_id === docFilter.value);
  evalScopeNote.textContent = selected
    ? `Evaluating within: ${truncate(selected.filename, 36)}`
    : 'Evaluating across all indexed documents';
}

function openSourceModal(source) {
  sourceModalTitle.textContent = source.filename || 'Source passage';
  const parts = [`Page ${source.page}`];
  if (source.section_title) parts.push(source.section_title);
  if (typeof source.score === 'number') parts.push(`${Math.round(source.score * 100)}% match`);
  sourceModalMeta.textContent = parts.join(' · ');
  sourceModalBody.textContent = source.snippet || 'No passage preview available.';
  sourceModal.classList.remove('hidden');
  sourceModal.setAttribute('aria-hidden', 'false');
}

function closeSourceModal() {
  sourceModal.classList.add('hidden');
  sourceModal.setAttribute('aria-hidden', 'true');
}

// ════════════════════════════════════════════════════════════════════════════
// TAB SWITCHING
// ════════════════════════════════════════════════════════════════════════════
function switchTab(tab) {
  const isChat = tab === 'chat';
  tabChat.classList.toggle('active', isChat);
  tabEval.classList.toggle('active', !isChat);
  tabChat.setAttribute('aria-selected', isChat);
  tabEval.setAttribute('aria-selected', !isChat);
  panelChat.classList.toggle('hidden', !isChat);
  panelEval.classList.toggle('hidden', isChat);
  if (!isChat) syncEvalScopeNote();
}

// ════════════════════════════════════════════════════════════════════════════
// RAGAS EVALUATION
// ════════════════════════════════════════════════════════════════════════════
async function handleEvaluation() {
  const question = evalQuestion.value.trim();
  if (!question) {
    showToast('Enter a test question first.', 'error');
    return;
  }

  evalResults.classList.add('hidden');
  evalLoading.classList.remove('hidden');
  evalBtn.disabled = true;

  let jobId;
  try {
    const res = await fetch(`${API}/evaluate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        doc_filter: docFilter.value || null,
      }),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Evaluation queue failed');
    jobId = data.job_id;
  } catch (err) {
    evalLoading.classList.add('hidden');
    showToast(err.message || 'Connection error.', 'error');
    evalBtn.disabled = false;
    return;
  }

  const POLL_INTERVAL_MS = 1000;
  const MAX_WAIT_MS      = 5 * 60 * 1000;
  const started          = Date.now();

  try {
    while (true) {
      await delay(POLL_INTERVAL_MS);

      let statusData;
      try {
        const statusRes = await fetch(`${API}/evaluate/status/${jobId}`);
        statusData = await statusRes.json();
        if (!statusRes.ok) throw new Error(statusData.detail || 'Status check failed');
      } catch {
        if (Date.now() - started > MAX_WAIT_MS) {
          throw new Error('Evaluation timed out.');
        }
        continue;
      }

      if (statusData.status === 'done') {
        evalLoading.classList.add('hidden');
        renderEvaluationResults(statusData.result);
        return;
      }

      if (statusData.status === 'error') {
        throw new Error(statusData.error || 'Evaluation failed.');
      }

      if (Date.now() - started > MAX_WAIT_MS) {
        throw new Error('Evaluation timed out.');
      }
    }
  } catch (err) {
    evalLoading.classList.add('hidden');
    showToast(err.message || 'Evaluation failed.', 'error', 6000);
  } finally {
    evalBtn.disabled = false;
  }
}

function renderEvaluationResults(data) {
  const pct = Math.round(data.overall_score * 100);
  overallPct.textContent = pct + '%';

  const circumference = 264;
  const offset = circumference * (1 - data.overall_score);
  ringProgress.style.stroke = scoreColor(data.overall_score);
  setTimeout(() => {
    ringProgress.style.strokeDashoffset = offset;
  }, 50);

  metricCards.innerHTML = '';
  const metricOrder = ['faithfulness', 'answer_relevance', 'context_precision'];
  metricOrder.forEach(key => {
    const m = data.metrics[key];
    if (!m) return;
    const tier = scoreTier(m.score);
    const pctM = Math.round(m.score * 100);

    const card = document.createElement('div');
    card.className = 'metric-card';
    card.innerHTML = `
      <div class="metric-card-header">
        <span class="metric-name">${escapeHtml(m.label)}</span>
        <span class="metric-score-badge ${tier}">${pctM}%</span>
      </div>
      <div class="metric-bar-wrap">
        <div class="metric-bar ${tier}" id="bar-${key}" style="width:0%"></div>
      </div>
      <p class="metric-desc">${escapeHtml(m.description)}</p>
      ${m.reason ? `<p class="metric-reason">${escapeHtml(m.reason)}</p>` : ''}
    `;
    metricCards.appendChild(card);

    setTimeout(() => {
      const bar = document.getElementById(`bar-${key}`);
      if (bar) bar.style.width = pctM + '%';
    }, 80);
  });

  // Render formatted markdown instead of raw markup
  evalAnswerBox.innerHTML = simpleMarkdown(data.answer);

  evalSources.innerHTML = '';
  if (data.sources && data.sources.length > 0) {
    data.sources.forEach(s => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'source-chip';
      const sec = s.section_title ? ` · ${truncate(s.section_title, 18)}` : '';
      btn.innerHTML = `
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/>
          <path d="M14 2v6h6"/>
        </svg>
        ${escapeHtml(truncate(s.filename, 24))} · p.${s.page}${escapeHtml(sec)}
      `;
      if (s.snippet) {
        btn.addEventListener('click', () => openSourceModal(s));
      }
      evalSources.appendChild(btn);
    });
  } else {
    evalSources.textContent = 'No sources returned.';
  }

  evalResults.classList.remove('hidden');
}

function scoreTier(score) {
  if (score >= 0.7) return 'good';
  if (score >= 0.4) return 'medium';
  return 'poor';
}

function scoreColor(score) {
  if (score >= 0.7) return '#22C55E';
  if (score >= 0.4) return '#F59E0B';
  return '#EF4444';
}

// ════════════════════════════════════════════════════════════════════════════
// FILE UPLOAD
// ════════════════════════════════════════════════════════════════════════════
async function handleFileUpload(file) {
  const allowed = ['.pdf', '.docx'];
  const ext = '.' + file.name.split('.').pop().toLowerCase();
  if (!allowed.includes(ext)) {
    showToast(`Unsupported file type: ${ext}. Use PDF or DOCX.`, 'error');
    fileInput.value = '';
    return;
  }

  uploadProgress.classList.add('show');
  progressBar.style.width = '0%';
  progressText.textContent = `Uploading ${file.name}…`;
  animateProgress(0, 30, 300);

  let jobId;
  const MAX_UPLOAD_RETRIES = 2;
  let lastUploadError = null;

  for (let attempt = 1; attempt <= MAX_UPLOAD_RETRIES; attempt++) {
    try {
      if (attempt > 1) {
        progressText.textContent = `Retrying upload (${attempt}/${MAX_UPLOAD_RETRIES})…`;
        await delay(800);
      }
      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch(`${API}/upload`, { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) {
        const err = new Error(data.detail || 'Upload failed');
        err.noRetry = res.status >= 400 && res.status < 500;
        throw err;
      }
      jobId = data.job_id;
      lastUploadError = null;
      break;
    } catch (err) {
      lastUploadError = err;
      if (err.noRetry) break;
    }
  }

  if (lastUploadError) {
    uploadProgress.classList.remove('show');
    progressBar.style.width = '0%';
    fileInput.value = '';
    showToast(lastUploadError.message || 'Upload failed.', 'error', 5000);
    return;
  }

  animateProgress(30, 85, 450);
  progressText.textContent = `Indexing ${file.name}…`;

  const POLL_INTERVAL_MS = 200;
  const MAX_WAIT_MS      = 5 * 60 * 1000;
  const started          = Date.now();

  while (true) {
    await delay(POLL_INTERVAL_MS);

    let statusData;
    try {
      const statusRes = await fetch(`${API}/upload/status/${jobId}`);
      statusData = await statusRes.json();
      if (!statusRes.ok) throw new Error(statusData.detail || 'Status check failed');
    } catch {
      if (Date.now() - started > MAX_WAIT_MS) {
        uploadProgress.classList.remove('show');
        progressBar.style.width = '0%';
        fileInput.value = '';
        showToast('Timed out waiting for indexing to finish.', 'error', 6000);
        return;
      }
      continue;
    }

    if (statusData.status === 'done') {
      const result = statusData.result;
      animateProgress(85, 100, 150);
      uploadProgress.classList.remove('show');
      progressBar.style.width = '0%';
      fileInput.value = '';
      showToast(result.message || `${result.filename} indexed`, 'success', 4000);
      await fetchDocuments();
      return;
    }

    if (statusData.status === 'error') {
      uploadProgress.classList.remove('show');
      progressBar.style.width = '0%';
      fileInput.value = '';
      showToast(statusData.error || 'Ingestion failed.', 'error', 6000);
      return;
    }

    if (Date.now() - started > MAX_WAIT_MS) {
      uploadProgress.classList.remove('show');
      progressBar.style.width = '0%';
      fileInput.value = '';
      showToast('Indexing is taking too long. Check server logs.', 'error', 6000);
      return;
    }

    const elapsed  = Date.now() - started;
    const nudgePct = Math.min(85, 30 + (elapsed / MAX_WAIT_MS) * 55);
    progressBar.style.width = nudgePct + '%';
  }
}

function animateProgress(from, to, duration) {
  const start = performance.now();
  function step(now) {
    const t = Math.min((now - start) / duration, 1);
    progressBar.style.width = (from + (to - from) * easeOut(t)) + '%';
    if (t < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function easeOut(t) { return 1 - Math.pow(1 - t, 2); }
function delay(ms)  { return new Promise(r => setTimeout(r, ms)); }

// ════════════════════════════════════════════════════════════════════════════
// DOCUMENT LIBRARY
// ════════════════════════════════════════════════════════════════════════════
async function fetchDocuments() {
  try {
    const res  = await fetch(`${API}/documents`);
    if (!res.ok) return;
    const data = await res.json();
    documents  = data.documents || [];
    renderDocumentLibrary();
    syncEvalScopeNote();
  } catch {}
}

function renderDocumentLibrary() {
  docCount.textContent = documents.length;

  const currentFilter = docFilter.value;
  docFilter.innerHTML = '<option value="">All documents</option>';
  documents.forEach(doc => {
    const opt = document.createElement('option');
    opt.value = doc.doc_id;
    opt.textContent = truncate(doc.filename, 30);
    if (doc.doc_id === currentFilter || doc.filename === currentFilter) opt.selected = true;
    docFilter.appendChild(opt);
  });

  if (documents.length === 0) {
    docList.innerHTML = `<li class="doc-empty">Upload an NDA, contract, or policy to start reviewing.</li>`;
    return;
  }

  docList.innerHTML = '';
  documents.forEach(doc => {
    const li = document.createElement('li');
    const isActive = docFilter.value === doc.doc_id;
    li.className = `doc-item${isActive ? ' active' : ''}`;
    li.dataset.docId = doc.doc_id;
    li.title = isActive ? 'Click to show all documents' : `Filter to ${doc.filename}`;
    const pagesLabel = doc.page_count ? `${doc.page_count}p · ` : '';

    li.innerHTML = `
      <div class="doc-icon">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/>
          <path d="M14 2v6h6"/>
        </svg>
      </div>
      <div class="doc-info">
        <span class="doc-name">${escapeHtml(doc.filename)}</span>
        <div class="doc-meta">${pagesLabel}${doc.chunk_count} chunks</div>
      </div>
      <button class="doc-delete" type="button" title="Remove document" data-doc-id="${doc.doc_id}" aria-label="Delete ${escapeHtml(doc.filename)}">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 6h18"/>
          <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/>
          <path d="M10 11v6M14 11v6"/>
        </svg>
      </button>
    `;

    li.addEventListener('click', () => {
      docFilter.value = isActive ? '' : doc.doc_id;
      renderDocumentLibrary();
      syncEvalScopeNote();
    });

    li.querySelector('.doc-delete').addEventListener('click', (e) => {
      e.stopPropagation();
      deleteDocument(doc.doc_id, doc.filename);
    });

    docList.appendChild(li);
  });
}

async function deleteDocument(docId, filename) {
  if (!confirm(`Remove "${filename}" from the local knowledge base?`)) return;
  try {
    const res  = await fetch(`${API}/documents/${docId}`, { method: 'DELETE' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Delete failed');
    if (docFilter.value === docId) docFilter.value = '';
    showToast(`Removed ${filename}`, 'info');
    await fetchDocuments();
  } catch (err) {
    showToast(err.message || 'Could not delete document.', 'error');
  }
}

// ════════════════════════════════════════════════════════════════════════════
// CHAT (SSE Streaming)
// ════════════════════════════════════════════════════════════════════════════
async function handleSend() {
  const question = questionInput.value.trim();
  if (!question || isLoading) return;

  isLoading = true;
  updateSendState();

  welcomeScreen.classList.add('hidden');
  appendMessage('user', question);
  questionInput.value = '';
  questionInput.style.height = 'auto';

  const typingId = appendTyping();

  try {
    const res = await fetch(`${API}/query/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        doc_filter: docFilter.value || null,
        conversation_id: conversationId,
      }),
    });

    if (!res.ok) {
      removeTyping(typingId);
      let detail = 'Something went wrong.';
      try {
        const errData = await res.json();
        detail = errData.detail || detail;
      } catch (_) {}
      appendMessage('assistant', `**Error:** ${detail}`, [], 0);
      return;
    }

    removeTyping(typingId);
    const assistantMsg = createStreamingMessage();
    const reader = res.body.getReader();
    const decoder = new TextDecoder();

    let sseBuffer = '';
    let fullText = '';
    let currentEvent = 'message';
    let hadError = false;
    let pendingSources = [];
    let pendingChunks = 0;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      sseBuffer += decoder.decode(value, { stream: true });

      const lines = sseBuffer.split('\n');
      sseBuffer = lines.pop() || '';

      for (const rawLine of lines) {
        const line = rawLine.replace(/\r$/, '');
        if (line === '') {
          currentEvent = 'message';
          continue;
        }
        if (line.startsWith('event:')) {
          currentEvent = line.slice(6).trim();
          continue;
        }
        if (line.startsWith('data:')) {
          const payloadStr = line.slice(5).trim();
          if (!payloadStr) continue;
          let payload;
          try {
            payload = JSON.parse(payloadStr);
          } catch {
            continue;
          }

          if (currentEvent === 'sources') {
            if (payload.conversation_id) conversationId = payload.conversation_id;
            pendingSources = payload.sources || [];
            pendingChunks = payload.chunks_retrieved || 0;
            attachAssistantFooter(assistantMsg, pendingSources, pendingChunks, '');
          } else if (currentEvent === 'token') {
            fullText += payload.token || '';
            assistantMsg.bubble.innerHTML = simpleMarkdown(fullText);
            scrollToBottom();
          } else if (currentEvent === 'error') {
            hadError = true;
            assistantMsg.bubble.innerHTML = simpleMarkdown(`**Error:** ${payload.detail || 'Stream error.'}`);
          } else if (currentEvent === 'done') {
            if (payload.conversation_id) conversationId = payload.conversation_id;
          }
        }
      }
    }

    if (!hadError && fullText.trim()) {
      attachAssistantFooter(assistantMsg, pendingSources, pendingChunks, fullText);
      chatHistory.push({ role: 'user', content: question });
      chatHistory.push({ role: 'assistant', content: fullText });
    }
  } catch {
    removeTyping(typingId);
    appendMessage('assistant', `**Connection error:** Could not reach the local backend.`, [], 0);
  } finally {
    isLoading = false;
    updateSendState();
    questionInput.focus();
  }
}

function assistantAvatarSvg() {
  return `<div class="msg-avatar" aria-hidden="true">
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 3v18"/><path d="M5 7h14"/>
      <path d="M5 7l-2.5 5.5a2.5 2.5 0 0 0 5 0L5 7Z"/>
      <path d="M19 7l-2.5 5.5a2.5 2.5 0 0 0 5 0L19 7Z"/>
      <path d="M8 21h8"/>
    </svg>
  </div>`;
}

function createStreamingMessage() {
  const div = document.createElement('div');
  div.className = 'message assistant';
  div.innerHTML = `
    ${assistantAvatarSvg()}
    <div class="msg-body">
      <div class="msg-bubble"><span class="typing-dots"><span></span><span></span><span></span></span></div>
      <div class="msg-meta-slot"></div>
    </div>
  `;
  chatArea.appendChild(div);
  scrollToBottom();
  return {
    root: div,
    bubble: div.querySelector('.msg-bubble'),
    metaSlot: div.querySelector('.msg-meta-slot'),
  };
}

function attachAssistantFooter(msgHandle, sources, chunksRetrieved, rawText) {
  const metaSlot = msgHandle.metaSlot;
  metaSlot.innerHTML = '';

  if (sources && sources.length > 0) {
    const sourcesWrap = document.createElement('div');
    sourcesWrap.className = 'msg-sources';
    sources.forEach(s => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'source-chip';
      const pct = typeof s.score === 'number' ? Math.round(s.score * 100) + '%' : '';
      btn.title = `${s.filename} · p.${s.page}${pct ? ' · ' + pct : ''} (inspect passage)`;
      const secLabel = s.section_title ? ` · ${truncate(s.section_title, 18)}` : '';
      btn.innerHTML = `
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/>
          <path d="M14 2v6h6"/>
        </svg>
        ${escapeHtml(truncate(s.filename, 22))} · p.${s.page}${escapeHtml(secLabel)}
      `;
      btn.addEventListener('click', () => openSourceModal(s));
      sourcesWrap.appendChild(btn);
    });
    metaSlot.appendChild(sourcesWrap);
  }

  if (rawText) {
    const row = document.createElement('div');
    row.className = 'msg-actions-row';

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'btn-msg-action';
    copyBtn.innerHTML = `
      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
        <rect x="9" y="9" width="13" height="13" rx="2"/>
        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
      </svg>
      <span>Copy</span>
    `;
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(rawText);
        const label = copyBtn.querySelector('span');
        label.textContent = 'Copied';
        setTimeout(() => { label.textContent = 'Copy'; }, 1600);
      } catch {
        showToast('Clipboard permission unavailable.', 'error');
      }
    });
    row.appendChild(copyBtn);

    if (chunksRetrieved > 0) {
      const count = document.createElement('span');
      count.className = 'msg-retrieval';
      count.textContent = `${chunksRetrieved} passage${chunksRetrieved !== 1 ? 's' : ''} grounded`;
      row.appendChild(count);
    }

    metaSlot.appendChild(row);
  }
}

function appendMessage(role, text, sources = [], chunksRetrieved = 0) {
  const div = document.createElement('div');
  div.className = `message ${role}`;

  if (role === 'user') {
    div.innerHTML = `
      <div class="msg-body">
        <div class="msg-bubble">${escapeHtml(text).replace(/\n/g, '<br/>')}</div>
      </div>
    `;
  } else {
    div.innerHTML = `
      ${assistantAvatarSvg()}
      <div class="msg-body">
        <div class="msg-bubble">${simpleMarkdown(text)}</div>
        <div class="msg-meta-slot"></div>
      </div>
    `;
    attachAssistantFooter(
      { root: div, bubble: div.querySelector('.msg-bubble'), metaSlot: div.querySelector('.msg-meta-slot') },
      sources,
      chunksRetrieved,
      text
    );
  }

  chatArea.appendChild(div);
  scrollToBottom();
  return div;
}

function appendTyping() {
  const id = 'typing-' + Date.now();
  const div = document.createElement('div');
  div.className = 'message assistant';
  div.id = id;
  div.innerHTML = `
    ${assistantAvatarSvg()}
    <div class="msg-body">
      <div class="msg-bubble">
        <div class="typing-dots"><span></span><span></span><span></span></div>
      </div>
    </div>
  `;
  chatArea.appendChild(div);
  scrollToBottom();
  return id;
}

function removeTyping(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

function scrollToBottom() {
  chatArea.scrollTo({ top: chatArea.scrollHeight, behavior: 'smooth' });
}

// ════════════════════════════════════════════════════════════════════════════
// BLOCK-LEVEL MARKDOWN RENDERER
// ════════════════════════════════════════════════════════════════════════════
function renderInlineMarkdown(escapedLine) {
  return escapedLine
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^\*])\*([^\*]+)\*(?!\*)/g, '$1<em>$2</em>');
}

function simpleMarkdown(text) {
  if (!text) return '';
  const lines = String(text).replace(/\r\n/g, '\n').split('\n');
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (line.trim().startsWith('```')) {
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(escapeHtml(lines[i]));
        i++;
      }
      if (i < lines.length) i++;
      out.push(`<pre><code>${codeLines.join('\n')}</code></pre>`);
      continue;
    }

    if (!line.trim()) {
      i++;
      continue;
    }

    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      out.push(`<h${level}>${renderInlineMarkdown(escapeHtml(headingMatch[2]))}</h${level}>`);
      i++;
      continue;
    }

    if (line.startsWith('> ')) {
      const quoteLines = [];
      while (i < lines.length && lines[i].startsWith('> ')) {
        quoteLines.push(renderInlineMarkdown(escapeHtml(lines[i].slice(2))));
        i++;
      }
      out.push(`<blockquote>${quoteLines.join('<br/>')}</blockquote>`);
      continue;
    }

    if (line.trim().startsWith('|') && i + 1 < lines.length && /^\s*\|[\s\-:|]+\|\s*$/.test(lines[i + 1])) {
      const parseCells = (row) =>
        row.trim().replace(/^\||\|$/g, '').split('|').map(c => renderInlineMarkdown(escapeHtml(c.trim())));
      const headers = parseCells(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        rows.push(parseCells(lines[i]));
        i++;
      }
      const ths = headers.map(h => `<th>${h}</th>`).join('');
      const trs = rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('');
      out.push(`<table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`);
      continue;
    }

    if (/^\s*[\-\*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[\-\*]\s+/.test(lines[i])) {
        const content = lines[i].replace(/^\s*[\-\*]\s+/, '');
        items.push(`<li>${renderInlineMarkdown(escapeHtml(content))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join('')}</ul>`);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        const content = lines[i].replace(/^\s*\d+\.\s+/, '');
        items.push(`<li>${renderInlineMarkdown(escapeHtml(content))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join('')}</ol>`);
      continue;
    }

    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith('```') &&
      !/^#{1,3}\s+/.test(lines[i]) &&
      !lines[i].startsWith('> ') &&
      !/^\s*[\-\*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !(lines[i].trim().startsWith('|') && i + 1 < lines.length && /^\s*\|[\s\-:|]+\|\s*$/.test(lines[i + 1]))
    ) {
      paraLines.push(renderInlineMarkdown(escapeHtml(lines[i])));
      i++;
    }
    out.push(`<p>${paraLines.join('<br/>')}</p>`);
  }

  return out.join('\n');
}

// ════════════════════════════════════════════════════════════════════════════
// TOAST NOTIFICATIONS
// ════════════════════════════════════════════════════════════════════════════
function showToast(message, type = 'info', duration = 3500) {
  clearTimeout(toastTimeout);
  toast.textContent = message;
  toast.className = `toast ${type} show`;
  toastTimeout = setTimeout(() => {
    toast.className = `toast ${type}`;
  }, duration);
}

// ════════════════════════════════════════════════════════════════════════════
// UTILITIES
// ════════════════════════════════════════════════════════════════════════════
function escapeHtml(str = '') {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function truncate(str, maxLen) {
  if (!str) return '';
  return str.length > maxLen ? str.slice(0, maxLen - 1) + '…' : str;
}
