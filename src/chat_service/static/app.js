// UI chat (Service 3). Văn bản từ người dùng, tài liệu và LLM luôn gán bằng textContent, không innerHTML.
'use strict';
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

const clientId = localStorage.getItem('chat-client-id') || (() => {
  const id = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now()).replace(/[^A-Za-z0-9_-]/g, '');
  localStorage.setItem('chat-client-id', id); return id;
})();

const STATUS_LABEL = {insufficient_evidence: 'Không đủ dẫn chứng', clarify: 'Cần làm rõ', error: 'Lỗi'};
const STAGE_TEXT = {analyzing: 'Đang hiểu câu hỏi…', retrieving: 'Đang tìm trong tài liệu…', generating: 'Đang viết câu trả lời…'};
const DOC_STATUS = {uploaded: ['Chờ gửi', 'run'], processing: ['Đang OCR', 'run'], indexing: ['Đang lập chỉ mục', 'run'],
                    ready: ['Sẵn sàng', 'ready'], failed: ['Lỗi', 'failed'], deleted: ['Đã xóa', '']};
const ACTIVE = new Set(['uploaded', 'processing', 'indexing']);

let convId = null, docs = [], busy = false, docTimer = null;
const WELCOME = $('welcome');
const selected = new Set(JSON.parse(localStorage.getItem('chat-selected-docs') || '[]'));

async function api(path, options = {}) {
  const response = await fetch(path, {...options, headers: {'X-Client-ID': clientId, ...(options.headers || {})}});
  if (!response.ok) {
    let detail = response.statusText;
    try { const body = await response.json(); detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail); } catch (_) {}
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return response;
}
const fmtSeconds = ms => `${(ms / 1000).toLocaleString('vi-VN', {maximumFractionDigits: 1})} s`;
const fmtSize = n => n >= 1048576 ? `${(n / 1048576).toLocaleString('vi-VN', {maximumFractionDigits: 1})} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;

// ------------------------------------------------------------------ trạng thái service
async function refreshStatus() {
  const chip = $('service-status'), text = chip.querySelector('span');
  try {
    const s = await (await api('/api/status')).json();
    const down = [s.qa.ok ? null : 'hỏi đáp', s.backend.ok ? null : 'tài liệu'].filter(Boolean);
    chip.className = 'service-status ' + (down.length ? 'down' : 'ready');
    text.textContent = down.length ? `Chưa sẵn sàng: ${down.join(', ')}` : 'Sẵn sàng';
  } catch (_) { chip.className = 'service-status down'; text.textContent = 'Mất kết nối'; }
}

// ------------------------------------------------------------------ phiên
async function loadConversations() {
  const {items} = await (await api('/api/conversations')).json();
  const list = $('conv-list'); list.replaceChildren();
  for (const c of items) {
    const li = el('li', c.id === convId ? 'on' : '');
    const open = el('button', 'conv-open', c.title); open.type = 'button'; open.title = c.title;
    open.onclick = () => { openConversation(c.id); closeSide(); };
    const del = el('button', 'icon', '✕'); del.type = 'button'; del.setAttribute('aria-label', `Xóa phiên ${c.title}`);
    del.onclick = async () => {
      if (!confirm(`Xóa phiên “${c.title}”?`)) return;
      try { await api(`/api/conversations/${c.id}`, {method: 'DELETE'}); if (c.id === convId) newConversation(); loadConversations(); }
      catch (e) { alert(`Không xóa được: ${e.message}`); }
    };
    li.append(open, del); list.append(li);
  }
  $('conv-empty').classList.toggle('hidden', items.length > 0);
}

function newConversation() {
  convId = null; localStorage.removeItem('chat-conv');
  WELCOME.classList.remove('hidden'); $('messages').replaceChildren(WELCOME);
  loadConversations(); $('question').focus();
}

async function openConversation(id) {
  try {
    const conv = await (await api(`/api/conversations/${id}`)).json();
    convId = id; localStorage.setItem('chat-conv', id);
    const box = $('messages'); box.replaceChildren();
    let question = null;
    for (const m of conv.messages) {
      if (m.role === 'user') { question = m.content; box.append(userMessage(m.content)); }
      else box.append(assistantMessage({...m, _question: question}));
    }
    if (!conv.messages.length) { WELCOME.classList.remove('hidden'); box.append(WELCOME); }
    box.scrollTop = box.scrollHeight; loadConversations();
  } catch (_) { newConversation(); }
}

// ------------------------------------------------------------------ tin nhắn
function userMessage(text) {
  const wrap = el('div', 'msg user'); wrap.append(el('div', 'bubble', text)); return wrap;
}

// Hiển thị câu trả lời: markdown tối thiểu mà LLM hay dùng (**đậm**, dòng bắt đầu bằng * / - / số.) dựng bằng DOM;
// [1], [1][3], [1, 3], [1-3] thành nút mở nguồn; số không có nguồn giữ nguyên chữ.
function renderAnswer(target, text, lookup) {
  target.replaceChildren();
  const lines = text.replace(/\n{3,}/g, '\n\n').split('\n');
  lines.forEach((raw, i) => {
    let line = raw;
    const bullet = /^\s*[*\-•]\s+/.exec(line);
    if (bullet) { line = line.slice(bullet[0].length); target.append('• '); }
    line = line.replace(/^#{1,6}\s+/, '');
    line.split(/\*\*(.+?)\*\*/g).forEach((part, k) => {
      if (k % 2) { const strong = el('strong'); appendCited(strong, part, lookup); target.append(strong); }
      else appendCited(target, part, lookup);
    });
    if (i < lines.length - 1) target.append('\n');
  });
}

function appendCited(target, text, lookup) {
  const pattern = /\[(\d+(?:\s*[,\-–]\s*\d+)*)\]/g;
  let last = 0, match;
  while ((match = pattern.exec(text))) {
    target.append(text.slice(last, match.index));
    const numbers = [];
    for (const part of match[1].split(',')) {
      const range = part.split(/[-–]/).map(x => parseInt(x, 10));
      if (range.length === 2 && range[1] >= range[0] && range[1] - range[0] < 20) for (let n = range[0]; n <= range[1]; n++) numbers.push(n);
      else numbers.push(range[0]);
    }
    if (numbers.every(n => lookup(n))) for (const n of numbers) target.append(citeButton(n, lookup(n)));
    else target.append(match[0]);
    last = pattern.lastIndex;
  }
  target.append(text.slice(last));
}

function citeButton(n, source) {
  const b = el('button', 'cite', String(n)); b.type = 'button';
  b.title = `${source.filename}, trang ${source.page + 1}`;
  b.setAttribute('aria-label', `Nguồn ${n}: ${b.title}`);
  b.onclick = () => { document.querySelectorAll('.cite.on').forEach(x => x.classList.remove('on')); b.classList.add('on'); openSource(source, n); };
  return b;
}

function sourcesBlock(sources, open) {
  const details = el('details', 'sources'); details.open = !!open;
  details.append(el('summary', null, `Nguồn tìm được (${sources.length})`));
  const ol = el('ol');
  sources.forEach((s, i) => {
    const li = el('li'), b = el('button', 'source'); b.type = 'button';
    b.append(el('span', 'cite', String(i + 1)));
    const body = el('span');
    const score = s.rerank_score != null ? ` · độ liên quan ${Math.round(s.rerank_score * 100)}%` : '';
    body.append(el('div', 'source-head', `${s.filename}, trang ${s.page + 1}${score}`), el('div', 'source-text', s.text));
    b.append(body); b.onclick = () => openSource(s, i + 1);
    li.append(b); ol.append(li);
  });
  details.append(ol); return details;
}

function assistantMessage(m) {
  const wrap = el('div', `msg assistant ${m.status || ''}`);
  const bubble = el('div', 'bubble');
  const cites = new Map((m.citations || []).map(c => [c.n, c]));
  const sources = m.sources || [];
  renderAnswer(bubble, m.content, n => cites.get(n) || sources[n - 1]);
  wrap.append(bubble);
  const meta = el('div', 'msg-meta');
  if (STATUS_LABEL[m.status]) meta.append(el('span', 'msg-label', STATUS_LABEL[m.status]));
  if (m.query && m._question && m._question !== m.query && m.status !== 'chitchat') meta.append(el('span', null, `Đã tìm: “${m.query}”`));
  if (m.timing && m.timing.total) meta.append(el('span', null, fmtSeconds(m.timing.total)));
  if (m.document_ids) meta.append(el('span', null, `Trong ${m.document_ids.length} tài liệu đã chọn`));
  if (meta.childNodes.length) wrap.append(meta);
  if (sources.length && m.status !== 'chitchat') wrap.append(sourcesBlock(sources, m.status === 'insufficient_evidence'));
  return wrap;
}

function pendingMessage() {
  const wrap = el('div', 'msg assistant');
  const stage = el('div', 'stage'); stage.append(el('i'), el('span', null, 'Đang gửi…'));
  wrap.append(stage);
  return {wrap, stage: text => { stage.lastChild.textContent = text; },
          sources: list => { wrap.querySelector('.sources')?.remove(); if (list.length) wrap.append(sourcesBlock(list, false)); }};
}

// Đọc SSE từ fetch (EventSource không gửi được POST).
async function* readEvents(response) {
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const {value, done} = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, {stream: true});
    let cut;
    while ((cut = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, cut); buffer = buffer.slice(cut + 2);
      let name = 'message'; const data = [];
      for (const line of block.split('\n')) {
        if (line.startsWith('event:')) name = line.slice(6).trim();
        else if (line.startsWith('data:')) data.push(line.slice(5).trim());
      }
      yield [name, data.length ? JSON.parse(data.join('\n')) : {}];
    }
  }
}

async function ask(question) {
  if (busy || !question.trim()) return;
  busy = true; $('send').disabled = true;
  const box = $('messages');
  WELCOME.classList.add('hidden');
  box.append(userMessage(question));
  const pending = pendingMessage(); box.append(pending.wrap); box.scrollTop = box.scrollHeight;
  try {
    if (!convId) {
      const conv = await (await api('/api/conversations', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'})).json();
      convId = conv.id; localStorage.setItem('chat-conv', convId);
    }
    const ids = [...selected].filter(id => docs.some(d => d.document_id === id && d.status === 'ready'));
    const response = await api(`/api/conversations/${convId}/messages`, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({content: question, document_ids: ids.length ? ids : null})});
    for await (const [name, data] of readEvents(response)) {
      if (name === 'stage') pending.stage(data.stage === 'queued' ? `Đang chờ tới lượt mô hình (vị trí ${data.position})…` : STAGE_TEXT[data.stage] || '…');
      else if (name === 'sources') pending.sources(data.sources || []);
      else if (name === 'saved') { pending.wrap.replaceWith(assistantMessage({...data, _question: question})); }
      box.scrollTop = box.scrollHeight;
    }
    loadConversations();
  } catch (e) {
    pending.wrap.replaceWith(assistantMessage({content: `Không gửi được câu hỏi: ${e.message}`, status: 'error'}));
  } finally {
    busy = false; $('send').disabled = false; $('question').focus();
  }
}

$('ask').onsubmit = e => { e.preventDefault(); const q = $('question').value.trim(); if (!q) return; $('question').value = ''; ask(q); };
$('question').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('ask').requestSubmit(); } });
$('new-conv').onclick = () => { newConversation(); closeSide(); };

// ------------------------------------------------------------------ khung xem trang trích dẫn
let viewToken = 0;
function openSource(source, n) {
  const token = ++viewToken;
  $('viewer').classList.remove('hidden'); document.querySelector('.layout').classList.add('with-viewer');
  $('viewer-title').textContent = `[${n}] ${source.filename}`;
  const parts = [`Trang ${source.page + 1}`];
  if (source.section_path && source.section_path.length) parts.push(source.section_path[source.section_path.length - 1]);
  if (source.page_headers && source.page_headers.length) parts.push(source.page_headers.join(' · '));
  $('viewer-meta').textContent = parts.join(' · ');
  $('viewer-quote').textContent = source.text;
  $('viewer-file').href = `/api/documents/${encodeURIComponent(source.document_id)}/file`;
  const page = $('viewer-page'), img = $('viewer-img');
  page.querySelectorAll('.box').forEach(b => b.remove());
  page.classList.remove('hidden'); $('viewer-message').textContent = 'Đang tải ảnh trang…';
  img.alt = `Trang ${source.page + 1} của ${source.filename}`;
  img.onload = () => {
    if (token !== viewToken) return;
    $('viewer-message').textContent = '';
    const w = source.page_width || 1000, h = source.page_height || 1000;
    const boxes = (source.bboxes && source.bboxes.length ? source.bboxes : [source.bbox]).filter(Boolean);
    let first = null;
    for (const b of boxes) {
      const d = el('div', 'box');
      d.style.left = `${b[0] / w * 100}%`; d.style.top = `${b[1] / h * 100}%`;
      d.style.width = `${Math.max(0, b[2] - b[0]) / w * 100}%`; d.style.height = `${Math.max(0, b[3] - b[1]) / h * 100}%`;
      page.append(d); first = first || d;
    }
    if (first) first.scrollIntoView({block: 'center', behavior: 'smooth'});
  };
  img.onerror = () => {
    if (token !== viewToken) return;
    page.classList.add('hidden');
    $('viewer-message').textContent = 'Không mở được ảnh trang (tài liệu đã bị xóa hoặc loại tài liệu không có ảnh trang). Đoạn trích ở dưới.';
  };
  img.src = `/api/documents/${encodeURIComponent(source.document_id)}/pages/${source.page + 1}`;
}
$('viewer-close').onclick = () => { $('viewer').classList.add('hidden'); document.querySelector('.layout').classList.remove('with-viewer'); };

// ------------------------------------------------------------------ tài liệu
function saveSelection() { localStorage.setItem('chat-selected-docs', JSON.stringify([...selected])); renderScope(); }
function renderScope() {
  const ids = [...selected].filter(id => docs.some(d => d.document_id === id && d.status === 'ready'));
  const scope = $('scope');
  scope.classList.toggle('hidden', !ids.length); scope.replaceChildren();
  if (!ids.length) return;
  scope.append(`Chỉ hỏi trong ${ids.length} tài liệu đã chọn.`);
  const clear = el('button', 'ghost small', 'Hỏi cả kho'); clear.type = 'button';
  clear.onclick = () => { selected.clear(); saveSelection(); renderDocs(); };
  scope.append(clear);
}

function renderDocs() {
  const list = $('doc-list'); list.replaceChildren();
  for (const d of docs) {
    const li = el('li');
    const pick = el('input'); pick.type = 'checkbox'; pick.checked = selected.has(d.document_id); pick.disabled = d.status !== 'ready';
    pick.setAttribute('aria-label', `Chỉ hỏi trong ${d.filename}`);
    pick.onchange = () => { pick.checked ? selected.add(d.document_id) : selected.delete(d.document_id); saveSelection(); };
    const info = el('div');
    const name = el('a', 'doc-name', d.filename); name.href = `/api/documents/${d.document_id}/file`; name.target = '_blank'; name.rel = 'noopener';
    const sub = el('div', 'doc-sub');
    const [label, cls] = DOC_STATUS[d.status] || [d.status, ''];
    sub.append(el('span', `badge ${cls}`, label));
    if (d.pages) sub.append(el('span', null, `${d.pages} trang`));
    sub.append(el('span', null, fmtSize(d.size)));
    info.append(name, sub);
    const del = el('button', 'icon', '✕'); del.type = 'button'; del.setAttribute('aria-label', `Xóa tài liệu ${d.filename}`);
    del.disabled = d.status === 'processing' || d.status === 'indexing';
    del.title = del.disabled ? 'Đang xử lý, xóa sau khi xong' : 'Xóa khỏi kho';
    del.onclick = async () => {
      if (!confirm(`Xóa “${d.filename}” khỏi kho? Các câu trả lời cũ vẫn giữ đoạn trích nhưng không mở được trang.`)) return;
      try { await api(`/api/documents/${d.document_id}`, {method: 'DELETE'}); selected.delete(d.document_id); saveSelection(); loadDocs(); }
      catch (e) { alert(`Không xóa được: ${e.message}`); }
    };
    li.append(pick, info, del);
    if (d.error && (d.status === 'failed' || d.status === 'uploaded')) li.append(el('div', 'doc-error', d.error));
    list.append(li);
  }
  const ready = docs.filter(d => d.status === 'ready').length;
  $('doc-count').textContent = docs.length ? `${ready}/${docs.length} sẵn sàng` : '';
  $('doc-empty').classList.toggle('hidden', docs.length > 0);
  renderScope();
}

async function loadDocs() {
  clearTimeout(docTimer);
  try {
    docs = (await (await api('/api/documents?limit=200')).json()).items;
    renderDocs();
  } catch (_) { /* backend chưa chạy: thử lại sau */ }
  docTimer = setTimeout(loadDocs, docs.some(d => ACTIVE.has(d.status)) ? 3000 : 20000);
}

function upload(file) {
  const row = el('li'); const label = el('div', null, file.name); const bar = el('progress'); bar.max = 1; bar.value = 0;
  row.append(label, bar); $('upload-list').append(row);
  return new Promise(resolve => {
    const xhr = new XMLHttpRequest(), form = new FormData();
    form.append('file', file);
    xhr.open('POST', '/api/documents'); xhr.setRequestHeader('X-Client-ID', clientId);
    xhr.upload.onprogress = e => { if (e.lengthComputable) bar.value = e.loaded / e.total; };
    xhr.onload = () => {
      if (xhr.status === 200 || xhr.status === 201) {
        row.remove();
        if (xhr.status === 200) { const d = JSON.parse(xhr.responseText); alert(`“${file.name}” trùng nội dung với tài liệu đã có: “${d.filename}”.`); }
      } else {
        let detail = xhr.statusText; try { detail = JSON.parse(xhr.responseText).detail; } catch (_) {}
        bar.remove(); label.className = 'bad'; label.textContent = `${file.name}: ${detail}`; setTimeout(() => row.remove(), 12000);
      }
      resolve();
    };
    xhr.onerror = () => { bar.remove(); label.className = 'bad'; label.textContent = `${file.name}: mất kết nối`; resolve(); };
    xhr.send(form);
  });
}
async function uploadAll(files) { for (const f of files) { await upload(f); loadDocs(); } }
$('file-input').onchange = e => { uploadAll([...e.target.files]); e.target.value = ''; };
const drop = $('drop');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('over'); uploadAll([...e.dataTransfer.files]); });

// ------------------------------------------------------------------ màn hình hẹp
function closeSide() { $('side').classList.remove('open'); $('side-toggle').setAttribute('aria-expanded', 'false'); }
$('side-toggle').onclick = () => { const open = $('side').classList.toggle('open'); $('side-toggle').setAttribute('aria-expanded', String(open)); };

// ------------------------------------------------------------------ khởi động
refreshStatus(); setInterval(refreshStatus, 15000);
loadDocs();
const saved = localStorage.getItem('chat-conv');
saved ? openConversation(saved) : loadConversations();
