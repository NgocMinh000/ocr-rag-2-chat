// UI chat (Service 3). Văn bản từ người dùng, tài liệu và LLM luôn gán bằng textContent, không gán HTML.
'use strict';
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const SVG = 'http://www.w3.org/2000/svg';
function icon(name) {
  const svg = document.createElementNS(SVG, 'svg'), use = document.createElementNS(SVG, 'use');
  svg.setAttribute('aria-hidden', 'true'); use.setAttribute('href', `#i-${name}`); svg.append(use); return svg;
}
function iconButton(name, label, cls = '') {
  const b = el('button', `icon-btn ${cls}`.trim()); b.type = 'button'; b.setAttribute('aria-label', label); b.title = label; b.append(icon(name)); return b;
}

const clientId = localStorage.getItem('chat-client-id') || (() => {
  const id = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now()).replace(/[^A-Za-z0-9_-]/g, '');
  localStorage.setItem('chat-client-id', id); return id;
})();

const NOTE = {insufficient_evidence: ['alert', 'Tài liệu không đủ dẫn chứng'], clarify: ['question', 'Cần làm rõ câu hỏi'], error: ['alert', 'Không trả lời được']};
const STAGE_TEXT = {analyzing: 'Đang hiểu câu hỏi', retrieving: 'Đang tìm trong tài liệu', generating: 'Đang viết câu trả lời'};
const DOC_STATUS = {uploaded: ['Chờ xử lý', 'run'], processing: ['Đang nhận dạng chữ', 'run'], indexing: ['Đang lập chỉ mục', 'run'],
                    ready: ['Sẵn sàng', 'ready'], failed: ['Lỗi xử lý', 'failed'], deleted: ['Đã xóa', '']};
const ACTIVE = new Set(['uploaded', 'processing', 'indexing']);
const IMAGE = /\.(png|jpe?g|jp2|webp|gif|bmp|tiff?)$/i;

let convId = null, docs = [], busy = false, docTimer = null, toastTimer = null;
const app = $('app'), chat = $('chat'), WELCOME = $('welcome');
const selected = new Set(JSON.parse(localStorage.getItem('chat-selected-docs') || '[]'));
const uploads = new Map();  // khóa tạm → {name, progress, error}

async function api(path, options = {}) {
  const response = await fetch(path, {...options, headers: {'X-Client-ID': clientId, ...(options.headers || {})}});
  if (!response.ok) {
    let detail = response.statusText;
    try { const body = await response.json(); detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail); } catch (_) {}
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return response;
}
const fmtSeconds = ms => `${(ms / 1000).toLocaleString('vi-VN', {maximumFractionDigits: 1})} giây`;
const fmtSize = n => n >= 1048576 ? `${(n / 1048576).toLocaleString('vi-VN', {maximumFractionDigits: 1})} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
function toast(text) {
  const t = $('toast'); t.textContent = text; t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 5000);
}

// ------------------------------------------------------------------ trạng thái dịch vụ
async function refreshStatus() {
  const chip = $('service-status'), text = chip.querySelector('span');
  try {
    const s = await (await api('/api/status')).json();
    const down = [s.qa.ok ? null : 'hỏi đáp', s.backend.ok ? null : 'kho tài liệu'].filter(Boolean);
    chip.className = 'service-status ' + (down.length ? 'down' : 'ready');
    text.textContent = down.length ? `Chưa sẵn sàng: ${down.join(', ')}` : 'Dịch vụ sẵn sàng';
  } catch (_) { chip.className = 'service-status down'; text.textContent = 'Mất kết nối tới máy chủ'; }
}

// ------------------------------------------------------------------ thanh bên
const narrow = () => matchMedia('(max-width:820px)').matches;
function setSide(open) {
  if (narrow()) { app.classList.toggle('side-open', open); $('scrim').hidden = !open; }
  else { app.classList.toggle('side-collapsed', !open); localStorage.setItem('chat-side', open ? 'open' : 'closed'); }
  $('side-open').setAttribute('aria-expanded', String(open));
}
function closeSide() { if (narrow()) setSide(false); }
$('side-open').onclick = () => setSide(true);
$('side-close').onclick = () => setSide(false);
$('scrim').onclick = () => setSide(false);
if (localStorage.getItem('chat-side') === 'closed') app.classList.add('side-collapsed');

// ------------------------------------------------------------------ phiên
async function loadConversations() {
  const {items} = await (await api('/api/conversations')).json();
  const list = $('conv-list'); list.replaceChildren();
  for (const c of items) {
    const li = el('li', c.id === convId ? 'on' : '');
    const open = el('button', 'conv-open', c.title); open.type = 'button'; open.title = c.title;
    if (c.id === convId) { open.setAttribute('aria-current', 'page'); $('conv-title').textContent = c.title; }
    open.onclick = () => { openConversation(c.id); closeSide(); };
    const del = iconButton('trash', `Xóa phiên “${c.title}”`, 'conv-del');
    del.onclick = async () => {
      if (!confirm(`Xóa phiên “${c.title}”?`)) return;
      try { await api(`/api/conversations/${c.id}`, {method: 'DELETE'}); if (c.id === convId) newConversation(); else loadConversations(); }
      catch (e) { toast(`Không xóa được phiên: ${e.message}`); }
    };
    li.append(open, del); list.append(li);
  }
  $('conv-empty').hidden = items.length > 0;
}

function showWelcome(on) {
  chat.classList.toggle('is-empty', on);
  if (on) { $('messages').replaceChildren(WELCOME); $('conv-title').textContent = ''; }
}

function newConversation() {
  convId = null; localStorage.removeItem('chat-conv');
  showWelcome(true); loadConversations(); $('question').focus();
}

async function openConversation(id) {
  try {
    const conv = await (await api(`/api/conversations/${id}`)).json();
    convId = id; localStorage.setItem('chat-conv', id);
    if (!conv.messages.length) { showWelcome(true); loadConversations(); return; }
    showWelcome(false);
    const box = $('messages'); box.replaceChildren();
    let question = null;
    for (const m of conv.messages) {
      if (m.role === 'user') { question = m.content; box.append(userMessage(m.content)); }
      else box.append(assistantMessage({...m, _question: question}));
    }
    box.scrollTop = box.scrollHeight; loadConversations();
  } catch (_) { newConversation(); }
}

// ------------------------------------------------------------------ tin nhắn
function userMessage(text) {
  const wrap = el('div', 'msg user'); wrap.append(el('div', 'bubble', text)); return wrap;
}

// Câu trả lời: markdown tối thiểu mà LLM hay dùng (**đậm**, dòng bắt đầu bằng * / - / •, tiêu đề #) dựng bằng DOM;
// [1], [1][3], [1, 3], [1-3] thành nút mở nguồn; số không có nguồn giữ nguyên chữ.
function renderAnswer(target, text, lookup) {
  target.replaceChildren();
  const lines = text.replace(/\n{3,}/g, '\n\n').split('\n');
  lines.forEach((raw, i) => {
    let line = raw;
    const bullet = /^\s*[*\-•]\s+/.exec(line);
    if (bullet) { line = line.slice(bullet[0].length); target.append('•  '); }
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
  const summary = el('summary', null, `${sources.length} nguồn tìm được`); summary.append(icon('chevron'));
  details.append(summary);
  const ol = el('ol');
  sources.forEach((s, i) => {
    const li = el('li'), b = el('button', 'source'); b.type = 'button';
    b.append(el('span', 'cite', String(i + 1)));
    const body = el('span'), head = el('div', 'source-head', `${s.filename}, trang ${s.page + 1} `);
    if (s.rerank_score != null) head.append(el('small', null, `độ liên quan ${Math.round(s.rerank_score * 100)}%`));
    body.append(head, el('div', 'source-text', s.text));
    b.append(body); b.onclick = () => openSource(s, i + 1);
    li.append(b); ol.append(li);
  });
  details.append(ol); return details;
}

function assistantMessage(m) {
  const wrap = el('div', `msg assistant ${m.status || ''}`);
  if (NOTE[m.status]) { const [name, label] = NOTE[m.status]; const note = el('div', 'note'); note.append(icon(name), label); wrap.append(note); }
  const bubble = el('div', 'bubble');
  const cites = new Map((m.citations || []).map(c => [c.n, c]));
  const sources = m.sources || [];
  renderAnswer(bubble, m.content, n => cites.get(n) || sources[n - 1]);
  wrap.append(bubble);
  if (sources.length && m.status !== 'chitchat') wrap.append(sourcesBlock(sources, m.status === 'insufficient_evidence'));
  const meta = el('div', 'msg-meta');
  if (m.status !== 'error') {
    const copy = iconButton('copy', 'Sao chép câu trả lời');
    copy.onclick = async () => {
      try { await navigator.clipboard.writeText(m.content); copy.replaceChildren(icon('check')); setTimeout(() => copy.replaceChildren(icon('copy')), 1500); }
      catch (_) { toast('Trình duyệt không cho sao chép tự động; hãy bôi đen và sao chép.'); }
    };
    meta.append(copy);
  }
  if (m.timing && m.timing.total) meta.append(el('span', null, fmtSeconds(m.timing.total)));
  if (m.document_ids) meta.append(el('span', null, `Trong ${m.document_ids.length} tài liệu đã chọn`));
  if (m.query && m._question && m._question !== m.query && m.status !== 'chitchat') meta.append(el('span', null, `Đã tìm với: “${m.query}”`));
  if (meta.childNodes.length) wrap.append(meta);
  return wrap;
}

function pendingMessage() {
  const wrap = el('div', 'msg assistant');
  const stage = el('div', 'stage'), dots = el('span', 'dots'), text = el('span', null, 'Đang gửi');
  dots.append(el('i'), el('i'), el('i')); stage.append(dots, text); wrap.append(stage);
  return {wrap, stage: t => { text.textContent = t; },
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

function scrollDown() { const box = $('messages'); box.scrollTop = box.scrollHeight; }

async function ask(question) {
  if (busy || !question.trim()) return;
  busy = true; syncSend();
  const box = $('messages');
  if (chat.classList.contains('is-empty')) { showWelcome(false); box.replaceChildren(); $('conv-title').textContent = question.slice(0, 60); }
  box.append(userMessage(question));
  const pending = pendingMessage(); box.append(pending.wrap); scrollDown();
  try {
    if (!convId) {
      const conv = await (await api('/api/conversations', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'})).json();
      convId = conv.id; localStorage.setItem('chat-conv', convId);
    }
    const ids = scopeIds();
    const response = await api(`/api/conversations/${convId}/messages`, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({content: question, document_ids: ids.length ? ids : null})});
    for await (const [name, data] of readEvents(response)) {
      if (name === 'stage') pending.stage(data.stage === 'queued' ? `Đang chờ tới lượt mô hình, còn ${data.position} câu trước` : STAGE_TEXT[data.stage] || 'Đang xử lý');
      else if (name === 'sources') pending.sources(data.sources || []);
      else if (name === 'saved') pending.wrap.replaceWith(assistantMessage({...data, _question: question}));
      scrollDown();
    }
    loadConversations();
  } catch (e) {
    pending.wrap.replaceWith(assistantMessage({content: `Không gửi được câu hỏi: ${e.message}`, status: 'error'}));
  } finally {
    busy = false; syncSend(); $('question').focus();
  }
}

// ------------------------------------------------------------------ ô nhập
const question = $('question');
function grow() { question.style.height = 'auto'; question.style.height = `${Math.min(question.scrollHeight, innerHeight * 0.4)}px`; }
function syncSend() { $('send').disabled = busy || !question.value.trim(); }
question.addEventListener('input', () => { grow(); syncSend(); });
question.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('ask').requestSubmit(); } });
$('ask').onsubmit = e => { e.preventDefault(); const q = question.value.trim(); if (!q || busy) return; question.value = ''; grow(); ask(q); };
$('new-conv').onclick = () => { newConversation(); closeSide(); };
$('new-conv-top').onclick = () => newConversation();
syncSend();

// ------------------------------------------------------------------ khung xem trang trích dẫn
let viewToken = 0;
function openSource(source, n) {
  const token = ++viewToken;
  $('viewer').hidden = false; app.classList.add('with-viewer');
  $('viewer-title').textContent = source.filename;
  const parts = [`Nguồn ${n}`, `trang ${source.page + 1}`];
  if (source.section_path && source.section_path.length) parts.push(source.section_path[source.section_path.length - 1]);
  $('viewer-meta').textContent = parts.join(', ');
  $('viewer-quote').textContent = source.text;
  $('viewer-file').href = `/api/documents/${encodeURIComponent(source.document_id)}/file`;
  const page = $('viewer-page'), img = $('viewer-img');
  page.querySelectorAll('.box').forEach(b => b.remove());
  page.hidden = false; $('viewer-message').textContent = 'Đang tải ảnh trang…';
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
    if (first) first.scrollIntoView({block: 'center', behavior: matchMedia('(prefers-reduced-motion:reduce)').matches ? 'auto' : 'smooth'});
  };
  img.onerror = () => {
    if (token !== viewToken) return;
    page.hidden = true;
    $('viewer-message').textContent = 'Không mở được ảnh trang: tài liệu đã bị xóa hoặc loại tài liệu này không có ảnh trang. Đoạn được trích ở dưới.';
  };
  img.src = `/api/documents/${encodeURIComponent(source.document_id)}/pages/${source.page + 1}`;
}
function closeViewer() { $('viewer').hidden = true; app.classList.remove('with-viewer'); document.querySelectorAll('.cite.on').forEach(x => x.classList.remove('on')); }
$('viewer-close').onclick = closeViewer;
addEventListener('keydown', e => { if (e.key === 'Escape' && !$('viewer').hidden && !$('docs').open) closeViewer(); });

// ------------------------------------------------------------------ kho tài liệu
const readyDocs = () => docs.filter(d => d.status === 'ready');
const scopeIds = () => [...selected].filter(id => docs.some(d => d.document_id === id && d.status === 'ready'));
function saveSelection() { localStorage.setItem('chat-selected-docs', JSON.stringify([...selected])); renderScope(); }

function renderScope() {
  const ids = scopeIds(), ready = readyDocs().length, chip = $('scope');
  chip.classList.toggle('on', ids.length > 0);
  $('scope-text').textContent = ids.length ? `${ids.length} tài liệu đã chọn` : ready ? `Cả kho, ${ready} tài liệu` : 'Kho trống';
  chip.title = ids.length ? 'Chỉ hỏi trong các tài liệu đã chọn; bấm để đổi' : 'Hỏi trong toàn bộ kho; bấm để chọn tài liệu';
  $('scope-clear').disabled = !ids.length;
  const sub = $('welcome-sub');
  if (!docs.length) {
    sub.replaceChildren('Kho chưa có tài liệu. Hãy ');
    const b = el('button', null, 'tải tài liệu lên'); b.type = 'button'; b.onclick = () => $('file-input').click();
    sub.append(b, ' rồi hỏi về nội dung; câu trả lời kèm số trích dẫn mở đúng chỗ trên trang gốc.');
  } else sub.textContent = 'Câu trả lời chỉ dựa trên tài liệu trong kho, kèm số trích dẫn để mở đúng chỗ trên trang gốc.';
}

function renderDocs() {
  const list = $('doc-list'); list.replaceChildren();
  for (const d of docs) {
    const li = el('li');
    const pick = el('input'); pick.type = 'checkbox'; pick.checked = selected.has(d.document_id); pick.disabled = d.status !== 'ready';
    pick.setAttribute('aria-label', `Chỉ hỏi trong ${d.filename}`);
    pick.onchange = () => { pick.checked ? selected.add(d.document_id) : selected.delete(d.document_id); saveSelection(); };
    const ic = el('span', 'doc-icon'); ic.append(icon(IMAGE.test(d.filename) ? 'image' : 'doc'));
    const info = el('div');
    const name = el('a', 'doc-name', d.filename); name.href = `/api/documents/${d.document_id}/file`; name.target = '_blank'; name.rel = 'noopener';
    const sub = el('div', 'doc-sub');
    const [label, cls] = DOC_STATUS[d.status] || [d.status, ''];
    sub.append(el('span', `doc-state ${cls}`, label));
    if (d.pages) sub.append(el('span', null, `${d.pages} trang`));
    sub.append(el('span', null, fmtSize(d.size)));
    info.append(name, sub);
    const del = iconButton('trash', `Xóa ${d.filename} khỏi kho`);
    del.disabled = d.status === 'processing' || d.status === 'indexing';
    if (del.disabled) del.title = 'Đang xử lý; xóa được sau khi xong';
    del.onclick = async () => {
      if (!confirm(`Xóa “${d.filename}” khỏi kho? Câu trả lời cũ vẫn giữ đoạn trích nhưng không mở được trang.`)) return;
      try { await api(`/api/documents/${d.document_id}`, {method: 'DELETE'}); selected.delete(d.document_id); saveSelection(); loadDocs(); }
      catch (e) { toast(`Không xóa được: ${e.message}`); }
    };
    li.append(pick, ic, info, del);
    if (d.error && (d.status === 'failed' || d.status === 'uploaded')) li.append(el('div', 'doc-error', d.error));
    list.append(li);
  }
  const ready = readyDocs().length, running = docs.filter(d => ACTIVE.has(d.status)).length;
  $('doc-count').textContent = docs.length ? String(docs.length) : '';
  $('docs-sub').textContent = docs.length ? `${docs.length} tài liệu, ${ready} sẵn sàng${running ? `, ${running} đang xử lý` : ''}` : '';
  $('doc-empty').hidden = docs.length > 0; $('docs-hint').hidden = !docs.length;
  renderScope(); renderAttachments();
}

// Chip phía trên ô nhập: file đang tải lên, rồi tài liệu đang OCR/lập chỉ mục tới khi sẵn sàng.
function renderAttachments() {
  const list = $('upload-list'); list.replaceChildren();
  const chip = (name, sub, cls, onClose) => {
    const li = el('li', `attach ${cls}`); li.append(icon(IMAGE.test(name) ? 'image' : 'doc'), el('span', 'attach-name', name));
    if (onClose) { const x = iconButton('x', `Ẩn ${name}`); x.onclick = onClose; li.append(x); }
    li.append(el('span', 'attach-sub', sub)); list.append(li); return li;
  };
  for (const [key, u] of uploads) {
    if (u.error) chip(u.name, u.error, 'bad', () => { uploads.delete(key); renderAttachments(); });
    else { const li = chip(u.name, `Đang tải lên ${Math.round(u.progress * 100)}%`, 'run'); const bar = el('i', 'attach-bar'); bar.style.width = `${u.progress * 100}%`; li.append(bar); }
  }
  for (const d of docs) if (ACTIVE.has(d.status)) chip(d.filename, DOC_STATUS[d.status][0], 'run');
}

async function loadDocs() {
  clearTimeout(docTimer);
  try {
    const before = new Map(docs.map(d => [d.document_id, d.status]));
    docs = (await (await api('/api/documents?limit=200')).json()).items;
    for (const d of docs) {
      const was = before.get(d.document_id);
      if (was && ACTIVE.has(was) && d.status === 'ready') toast(`“${d.filename}” đã sẵn sàng để hỏi.`);
      if (was && ACTIVE.has(was) && d.status === 'failed') toast(`Không xử lý được “${d.filename}”. Mở Kho tài liệu để xem lỗi.`);
    }
    renderDocs();
  } catch (_) { /* backend chưa chạy: thử lại sau */ }
  docTimer = setTimeout(loadDocs, docs.some(d => ACTIVE.has(d.status)) ? 3000 : 20000);
}

function upload(file) {
  const key = `${Date.now()}-${Math.random()}`;
  uploads.set(key, {name: file.name, progress: 0}); renderAttachments();
  return new Promise(resolve => {
    const xhr = new XMLHttpRequest(), form = new FormData();
    form.append('file', file);
    xhr.open('POST', '/api/documents'); xhr.setRequestHeader('X-Client-ID', clientId);
    xhr.upload.onprogress = e => { if (e.lengthComputable) { uploads.get(key).progress = e.loaded / e.total; renderAttachments(); } };
    const fail = detail => { uploads.set(key, {name: file.name, error: detail}); renderAttachments(); setTimeout(() => { uploads.delete(key); renderAttachments(); }, 15000); };
    xhr.onload = () => {
      if (xhr.status === 200 || xhr.status === 201) {
        uploads.delete(key);
        if (xhr.status === 200) { const d = JSON.parse(xhr.responseText); toast(`“${file.name}” trùng nội dung với tài liệu đã có trong kho: “${d.filename}”.`); }
      } else { let detail = xhr.statusText; try { detail = JSON.parse(xhr.responseText).detail; } catch (_) {} fail(String(detail || `HTTP ${xhr.status}`)); }
      resolve();
    };
    xhr.onerror = () => { fail('Mất kết nối khi tải lên'); resolve(); };
    xhr.send(form);
  });
}
async function uploadAll(files) { for (const f of files) { await upload(f); await loadDocs(); } }

$('file-input').onchange = e => { const files = [...e.target.files]; e.target.value = ''; if ($('docs').open) $('docs').close(); uploadAll(files); };
$('attach').onclick = () => $('file-input').click();
$('scope').onclick = () => openDocs();
$('open-docs').onclick = () => { openDocs(); closeSide(); };
function openDocs() { renderDocs(); $('docs').showModal(); }
$('docs-close').onclick = () => $('docs').close();
$('docs-done').onclick = () => $('docs').close();
$('docs').addEventListener('click', e => { if (e.target === $('docs')) $('docs').close(); });  // bấm ra ngoài hộp thoại
$('scope-clear').onclick = () => { selected.clear(); saveSelection(); renderDocs(); };

// Kéo thả: vào ô trong hộp thoại, hoặc thả bất kỳ đâu trên trang.
const drop = $('drop');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => { e.preventDefault(); e.stopPropagation(); drop.classList.remove('over'); $('docs').close(); uploadAll([...e.dataTransfer.files]); });
let dragDepth = 0;
const hasFiles = e => [...(e.dataTransfer?.types || [])].includes('Files');
addEventListener('dragenter', e => { if (!hasFiles(e) || $('docs').open) return; dragDepth++; $('dropping').hidden = false; });
addEventListener('dragleave', e => { if (!hasFiles(e) || $('docs').open) return; if (--dragDepth <= 0) { dragDepth = 0; $('dropping').hidden = true; } });
addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
addEventListener('drop', e => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth = 0; $('dropping').hidden = true; if (!$('docs').open) uploadAll([...e.dataTransfer.files]); });

// ------------------------------------------------------------------ khởi động
refreshStatus(); setInterval(refreshStatus, 15000);
loadDocs();
const saved = localStorage.getItem('chat-conv');
saved ? openConversation(saved) : (loadConversations(), renderScope());
