// Client-side controller for the Ambient plugin-driven AgentX Web UI.
// Supports live Markdown rendering, instant optimistic message display,
// lazy session creation on first keystroke with URL bar sync (/s/<id>),
// draft persistence across reloads, live SSE streaming, and hot plugin swaps.

const state = {
  sid: null,
  after: 0,
  es: null,
  mode: 'edit',
  palette: (document.body && document.body.dataset.palette) || 'dark',
  manifest: null,
  rightTab: 'files',
  liveNode: null,
  liveTurn: 0,
  liveRaw: '',
  pendingUser: null,
  pendingBar: null,
  thinkEl: null,
  streamedTurns: {},
  creatingSession: null,
};

function el(id) {
  return document.getElementById(id);
}

function esc(s) {
  return String(s || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function copyCode(btn) {
  const pre = btn.closest('.md-code').querySelector('pre');
  if (!pre) return;
  if (navigator.clipboard) {
    navigator.clipboard.writeText(pre.textContent || '');
  }
  const old = btn.textContent;
  btn.textContent = 'Copied';
  setTimeout(() => { btn.textContent = old; }, 1200);
}

function renderInline(txt) {
  const codes = [];
  let s = esc(txt).replace(/`([^`\n]+)`/g, (_, c) => {
    codes.push(`<code>${c}</code>`);
    return `@@CODE_${codes.length - 1}@@`;
  });
  s = s.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );
  s = s.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
  s = s.replace(
    /(^|[^*\w])\*([^\s*][^*\n]*?[^\s*]|[^\s*])\*(?=[^*\w]|$)/g,
    '$1<em>$2</em>'
  );
  return s.replace(/@@CODE_(\d+)@@/g, (_, i) => codes[Number(i)] || '');
}

function renderBlocks(chunk) {
  const lines = chunk.split('\n');
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const ln = lines[i];
    const tr = ln.trim();
    if (!tr) {
      i++;
      continue;
    }
    const hm = tr.match(/^(#{1,4})\s+(.*)$/);
    if (hm) {
      const lvl = hm[1].length;
      out.push(`<h${lvl}>${renderInline(hm[2])}</h${lvl}>`);
      i++;
      continue;
    }
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(tr)) {
      out.push('<hr/>');
      i++;
      continue;
    }
    if (tr.startsWith('|') && i + 1 < lines.length && /^\|[\s:\-|]+\|?$/.test(lines[i + 1].trim())) {
      const hdr = tr.replace(/^\||\|$/g, '').split('|')
        .map((c) => `<th>${renderInline(c.trim())}</th>`)
        .join('');
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        const cells = lines[i].trim().replace(/^\||\|$/g, '').split('|')
          .map((c) => `<td>${renderInline(c.trim())}</td>`)
          .join('');
        rows.push(`<tr>${cells}</tr>`);
        i++;
      }
      out.push(`<table><thead><tr>${hdr}</tr></thead><tbody>${rows.join('')}</tbody></table>`);
      continue;
    }
    if (tr.startsWith('> ') || tr === '>') {
      const q = [];
      while (i < lines.length && (lines[i].trim().startsWith('> ') || lines[i].trim() === '>')) {
        q.push(lines[i].trim().replace(/^>\s?/, ''));
        i++;
      }
      out.push(`<blockquote>${q.map(renderInline).join('<br/>')}</blockquote>`);
      continue;
    }
    if (/^[-*]\s+/.test(tr)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*[-*]\s+/, ''))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join('')}</ul>`);
      continue;
    }
    if (/^\d+\.\s+/.test(tr)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join('')}</ol>`);
      continue;
    }
    const p = [];
    while (i < lines.length) {
      const l2 = lines[i].trim();
      if (
        !l2 ||
        /^(#{1,4})\s+/.test(l2) ||
        /^(-{3,}|\*{3,}|_{3,})$/.test(l2) ||
        l2.startsWith('> ') ||
        /^[-*]\s+/.test(l2) ||
        /^\d+\.\s+/.test(l2)
      ) {
        break;
      }
      p.push(renderInline(lines[i]));
      i++;
    }
    out.push(`<p>${p.join('<br/>')}</p>`);
  }
  return out.join('');
}

let mermaidLoadPromise = null;
let mermaidSeq = 0;

function ensureMermaid() {
  if (window.mermaid) return Promise.resolve(window.mermaid);
  if (mermaidLoadPromise) return mermaidLoadPromise;
  mermaidLoadPromise = new Promise((resolve) => {
    const s = document.createElement('script');
    s.src = 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js';
    s.async = true;
    s.onload = () => resolve(window.mermaid || null);
    s.onerror = () => resolve(null);
    document.head.appendChild(s);
  });
  return mermaidLoadPromise;
}

function toggleMermaidSource(btn) {
  const card = btn.closest('.md-mermaid');
  if (!card) return;
  const svgBox = card.querySelector('.mermaid-svg');
  const srcBox = card.querySelector('.mermaid-src');
  if (!svgBox || !srcBox) return;
  const showingSrc = !srcBox.hidden;
  srcBox.hidden = showingSrc;
  svgBox.hidden = !showingSrc;
  btn.textContent = showingSrc ? 'Source' : 'Diagram';
}

function copyMermaid(btn) {
  const card = btn.closest('.md-mermaid');
  const pre = card && card.querySelector('.mermaid-src code');
  if (!pre) return;
  if (navigator.clipboard) navigator.clipboard.writeText(pre.textContent || '');
  const old = btn.textContent;
  btn.textContent = 'Copied';
  setTimeout(() => { btn.textContent = old; }, 1200);
}

async function renderMermaidBlocks(root) {
  const scope = root || el('chat');
  if (!scope) return;
  const nodes = Array.from(scope.querySelectorAll('.md-mermaid'));
  if (nodes.length === 0) return;
  const m = await ensureMermaid();
  if (!m) return;
  const theme = state.palette === 'dark' ? 'dark' : 'default';
  try {
    m.initialize({ startOnLoad: false, theme, securityLevel: 'strict' });
  } catch (_) {}
  for (const card of nodes) {
    const srcEl = card.querySelector('.mermaid-src code');
    const svgBox = card.querySelector('.mermaid-svg');
    const srcBox = card.querySelector('.mermaid-src');
    if (!srcEl || !svgBox || !srcBox) continue;
    const src = srcEl.textContent || '';
    if (!src.trim()) continue;
    if (card.dataset.renderedTheme === theme && card.dataset.renderedSrc === src) continue;
    try {
      const uid = `mmd_${++mermaidSeq}`;
      const res = await m.render(uid, src);
      svgBox.innerHTML = res.svg || '';
      svgBox.hidden = false;
      srcBox.hidden = true;
      card.dataset.renderedTheme = theme;
      card.dataset.renderedSrc = src;
      const tog = card.querySelector('.mermaid-toggle');
      if (tog) { tog.hidden = false; tog.textContent = 'Source'; }
    } catch (_) {
      // Keep raw source visible if Mermaid syntax is invalid or incomplete.
      svgBox.hidden = true;
      srcBox.hidden = false;
    }
  }
}

function renderMarkdown(raw) {
  const text = String(raw || '').replace(/\r\n/g, '\n');
  const parts = text.split('```');
  let html = '';
  for (let i = 0; i < parts.length; i++) {
    if (i % 2 === 0) {
      if (parts[i]) html += renderBlocks(parts[i]);
    } else {
      const block = parts[i];
      const nl = block.indexOf('\n');
      const lang = nl >= 0 ? block.slice(0, nl).trim() : '';
      const code = nl >= 0 ? block.slice(nl + 1) : block;
      const closed = i + 1 < parts.length;
      if (closed && lang.toLowerCase() === 'mermaid') {
        html +=
          `<div class="md-code md-mermaid">` +
          `<div class="md-code-head"><span>mermaid</span>` +
          `<div style="display:flex;gap:6px;">` +
          `<button class="btn btn-sm mermaid-toggle" hidden onclick="toggleMermaidSource(this)">Source</button>` +
          `<button class="btn btn-sm" onclick="copyMermaid(this)">Copy</button>` +
          `</div></div>` +
          `<div class="mermaid-svg" hidden></div>` +
          `<pre class="mermaid-src"><code>${esc(code)}</code></pre></div>`;
      } else {
        html +=
          `<div class="md-code">` +
          `<div class="md-code-head"><span>${esc(lang || 'code')}</span>` +
          `<button class="btn btn-sm" onclick="copyCode(this)">Copy</button></div>` +
          `<pre><code>${esc(code)}</code></pre></div>`;
      }
    }
  }
  return html;
}

function toolSummary(msg, prefix) {
  const s = String(msg || '').trim();
  const sp = s.indexOf(' ');
  const name = sp > 0 ? s.slice(0, sp) : s;
  const rest = sp > 0 ? s.slice(sp + 1).trim() : '';
  let brief = '';
  if (rest.startsWith('{')) {
    try {
      const o = JSON.parse(rest);
      brief = o.file_path || o.path || o.pattern || o.command || '';
    } catch (_) {}
  } else if (rest.startsWith('->')) {
    brief = rest.slice(2).trim().split('\n')[0];
  }
  if (brief.length > 56) brief = `${brief.slice(0, 56)}…`;
  return `${prefix} ${esc(name)}${brief ? ` · <span style="font-weight:400;opacity:0.85;">${esc(brief)}</span>` : ''}`;
}

function renderEditDiff(msg) {
  const s = String(msg || '').trim();
  if (!s.startsWith('Edit ')) return null;
  const rest = s.slice(5).trim();
  if (!rest.startsWith('{')) return null;
  try {
    const o = JSON.parse(rest);
    if (typeof o.old_string !== 'string' || typeof o.new_string !== 'string') return null;
    const oldLines = o.old_string.split('\n');
    const newLines = o.new_string.split('\n');
    const html = [
      ...oldLines.map((l) => `<div class="diff-line diff-del">- ${esc(l)}</div>`),
      ...newLines.map((l) => `<div class="diff-line diff-add">+ ${esc(l)}</div>`),
    ].join('');
    return `<div class="diff-box">${html}</div>`;
  } catch (_) {
    return null;
  }
}

function fmtTokens(n) {
  const num = Number(n || 0);
  if (num >= 1000000) return `${(num / 1000000).toFixed(1)}M`;
  if (num >= 1000) return `${(num / 1000).toFixed(1)}k`;
  return String(num);
}

function updateTokenPill(s) {
  const tp = el('tok-pill');
  if (!tp) return;
  if (!s) {
    tp.textContent = '0 in · 0 out tok';
    return;
  }
  tp.textContent = `${fmtTokens(s.input_tokens)} in · ${fmtTokens(s.output_tokens)} out tok`;
}

const THINK_ICONS = ['⋆', '✴', '✺', '✻'];
const THINK_WORDS = [
  'Accomplishing', 'Architecting', 'Brewing', 'Calculating', 'Cerebrating',
  'Cogitating', 'Combobulating', 'Composing', 'Concocting', 'Contemplating',
  'Crafting', 'Crystallizing', 'Deciphering', 'Deliberating', 'Elucidating',
  'Envisioning', 'Fermenting', 'Flambéing', 'Forging', 'Harmonizing',
  'Hyperspacing', 'Ideating', 'Incubating', 'Manifesting', 'Marinating',
  'Metamorphosing', 'Mulling', 'Noodling', 'Orchestrating', 'Percolating',
  'Pondering', 'Processing', 'Quantumizing', 'Reticulating', 'Ruminating',
  'Scheming', 'Simmering', 'Spelunking', 'Spinning', 'Synthesizing',
  'Thinking', 'Tinkering', 'Transmuting', 'Unfurling', 'Vibing',
  'Warping', 'Whirring', 'Wrangling', 'Zesting', 'Zigzagging',
];
let thinkTimer = null;
let thinkWordCur = 'Working';
let thinkStartMs = 0;

function pastTenseWord(w) {
  if (w === 'Thinking') return 'Thought';
  if (w === 'Doing') return 'Did';
  if (w === 'Spinning') return 'Spun';
  if (w.endsWith("in'")) return `${w.slice(0, -3)}ed`;
  if (!w.endsWith('ing')) return `${w}ed`;
  const stem = w.slice(0, -3);
  if (stem.endsWith('é')) return `${stem}d`;
  if (stem.endsWith('y')) return `${stem.slice(0, -1)}ied`;
  return `${stem}ed`;
}

let thinkLiveTok = 0;

function showThinking() {
  hideThinking();
  thinkWordCur = THINK_WORDS[Math.floor(Math.random() * THINK_WORDS.length)];
  thinkStartMs = Date.now();
  thinkLiveTok = 0;
  let frame = 0;
  const d = document.createElement('div');
  d.className = 'pending-think';
  const renderFrame = () => {
    const icon = THINK_ICONS[frame % THINK_ICONS.length];
    const secs = Math.floor((Date.now() - thinkStartMs) / 1000);
    const parts = [];
    if (secs >= 1) parts.push(`${secs}s`);
    if (thinkLiveTok > 0) parts.push(`↓ ${fmtTokens(thinkLiveTok)} tokens`);
    const meta = parts.length ? ` <span style="color:var(--muted)">(${parts.join(' · ')})</span>` : '';
    d.innerHTML = `<span class="shimmer-text">${icon} ${esc(thinkWordCur)}...</span>${meta}`;
    frame++;
  };
  renderFrame();
  el('chat').appendChild(d);
  state.thinkEl = d;
  thinkTimer = setInterval(renderFrame, 250);
  el('chat').scrollTop = el('chat').scrollHeight;
}

function hideThinking() {
  if (thinkTimer) {
    clearInterval(thinkTimer);
    thinkTimer = null;
  }
  if (state.thinkEl && state.thinkEl.parentNode) {
    state.thinkEl.parentNode.removeChild(state.thinkEl);
  }
  state.thinkEl = null;
}

async function api(path, opts) {
  const r = await fetch(path, opts || {});
  const t = await r.text();
  try {
    return { ok: r.ok, status: r.status, data: JSON.parse(t) };
  } catch (_) {
    return { ok: r.ok, status: r.status, data: { raw: t } };
  }
}

function syncUrl(sid, push) {
  if (!window.history) return;
  const target = sid ? `/s/${encodeURIComponent(sid)}` : '/';
  if (window.location.pathname === target) return;
  if (push) {
    window.history.pushState({ sid }, '', target);
  } else {
    window.history.replaceState({ sid }, '', target);
  }
}

function readSidFromUrl() {
  const m = window.location.pathname.match(/^\/s\/([^/?#]+)/);
  if (m) return decodeURIComponent(m[1]);
  const ds = (document.body && document.body.dataset.initialSid) || '';
  return ds;
}

function draftKey(sid) {
  return `agentx_draft_${sid || 'new'}`;
}

function saveDraft() {
  const ta = el('prompt-input');
  if (!ta) return;
  try {
    sessionStorage.setItem(draftKey(state.sid), ta.value);
  } catch (_) {}
}

function restoreDraft(sid) {
  const ta = el('prompt-input');
  if (!ta) return;
  try {
    const saved = sessionStorage.getItem(draftKey(sid));
    if (saved !== null && ta.value === '') {
      ta.value = saved;
    }
  } catch (_) {}
}

function applyTheme(m) {
  state.manifest = m;
  const th = (m && m.theme) || {};
  const panelCss = ((m && m.panels) || []).map((p) => p.css || '').join('\n');
  el('theme-style').textContent = `${th.css || ''}\n${panelCss}`;
  el('brand-icon').textContent = th.brand_icon || '◆';
  el('brand-title').textContent = th.brand_title || 'Hxo';
  document.documentElement.setAttribute('data-palette', state.palette);
  setModeBadge((m && m.mode) || 'edit');
  renderRightPanels((m && m.panels) || []);
}

function setModeBadge(mode) {
  state.mode = mode;
  const b = el('mode-btn');
  b.textContent = `mode: ${mode}`;
  const cls = mode === 'plan' ? 'mode-plan' : mode === 'ask' ? 'mode-ask' : 'mode-edit';
  b.className = `pill ${cls}`;
}

async function toggleMode() {
  const next = state.mode === 'ask' ? 'edit' : state.mode === 'edit' ? 'plan' : 'ask';
  const r = await api('/mode', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode: next }),
  });
  if (r.ok) {
    setModeBadge(r.data.mode);
    refreshHealth();
  }
}

function togglePalette() {
  state.palette = state.palette === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-palette', state.palette);
  renderMermaidBlocks(el('chat'));
}

async function refreshHealth() {
  const r = await api('/health');
  if (r.ok) {
    el('health-pill').textContent = `${r.data.active_tools} tools · ${r.data.plugins} plugins`;
    setModeBadge(r.data.mode);
  }
}

async function refreshManifest() {
  const r = await api('/ui/manifest');
  if (r.ok) applyTheme(r.data);
}

function renderRightPanels(panels) {
  const app = el('app-root');
  const tabs = el('right-tabs');
  if (!panels || panels.length === 0) {
    app.classList.remove('has-right');
    tabs.innerHTML = '';
    el('right-body').innerHTML = '';
    return;
  }
  app.classList.add('has-right');
  if (!panels.some((p) => p.id === state.rightTab)) {
    state.rightTab = panels[0].id;
  }
  tabs.innerHTML = panels
    .map(
      (p) =>
        `<button class="btn btn-sm ${p.id === state.rightTab ? 'btn-accent' : ''}" onclick="selectRightTab('${esc(p.id)}')">${esc(p.title || p.id)}</button>`
    )
    .join('');
  const cur = panels.find((p) => p.id === state.rightTab) || panels[0];
  if (cur.kind === 'workspace_files') {
    loadWorkspaceFiles();
  } else if (cur.kind === 'team_bus') {
    loadTeamPanel();
  } else {
    el('right-body').innerHTML =
      cur.html || `<div style="color:var(--muted)">Plugin panel: ${esc(cur.title || cur.id)}</div>`;
  }
}

async function loadTeamPanel() {
  const rb = el('right-body');
  if (!rb) return;
  const [sr, mr] = await Promise.all([api('/sessions'), api('/team/messages')]);
  const sessions = (sr.ok && Array.isArray(sr.data)) ? sr.data : [];
  const msgs = (mr.ok && Array.isArray(mr.data)) ? mr.data : [];
  const opts = [
    `<option value="*">* (Broadcast all)</option>`,
    ...sessions.map((s) => `<option value="${esc(s.name || s.id)}">${esc(s.name ? `${s.name} (${s.id})` : s.id)}</option>`),
  ].join('');
  let html =
    `<div class="files-head"><span style="color:var(--muted)">${sessions.length} peer sessions</span>` +
    `<button class="btn btn-sm" onclick="loadTeamPanel()">Refresh</button></div>`;
  html += `<div style="display:flex;flex-direction:column;gap:4px;margin-bottom:10px;">` +
    sessions.map((s) => {
      const label = s.name ? `<strong>${esc(s.name)}</strong> <span style="color:var(--muted);font-size:11px;">${esc(s.id)}</span>` : `<span>${esc(s.id)}</span>`;
      const active = s.id === state.sid ? ' style="border-color:var(--accent);"' : '';
      return `<div class="file-row"${active} onclick="selectSession('${esc(s.id)}', true)">` +
        `<div style="display:flex;justify-content:space-between;gap:6px;"><span>${label}</span>` +
        `<span style="color:var(--muted);font-size:11px;">${esc(s.status)} · ${esc(s.mode)}</span></div></div>`;
    }).join('') +
    `</div>`;
  html +=
    `<div style="border-top:1px solid var(--border);padding-top:8px;margin-bottom:10px;">` +
    `<div style="font-size:11.5px;color:var(--muted);margin-bottom:4px;">Send message from current session:</div>` +
    `<select id="team-to" style="width:100%;margin-bottom:4px;padding:4px 6px;background:var(--surface-2);color:var(--text);border:1px solid var(--border);border-radius:6px;font-size:12px;">${opts}</select>` +
    `<div style="display:flex;gap:4px;">` +
    `<input id="team-msg" placeholder="Message peer agent..." style="flex:1;padding:4px 6px;background:var(--surface-2);color:var(--text);border:1px solid var(--border);border-radius:6px;font-size:12px;"/>` +
    `<button class="btn btn-sm btn-accent" onclick="sendTeamPanelMsg()">Send</button>` +
    `</div></div>`;
  html += `<div style="font-size:11.5px;color:var(--muted);margin-bottom:4px;">Recent peer traffic (${msgs.length}):</div>`;
  if (!msgs.length) {
    html += `<div style="color:var(--muted);font-size:12px;">No peer messages yet. Use /msg or SendMessage.</div>`;
  } else {
    html += msgs.slice().reverse().map((m) => {
      const fr = m.from_name || m.from_id;
      const to = m.to_name || m.to_id;
      return `<div class="card" style="margin-bottom:6px;padding:6px 8px;font-size:12px;">` +
        `<div style="color:var(--accent);font-weight:600;">✉ ${esc(fr)} → ${esc(to)}</div>` +
        `<div style="white-space:pre-wrap;margin-top:2px;">${esc(m.body)}</div></div>`;
    }).join('');
  }
  rb.innerHTML = html;
}

async function sendTeamPanelMsg() {
  const sid = await ensureSession(false);
  const toEl = el('team-to');
  const msgEl = el('team-msg');
  if (!sid || !toEl || !msgEl) return;
  const to = toEl.value.trim();
  const message = msgEl.value.trim();
  if (!to || !message) return;
  msgEl.value = '';
  const r = await api(`/sessions/${encodeURIComponent(sid)}/message_agent`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ to, message, wake: true }),
  });
  if (r.ok) {
    await loadTeamPanel();
  }
}

function selectRightTab(id) {
  state.rightTab = id;
  renderRightPanels((state.manifest && state.manifest.panels) || []);
}

async function loadWorkspaceFiles() {
  const rb = el('right-body');
  rb.innerHTML = '<div style="color:var(--muted);margin-bottom:6px;">Loading workspace...</div>';
  const r = await api('/workspace/files');
  if (!r.ok) {
    rb.innerHTML = '<div style="color:var(--err)">Failed to list files</div>';
    return;
  }
  const fs = (r.data && r.data.files) || [];
  let html =
    `<div class="files-head"><span style="color:var(--muted)">${fs.length} files</span>` +
    `<button class="btn btn-sm" onclick="loadWorkspaceFiles()">Refresh</button></div>`;
  html +=
    `<div id="file-list">` +
    fs.map((f) => `<div class="file-row" onclick="openWorkspaceFile('${encodeURIComponent(f)}')">${esc(f)}</div>`).join('') +
    `</div><div id="file-preview"></div>`;
  rb.innerHTML = html;
}

let openFilePath = '';
let openFileContent = '';

function renderFilePreview(editing, note) {
  const pv = el('file-preview');
  if (!pv || !openFilePath) return;
  const noteHtml = note ? `<span style="color:var(--ok);font-size:11px;">${esc(note)}</span>` : '';
  if (editing) {
    pv.innerHTML =
      `<div class="file-actions">` +
      `<span style="font-weight:600;font-size:11.5px;color:var(--accent);overflow:hidden;text-overflow:ellipsis;">${esc(openFilePath)}</span>` +
      `<div style="display:flex;gap:4px;">` +
      `<button class="btn btn-sm btn-accent" onclick="saveOpenFile()">Save</button>` +
      `<button class="btn btn-sm" onclick="renderFilePreview(false)">Cancel</button>` +
      `</div></div>` +
      `<textarea id="file-editor-ta" class="file-edit"></textarea>`;
    const ta = el('file-editor-ta');
    if (ta) {
      ta.value = openFileContent;
      ta.addEventListener('keydown', (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
          e.preventDefault();
          saveOpenFile();
        }
      });
    }
    return;
  }
  pv.innerHTML =
    `<div class="file-actions">` +
    `<span style="font-weight:600;font-size:11.5px;color:var(--accent);overflow:hidden;text-overflow:ellipsis;">${esc(openFilePath)}</span>` +
    `<div style="display:flex;align-items:center;gap:6px;">${noteHtml}` +
    `<button class="btn btn-sm" onclick="renderFilePreview(true)">Edit</button></div></div>` +
    `<pre class="file-view">${esc(openFileContent)}</pre>`;
}

async function openWorkspaceFile(encPath) {
  const p = decodeURIComponent(encPath);
  const r = await api(`/workspace/file?path=${encPath}`);
  const pv = el('file-preview');
  if (!pv) return;
  if (!r.ok) {
    pv.innerHTML = `<div style="color:var(--err);margin-top:8px;">${esc((r.data && r.data.error) || 'Read failed')}</div>`;
    return;
  }
  openFilePath = p;
  openFileContent = r.data.content || '';
  renderFilePreview(false);
}

async function saveOpenFile() {
  const ta = el('file-editor-ta');
  if (!ta || !openFilePath) return;
  const nextContent = ta.value;
  const r = await api('/workspace/file', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: openFilePath, content: nextContent }),
  });
  if (!r.ok) {
    const pv = el('file-preview');
    if (pv) {
      const err = document.createElement('div');
      err.style.color = 'var(--err)';
      err.style.marginTop = '6px';
      err.textContent = (r.data && r.data.error) || 'Save failed';
      pv.appendChild(err);
    }
    return;
  }
  openFileContent = nextContent;
  renderFilePreview(false, 'Saved');
}

async function loadSessions() {
  const r = await api('/sessions');
  if (!r.ok) return [];
  const list = r.data || [];
  el('sess-list').innerHTML = list
    .map(
      (s) =>
        `<div class="sess-item ${s.id === state.sid ? 'active' : ''}" onclick="selectSession('${esc(s.id)}', true)">` +
        `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${esc(s.id)}">${esc(s.name || s.id)}</span>` +
        `<span style="display:flex;align-items:center;gap:4px;">` +
        `<span style="color:var(--muted);font-size:11px;">t${s.turns}</span>` +
        `<button class="sess-del" title="Rename session" onclick="renameSessionPrompt('${esc(s.id)}','${esc(s.name || '')}',event)">✎</button>` +
        `<button class="sess-del" title="Delete session" onclick="deleteSession('${esc(s.id)}', event)">×</button>` +
        `</span></div>`
    )
    .join('');
  const cur = list.find((s) => s.id === state.sid);
  if (cur) {
    el('sess-pill').textContent = cur.name ? `${cur.name} · ${cur.id}` : cur.id;
    updateTokenPill(cur);
  }
  return list;
}

async function renameSessionPrompt(sid, curName, ev) {
  if (ev) ev.stopPropagation();
  const next = window.prompt('Rename session:', curName || '');
  if (!next || !next.trim()) return;
  const r = await api(`/sessions/${encodeURIComponent(sid)}/rename`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: next.trim() }),
  });
  if (r.ok) {
    await loadSessions();
  }
}

async function deleteSession(sid, ev) {
  if (ev) ev.stopPropagation();
  const r = await api(`/sessions/${encodeURIComponent(sid)}`, { method: 'DELETE' });
  if (!r.ok) return;
  if (state.sid === sid) {
    await newSession();
  } else {
    await loadSessions();
  }
}

async function ensureSession(pushUrl) {
  if (state.sid) return state.sid;
  if (state.creatingSession) return state.creatingSession;
  state.creatingSession = (async () => {
    const r = await api('/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: state.mode }),
    });
    state.creatingSession = null;
    if (!r.ok) return null;
    const sid = r.data.id;
    selectSession(sid, !!pushUrl, true);
    await loadSessions();
    return sid;
  })();
  return state.creatingSession;
}

async function newSession() {
  if (state.es) {
    state.es.close();
    state.es = null;
  }
  state.sid = null;
  state.after = 0;
  state.liveNode = null;
  state.liveTurn = 0;
  state.liveRaw = '';
  state.pendingUser = null;
  state.pendingBar = null;
  state.streamedTurns = {};
  hideThinking();
  el('chat').innerHTML = '';
  el('sess-pill').textContent = 'new chat';
  updateTokenPill(null);
  el('prompt-input').value = '';
  syncUrl(null, true);
  await loadSessions();
  el('prompt-input').focus();
}

async function selectSession(sid, pushUrl, keepDraft) {
  if (state.es) {
    state.es.close();
    state.es = null;
  }
  state.sid = sid;
  state.after = 0;
  state.liveNode = null;
  state.liveTurn = 0;
  state.liveRaw = '';
  state.pendingUser = null;
  state.pendingBar = null;
  state.streamedTurns = {};
  hideThinking();
  el('chat').innerHTML = '';
  el('sess-pill').textContent = sid;
  syncUrl(sid, !!pushUrl);
  if (!keepDraft) {
    el('prompt-input').value = '';
    restoreDraft(sid);
  } else {
    saveDraft();
  }
  loadSessions();
  const snap = await api(`/sessions/${encodeURIComponent(sid)}/events?after=0`);
  if (state.sid !== sid) return;
  if (snap.ok && Array.isArray(snap.data.events)) {
    for (const item of snap.data.events) {
      if (item.seq > state.after) state.after = item.seq;
      renderEvent(item);
    }
    renderMermaidBlocks(el('chat'));
  }
  connectStream(sid);
}

function connectStream(sid) {
  const es = new EventSource(`/sessions/${encodeURIComponent(sid)}/stream?after=${state.after}`);
  state.es = es;
  es.onmessage = (ev) => {
    try {
      const item = JSON.parse(ev.data);
      if (item.seq > state.after) state.after = item.seq;
      renderEvent(item);
    } catch (_) {}
  };
  es.addEventListener('live_tokens', (ev) => {
    try {
      const d = JSON.parse(ev.data);
      if (d && Number(d.tokens) > thinkLiveTok) {
        thinkLiveTok = Number(d.tokens);
      }
    } catch (_) {}
  });
}

function ensureLiveNode(turn) {
  if (state.liveNode && state.liveTurn === turn) return state.liveNode;
  const wrap = document.createElement('div');
  wrap.className = 'msg msg-assistant';
  const prose = document.createElement('div');
  prose.className = 'msg-prose';
  wrap.appendChild(prose);
  el('chat').appendChild(wrap);
  state.liveNode = prose;
  state.liveTurn = turn;
  state.liveRaw = '';
  return prose;
}

function renderEvent(ev) {
  const chat = el('chat');
  if (ev.kind === 'text_delta') {
    hideThinking();
    const n = ensureLiveNode(ev.turn);
    state.liveRaw += ev.message;
    state.streamedTurns[ev.turn] = true;
    n.innerHTML = renderMarkdown(state.liveRaw);
    chat.scrollTop = chat.scrollHeight;
    return;
  }
  if (ev.kind === 'text') {
    hideThinking();
    if (!state.streamedTurns[ev.turn]) {
      const n = ensureLiveNode(ev.turn);
      state.liveRaw = ev.message;
      n.innerHTML = renderMarkdown(ev.message);
    }
    state.liveNode = null;
    state.liveRaw = '';
    renderMermaidBlocks(chat);
    chat.scrollTop = chat.scrollHeight;
    return;
  }
  state.liveNode = null;
  state.liveRaw = '';
  if (ev.kind === 'user') {
    if (state.pendingUser !== null) {
      if (state.pendingBar) {
        state.pendingBar.innerHTML =
          `<span>Turn ${ev.turn}</span>` +
          `<button class="btn btn-sm" onclick="rewindTurn(${ev.turn})">↺ Rewind</button>`;
      }
      state.pendingUser = null;
      state.pendingBar = null;
    } else {
      const d = document.createElement('div');
      d.className = 'msg msg-user';
      d.textContent = ev.message;
      const bar = document.createElement('div');
      bar.className = 'turn-bar';
      bar.innerHTML =
        `<span>Turn ${ev.turn}</span>` +
        `<button class="btn btn-sm" onclick="rewindTurn(${ev.turn})">↺ Rewind</button>`;
      chat.appendChild(d);
      chat.appendChild(bar);
    }
  } else if (ev.kind === 'thinking') {
    hideThinking();
    const det = document.createElement('details');
    det.className = 'card';
    det.innerHTML = `<summary><span class="thinking-spin">✳</span> Thinking (turn ${ev.turn})</summary><pre>${esc(ev.message)}</pre>`;
    chat.appendChild(det);
  } else if (ev.kind === 'tool_start') {
    hideThinking();
    const det = document.createElement('details');
    det.className = 'card tool-card';
    const diffHtml = renderEditDiff(ev.message);
    if (diffHtml) {
      det.open = true;
      det.innerHTML = `<summary>${toolSummary(ev.message, '✎')}</summary>${diffHtml}`;
    } else {
      det.innerHTML = `<summary>${toolSummary(ev.message, '⚙')}</summary><pre>${esc(ev.message)}</pre>`;
    }
    chat.appendChild(det);
  } else if (ev.kind === 'tool_done') {
    const rawMsg = String(ev.message || '');
    const isErr = rawMsg.includes('error:') || rawMsg.includes('exit ');
    const det = document.createElement('details');
    det.className = `card tool-card ${isErr ? 'tool-err' : 'tool-ok'}`;
    const hasDiff = rawMsg.includes('\n--- a/') || rawMsg.includes('\n+++ b/');
    if (hasDiff) {
      const idx = rawMsg.indexOf(' -> ');
      const body = idx >= 0 ? rawMsg.slice(idx + 4) : rawMsg;
      const dhtml = body.split('\n').map((l) => {
        if (l.startsWith('+++') || l.startsWith('---') || l.startsWith('@@')) return `<div class="diff-line" style="font-weight:600;opacity:0.85;">${esc(l)}</div>`;
        if (l.startsWith('+')) return `<div class="diff-line diff-add">${esc(l)}</div>`;
        if (l.startsWith('-')) return `<div class="diff-line diff-del">${esc(l)}</div>`;
        return `<div class="diff-line">${esc(l)}</div>`;
      }).join('');
      det.open = true;
      det.innerHTML = `<summary>${toolSummary(rawMsg, isErr ? '✕' : '✓')}</summary><div class="diff-box">${dhtml}</div>`;
    } else {
      det.innerHTML = `<summary>${toolSummary(rawMsg, isErr ? '✕' : '✓')}</summary><pre>${esc(rawMsg)}</pre>`;
    }
    chat.appendChild(det);
  } else if (ev.kind === 'approval_required') {
    hideThinking();
    let ap = {};
    try { ap = JSON.parse(ev.message); } catch (_) {}
    const box = document.createElement('div');
    box.className = 'approval-card';
    box.innerHTML =
      `<div><strong>Approval required:</strong> ${esc(ap.summary || ev.message)}</div>` +
      `<div style="display:flex;gap:8px;">` +
      `<button class="btn btn-accent" onclick="decideApproval('${esc(ap.id)}',true,false,'${esc(ap.tool || '')}',this)">Allow</button>` +
      `<button class="btn" onclick="decideApproval('${esc(ap.id)}',true,true,'${esc(ap.tool || '')}',this)">Always</button>` +
      `<button class="btn" onclick="decideApproval('${esc(ap.id)}',false,false,'${esc(ap.tool || '')}',this)">Deny</button>` +
      `</div>`;
    chat.appendChild(box);
  } else if (ev.kind === 'error' || ev.kind === 'policy_denied') {
    hideThinking();
    const d = document.createElement('div');
    d.className = 'card tool-err';
    d.textContent = `[${ev.kind}] ${ev.message}`;
    chat.appendChild(d);
  } else if (ev.kind === 'policy_hint') {
    const d = document.createElement('div');
    d.className = 'card';
    d.style.borderColor = 'var(--warn)';
    d.innerHTML = `<span style="color:var(--warn);font-weight:600;">◆ Tool Hint:</span> ${esc(ev.message)}`;
    chat.appendChild(d);
  } else if (ev.kind === 'user_steer') {
    if (state.pendingUser !== null) {
      if (state.pendingBar) {
        state.pendingBar.innerHTML = `<span>↳ Steered at turn ${ev.turn}</span>`;
      }
      state.pendingUser = null;
      state.pendingBar = null;
    } else {
      const d = document.createElement('div');
      d.className = 'msg msg-user';
      d.textContent = ev.message;
      const bar = document.createElement('div');
      bar.className = 'turn-bar';
      bar.innerHTML = `<span>↳ Steered at turn ${ev.turn}</span>`;
      chat.appendChild(d);
      chat.appendChild(bar);
    }
  } else if (ev.kind === 'subagent_start' || ev.kind === 'subagent_done') {
    const d = document.createElement('div');
    d.className = 'card';
    d.innerHTML = `<span style="color:var(--accent);font-weight:600;">◎ Subagent:</span> ${esc(ev.message)}`;
    chat.appendChild(d);
  } else if (ev.kind === 'agent_msg') {
    const d = document.createElement('div');
    d.className = 'card';
    d.innerHTML = `<span style="color:var(--accent);font-weight:600;">✉ Agent Message:</span> ${esc(ev.message)}`;
    chat.appendChild(d);
    if (state.rightTab === 'team') loadTeamPanel();
  } else if (ev.kind === 'turn_done' || ev.kind === 'canceled') {
    hideThinking();
    if (thinkStartMs > 0) {
      const secs = Math.max(1, Math.floor((Date.now() - thinkStartMs) / 1000));
      const label = ev.kind === 'canceled' ? `Canceled after ${secs}s` : `${pastTenseWord(thinkWordCur)} for ${secs}s`;
      const doneEl = document.createElement('div');
      doneEl.className = 'turn-bar';
      doneEl.textContent = `✻ ${label}`;
      chat.appendChild(doneEl);
      thinkStartMs = 0;
    }
    renderMermaidBlocks(chat);
    loadSessions();
  }
  chat.scrollTop = chat.scrollHeight;
}

async function decideApproval(aid, allow, always, tool, btn) {
  const r = await api(`/sessions/${encodeURIComponent(state.sid)}/approve`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id: aid, allow, always, tool }),
  });
  if (r.ok && btn && btn.parentNode) {
    btn.parentNode.innerHTML =
      `<span style="color:var(--muted)">${allow ? (always ? 'Allowed for session' : 'Allowed') : 'Denied'}</span>`;
  }
}

async function rewindTurn(turn) {
  if (!state.sid) return;
  const r = await api(`/sessions/${encodeURIComponent(state.sid)}/rewind`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ target_turn: turn, restore_files: true }),
  });
  if (r.ok) {
    const d = document.createElement('div');
    d.className = 'card';
    d.textContent = `↺ Rewound to turn ${turn} (files restored: ${r.data.files_restored})`;
    el('chat').appendChild(d);
    loadWorkspaceFiles();
  }
}

const WEB_SLASH_CMDS = [
  { name: '/ask', desc: 'Switch to ask mode (prompt before edits and shell)' },
  { name: '/plan', desc: 'Switch to read-only plan mode' },
  { name: '/edit', desc: 'Switch to edit mode (allows edits and shell)' },
  { name: '/rename', desc: 'Rename this session (/rename <name>)', needsArg: true },
  { name: '/msg', desc: 'Message another agent session (/msg <name|id|*> <text>)', needsArg: true },
  { name: '/compact', desc: 'Compact conversation context now (/compact [focus])' },
  { name: '/context', desc: 'Show context window token breakdown vs budget' },
  { name: '/model', desc: 'Switch active model live (/model <name>)', needsArg: true },
  { name: '/clear', desc: 'Clear conversation context for this session' },
  { name: '/rewind', desc: 'Rewind to an earlier turn (/rewind <turn>)', needsArg: true },
  { name: '/plugins', desc: 'Open Ambient plugins and theme drawer' },
  { name: '/export', desc: 'Download this conversation as Markdown' },
  { name: '/help', desc: 'Show slash commands and shortcuts' },
];
let slashSel = 0;
let slashMatches = [];
let pendingImages = [];

function renderAttachBar() {
  const bar = el('attach-bar');
  if (!bar) return;
  if (!pendingImages.length) {
    bar.hidden = true;
    bar.innerHTML = '';
    return;
  }
  bar.hidden = false;
  bar.innerHTML = pendingImages
    .map(
      (img, idx) =>
        `<span class="attach-chip"><img src="${img.preview}" alt=""/>` +
        `<span>[Image #${idx + 1}]</span>` +
        `<button onclick="removePendingImage(${idx})" title="Remove">×</button></span>`
    )
    .join('');
}

function removePendingImage(idx) {
  pendingImages.splice(idx, 1);
  renderAttachBar();
}

function addImageFiles(fileList) {
  if (!fileList) return;
  for (const f of Array.from(fileList)) {
    if (!f || !String(f.type || '').startsWith('image/')) continue;
    const reader = new FileReader();
    reader.onload = () => {
      const url = String(reader.result || '');
      const comma = url.indexOf(',');
      if (comma < 0) return;
      const b64 = url.slice(comma + 1);
      pendingImages.push({
        name: f.name || 'image.png',
        media_type: f.type || 'image/png',
        data: b64,
        preview: url,
      });
      renderAttachBar();
    };
    reader.readAsDataURL(f);
  }
}

function updateSlashMenu() {
  const ta = el('prompt-input');
  const menu = el('slash-menu');
  if (!ta || !menu) return;
  const val = ta.value;
  if (!val.startsWith('/') || val.includes(' ') || val.includes('\n')) {
    slashMatches = [];
    menu.hidden = true;
    return;
  }
  const q = val.toLowerCase();
  slashMatches = WEB_SLASH_CMDS.filter((c) => c.name.startsWith(q) || c.desc.toLowerCase().includes(q.slice(1)));
  if (!slashMatches.length) {
    menu.hidden = true;
    return;
  }
  if (slashSel >= slashMatches.length) slashSel = 0;
  menu.hidden = false;
  menu.innerHTML = slashMatches
    .map(
      (c, i) =>
        `<div class="slash-item ${i === slashSel ? 'active' : ''}" onmousedown="event.preventDefault();pickSlashCmd(${i})">` +
        `<span class="slash-name">${esc(c.name)}</span><span class="slash-desc">${esc(c.desc)}</span></div>`
    )
    .join('');
}

function pickSlashCmd(idx) {
  const c = slashMatches[idx];
  const ta = el('prompt-input');
  if (!c || !ta) return;
  if (c.needsArg) {
    ta.value = `${c.name} `;
    updateSlashMenu();
    ta.focus();
  } else {
    ta.value = c.name;
    updateSlashMenu();
    sendPrompt();
  }
}

async function exportSession() {
  if (!state.sid) return;
  window.location.href = `/sessions/${encodeURIComponent(state.sid)}/export`;
}

async function handleWebSlash(txt) {
  if (txt === '/plan' || txt === '/edit' || txt === '/ask') {
    const mode = txt.slice(1);
    const r = await api('/mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
    });
    if (r.ok) {
      setModeBadge(r.data.mode);
      await refreshHealth();
    }
    return true;
  }
  if (txt.startsWith('/rename ')) {
    const sid = await ensureSession(false);
    const name = txt.slice(8).trim();
    if (sid && name) {
      const r = await api(`/sessions/${encodeURIComponent(sid)}/rename`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name }),
      });
      const d = document.createElement('div');
      d.className = 'card';
      d.textContent = r.ok ? `✓ Renamed session to "${name}".` : `✕ Rename failed: ${(r.data && r.data.error) || ''}`;
      el('chat').appendChild(d);
      if (r.ok) await loadSessions();
    }
    return true;
  }
  if (txt.startsWith('/msg ')) {
    const sid = await ensureSession(false);
    const rest = txt.slice(5).trim();
    const sp = rest.indexOf(' ');
    if (sid && sp > 0) {
      const to = rest.slice(0, sp).trim();
      const message = rest.slice(sp + 1).trim();
      const r = await api(`/sessions/${encodeURIComponent(sid)}/message_agent`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ to, message, wake: true }),
      });
      const d = document.createElement('div');
      d.className = 'card';
      d.textContent = r.ok ? `✉ ${(r.data && r.data.result) || 'Message delivered'}` : `✕ ${(r.data && r.data.error) || 'Delivery failed'}`;
      el('chat').appendChild(d);
    }
    return true;
  }
  if (txt === '/compact' || txt.startsWith('/compact ')) {
    if (state.sid) {
      const instructions = txt.slice(8).trim();
      const r = await api(`/sessions/${encodeURIComponent(state.sid)}/compact`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ instructions }),
      });
      const d = document.createElement('div');
      d.className = 'card';
      d.textContent = r.ok
        ? `✓ Compacted context: ${r.data.before_tokens}t → ${r.data.after_tokens}t (${r.data.messages_before} → ${r.data.messages_after} msgs)`
        : `✕ Compact failed: ${(r.data && r.data.error) || ''}`;
      el('chat').appendChild(d);
    }
    return true;
  }
  if (txt === '/context') {
    if (state.sid) {
      const r = await api(`/sessions/${encodeURIComponent(state.sid)}/context`);
      const d = document.createElement('div');
      d.className = 'card';
      if (r.ok) {
        const c = r.data;
        d.innerHTML =
          `<strong>Context window:</strong> ${c.percent_used}% (${c.total_tokens} / ${c.budget_tokens} est. tokens)<br/>` +
          `<span style="color:var(--muted)">System: ${c.system_tokens}t · Tools (${c.tool_count}): ${c.tools_tokens}t · Messages (${c.message_count}): ${c.messages_tokens}t · Tool results: ${c.tool_results_tokens}t · Images (${c.images_count}): ${c.images_tokens}t</span>`;
      } else {
        d.textContent = '✕ Failed to read context breakdown';
      }
      el('chat').appendChild(d);
    }
    return true;
  }
  if (txt.startsWith('/model ')) {
    const model = txt.slice(7).trim();
    if (model) {
      const r = await api('/model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model }),
      });
      const d = document.createElement('div');
      d.className = 'card';
      d.textContent = r.ok ? `✓ Switched model to ${r.data.model}` : `✕ ${(r.data && r.data.error) || 'Model switch failed'}`;
      el('chat').appendChild(d);
    }
    return true;
  }
  if (txt === '/plugins') {
    openPluginsDrawer();
    return true;
  }
  if (txt === '/export') {
    await exportSession();
    return true;
  }
  if (txt === '/clear') {
    if (state.sid) {
      await api(`/sessions/${encodeURIComponent(state.sid)}/clear`, { method: 'POST' });
      el('chat').innerHTML = '';
      const d = document.createElement('div');
      d.className = 'card';
      d.textContent = '✓ Cleared conversation context.';
      el('chat').appendChild(d);
    }
    return true;
  }
  if (txt.startsWith('/rewind')) {
    const t = parseInt(txt.slice(7).trim(), 10) || 1;
    await rewindTurn(t);
    return true;
  }
  if (txt === '/help') {
    const d = document.createElement('div');
    d.className = 'card';
    d.innerHTML = WEB_SLASH_CMDS.map((c) => `<div><code>${esc(c.name)}</code> — ${esc(c.desc)}</div>`).join('');
    el('chat').appendChild(d);
    el('chat').scrollTop = el('chat').scrollHeight;
    return true;
  }
  return false;
}

async function sendPrompt() {
  const ta = el('prompt-input');
  const txt = ta.value.trim();
  const imgs = pendingImages.slice();
  if (!txt && !imgs.length) return;
  ta.value = '';
  pendingImages = [];
  renderAttachBar();
  updateSlashMenu();

  if (txt.startsWith('/') && !imgs.length && (await handleWebSlash(txt))) {
    return;
  }
  const sid = await ensureSession(false);
  if (!sid) return;
  try { sessionStorage.removeItem(draftKey(sid)); } catch (_) {}

  const chat = el('chat');
  const d = document.createElement('div');
  d.className = 'msg msg-user';
  const imgTags = imgs.map((_, i) => `[Image #${i + 1}]`).join(' ');
  d.textContent = [imgTags, txt].filter(Boolean).join(' ');
  const bar = document.createElement('div');
  bar.className = 'turn-bar';
  bar.innerHTML = '<span>Sending…</span>';
  chat.appendChild(d);
  chat.appendChild(bar);
  state.pendingUser = d.textContent;
  state.pendingBar = bar;
  showThinking();

  const payload = {
    prompt: txt,
    images: imgs.map((im) => ({ media_type: im.media_type, data: im.data })),
  };
  const res = await api(`/sessions/${encodeURIComponent(sid)}/messages`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    hideThinking();
    bar.innerHTML = '<span style="color:var(--err)">Send failed</span>';
    state.pendingUser = null;
    state.pendingBar = null;
  }
}

async function cancelRun() {
  if (state.sid) {
    await api(`/sessions/${encodeURIComponent(state.sid)}/cancel`, { method: 'POST' });
  }
}

async function openPluginsDrawer() {
  el('drawer').classList.add('open');
  const [pr, st] = await Promise.all([api('/profile'), api('/plugins')]);
  const rows = (pr.ok && pr.data.plugins) || [];
  const mounted = (st.ok && st.data) || [];
  let html = '<div style="color:var(--muted);font-size:12px;margin-bottom:8px;">Toggle Ambient plugins live (zero restart):</div>';
  html += rows
    .map(
      (row) =>
        `<div class="plugin-row"><span><strong>${esc(row.name)}</strong></span>` +
        `<button class="btn btn-sm ${row.enabled ? 'btn-accent' : ''}" onclick="togglePlugin('${esc(row.name)}',${!row.enabled})">${row.enabled ? 'Enabled' : 'Disabled'}</button></div>`
    )
    .join('');
  html += `<div style="color:var(--muted);font-size:12px;margin:14px 0 6px;">Mounted runtime status (${mounted.length}):</div>`;
  html += mounted
    .map(
      (p) =>
        `<div class="plugin-row"><span>#${p.id} ${esc(p.name)}</span>` +
        `<span style="color:var(--muted);font-size:11.5px;">${esc(p.state)} · ${p.active_effects} fx</span></div>`
    )
    .join('');
  el('drawer-body').innerHTML = html;
}

async function togglePlugin(name, enabled) {
  await api('/profile', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, enabled }),
  });
  await refreshManifest();
  await refreshHealth();
  await openPluginsDrawer();
}

function closeDrawer() {
  el('drawer').classList.remove('open');
}

window.addEventListener('popstate', () => {
  const sid = readSidFromUrl();
  if (sid && sid !== state.sid) {
    selectSession(sid, false, false);
  }
});

window.addEventListener('DOMContentLoaded', async () => {
  const ta = el('prompt-input');
  const box = el('composer-box');
  const fileInp = el('img-file-input');
  ta.addEventListener('keydown', (e) => {
    if (slashMatches.length) {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        slashSel = (slashSel + 1) % slashMatches.length;
        updateSlashMenu();
        return;
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        slashSel = (slashSel - 1 + slashMatches.length) % slashMatches.length;
        updateSlashMenu();
        return;
      }
      if (e.key === 'Escape') {
        e.preventDefault();
        slashMatches = [];
        el('slash-menu').hidden = true;
        return;
      }
      if (e.key === 'Tab' || (e.key === 'Enter' && !e.shiftKey)) {
        e.preventDefault();
        pickSlashCmd(slashSel);
        return;
      }
    }
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });
  // Lazily start a session on the first keystroke and sync URL bar (/s/<id>) so reload keeps this session!
  ta.addEventListener('input', () => {
    updateSlashMenu();
    if (!state.sid && ta.value.trim().length > 0 && !ta.value.startsWith('/')) {
      ensureSession(false);
    } else {
      saveDraft();
    }
  });
  ta.addEventListener('paste', (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    const files = [];
    for (const it of Array.from(items)) {
      if (it.kind === 'file' && String(it.type || '').startsWith('image/')) {
        const f = it.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) {
      e.preventDefault();
      addImageFiles(files);
    }
  });
  if (fileInp) {
    fileInp.addEventListener('change', () => {
      addImageFiles(fileInp.files);
      fileInp.value = '';
    });
  }
  if (box) {
    box.addEventListener('dragover', (e) => {
      e.preventDefault();
      box.classList.add('drag-over');
    });
    box.addEventListener('dragleave', () => box.classList.remove('drag-over'));
    box.addEventListener('drop', (e) => {
      e.preventDefault();
      box.classList.remove('drag-over');
      if (e.dataTransfer && e.dataTransfer.files) {
        addImageFiles(e.dataTransfer.files);
      }
    });
  }

  await refreshManifest();
  await refreshHealth();
  await loadSessions();

  const urlSid = readSidFromUrl();
  if (urlSid) {
    const check = await api(`/sessions/${encodeURIComponent(urlSid)}`);
    if (check.ok) {
      selectSession(urlSid, false, false);
      return;
    }
    syncUrl(null, false);
  }
});
