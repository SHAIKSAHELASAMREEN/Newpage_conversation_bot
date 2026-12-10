// Vanilla JS on purpose: no build step, nothing to audit but this file.
const $ = (s) => document.querySelector(s);
const STARTERS = [
  "How well does my resume fit each job?",
  "What skills am I missing for Job #1?",
  "Rank the jobs by fit and explain why",
  "Which of my experiences should I highlight for Job #2?",
  "Give me interview questions to prepare for Job #1",
];
let sid = null, busy = false, sources = {};   // sources: citation id -> {doc, section, text}

const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Minimal, safe markdown: escape first, then add structure. Handles **bold**, `code`, bullets, paragraphs, [citations].
function render(md) {
  const inline = (t) => esc(t)
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\[((?:R|J\d{1,2})-\d{1,3}(?:\s*,\s*(?:R|J\d{1,2})-\d{1,3})*)\]/g,
      (_, ids) => ids.split(",").map((i) => `<button class="cite" data-id="${i.trim()}">${i.trim()}</button>`).join(""));
  const out = []; let list = false;
  for (const line of md.replace("[[NO_EVIDENCE]]", "").split("\n")) {
    const m = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)/);
    if (m) { if (!list) { out.push("<ul>"); list = true; } out.push(`<li>${inline(m[1])}</li>`); continue; }
    if (list) { out.push("</ul>"); list = false; }
    if (line.trim()) { const h = line.match(/^#+\s*(.*)/); out.push(h ? `<p><b>${inline(h[1])}</b></p>` : `<p>${inline(line)}</p>`); }
  }
  if (list) out.push("</ul>");
  return out.join("");
}

async function api(path, opts = {}) {
  const r = await fetch(`/api/sessions${path}`, opts);
  if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.detail || `Request failed (${r.status})`); }
  return r.json();
}
function notice(msg, err = false) {
  const n = document.createElement("div"); n.className = "notice" + (err ? " err" : ""); n.textContent = msg;
  $("#notices").appendChild(n); setTimeout(() => n.remove(), err ? 9000 : 12000);
}

function renderDocs(s) {
  const item = (d) => `<li class="doc"><div class="t"><b title="${esc(d.label)}">${esc(d.label)}</b><small>${esc(d.filename)} · ${d.words} words · ${d.chunks} chunks</small></div><button class="x" data-del="${d.id}" aria-label="Remove ${esc(d.label)}">×</button></li>`;
  const resume = s.docs.find((d) => d.kind === "resume"), jobs = s.docs.filter((d) => d.kind === "job");
  $("#resume-slot").innerHTML = resume ? `<ul class="doclist">${item(resume)}</ul>` : "";
  $("#resume-drop").hidden = !!resume;
  $("#job-list").innerHTML = jobs.map(item).join("");
  $("#job-count").textContent = jobs.length ? `${jobs.length} added` : "";
}
function renderHistory(s) {
  if (!s.history.length) return;
  $("#empty")?.remove();
  s.history.forEach((t) => { addMsg("user", esc(t.question)); addMsg("bot", render(t.answer)); });
}

function addMsg(role, html) {
  $("#empty")?.remove();
  const el = document.createElement("div"); el.className = `msg ${role}`;
  el.innerHTML = `<div class="bubble">${html}</div>`;
  $("#messages").appendChild(el); el.scrollIntoView({ block: "end" });
  return el;
}

async function upload(kind, file, extra = {}) {
  const fd = new FormData(); fd.append("kind", kind);
  if (file) fd.append("file", file);
  for (const [k, v] of Object.entries(extra)) fd.append(k, v);
  try {
    const r = await api(`/${sid}/documents`, { method: "POST", body: fd });
    r.warnings.forEach((w) => notice(w));
    renderDocs(r.session);
  } catch (e) { notice(e.message, true); }
}

function openSource(id) {
  const s = sources[id]; if (!s) return;
  $("#sources-body").innerHTML = `<div class="src-card"><h3>${esc(s.doc)}</h3><small>Section: ${esc(s.section)} · passage ${esc(id)}</small><pre>${esc(s.text)}</pre></div>`;
  $("#sources").hidden = false;
}

async function ask(question) {
  if (busy || !question.trim()) return;
  busy = true; $("#send").disabled = true;
  addMsg("user", esc(question));
  const bot = addMsg("bot", '<span class="typing"><i></i><i></i><i></i></span>');
  const bubble = bot.querySelector(".bubble");
  let text = "", meta = null;
  try {
    const r = await fetch(`/api/sessions/${sid}/chat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Request failed (${r.status})`);
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i; while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = block.match(/^event: (.*)$/m)?.[1], data = JSON.parse(block.match(/^data: (.*)$/m)?.[1] || "{}");
        if (ev === "meta") { meta = data; data.sources.forEach((s) => (sources[s.id] = s)); }
        else if (ev === "token") { text += data.t; bubble.innerHTML = render(text); }
        else if (ev === "error") { bubble.innerHTML = `<span style="color:var(--bad)">${esc(data.message)}</span>`; }
        else if (ev === "done") { bubble.innerHTML = render(data.answer); decorate(bot, meta, data); }
        $("#messages").scrollTop = $("#messages").scrollHeight;
      }
    }
  } catch (e) { bubble.innerHTML = `<span style="color:var(--bad)">${esc(e.message)}</span>`; }
  busy = false; $("#send").disabled = false; $("#question").focus();
}

function decorate(el, meta, done) {
  const tag = done.no_evidence ? '<span class="tag warn">Not found in your documents</span>'
    : done.grounded ? `<span class="tag ok">Grounded · ${done.citations.length} sources cited</span>`
    : '<span class="tag warn">Unverified: no citations, double-check</span>';
  const scope = `<span class="tag" title="${esc(meta.reason)}">Searched: ${meta.targets.map((t) => esc(t.split(":")[0])).join(", ")}</span>`;
  const trunc = done.truncated ? '<span class="tag warn">Answer was cut off</span>' : "";
  const list = meta.sources.map((s) => `<button class="s" data-id="${s.id}"><b>${s.id}</b> · ${esc(s.doc.split(":")[0])} / ${esc(s.section)}</button>`).join("");
  const box = document.createElement("div");
  box.innerHTML = `<div class="meta">${tag}${scope}${trunc}<span>${(done.latency_ms / 1000).toFixed(1)}s</span>
    <span style="margin-left:auto"><button class="fb" data-r="up" title="Helpful">👍</button><button class="fb" data-r="down" title="Not helpful">👎</button></span></div>
    <details class="srcs"><summary>${meta.sources.length} passages retrieved</summary>${list}</details>`;
  el.appendChild(box);
  box.querySelectorAll(".fb").forEach((b) => b.addEventListener("click", async () => {
    box.querySelectorAll(".fb").forEach((x) => x.classList.remove("on")); b.classList.add("on");
    api(`/${sid}/feedback`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message_id: meta.message_id, rating: b.dataset.r }) }).catch(() => {});
  }));
}

async function init() {
  const health = await fetch("/healthz").then((r) => r.json()).catch(() => ({}));
  $("#demo-banner").hidden = !health.demo_mode;
  $("#engine-info").textContent = health.llm ? `LLM: ${health.llm} · Embeddings: ${health.embedder}` : "";
  const saved = localStorage.getItem("cc_sid");
  try { if (!saved) throw new Error("none"); const s = await api(`/${saved}`); sid = saved; renderDocs(s); renderHistory(s); }
  catch { sid = (await api("", { method: "POST" })).id; localStorage.setItem("cc_sid", sid); renderDocs({ docs: [] }); }

  $("#starters").innerHTML = STARTERS.map((q) => `<button class="chip">${esc(q)}</button>`).join("");
  $("#starters").addEventListener("click", (e) => e.target.closest(".chip") && ask(e.target.textContent));
  $("#composer").addEventListener("submit", (e) => { e.preventDefault(); const q = $("#question").value; $("#question").value = ""; ask(q); });
  $("#question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); } });
  $("#resume-file").addEventListener("change", (e) => e.target.files[0] && upload("resume", e.target.files[0]));
  $("#job-file").addEventListener("change", async (e) => { for (const f of e.target.files) await upload("job", f); e.target.value = ""; });
  const drop = $("#resume-drop");
  ["dragover", "dragenter"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((n) => drop.addEventListener(n, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); e.dataTransfer.files[0] && upload("resume", e.dataTransfer.files[0]); });
  $("#paste-btn").addEventListener("click", () => $("#paste-dialog").showModal());
  $("#paste-form").addEventListener("submit", (e) => {
    if (e.submitter?.value !== "ok") return;
    const text = $("#paste-text").value, label = $("#paste-label").value;
    if (text.trim()) upload("job", null, { text, ...(label ? { label } : {}) });
    $("#paste-text").value = ""; $("#paste-label").value = "";
  });
  $("#sample-btn").addEventListener("click", async () => { try { const s = await api(`/${sid}/sample`, { method: "POST" }); renderDocs(s); } catch (e) { notice(e.message, true); } });
  document.addEventListener("click", async (e) => {
    const del = e.target.closest("[data-del]"); if (del) { renderDocs(await api(`/${sid}/documents/${del.dataset.del}`, { method: "DELETE" })); }
    const c = e.target.closest(".cite, .s"); if (c) openSource(c.dataset.id);
    if (e.target.id === "close-sources") $("#sources").hidden = true;
  });
}
init();
