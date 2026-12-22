/* GridPulse AI — API client */
const API = ""; // same origin; set VITE-style override via window.GP_API_BASE if ever needed
window.GP_API_BASE = window.GP_API_BASE || API;

async function api(path, opts = {}) {
  const { timeout = 60000, ...rest } = opts;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeout);
  let res;
  try {
    res = await fetch(window.GP_API_BASE + "/api/v1" + path, {
      headers: { "Content-Type": "application/json" },
      signal: ctrl.signal,
      ...rest,
    });
  } catch (e) {
    if (e.name === "AbortError") {
      const err = new Error(`Request timed out after ${Math.round(timeout / 1000)}s: ${path}`);
      err.status = 0;
      throw err;
    }
    const err = new Error(`Network error — is the backend running? (${e.message})`);
    err.status = 0;
    throw err;
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? detail);
    } catch (_) {}
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  const ct = res.headers.get("content-type") || "";
  return ct.includes("json") ? res.json() : res;
}

const get = (p) => api(p);
const post = (p, body, opts = {}) => api(p, { method: "POST", body: JSON.stringify(body || {}), ...opts });

function fmt(n, d = 2) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return Number(n).toLocaleString(undefined, { maximumFractionDigits: d });
}
function fmtInt(n) { return n === null || n === undefined ? "—" : Number(n).toLocaleString(); }
function fmtPct(x) { return x === null || x === undefined ? "—" : (x * 100).toFixed(2) + "%"; }
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function shortTs(s) { return s ? String(s).replace("T", " ").slice(0, 16) : "—"; }
function toast(msg, kind = "ok") {
  const root = document.getElementById("toast-root");
  const el = document.createElement("div");
  el.className = "toast " + kind;
  el.textContent = msg;
  root.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}
function confirmDialog(title, bodyHtml, confirmLabel = "Confirm") {
  return new Promise((resolve) => {
    const root = document.getElementById("modal-root");
    root.innerHTML = `
      <div class="overlay"><div class="modal">
        <h2>${esc(title)}</h2>
        <div>${bodyHtml}</div>
        <div class="actions">
          <button class="btn" id="m-cancel">Cancel</button>
          <button class="btn primary" id="m-ok">${esc(confirmLabel)}</button>
        </div>
      </div></div>`;
    root.querySelector("#m-cancel").onclick = () => { root.innerHTML = ""; resolve(false); };
    root.querySelector("#m-ok").onclick = () => { root.innerHTML = ""; resolve(true); };
  });
}
function loading(el) { if (el) el.innerHTML = `<div class="spinner"></div>`; }
function errorHtml(e) {
  return `<div class="empty-note"><div class="big">⚠</div><div>${esc(e?.message || e || "Unknown error")}</div></div>`;
}
function errorBox(el, e) {
  const html = errorHtml(e);
  if (el) el.innerHTML = html;
  return html;
}
function emptyBox(msg) {
  return `<div class="empty-note"><div class="big">∅</div><div>${esc(msg)}</div></div>`;
}
