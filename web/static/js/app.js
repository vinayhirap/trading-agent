/* Shared data layer: one merged price snapshot, pushed signals, risk strip, helpers. */
"use strict";
const STALE_AFTER = 120;
const PTS_SYMS = new Set(["NIFTY50","BANKNIFTY","NIFTYIT","SENSEX","NIFTYMID","FINNIFTY","NIFTYPHARMA","NIFTYAUTO","NIFTYFMCG"]);
const FOREX_INR = new Set(["USDINR","EURINR","GBPINR","JPYINR"]);
const FOREX_USD = new Set(["EURUSD","GBPUSD"]);
/* Cash equities the paper account can buy and that have a live stream. */
const PAPER_SYMS = ["RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK","SBIN","WIPRO","AXISBANK","KOTAKBANK","LT","BAJFINANCE","MARUTI","SUNPHARMA","BHARTIARTL","TATASTEEL"];

const $ = id => document.getElementById(id);
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const link = u => /^https?:\/\//i.test(u || "") ? esc(u) : "#";   // a link from an outside feed
const num = (v, d = 2) => v == null || !isFinite(v) ? "—" : Number(v).toLocaleString("en-IN", {maximumFractionDigits: d});
const rupees = (v, d = 0) => v == null || !isFinite(v) ? "—" : (v < 0 ? "-₹" : "₹") + num(Math.abs(v), d);
const signed = (v, d = 0) => v == null || !isFinite(v) ? "—" : (v > 0 ? "+" : "") + rupees(v, d);
const tone = v => v > 0 ? "up" : v < 0 ? "dn" : "";

function fmtDisplay(sym, v, label) {
  if (!v || v <= 0) return "—";
  if (PTS_SYMS.has(sym)) return v.toLocaleString("en-IN", {minimumFractionDigits: 2, maximumFractionDigits: 2});
  if (FOREX_INR.has(sym)) return "₹" + v.toFixed(4);
  if (FOREX_USD.has(sym)) return "$" + v.toFixed(4);
  return "₹" + v.toLocaleString("en-IN", {minimumFractionDigits: 2, maximumFractionDigits: 2}) + (label || "");
}

const daysOld = d => Math.floor((Date.now() - Date.parse(d)) / 86400000);
const todayIST = () => new Date().toLocaleDateString("en-CA", {timeZone: "Asia/Kolkata"});

/* ── API ─────────────────────────────────────────────────────── */
async function api(url, method = "GET", body = null) {
  try {
    const r = await fetch(url, {method, headers: {"Content-Type": "application/json"}, body: body ? JSON.stringify(body) : undefined});
    if (r.status === 401) { location.href = "/login"; return {ok: false, error: "Signed out"}; }
    return await r.json();
  } catch (e) { return {ok: false, error: "The server did not answer"}; }
}

/* Repeat without overlapping, and not while the tab is hidden. */
function every(ms, fn) {
  let busy = false;
  const run = async () => { if (busy || document.hidden) return; busy = true; try { await fn(); } finally { busy = false; } };
  setInterval(run, ms);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) run(); });
  run();
}

function toast(msg, type = "inf", ms = 4500) {
  const el = document.createElement("div");
  el.className = "toast " + type;
  el.setAttribute("role", type === "err" ? "alert" : "status");
  el.textContent = msg;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), ms);
}

/* Account value after each sale, against the starting capital. */
function equityCurve(v) {
  if (v.length < 3) return `<div class="dim" style="font-size:12px;margin:6px 0">The profit curve appears after two sales.</div>`;
  const lo = Math.min(...v), hi = Math.max(...v), y = x => (54 - (x - lo) / (hi - lo || 1) * 50).toFixed(1);
  const pts = v.map((x, i) => `${(i / (v.length - 1) * 260).toFixed(1)},${y(x)}`).join(" ");
  return `<svg viewBox="0 0 260 58" width="100%" height="58" role="img" aria-label="Account value after each closed trade; the dashed line is the starting capital">
    <line x1="0" x2="260" y1="${y(v[0])}" y2="${y(v[0])}" stroke="var(--border-3)" stroke-dasharray="4"/>
    <polyline fill="none" stroke="${v[v.length - 1] >= v[0] ? "var(--green)" : "var(--red)"}" stroke-width="1.5" points="${pts}"/></svg>`;
}

/* ── Prices ──────────────────────────────────────────────────── */
/* A message may hold one symbol (a tick) or all of them. Pages always get the merged snapshot. */
const Market = {prices: {}, heardAt: {}, usdinr: null, connected: false, status: null};
const MCX_SYMS = new Set(["GOLD","SILVER","CRUDEOIL","NATURALGAS","COPPER","ZINC","ALUMINIUM"]);
const ROUND_THE_CLOCK = new Set(["BTC","ETH","SOL","BNB","XRP", ...FOREX_INR, ...FOREX_USD]);
/* True only when the server has said this symbol's exchange is shut. */
const isClosed = sym => !!Market.status && !ROUND_THE_CLOCK.has(sym)
  && !(MCX_SYMS.has(sym) ? Market.status.mcx_open : Market.status.nse_open);
const isStale = sym => !isClosed(sym) && feedAge(sym) > STALE_AFTER;   // an old price in a shut market is expected
const feedAge = sym => {
  const p = Market.prices[sym];
  return !p || p.age == null ? Infinity : p.age + (Date.now() - Market.heardAt[sym]) / 1000;
};
const changed = new Set();
let flushTimer = null;

function mergePrices(data) {
  if (!data || !data.prices) return;
  const now = Date.now();
  for (const [sym, info] of Object.entries(data.prices)) {
    const old = Market.prices[sym];
    if (!old || old.display !== info.display) changed.add(sym);
    Market.prices[sym] = info; Market.heardAt[sym] = now;
  }
  if (data.usdinr) Market.usdinr = data.usdinr;
  if (!flushTimer) flushTimer = setTimeout(flush, 200);   // at most 5 screen updates a second
}

function paintPrices(flash = new Map()) {
  document.querySelectorAll("[data-px]").forEach(el => {
    const sym = el.dataset.px, p = Market.prices[sym];
    el.classList.toggle("stale", !!p && isStale(sym));
    if (!p) return;
    const text = fmtDisplay(sym, p.display, p.label);
    if (el.textContent !== text) el.textContent = text;
    const dir = flash.get(sym);
    if (dir) { el.classList.remove("flash-up", "flash-dn"); void el.offsetWidth; el.classList.add("flash-" + dir); }
  });
}

const lastShown = {};
function flush() {
  flushTimer = null;
  const flash = new Map();
  for (const sym of changed) {
    const v = Market.prices[sym].display;
    if (lastShown[sym] !== undefined && v !== lastShown[sym]) flash.set(sym, v > lastShown[sym] ? "up" : "dn");
    lastShown[sym] = v;
  }
  changed.clear();
  paintPrices(flash);
  window.dispatchEvent(new CustomEvent("prices", {detail: {prices: Market.prices, usdinr: Market.usdinr}}));
}

/* The shown price is the feed's own, give or take rounding (no currency conversion). */
const sameUnit = p => Math.abs(p.display - p.raw) <= Math.abs(p.raw) * 0.0005;

/* ── Signals (pushed by the server) ──────────────────────────── */
const Signals = {data: {}, at: null};
function onSignals(fn) {
  window.addEventListener("signals", () => fn(Signals.data));
  if (Signals.at) fn(Signals.data);
}
function mergeSignals(data) {
  if (!data || !data.signals) return;
  Signals.data = data.signals; Signals.at = Date.now();
  window.dispatchEvent(new CustomEvent("signals"));
}

/* What a signal says. No price means there is no signal to show. */
function verdict(s) {
  if (!s || !s.price) return {text: "No signal", side: "none", score: null};
  const text = String(s.recommended_instrument || s.action || "HOLD").toUpperCase();
  // bearish first: "BUY PUT" is a bet on a fall
  const side = /SELL|PUT/.test(text) ? "sell" : /BUY|CALL/.test(text) ? "buy" : "hold";
  return {text, side, score: Math.round((s.confidence || 0) * 100)};
}
const chip = v => `<span class="chip ${v.side}">${esc(v.text)}</span>`;
const scoreBar = v => v.score == null ? "—" : `<span class="score"><i class="${v.side}" style="width:${v.score}%"></i></span> ${v.score}`;

/* Signal price, stop and target in the unit the live feed shows. Null if the units do not match
   (for example US dollar candles against a rupee price), so a wrong number is never printed. */
function levels(sym, s) {
  const p = Market.prices[sym];
  if (!s || !s.price || !p || !p.raw || Math.abs(s.price / p.raw - 1) > 0.15) return null;
  const k = p.display / p.raw;
  const near = v => v && Math.abs(v / s.price - 1) < 0.25 ? v * k : null;
  return {price: s.price * k, stop: near(s.stop_loss), target: near(s.target)};
}

/* ── Sockets ─────────────────────────────────────────────────── */
function socket(path, onData, onState) {
  let delay = 500;
  (function open() {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`);
    let ping;
    ws.onopen = () => { delay = 500; onState?.(true); ping = setInterval(() => ws.send("ping"), 10000); };
    ws.onmessage = e => { try { onData(JSON.parse(e.data)); } catch (err) { console.error(err); } };
    ws.onclose = () => { clearInterval(ping); onState?.(false); setTimeout(open, delay); delay = Math.min(delay * 2, 5000); };
  })();
}

/* ── Header: feed state, market state, risk limits ───────────── */
function cell(id, value, cls = "") { const el = $(id); if (el) { el.className = cls; el.querySelector("b").textContent = value; } }

function paintFeed() {
  const syms = Object.keys(Market.prices);
  const stale = syms.filter(isStale).length;
  if (!Market.connected) cell("rk-feed", "disconnected", "bad");
  else if (!syms.length) cell("rk-feed", "none received", "bad");
  else if (stale === syms.length) cell("rk-feed", "all stale", "bad");
  else if (stale) cell("rk-feed", `${stale} of ${syms.length} stale`, "warn");
  else cell("rk-feed", `${syms.length} up to date`, "good");
  paintPrices();
}

async function paintRisk() {
  const r = await api("/api/risk");
  if (!r.ok) { ["rk-pos","rk-day","rk-room","rk-open"].forEach(id => cell(id, "unavailable", "bad")); return; }
  cell("rk-pos", `${r.open_positions} of ${r.max_positions}`, r.open_positions >= r.max_positions ? "warn" : "");
  cell("rk-day", signed(r.realized_today), r.realized_today < 0 ? "bad" : "");
  // open losses count against the limit too; with a stale price the figure is unknown, not "used up"
  cell("rk-room", r.daily_loss_room == null ? "unknown, price stale" : r.daily_loss_room <= 0 ? "used up, no new entries" : rupees(r.daily_loss_room),
       r.daily_loss_room == null ? "warn" : r.daily_loss_room <= 0 ? "bad" : "");
  cell("rk-open", rupees(r.open_risk) + (r.unpriced.length ? ` (${r.unpriced.length} unpriced)` : ""), r.unpriced.length ? "warn" : "");
}

async function paintMarket() {
  const r = await api("/api/market-status");
  const el = $("mkt-badge");
  if (!r.ok || !el) return;
  Market.status = r.status;
  paintPrices();
  el.className = "mkt-badge " + (r.status.nse_open ? "open" : "closed");
  el.textContent = r.status.nse_open ? "NSE open" : r.status.is_holiday ? "NSE holiday" : "NSE closed";
}

/* ── Start ───────────────────────────────────────────────────── */
socket("/ws/prices", d => { if (d.type === "prices") mergePrices(d); }, up => { Market.connected = up; paintFeed(); });
socket("/ws/signals", mergeSignals);
api("/api/prices").then(mergePrices);          // first paint without waiting for the socket
setInterval(paintFeed, 2000);
every(10000, paintRisk);
every(30000, paintMarket);
setInterval(() => { const el = $("live-clock"); if (el) el.textContent = new Date().toLocaleTimeString("en-GB", {timeZone: "Asia/Kolkata"}) + " IST"; }, 1000);

function toggleSidebar(force) {
  const open = $("sidebar").classList.toggle("mobile-open", force);
  $("sidebar-overlay").classList.toggle("active", open);
  $("hamburger-btn").setAttribute("aria-expanded", open);
}
document.addEventListener("keydown", e => { if (e.key === "Escape") toggleSidebar(false); });
