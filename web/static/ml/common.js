/* Shared by the ML page and the panels on other pages. */
(function () {
  const KEYS = ["swing", "medium", "long"];
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const clean = s => String(s || "").trim().toUpperCase().replace(/^NSE:/, "").replace(/\.NS$|-EQ$/, "");
  const verdict = h => h.passed ? '<span class="ml-pass">Passed test</span>' : '<span class="ml-fail">Failed test: research only</span>';

  async function load() {
    const res = await fetch("/static/ml/predictions.json", {cache: "no-store"});
    if (!res.ok) throw new Error("none");
    const rep = await res.json();
    rep.auto = await fetch("/static/ml/status.json", {cache: "no-store"})
      .then(r => r.ok ? r.json() : null).catch(() => null);    // optional file
    return rep;
  }

  function warnings(rep) {
    const out = [];
    const age = Math.floor((Date.now() - new Date(rep.asof + "T15:30:00+05:30")) / 864e5);
    if (age > 4) out.push(`Predictions use prices up to ${rep.asof}, ${age} days old. The automatic update has not brought newer data.`);
    if (rep.missing_inputs.length) out.push(`The newest day lacks ${rep.missing_inputs.join(", ")}; accuracy figures assume they are present.`);
    if (rep.auto && rep.auto.failed.length) out.push(`Automatic update on ${rep.auto.ran_at.slice(0, 10)} failed at: ${rep.auto.failed.join(", ")}. Details are in data\\ml\\auto.log.`);
    return out.map(w => `<p class="ml-fail">${esc(w)}</p>`).join("");
  }

  /* One share: its place in the ranking and what happened to shares ranked like it. */
  function symbolTable(rep, symbol) {
    const sym = clean(symbol), s = rep.stocks[sym];
    if (!s || !s.tested) {
      return `<p class="ml-dim">${esc(sym)}: no tested model. Only the ${rep.universe} most traded NSE shares are covered; indices, MCX, crypto and currencies are not.</p>`;
    }
    const rows = KEYS.map(k => {
      const h = rep.horizons[k], p = s[k];
      if (!p) return "";
      const b = h.buckets[p[0] - 1];
      return `<tr><td>${h.label}</td><td>${p[0]} of 10 (rank ${p[1]})</td><td>${b.beat_pct}%</td><td>${b.up_pct}%</td>
        <td>${b.median_pct}% <span class="ml-dim">(${b.low_pct} to ${b.high_pct})</span></td><td>${verdict(h)}</td></tr>`;
    }).join("");
    return `<div class="ml-scroll"><table><thead><tr><th>Horizon</th><th>Model score (10 best)</th><th>Beat the typical share</th>
      <th>Rose</th><th>Median move (8 in 10 range)</th><th>Model</th></tr></thead><tbody>${rows}</tbody></table></div>
      <p class="ml-dim">${esc(sym)}: percentages are past results of shares ranked in the same tenth on unseen years, before costs. Not a forecast for this share.</p>`;
  }

  window.ML = {KEYS, esc, clean, verdict, load, warnings, symbolTable};
})();
