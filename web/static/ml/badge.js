/* Adds the ML panel and score chips to the existing pages. */
(async function () {
  const path = location.pathname;
  if (!["/", "/trade", "/holdings", "/scanner", "/charts"].includes(path)) return;
  const main = document.querySelector("main.main");
  if (!main) return;
  const box = document.createElement("section");
  box.className = "ml-box";
  box.setAttribute("aria-label", "Machine learning ranking");
  main.prepend(box);
  let rep;
  try { rep = await ML.load(); }
  catch (e) { box.innerHTML = 'No ML predictions yet. Run <code>win\\ml.ps1</code>, then reload.'; return; }

  const status = ML.KEYS.map(k => `${rep.horizons[k].label}: ${ML.verdict(rep.horizons[k])}`).join(" · ");
  const head = `<h4>ML ranking <a href="/static/ml/index.html">full accuracy report</a></h4><p>${status}</p>${ML.warnings(rep)}`;
  // beside an order form or your own shares, a model that failed its test must not look like advice
  if ((path === "/trade" || path === "/holdings") && ML.KEYS.every(k => !rep.horizons[k].passed)) {
    box.innerHTML = 'ML model failed its test, so no score is shown here. <a href="/static/ml/index.html">Report</a>';
    return;
  }
  const select = document.getElementById(path === "/trade" ? "t-sym" : path === "/charts" ? "sym-sel" : "_none");

  function paint() {
    box.innerHTML = head + (select ? ML.symbolTable(rep, select.value) : "");
  }
  paint();
  if (select) select.addEventListener("change", paint);

  /* chips beside each share in the scanner and holdings lists */
  const target = path === "/scanner" ? "#scan-tbody td.ui" : path === "/holdings" ? "#h-list summary strong" : null;
  if (!target) return;
  function chips() {
    document.querySelectorAll(target).forEach(el => {
      if (el.dataset.ml) return;
      el.dataset.ml = "1";
      const s = rep.stocks[ML.clean(el.textContent)];
      const chip = document.createElement("span");
      chip.className = "ml-chip";
      chip.textContent = s && s.tested && s.medium ? `ML 3m ${s.medium[0]}/10` : "no ML";
      chip.title = "Rank tenth, 10 is highest. See the ML report for measured accuracy.";
      el.after(chip);
    });
  }
  chips();
  new MutationObserver(chips).observe(main, {childList: true, subtree: true});
})();
