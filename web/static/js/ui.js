/* Shared interface behaviour: entrances, price flash, section tabs, table sort, Ctrl+K. */
(() => {
  const main = document.querySelector('.main');
  if (!main) return;
  const cards = [...main.querySelectorAll('.card')];
  cards.forEach((c, i) => {
    c.style.animationDelay = Math.min(i * 60, 360) + 'ms';
    c.classList.add('enter');
    c.addEventListener('animationend', e => { if (e.target === c) c.classList.remove('enter'); });
  });

  const num = t => parseFloat(String(t).replace(/[^0-9.\-]/g, ''));
  document.querySelectorAll('[data-px]').forEach(el => {
    let last = num(el.textContent);
    new MutationObserver(() => {
      const now = num(el.textContent);
      if (Number.isFinite(now) && Number.isFinite(last) && now !== last) {
        el.classList.remove('up', 'down'); void el.offsetWidth;
        el.classList.add(now > last ? 'up' : 'down');
      }
      last = now;
    }).observe(el, { childList: true, characterData: true, subtree: true });
  });

  // The title only: headers also hold links, menus, buttons and grey notes.
  const title = h => {
    const c = h.cloneNode(true);
    c.querySelectorAll('a,button,select,input,label,small,.dim').forEach(x => x.remove());
    return c.textContent.replace(/\s+/g, ' ').split(/[(,]/)[0].trim().slice(0, 28);
  };
  const heads = [...main.querySelectorAll('.card-hd')].filter(h => h.offsetParent && title(h));
  if (heads.length > 2) {
    const bar = document.createElement('div'); bar.className = 'jump';
    const tabs = heads.map(h => {
      const b = document.createElement('button'); b.type = 'button';
      b.textContent = title(h);
      b.onclick = () => (h.closest('.card') || h).scrollIntoView({ behavior: 'smooth', block: 'start' });
      bar.appendChild(b); return b;
    });
    main.prepend(bar);
    const mark = () => {
      const limit = main.getBoundingClientRect().top + 120;
      let on = 0;
      heads.forEach((h, i) => { if (h.getBoundingClientRect().top < limit) on = i; });
      tabs.forEach((t, i) => t.classList.toggle('on', i === on));
    };
    main.addEventListener('scroll', mark, { passive: true }); mark();
  }

  main.addEventListener('click', e => {
    const th = e.target.closest('th');
    if (!th || e.target.closest('a,button,input,select')) return;
    const body = th.closest('table')?.tBodies[0];
    if (!body) return;
    const rows = [...body.rows], i = th.cellIndex;
    if (rows.length < 2 || rows.some(r => r.cells.length !== th.parentElement.cells.length)) return;
    const dir = th.dataset.dir === 'asc' ? -1 : 1;
    [...th.parentElement.cells].forEach(c => delete c.dataset.dir);
    th.dataset.dir = dir > 0 ? 'asc' : 'desc';
    const key = r => r.cells[i].textContent.trim();
    const blank = v => v === '' || v === '--';
    // Numbers compare as numbers (0.7 is above 0.67); blanks stay at the bottom both ways.
    const numeric = rows.every(r => blank(key(r)) || /^[+\-−]?₹?[\d,]+(\.\d+)?\s*[%x]?$/.test(key(r)));
    const val = v => num(v.replace('\u2212', '-'));
    rows.sort((a, b) => {
      const x = key(a), y = key(b);
      if (blank(x) || blank(y)) return blank(x) - blank(y);
      return dir * (numeric ? val(x) - val(y) : x.localeCompare(y, undefined, { numeric: true }));
    }).forEach(r => body.appendChild(r));
  });

  // Command line, Bloomberg style: SYMBOL then a function code, then Enter.
  const CODES = [['DES', 'Analyse against NIFTY', s => '/analytics?sym=' + s],
    ['GP', 'Price chart', s => '/charts?sym=' + s],
    ['TKT', 'Paper order ticket', s => '/trade?sym=' + s]];
  const pal = document.createElement('dialog'); pal.id = 'pal';
  pal.innerHTML = '<input aria-label="Command" placeholder="SBIN GP, or a page name"><div></div>';
  document.body.appendChild(pal);
  const input = pal.firstChild, list = pal.lastChild;
  const pages = [...document.querySelectorAll('.sidebar .nav-link')];
  let found = [], at = 0;
  const draw = () => list.replaceChildren(...found.map((f, i) => {
    const a = document.createElement('a'); a.href = f.href; a.textContent = f.text;
    if (i === at) a.className = 'on';
    return a;
  }));
  const search = () => {
    const q = input.value.trim(), [sym = '', code = ''] = q.toUpperCase().split(/\s+/);
    const acts = /^[A-Z0-9&-]{2,20}$/.test(sym) ? CODES.filter(c => c[0].startsWith(code))
      .map(c => ({ text: `${sym} ${c[0]}   ${c[1]}`, href: c[2](encodeURIComponent(sym)) })) : [];
    const hits = pages.filter(p => p.textContent.toLowerCase().includes(q.toLowerCase()))
      .map(p => ({ text: p.textContent, href: p.href }));
    // Whole-market codes need no symbol.
    const market = { FLOW: ['FLOW   Money in and out', '/flow'], OI: ['OI   Options open interest', '/options-oi'] }[q.toUpperCase()];
    found = market ? [{ text: market[0], href: market[1] }] : code || !hits.length || !q ? acts.concat(hits) : hits.concat(acts);
    at = 0; draw();
  };
  const open = text => { input.value = text || ''; search(); if (!pal.open) pal.show(); input.focus(); };
  input.oninput = search;
  input.onkeydown = e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      at = (at + (e.key === 'ArrowDown' ? 1 : found.length - 1)) % (found.length || 1); draw();
    } else if (e.key === 'Enter' && found[at]) location.href = found[at].href;
  };
  // Not modal: a click anywhere else closes it and still does what it was aimed at.
  document.addEventListener('pointerdown', e => { if (pal.open && !pal.contains(e.target)) pal.close(); }, true);
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && pal.open) pal.close(); });
  document.addEventListener('keydown', e => {
    const typing = e.target.closest && e.target.closest('input,select,textarea');
    if (((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') || (e.key === '/' && !typing)) { e.preventDefault(); open(); }
  });
  const line = document.createElement('input');
  line.readOnly = true; line.placeholder = 'Command  /'; line.setAttribute('aria-label', 'Command line');
  line.style.cssText = 'width:120px;background:var(--bg);color:var(--txt);border:1px solid var(--border-2);border-radius:3px;padding:3px 8px';
  line.addEventListener('click', () => open());
  line.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); open(); } });
  document.querySelector('.topbar-right')?.prepend(line);
  // A symbol in a heatmap tile or the first column of a table opens its actions.
  main.addEventListener('click', e => {
    const el = e.target.closest('#hm > div, #lf-map > div, td:first-child');
    if (!el || e.target.closest('a,button,input,select')) return;
    const sym = el.textContent.trim().split('\n')[0];
    if (/^[A-Z][A-Z0-9&-]{1,19}$/.test(sym)) open(sym);
  });
  const wanted = new URLSearchParams(location.search).get('sym'), form = document.getElementById('share-form');
  if (wanted && form) {
    document.getElementById('share-symbol').value = wanted.toUpperCase();
    form.requestSubmit(); form.scrollIntoView({ block: 'start' });
  }
})();
