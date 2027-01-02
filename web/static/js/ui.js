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

  const heads = [...main.querySelectorAll('.card-hd')].filter(h => h.offsetParent);
  if (heads.length > 2) {
    const bar = document.createElement('div'); bar.className = 'jump';
    const tabs = heads.map(h => {
      const b = document.createElement('button'); b.type = 'button';
      b.textContent = (h.firstElementChild || h).textContent.trim().split(',')[0].slice(0, 28);
      b.onclick = () => h.closest('.card').scrollIntoView({ behavior: 'smooth', block: 'start' });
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
    rows.sort((a, b) => dir * key(a).localeCompare(key(b), undefined, { numeric: true })).forEach(r => body.appendChild(r));
    if (rows.some(r => /^-\d/.test(key(r)))) {
      rows.sort((a, b) => dir * ((num(key(a)) || 0) - (num(key(b)) || 0))).forEach(r => body.appendChild(r));
    }
  });

  const pal = document.createElement('dialog'); pal.id = 'pal';
  pal.innerHTML = '<input aria-label="Go to page" placeholder="Go to page"><div></div>';
  document.body.appendChild(pal);
  const input = pal.firstChild, list = pal.lastChild;
  const pages = [...document.querySelectorAll('.sidebar .nav-link')];
  let found = [], at = 0;
  const draw = () => {
    list.replaceChildren(...found.map((p, i) => {
      const a = document.createElement('a'); a.href = p.href; a.textContent = p.textContent;
      if (i === at) a.className = 'on';
      return a;
    }));
  };
  const search = () => { found = pages.filter(p => p.textContent.toLowerCase().includes(input.value.toLowerCase())); at = 0; draw(); };
  input.oninput = search;
  input.onkeydown = e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      at = (at + (e.key === 'ArrowDown' ? 1 : found.length - 1)) % (found.length || 1); draw();
    } else if (e.key === 'Enter' && found[at]) location.href = found[at].href;
  };
  document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (!pal.open) { input.value = ''; search(); pal.showModal(); }
    }
  });
})();
