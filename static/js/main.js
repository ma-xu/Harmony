/* Harmony project page. Data: static/data/paper.json (tools/build_data.py, parsed from the paper),
   gallery.json (tools/build_gallery.py), demo_group.json and unit_checks.json (tools/make_unit_checks.py),
   llm_examples.json (tools/build_llm_examples.py), teaser.json (tools/make_videos.py). */
{
  'use strict';
  const CFG = window.PAGE_CONFIG || { links: {}, bibtex: {} };
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const lin = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0 || 1) * (r1 - r0);
  const ease = t => t < .5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
  const fx = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
  const getJSON = u => fetch(u).then(r => { if (!r.ok) throw new Error(u + ' ' + r.status); return r.json(); });
  const onVisible = (el, cb, opts) => {
    if (!('IntersectionObserver' in window)) { cb(true); return; }
    const io = new IntersectionObserver(es => es.forEach(e => cb(e.isIntersecting, io)), opts || { rootMargin: '200px' });
    io.observe(el);
  };
  const typeset = el => { try { if (window.renderMathInElement) renderMathInElement(el, { delimiters: [{ left: '\\(', right: '\\)', display: false }, { left: '\\[', right: '\\]', display: true }], throwOnError: false }); } catch (e) { console.warn(e); } };
  const tex = s => { try { return window.katex ? katex.renderToString(s, { throwOnError: false }) : esc(s); } catch (e) { return esc(s); } };

  const COLORS = () => ({
    gm_indep_sym: css('--harmony'), gm_indep_sym_pw92l2: css('--harmony-light'), gdpo: css('--gdpo'),
    ws: css('--ws'), ws_wt: css('--ws'), corrgrpo_bstd: css('--corr'), corrgrpo: css('--corr'), pareto: css('--pareto'),
    borda_sym: css('--harmony-light'), base: css('--base'), ink: css('--ink'), ink3: css('--ink3'), line: css('--line'),
    line2: css('--line2'), bg: css('--bg'), card: css('--card'), warn: css('--warn')
  });
  const NAME = { ws: 'Weighted Sum', ws_wt: 'Weighted Sum (tuned w)', gdpo: 'GDPO', corrgrpo: 'CorrGRPO', corrgrpo_bstd: 'CorrGRPO w/ norm.',
    pareto: 'Pareto', gm_indep_sym: 'Harmony', gm_indep_sym_pw92l2: 'Harmony-λ', base: 'SD3.5-M', base_cfg45: 'SD3.5-M', borda_sym: 'Sum of percentiles' };
  const DASH = { ws: '6 4', corrgrpo_bstd: '6 4', borda_sym: '3 3' };
  const RW = { ocr_nft: 'OCR', pickscore: 'PickScore', hpsv3: 'HPSv3', clipscore: 'CLIPScore' };
  const BLOCK = (t, b) => (t === 'ocr' ? 'Text rendering' : 'General') + ' · ' + (b === 'nft' ? 'DiffusionNFT' : 'Flow-GRPO-Fast');
  const BLOCK_SHORT = (t, b) => (t === 'ocr' ? 'Text' : 'General') + ' · ' + (b === 'nft' ? 'NFT' : 'FGF');
  const redraws = [];          // charts to redraw when the theme changes

  /* ---------------- player: play / pause, scrubber, autoplay when visible ---------------- */
  function player(host, { duration, onFrame, label, loop = false, autoplay = true }) {
    host.innerHTML = `<button type="button" aria-label="Play"><svg viewBox="0 0 16 16"></svg></button>
      <input type="range" min="0" max="1000" value="0" aria-label="Position"><span class="t"></span>`;
    const btn = host.querySelector('button'), rng = host.querySelector('input'), lab = host.querySelector('.t');
    const ICON_PLAY = '<path d="M4 2.5v11l9-5.5z" fill="currentColor"/>';
    const ICON_PAUSE = '<path d="M4 2.5h3v11H4zM9 2.5h3v11H9z" fill="currentColor"/>';
    let t = 0, playing = false, last = 0, raf = 0, started = false;
    const show = () => { rng.value = Math.round(t * 1000); lab.textContent = label ? label(t) : ''; onFrame(t); };
    const setIcon = () => { btn.querySelector('svg').innerHTML = playing ? ICON_PAUSE : ICON_PLAY; btn.setAttribute('aria-label', playing ? 'Pause' : 'Play'); };
    const step = now => {
      if (!playing) return;
      t += (now - last) / duration; last = now;
      if (t >= 1) { if (loop) t -= 1; else { t = 1; playing = false; setIcon(); } }
      show();
      if (playing) raf = requestAnimationFrame(step);
    };
    const play = () => { if (t >= 1 && !loop) t = 0; playing = true; started = true; last = performance.now(); setIcon(); cancelAnimationFrame(raf); raf = requestAnimationFrame(step); };
    const pause = () => { playing = false; setIcon(); cancelAnimationFrame(raf); };
    btn.addEventListener('click', () => playing ? pause() : play());
    rng.addEventListener('input', () => { pause(); started = true; t = rng.value / 1000; show(); });
    setIcon();
    if (reduced || !autoplay) { t = reduced ? 1 : 0; show(); }
    else { t = 0; show(); onVisible(host.parentElement.parentElement, vis => { if (vis && !started) play(); if (!vis && playing && loop) pause(); }, { threshold: .35 }); }
    return { set(v) { t = v; show(); }, play, pause, get t() { return t; }, refresh: show };
  }

  /* ---------------- generic SVG chart frame ---------------- */
  function chart(el, draw) {
    let state = {};
    const render = () => { const W = el.clientWidth, H = el.clientHeight; if (W > 0) el.innerHTML = draw(W, H, state); };
    new ResizeObserver(render).observe(el);
    redraws.push(render);
    return { update(s) { Object.assign(state, s); render(); }, state };
  }
  function ticks(d0, d1, n) {
    const span = d1 - d0, raw = span / Math.max(1, n), mag = 10 ** Math.floor(Math.log10(raw));
    const st = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
    const out = []; for (let v = Math.ceil(d0 / st - 1e-9) * st; v <= d1 + 1e-9; v += st) out.push(+v.toFixed(10));
    return out;
  }
  function axes(W, H, m, X, Y, xt, yt, o = {}) {
    let s = '<g class="grid">';
    yt.forEach(v => { s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>`; });
    s += '</g><g class="axis">';
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`;
    xt.forEach(v => { s += `<text x="${X(v)}" y="${H - m.b + 17}" text-anchor="middle">${o.xf ? o.xf(v) : v}</text>`; });
    yt.forEach(v => { s += `<text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${o.yf ? o.yf(v) : v}</text>`; });
    if (o.xl) s += `<text class="lab" x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">${o.xl}</text>`;
    if (o.yl) s += `<text class="lab" transform="translate(${12},${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${o.yl}</text>`;
    return s + '</g>';
  }
  const path = (xs, ys, X, Y) => xs.map((x, i) => (i ? 'L' : 'M') + X(x).toFixed(1) + ',' + Y(ys[i]).toFixed(1)).join('');
  function spread(labels, minGap, lo, hi) {       // push end labels apart vertically, inside [lo, hi] when they fit
    labels.forEach(l => { l.y = clamp(l.y, lo, hi); });
    labels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < minGap) labels[i].y = labels[i - 1].y + minGap;
    const over = labels.length ? labels[labels.length - 1].y - hi : 0;
    if (over > 0) labels.forEach(l => { l.y -= over; });
    return labels;
  }
  const legend = (host, items) => { host.innerHTML = items.map(([n, c, d]) => `<span><i class="${d ? 'dash' : ''}" style="background:${c};color:${c}"></i>${esc(n)}</span>`).join(''); };

  /* ---------------- config: venue, buttons, links in code, BibTeX ---------------- */
  function setupConfig() {
    if (CFG.venue) { const v = $('#venue'); v.textContent = CFG.venue; v.hidden = false; }
    const IC = {
      paper: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M14 3H6.5A1.5 1.5 0 0 0 5 4.5v15A1.5 1.5 0 0 0 6.5 21h11a1.5 1.5 0 0 0 1.5-1.5V8z"/><path d="M14 3v5h5M8.5 13h7M8.5 16.5h7"/></svg>',
      arxiv: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M5 4l14 16M19 4L5 20"/></svg>',
      code: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M8.5 7L3.5 12l5 5M15.5 7l5 5-5 5"/></svg>',
      models: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/></svg>',
      bibtex: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M7 7h4v4H7zM13 7h4v4h-4M7 15h4M13 15h4"/></svg>'
    };
    const B = [['paper', 'Paper'], ['arxiv', 'arXiv'], ['code', 'Code'], ['models', 'Models']];
    let s = B.map(([k, n]) => {
      const u = (CFG.links || {})[k];
      return u ? `<a class="btn${k === 'paper' ? ' primary' : ''}" href="${esc(u)}">${IC[k]}${n}</a>`
        : `<span class="btn soon" aria-disabled="true" title="${n}: coming soon">${IC[k]}${n}<span class="tag"><span class="long">coming </span>soon</span></span>`;
    }).join('');
    s += `<a class="btn" href="#bibtex">${IC.bibtex}BibTeX</a>`;
    $('#buttons').innerHTML = s;
    if (CFG.links && CFG.links.code) $('#repo-url').textContent = CFG.links.code.replace(/\/?$/, '') + '.git';
    if (CFG.links && CFG.links.models) {
      const m = CFG.links.models.match(/huggingface\.co\/([^/]+\/[^/?#]+)/);
      if (m) $('#hf-repo').textContent = `"${m[1]}"`;
    }
    const b = CFG.bibtex || {};
    const authors = 'Ma, Xu and Zhang, Yitian and Zhan, Xiaohang and Wang, Yilin and Liu, Ding and Zhou, Yuqian and Liu, Difan and Mei, Yiqun and Wang, Zihan and Xu, Songtao and Fu, Yun';
    const lines = [`@${b.arxiv ? 'article' : 'misc'}{${b.key || 'ma2026harmony'},`,
      `  title   = {Harmony without Uniformity: Towards Weight-Free Multi-Reward Reinforcement Learning},`,
      `  author  = {${authors}},`];
    if (b.arxiv) lines.push(`  journal = {arXiv preprint arXiv:${b.arxiv}},`);
    lines.push(`  year    = {${b.year || '2026'}}`, '}');
    $('#bib').textContent = lines.join('\n');
    $('#bib-copy').addEventListener('click', async e => {
      const btn = e.currentTarget;
      try { await navigator.clipboard.writeText($('#bib').textContent); btn.textContent = 'Copied'; }
      catch (err) { const r = document.createRange(); r.selectNodeContents($('#bib')); const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); btn.textContent = 'Selected: press Ctrl+C'; }
      setTimeout(() => { btn.textContent = 'Copy'; }, 1800);
    });
  }

  /* ---------------- theme + nav ---------------- */
  function setupTheme() {
    $('#theme').addEventListener('click', () => {
      const cur = document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
      const nxt = cur === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = nxt;
      try { localStorage.setItem('harmony-theme', nxt); } catch (e) { /* private mode */ }
      redraws.forEach(f => f());
    });
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => redraws.forEach(f => f()));
  }
  function setupNav() {
    const links = $$('#navlinks a');
    const map = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
    const io = new IntersectionObserver(es => {
      es.forEach(e => {
        if (!e.isIntersecting) return;
        links.forEach(a => a.classList.remove('on'));
        const a = map.get(e.target.id);
        if (!a) return;
        a.classList.add('on');
        // Scroll only the nav strip sideways. scrollIntoView would also move the page (the nav sits inside
        // html's scroll-padding-top) and any frame around it, which pulled the page back on every section.
        const box = a.parentElement, br = box.getBoundingClientRect(), ar = a.getBoundingClientRect();
        if (ar.left < br.left) box.scrollLeft += ar.left - br.left - 8;
        else if (ar.right > br.right) box.scrollLeft += ar.right - br.right + 8;
      });
    }, { rootMargin: '-45% 0px -50% 0px' });
    map.forEach((a, id) => { const s = document.getElementById(id); if (s) io.observe(s); });
  }

  /* ---------------- lazy videos ---------------- */
  function lazyVideo(v) {
    const load = () => {
      if (v.dataset.loaded) return;
      v.querySelectorAll('source[data-src]').forEach(s => { s.src = s.dataset.src; });
      v.dataset.loaded = 1; v.load();
    };
    onVisible(v, vis => {
      if (vis) { load(); if (!reduced) v.play().catch(() => {}); }
      else if (v.dataset.loaded) v.pause();
    }, { rootMargin: '150px' });
  }

  /* ---------------- teaser ---------------- */
  function setupTeaser(T) {
    const v = $('#teaser'), pr = $('#teaser-prompt'), st = $('#teaser-step'), dots = $('#teaser-dots');
    lazyVideo(v);
    if (!T) return;
    dots.innerHTML = T.segments.map((s, i) => `<button type="button" aria-label="Prompt ${i + 1}"></button>`).join('');
    const bs = $$('button', dots);
    bs.forEach((b, i) => b.addEventListener('click', () => { v.currentTime = T.segments[i].t0 + .01; v.play().catch(() => {}); }));
    let cur = -1;
    const tick = () => {
      const t = v.currentTime;
      let i = T.segments.findIndex(s => t >= s.t0 && t < s.t1);
      if (i < 0) i = 0;
      const s = T.segments[i];
      const k = Math.min(40, Math.floor((t - s.t0) * T.fps));
      st.textContent = `step ${Math.max(0, k)} / 40`;
      if (i !== cur) {
        cur = i;
        pr.innerHTML = `<b>${s.task === 'ocr' ? 'Text rendering' : 'General'}</b> · ${esc(s.prompt)}`;
        bs.forEach((b, j) => b.classList.toggle('on', j === i));
      }
      if (!v.paused) requestAnimationFrame(tick);
    };
    v.addEventListener('play', () => requestAnimationFrame(tick));
    v.addEventListener('seeked', tick);
    tick();
  }

  /* ---------------- highlight icons and step minis (inline SVG, theme colours via CSS vars) ---------------- */
  function drawIcons(P) {
    // 1: four rewards, four units
    const rul = [['OCR', 0, 1, [.12, .88, .94]], ['PickScore', 20, 24, [20.2, 23.8, 22.6]], ['HPSv3', 0, 16, [1.1, 15.5, 12.4]], ['CLIPScore', 26, 34, [26.9, 32.8, 31.8]]];
    let s = '';
    rul.forEach(([n, a, b, vs], i) => {
      const y = 12 + i * 21, X = lin(a, b, 96, 290);
      s += `<text x="0" y="${y + 4}" style="font:600 12px Inter,sans-serif;fill:var(--ink2)">${n}</text>`;
      s += `<line x1="96" x2="290" y1="${y}" y2="${y}" style="stroke:var(--line2);stroke-width:2"/>`;
      s += `<text x="96" y="${y + 13}" style="font:10px Inter,sans-serif;fill:var(--ink3)">${a}</text><text x="290" y="${y + 13}" text-anchor="end" style="font:10px Inter,sans-serif;fill:var(--ink3)">${b}</text>`;
      vs.forEach((v, j) => { s += `<circle cx="${X(v)}" cy="${y}" r="4.2" style="fill:${j === 1 ? 'var(--harmony)' : 'var(--ink3)'}"/>`; });
    });
    $('#hl1').innerHTML = s;
    // 2: balanced vs lopsided rectangles in rank space
    const sq = (x0, u, v, lab, green) => {
      const S = 70, y0 = 8;
      return `<rect x="${x0}" y="${y0}" width="${S}" height="${S}" rx="3" style="fill:none;stroke:var(--line2)"/>
        <rect x="${x0}" y="${y0 + S * (1 - v)}" width="${S * u}" height="${S * v}" style="fill:${green ? 'var(--harmony)' : 'var(--ink3)'};opacity:${green ? .85 : .45}"/>
        <circle cx="${x0 + S * u}" cy="${y0 + S * (1 - v)}" r="4" style="fill:${green ? 'var(--harmony)' : 'var(--ink2)'};stroke:var(--card);stroke-width:1.5"/>
        <text x="${x0 + S + 10}" y="${y0 + 30}" style="font:600 13px Inter,sans-serif;fill:var(--ink)">${lab[0]}</text>
        <text x="${x0 + S + 10}" y="${y0 + 48}" style="font:12px Inter,sans-serif;fill:var(--ink3)">${lab[1]}</text>`;
    };
    $('#hl2').innerHTML = sq(2, .5, .5, ['0.5 × 0.5', '= 0.25'], true) + sq(154, .9, .1, ['0.9 × 0.1', '= 0.09'], false);
    // 3: weighted sum's PickScore stalls while HPSv3 runs ahead (text rendering, DiffusionNFT)
    const b = P.dynamics.blocks[0], ws = b.methods.ws, hm = b.methods.gm_indep_sym;
    const X = lin(0, 500, 4, 188), Y = lin(0, 1.05, 80, 4);
    const ln = (xs, ys, c, d) => `<path d="${path(xs, ys, X, Y)}" style="fill:none;stroke:${c};stroke-width:2.2;${d ? 'stroke-dasharray:5 4' : ''}"/>`;
    const labs3 = spread([{ y: Y(ws.progress.hpsv3.at(-1)), t: 'HPSv3, Weighted Sum', c: 'var(--ink2)' },
      { y: Y(hm.progress.pickscore.at(-1)), t: 'PickScore, Harmony', c: 'var(--harmony-ink)' },
      { y: Y(ws.progress.pickscore.at(-1)), t: 'PickScore, WS', c: 'var(--ink2)' }], 13, 8, 82);
    $('#hl3').innerHTML = `<line x1="4" x2="188" y1="${Y(1)}" y2="${Y(1)}" style="stroke:var(--line2);stroke-dasharray:2 3"/>` +
      `<path d="${path(ws.it, ws.progress.hpsv3, X, Y)}" style="fill:none;stroke:var(--ws);stroke-width:1.4"/>` +
      ln(ws.it, ws.progress.pickscore, 'var(--ws)', true) + ln(hm.it, hm.progress.pickscore, 'var(--harmony)') +
      labs3.map(l => `<text x="194" y="${l.y + 4}" style="font:600 10.5px Inter,sans-serif;fill:${l.c}">${l.t}</text>`).join('');
    // step minis
    const vals = [21.6, 22.3, 22.35, 22.6, 22.9, 23.4];
    const X1 = lin(21.4, 23.6, 20, 300), Xe = v => lin(Math.exp(21.4), Math.exp(23.6), 20, 300)(Math.exp(v));
    let m1 = `<text x="20" y="13" style="font:600 11.5px Inter,sans-serif;fill:var(--ink2)">PickScore</text><line x1="20" x2="300" y1="22" y2="22" style="stroke:var(--line2)"/>`;
    m1 += `<text x="20" y="112" style="font:600 11.5px Inter,sans-serif;fill:var(--ink2)">exp(PickScore)</text><line x1="20" x2="300" y1="98" y2="98" style="stroke:var(--line2)"/>`;
    m1 += `<text x="300" y="64" text-anchor="end" style="font:600 11.5px Inter,sans-serif;fill:var(--harmony-ink)">percentile</text><line x1="20" x2="244" y1="60" y2="60" style="stroke:var(--harmony);opacity:.5"/>`;
    vals.forEach((v, i) => {
      const u = lin(0, 1, 20, 244)((i + .5) / 6);
      m1 += `<line x1="${X1(v)}" y1="22" x2="${u}" y2="60" style="stroke:var(--ink3);stroke-dasharray:2 2"/><line x1="${Xe(v)}" y1="98" x2="${u}" y2="60" style="stroke:var(--ink3);stroke-dasharray:2 2"/>`;
      m1 += `<circle cx="${X1(v)}" cy="22" r="4" style="fill:var(--ink2)"/><circle cx="${Xe(v)}" cy="98" r="4" style="fill:var(--ink2)"/><circle cx="${u}" cy="60" r="4.5" style="fill:var(--harmony)"/>`;
    });
    $('#st1').innerHTML = m1;
    const S = 100, x0 = 40, y0 = 8;
    let m2 = `<rect x="${x0}" y="${y0}" width="${S}" height="${S}" style="fill:none;stroke:var(--line2)"/>`;
    m2 += `<rect x="${x0}" y="${y0 + S * .5}" width="${S * .5}" height="${S * .5}" style="fill:var(--harmony);opacity:.75"/>`;
    m2 += `<rect x="${x0}" y="${y0 + S * .9}" width="${S * .9}" height="${S * .1}" style="fill:var(--ink3);opacity:.55"/>`;
    m2 += `<circle cx="${x0 + S * .5}" cy="${y0 + S * .5}" r="4.5" style="fill:var(--harmony)"/><circle cx="${x0 + S * .9}" cy="${y0 + S * .9}" r="4.5" style="fill:var(--ink2)"/>`;
    m2 += `<text x="${x0 + S / 2}" y="${y0 + S + 12}" text-anchor="middle" style="font:11px Inter,sans-serif;fill:var(--ink3)">u on reward 1</text>`;
    m2 += `<text transform="translate(${x0 - 8},${y0 + S / 2}) rotate(-90)" text-anchor="middle" style="font:11px Inter,sans-serif;fill:var(--ink3)">u on reward 2</text>`;
    m2 += `<text x="160" y="52" style="font:600 13px Inter,sans-serif;fill:var(--harmony-ink)">0.5 × 0.5 = 0.25</text><text x="160" y="96" style="font:600 13px Inter,sans-serif;fill:var(--ink2)">0.9 × 0.1 = 0.09</text>`;
    $('#st2').innerHTML = m2;
    const XN = lin(-2.6, 2.6, 16, 304), YN = lin(0, .42, 96, 10);
    const xsN = Array.from({ length: 81 }, (_, i) => -2.6 + i * 5.2 / 80);
    let m3 = `<path d="${path(xsN, xsN.map(x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI)), XN, YN)}" style="fill:none;stroke:var(--ink3);stroke-width:1.6"/>`;
    m3 += `<line x1="16" x2="304" y1="96" y2="96" style="stroke:var(--line2)"/>`;
    for (let m = 1; m <= 8; m++) {
      const z = Harmony.ppf((m - .5) / 8), c = z > 0 ? 'var(--harmony)' : 'var(--ink3)';
      m3 += `<line x1="${XN(z)}" x2="${XN(z)}" y1="96" y2="${YN(Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI))}" style="stroke:${c};stroke-dasharray:2 2"/><circle cx="${XN(z)}" cy="96" r="4.5" style="fill:${c}"/>`;
    }
    m3 += `<text x="16" y="114" style="font:11px Inter,sans-serif;fill:var(--ink3)">worst</text><text x="304" y="114" text-anchor="end" style="font:11px Inter,sans-serif;fill:var(--ink3)">best</text>`;
    m3 += `<text x="160" y="114" text-anchor="middle" style="font:11px Inter,sans-serif;fill:var(--ink3)">G = 8: ±${Harmony.ppf(7.5 / 8).toFixed(2)}, ±${Harmony.ppf(6.5 / 8).toFixed(2)}, …</text>`;
    $('#st3').innerHTML = m3;
  }

  function propsTable() {
    const Y = '<span class="yes" aria-label="yes">✓</span>', N = '<span class="no" aria-label="no">✗</span>';
    const R = [['Weighted sum', '\\sum_k w_k\\, r_{ik}', 0, 0, 0], ['GDPO', '\\sum_k r_{ik}/\\sigma^g_k', 0, 0, 0],
      ['CorrGRPO', '\\sum_k r_{ik}\\big/\\sqrt{\\textstyle\\sum_{k,l}\\rho^g_{kl}}', 0, 0, 0], ['Pareto', '\\mathbf{1}[x_i\\in\\mathcal{P}_g]', 1, 0, 0],
      ['Harmony (ours)', '\\mathcal{N}_g\\big(\\textstyle\\prod_k u_{ik}\\big)', 1, 1, 1]];
    $('#props').innerHTML = '<thead><tr><th>Method</th><th>Aggregation in group g</th><th>Unit-<br>free</th><th>Weak-<br>aware</th><th>Sym-<br>metric</th></tr></thead><tbody>' +
      R.map(r => `<tr class="${r[0].startsWith('Harmony') ? 'ours' : ''}"><td>${r[0]}</td><td>${tex(r[1])}</td><td>${r[2] ? Y : N}</td><td>${r[3] ? Y : N}</td><td>${r[4] ? Y : N}</td></tr>`).join('') + '</tbody>';
  }

  /* ---------------- motivation: reward dynamics ---------------- */
  function setupDynamics(P) {
    const D = P.dynamics.blocks, order = ['ws', 'corrgrpo_bstd', 'gdpo', 'gm_indep_sym'];
    let bi = 0, view = 'weak';
    $('#dyn-block').innerHTML = D.map((b, i) => `<button type="button" class="${i ? '' : 'on'}" data-i="${i}">${BLOCK_SHORT(b.task, b.backend)}</button>`).join('');
    $('#dyn-view').innerHTML = '<button type="button" class="on" data-v="weak">Weakest reward</button><button type="button" data-v="each">Each reward</button>';
    const C = chart($('#dyn-chart'), (W, H, st) => {
      const col = COLORS(), b = D[bi], px = st.px ?? 500;
      const panels = view === 'weak' ? [{ key: 'weak', title: '' }] : b.rewards.map(r => ({ key: r, title: RW[r] }));
      const n = panels.length, cols = view === 'weak' ? 1 : (W < 520 ? 1 : 2), rows = Math.ceil(n / cols);
      const pw = W / cols, ph = H / rows;
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Reward progress during training">`;
      panels.forEach((p, k) => {
        const ox = (k % cols) * pw, oy = Math.floor(k / cols) * ph;
        const m = { l: 42, r: view === 'weak' ? 132 : 14, t: view === 'weak' ? 10 : 22, b: view === 'weak' ? 34 : 22 };
        const get = mm => p.key === 'weak' ? b.methods[mm].weakest : b.methods[mm].progress[p.key];
        let lo = 0, hi = 1.02;
        order.forEach(mm => get(mm).forEach((v, i) => { if (b.methods[mm].it[i] > 0 || p.key === 'weak') { lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
        if (p.key !== 'weak') { lo = Math.min(...order.map(mm => Math.min(...get(mm).slice(1)))); lo = Math.max(0, Math.floor((lo - .03) * 20) / 20); }
        const X = lin(0, 500, ox + m.l, ox + pw - m.r), Y = lin(lo, hi, oy + ph - m.b, oy + m.t);
        const yt = ticks(lo, hi, view === 'weak' ? 5 : 3);
        s += `<g>` + axes(ox + pw, oy + ph, { l: ox + m.l, r: m.r, t: oy + m.t, b: m.b }, X, Y, view === 'weak' || k >= n - cols ? [0, 100, 200, 300, 400, 500] : [], yt,
          { yf: v => v.toFixed(yt.some(t => t % .1) ? 2 : 1), xl: view === 'weak' ? 'iteration' : '' }).replace(/<text class="lab" transform[^>]*>[^<]*<\/text>/, '') + `</g>`;
        if (p.title) s += `<text class="ttl" x="${ox + m.l}" y="${oy + 14}">${p.title}</text>`;
        s += `<line x1="${X(0)}" x2="${X(500)}" y1="${Y(1)}" y2="${Y(1)}" style="stroke:${col.ink3};stroke-dasharray:2 3;opacity:.6"/>`;
        const labs = [];
        order.forEach(mm => {
          const M = b.methods[mm], ys = get(mm);
          const xs = [], yy = [];
          for (let i = 0; i < M.it.length; i++) {
            if (M.it[i] <= px) { xs.push(M.it[i]); yy.push(ys[i]); }
            else if (i > 0) { const f = (px - M.it[i - 1]) / (M.it[i] - M.it[i - 1]); xs.push(px); yy.push(ys[i - 1] + f * (ys[i] - ys[i - 1])); break; }
          }
          s += `<path d="${path(xs, yy, X, Y)}" style="fill:none;stroke:${col[mm]};stroke-width:${mm === 'gm_indep_sym' ? 3 : 2.2};${DASH[mm] ? 'stroke-dasharray:' + DASH[mm] : ''};stroke-linejoin:round"/>`;
          if (xs.length) {
            s += `<circle cx="${X(xs.at(-1))}" cy="${Y(yy.at(-1))}" r="3.5" style="fill:${col[mm]}"/>`;
            if (view === 'weak') labs.push({ y: Y(yy.at(-1)), x: X(xs.at(-1)), t: `${NAME[mm]} ${yy.at(-1).toFixed(2)}`, c: col[mm], mm });
          }
        });
        spread(labs, 15, oy + m.t, oy + ph - m.b).forEach(l => { s += `<text x="${X(500) + 8}" y="${l.y + 4}" style="fill:${l.mm === 'gm_indep_sym' ? css('--harmony-ink') : css('--ink2')};font-weight:${l.mm === 'gm_indep_sym' ? 650 : 500}">${l.t}</text>`; });
        if (px < 500) s += `<line x1="${X(px)}" x2="${X(px)}" y1="${oy + m.t}" y2="${oy + ph - m.b}" style="stroke:${col.ink3};opacity:.35"/>`;
      });
      return s + '</svg>';
    });
    legend($('#dyn-legend'), order.map(m => [NAME[m], COLORS()[m], !!DASH[m]]));
    const pl = player($('#dyn-play'), { duration: 6500, onFrame: t => C.update({ px: 500 * ease(t) }), label: t => `iteration ${Math.round(500 * ease(t))}` });
    $('#dyn-block').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; bi = +b.dataset.i; $$('#dyn-block button').forEach(x => x.classList.toggle('on', x === b)); pl.set(0); pl.play(); });
    $('#dyn-view').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; view = b.dataset.v; $$('#dyn-view button').forEach(x => x.classList.toggle('on', x === b)); $('#dyn-chart').style.height = view === 'weak' ? '340px' : (innerWidth < 520 ? '640px' : '420px'); pl.refresh(); });
  }

  /* ---------------- explainer: one group through Harmony, on a canvas ---------------- */
  function setupExplainer(G0) {
    const cv = $('#exp-canvas'), host = cv.parentElement;
    const pick = G0.scores.map(r => r[1]), clip = G0.scores.map(r => r[3]);
    const n = pick.length, X2 = pick.map((p, i) => [p, clip[i]]);
    const h = Harmony.advantage('harmony', X2.map(() => 'g'), X2);
    const ws = Harmony.advantage('weighted_sum', X2.map(() => 'g'), X2.map(r => [r[0] / 26, r[1] / 30]));
    const U = h.U, area = U.map(u => u[0] * u[1]);
    const rank = h.m.map(v => Math.round(v * n + .5));      // 1 = lowest
    const CH = [['Score', 'K rewards score each sample in their own units'], ['Rank', 'Each reward becomes its in-group percentile'],
      ['Dominate', 'The product of percentiles is the area a sample dominates'], ['Order', 'Samples are ordered by that area'],
      ['Normal scores', 'Ranks map to symmetric normal scores: the advantages']];
    const D = 2600, TOT = D * CH.length + 1800;
    $('#exp-ch').innerHTML = CH.map((c, i) => `<button type="button" data-i="${i}"><i><b></b></i><span>${i + 1}. ${c[0]}</span></button>`).join('');
    const ctx = cv.getContext('2d');
    let W = 0, H = 0, dpr = 1;
    const size = () => { dpr = Math.min(2, devicePixelRatio || 1); W = host.clientWidth; H = host.clientHeight; cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px'; };
    new ResizeObserver(() => { size(); draw(pl ? pl.t : 1); }).observe(host);
    const pmin = Math.min(...pick), pmax = Math.max(...pick), cmin = Math.min(...clip), cmax = Math.max(...clip);
    const padR = (a, b) => [a - (b - a) * .12, b + (b - a) * .12];
    const [p0, p1] = padR(pmin, pmax), [c0, c1] = padR(cmin, cmax);
    function draw(t) {
      if (!W) return;
      const col = COLORS(), ink2 = css('--ink2');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      const T = t * TOT, st = Math.min(CH.length - 1, Math.floor(T / D)), lp = clamp((T - st * D) / (D * .8), 0, 1), e = ease(lp);
      $$('#exp-ch button').forEach((b, i) => { b.classList.toggle('on', i === st); b.querySelector('b').style.width = (i < st ? 100 : i === st ? lp * 100 : 0) + '%'; });
      const wide = W / H > 1.25;
      const S = wide ? Math.min(H - 70, W * .42) : Math.min(W - 70, H * .47);
      const ox = wide ? 54 : (W - S) / 2 + 14, oy = wide ? (H - S) / 2 - 6 : 26;
      const rx = wide ? ox + S + 56 : 22, ry = wide ? 34 : oy + S + 46, rw = wide ? W - rx - 22 : W - 44, rh = wide ? H - 70 : H - ry - 18;
      ctx.font = '600 14px Inter, sans-serif'; ctx.fillStyle = css('--ink'); ctx.textAlign = 'left';
      ctx.fillText(`${st + 1}. ${W < 560 ? CH[st][0] : CH[st][1]}`, 18, 20);
      // morph raw -> rank coordinates
      const m = st >= 1 ? (st === 1 ? e : 1) : 0;
      const pos = i => {
        const rawx = (pick[i] - p0) / (p1 - p0), rawy = (clip[i] - c0) / (c1 - c0);
        const x = rawx + (U[i][0] - rawx) * m, y = rawy + (U[i][1] - rawy) * m;
        return [ox + x * S, oy + (1 - y) * S];
      };
      ctx.strokeStyle = col.line2; ctx.lineWidth = 1; ctx.strokeRect(ox, oy, S, S);
      ctx.font = '12px Inter, sans-serif'; ctx.fillStyle = css('--ink3'); ctx.textAlign = 'center';
      ctx.fillText(m < .5 ? 'PickScore (raw)' : 'PickScore percentile u₁', ox + S / 2, oy + S + 30);
      ctx.save(); ctx.translate(ox - 36, oy + S / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(m < .5 ? 'CLIPScore (raw)' : 'CLIPScore percentile u₂', 0, 0); ctx.restore();
      ctx.globalAlpha = 1 - m;
      [p0 + (p1 - p0) * .1, (p0 + p1) / 2, p1 - (p1 - p0) * .1].forEach(v => ctx.fillText(v.toFixed(2), ox + (v - p0) / (p1 - p0) * S, oy + S + 15));
      ctx.textAlign = 'right';
      [c0 + (c1 - c0) * .1, (c0 + c1) / 2, c1 - (c1 - c0) * .1].forEach(v => ctx.fillText(v.toFixed(1), ox - 6, oy + (1 - (v - c0) / (c1 - c0)) * S + 4));
      ctx.globalAlpha = m; ctx.textAlign = 'center';
      for (let k = 0; k < n; k++) { const v = (k + .5) / n; ctx.fillText(`${2 * k + 1}/12`, ox + v * S, oy + S + 15); }
      ctx.textAlign = 'right';
      for (let k = 0; k < n; k++) { const v = (k + .5) / n; ctx.fillText(`${2 * k + 1}/12`, ox - 6, oy + (1 - v) * S + 4); }
      ctx.globalAlpha = 1;
      // rectangles
      const best = area.indexOf(Math.max(...area));
      const ra = st >= 2 ? (st === 2 ? e : 1) : 0;
      const colorOf = i => i === best ? col.gm_indep_sym : col.ink3;
      if (ra > 0) {
        const ord = [...Array(n).keys()].sort((a, b) => area[b] - area[a]);
        ord.forEach(i => {
          const [x, y] = pos(i);
          ctx.globalAlpha = (i === best ? .55 : .12) * ra;
          ctx.fillStyle = colorOf(i);
          ctx.fillRect(ox, y + (oy + S - y) * (1 - ra), (x - ox) * ra, (oy + S - y) * ra);
          ctx.globalAlpha = ra; ctx.strokeStyle = colorOf(i); ctx.lineWidth = i === best ? 1.6 : .8;
          ctx.strokeRect(ox, y + (oy + S - y) * (1 - ra), (x - ox) * ra, (oy + S - y) * ra);
        });
        ctx.globalAlpha = 1;
      }
      // points
      for (let i = 0; i < n; i++) {
        const [x, y] = pos(i);
        ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2);
        ctx.fillStyle = ra > 0 && i === best ? col.gm_indep_sym : css('--ink2'); ctx.fill();
        ctx.lineWidth = 2; ctx.strokeStyle = col.card; ctx.stroke();
        ctx.font = '600 12.5px Inter, sans-serif'; ctx.fillStyle = css('--ink'); ctx.textAlign = 'left';
        const lab = `x${i + 1}` + (ra > .6 && S >= 300 ? `  ${(area[i] * 36).toFixed(2)}/36` : '');
        ctx.fillText(lab, Math.min(x + 10, ox + S - 4 - ctx.measureText(lab).width), y - 9 < oy + 12 ? y + 20 : y - 9);
      }
      // right / bottom panel
      if (st <= 1) {
        ctx.font = '600 13px Inter, sans-serif'; ctx.textAlign = 'left'; ctx.fillStyle = ink2;
        ctx.fillText('sample', rx, ry + 4); ctx.fillText('PickScore', rx + rw * .28, ry + 4); ctx.fillText('CLIPScore', rx + rw * .64, ry + 4);
        ctx.font = '13px Inter, sans-serif';
        const rowH = Math.min(26, (rh - 20) / n);
        for (let i = 0; i < n; i++) {
          const y = ry + 26 + i * rowH;
          ctx.fillStyle = css('--ink'); ctx.fillText(`x${i + 1}`, rx, y);
          const a = st === 0 ? pick[i].toFixed(2) : `${(U[i][0] * 12).toFixed(0)}/12`;
          const b = st === 0 ? clip[i].toFixed(2) : `${(U[i][1] * 12).toFixed(0)}/12`;
          ctx.fillStyle = st === 1 ? col.gm_indep_sym : css('--ink'); ctx.fillText(a, rx + rw * .28, y); ctx.fillText(b, rx + rw * .64, y);
        }
      } else if (st <= 3) {
        const ord = [...Array(n).keys()].sort((a, b) => area[b] - area[a]);
        const rowH = Math.min(30, (rh - 24) / n), bw = rw - 120;
        ctx.font = '600 13px Inter, sans-serif'; ctx.fillStyle = ink2; ctx.textAlign = 'left';
        ctx.fillText(st === 2 ? 'dominated area  u₁ × u₂' : 'order by area (rank m)', rx, ry + 4);
        const amax = Math.max(...area);
        for (let r = 0; r < n; r++) {
          const i = st === 3 ? ord[r] : r;
          const yS = ry + 18 + r * rowH, yO = ry + 18 + ord.indexOf(i) * rowH, yR = ry + 18 + i * rowH;
          const y = st === 3 ? yR + (yO - yR) * e : yR;
          ctx.fillStyle = css('--ink'); ctx.font = '600 13px Inter, sans-serif'; ctx.fillText(`x${i + 1}`, rx, y + rowH * .62);
          ctx.fillStyle = i === best ? col.gm_indep_sym : col.ink3; ctx.globalAlpha = i === best ? .9 : .55;
          ctx.fillRect(rx + 40, y + 4, bw * area[i] / amax * (st === 2 ? e : 1), rowH - 10); ctx.globalAlpha = 1;
          ctx.fillStyle = ink2; ctx.font = '12.5px Inter, sans-serif';
          ctx.fillText(st === 3 ? `m = ${rank[i]}` : (area[i] * 36).toFixed(2) + '/36', rx + 46 + bw * area[i] / amax, y + rowH * .62);
          void yS;
        }
        if (st === 3) { ctx.fillStyle = css('--ink3'); ctx.font = '12.5px Inter, sans-serif'; ctx.fillText(`x4 has the best PickScore but the worst CLIPScore: it ranks ${n + 1 - rank[3]}th of ${n}.`, rx, ry + rh - 2); }
      } else {
        // bell curve with symmetric values, then the advantage bars
        const bx0 = rx + 6, bx1 = rx + rw - 6, by = ry + rh * (wide ? .42 : .3), XN = lin(-2.4, 2.4, bx0, bx1), YN = lin(0, .42, by, ry + 14);
        ctx.beginPath();
        for (let k = 0; k <= 80; k++) { const z = -2.4 + k * 4.8 / 80; const yv = YN(Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI)); k ? ctx.lineTo(XN(z), yv) : ctx.moveTo(XN(z), yv); }
        ctx.strokeStyle = col.ink3; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.beginPath(); ctx.moveTo(bx0, by); ctx.lineTo(bx1, by); ctx.strokeStyle = col.line2; ctx.stroke();
        for (let i = 0; i < n; i++) {
          const z = h.R[i], x = XN(z);
          ctx.beginPath(); ctx.arc(x, by, 6, 0, Math.PI * 2); ctx.fillStyle = z > 0 ? col.gm_indep_sym : col.ink3; ctx.fill();
          ctx.font = '600 12px Inter, sans-serif'; ctx.fillStyle = css('--ink'); ctx.textAlign = 'center'; ctx.fillText(`x${i + 1}`, x, by - 12);
        }
        const rowH = Math.min(22, (ry + rh - by - 46) / n), cx = rx + rw / 2, sc = (rw / 2 - 40) / 2.2;
        ctx.textAlign = 'left'; ctx.font = '600 12.5px Inter, sans-serif'; ctx.fillStyle = ink2;
        ctx.fillText('advantage Â', rx, by + 30);
        ctx.fillStyle = css('--ink3'); ctx.font = '12px Inter, sans-serif'; ctx.textAlign = 'right';
        ctx.fillText('weighted sum, dashed', rx + rw, by + 30);
        for (let i = 0; i < n; i++) {
          const y = by + 40 + i * rowH, a = h.adv[i] * e, b = ws.adv[i] * e;
          ctx.fillStyle = a > 0 ? col.gm_indep_sym : col.ink3;
          ctx.fillRect(Math.min(cx, cx + a * sc), y, Math.abs(a * sc), rowH - 8);
          ctx.setLineDash([4, 3]); ctx.strokeStyle = col.ws; ctx.lineWidth = 1.2;
          ctx.strokeRect(Math.min(cx, cx + b * sc), y - 1, Math.abs(b * sc), rowH - 6); ctx.setLineDash([]);
          ctx.fillStyle = css('--ink'); ctx.font = '600 12px Inter, sans-serif'; ctx.textAlign = 'right'; ctx.fillText(`x${i + 1}`, rx + 22, y + rowH * .5);
          ctx.textAlign = a > 0 ? 'left' : 'right'; ctx.font = '12px Inter, sans-serif'; ctx.fillStyle = ink2;
          ctx.fillText(fx(h.adv[i], 2), cx + a * sc + (a > 0 ? 6 : -6), y + rowH * .5);
        }
        ctx.beginPath(); ctx.moveTo(cx, by + 36); ctx.lineTo(cx, by + 40 + n * rowH); ctx.strokeStyle = col.line2; ctx.stroke();
      }
    }
    const pl = player($('#exp-play'), { duration: TOT, loop: true, onFrame: draw, label: t => `${Math.min(CH.length, Math.floor(t * TOT / D) + 1)} / ${CH.length}` });
    $('#exp-ch').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; pl.pause(); pl.set((+b.dataset.i * D + D * .85) / TOT); });
    size(); draw(pl.t);
    redraws.push(() => draw(pl.t));
  }

  /* ---------------- interactive demo ---------------- */
  function setupDemo(G0, CHECKS) {
    const RN = ['OCR', 'PickScore', 'HPSv3', 'CLIPScore'];
    const RANGE = [[0, 1], [20, 24], [8, 17], [28, 40]];
    const DEC = [3, 2, 2, 2];
    const SHORT = { OCR: 'OCR', PickScore: 'Pick', HPSv3: 'HPS', CLIPScore: 'CLIP' };
    const PAL = ['#d97706', '#9b5de5', '#e05780', '#0ea5e9', '#8d6e63', '#65a30d', '#f43f5e', '#6366f1', '#a16207', '#14b8a6'];   // not the method colours
    let G = 6, K = 4, X = [], tr = 'none', trk = 1, ax = [1, 3];
    const TR = { none: ['As is', x => x], x10: ['× 10', x => 10 * x], cube: ['x³', x => x ** 3], exp: ['exp(x)', x => Math.exp(x)], log: ['log(x − min + 1)', null] };
    const presets = {
      real: () => G0.scores.map(r => r.slice()),
      lop: () => [[0.95, 23.6, 15.6, 30.2], [0.9, 22.6, 14.6, 34.6], [0.6, 21.9, 13.8, 33.9], [0.3, 23.1, 15.1, 35.8], [0.85, 22.9, 15.0, 34.9], [0.7, 21.3, 12.4, 32.5]],
      skew: () => [[1, 22.4, 14.9, 34.1], [1, 22.1, 14.2, 33.6], [1, 22.6, 15.3, 34.8], [0.93, 22.9, 15.6, 35.2], [1, 21.8, 13.9, 33.1], [0.2, 22.5, 15.1, 34.5], [1, 22.3, 14.7, 34.0], [0.87, 22.0, 14.4, 33.8]],
      rand: () => Array.from({ length: G }, () => RANGE.map(([a, b], k) => k === 0 ? Math.round(Math.random() * 15) / 15 : +(a + (b - a) * (.25 + .5 * Math.random())).toFixed(2)))
    };
    $('#d-G').innerHTML = [4, 5, 6, 7, 8, 9, 10].map(g => `<option${g === G ? ' selected' : ''}>${g}</option>`).join('');
    $('#d-tr').innerHTML = Object.entries(TR).map(([k, v]) => `<button type="button" data-t="${k}" class="${k === 'none' ? 'on' : ''}">${v[0]}</button>`).join('');
    const fillTrk = () => {
      $('#d-tr-k').innerHTML = RN.slice(0, K).map((n, k) => `<option value="${k}"${k === trk ? ' selected' : ''}>${n}</option>`).join('');
      const pairs = []; for (let a = 0; a < K; a++) for (let b = a + 1; b < K; b++) pairs.push([a, b]);
      if (!pairs.some(p => p[0] === ax[0] && p[1] === ax[1])) ax = K >= 4 ? [1, 3] : [0, 1];
      $('#d-ax').innerHTML = pairs.map(p => `<option value="${p}"${p[0] === ax[0] && p[1] === ax[1] ? ' selected' : ''}>${RN[p[0]]} × ${RN[p[1]]}</option>`).join('');
    };
    const load = name => {
      X = presets[name]();
      G = X.length; $('#d-G').value = G;
      X = X.map(r => r.slice(0, K));
      fillTrk(); render(true);
    };
    const transform = (Xs, k) => {
      if (tr === 'none') return Xs;
      if (tr === 'log') { const mn = Math.min(...Xs.map(r => r[k])); return Xs.map(r => r.map((v, j) => j === k ? Math.log(v - mn + 1) : v)); }
      const f = TR[tr][1];
      return Xs.map(r => r.map((v, j) => j === k ? f(v) : v));
    };
    const methods = [['weighted_sum', 'Weighted Sum', '--ws'], ['gdpo', 'GDPO', '--gdpo'], ['harmony', 'Harmony', '--harmony']];
    legend($('#d-legend'), methods.map(m => [m[1], css(m[2])]));
    function compute(Xs) {
      const p = Xs.map(() => 'g');
      return Object.fromEntries(methods.map(([m]) => [m, Harmony.advantage(m, p, Xs)]));
    }
    function scoresTable(rebuild) {
      const tb = $('#d-scores');
      if (rebuild || tb.rows.length !== G + 1 || tb.rows[0].cells.length !== K + 1) {
        tb.innerHTML = `<thead><tr><th></th>${RN.slice(0, K).map(n => `<th>${n}</th>`).join('')}</tr></thead><tbody>` +
          X.map((r, i) => `<tr><td class="xi"><span class="chip" style="background:${PAL[i]}"></span>x${i + 1}</td>${r.map((v, k) => `<td><input type="number" step="${k ? 0.01 : 0.05}" value="${v}" data-i="${i}" data-k="${k}" aria-label="x${i + 1} ${RN[k]}"></td>`).join('')}</tr>`).join('') + '</tbody>';
      } else {
        $$('input', tb).forEach(inp => { if (document.activeElement !== inp) inp.value = +X[inp.dataset.i][inp.dataset.k].toFixed(DEC[inp.dataset.k] + 1); });
      }
      const k = trk;
      const NEWU = { x10: n => `10 × ${n}`, cube: n => `${n}³`, exp: n => `exp(${n})`, log: n => `log(${n} − min + 1)` };
      $('#d-units-note').textContent = tr === 'none' ? 'PickScore, CLIPScore as in the paper\'s tables' : `${RN[k]} enters training as ${NEWU[tr](RN[k])}`;
    }
    function rankView(res) {
      const sv = $('#d-rank'), W = sv.clientWidth || 360, H = sv.clientHeight || 360;
      const m = { l: 40, r: 14, t: 12, b: 36 }, S = Math.min(W - m.l - m.r, H - m.t - m.b);
      const ox = m.l + (W - m.l - m.r - S) / 2, oy = m.t;
      const U = res.harmony.U, [a, b] = ax;
      const best = res.harmony.adv.indexOf(Math.max(...res.harmony.adv));
      let s = `<rect x="${ox}" y="${oy}" width="${S}" height="${S}" style="fill:none;stroke:var(--line2)"/>`;
      for (let k = 1; k < G; k++) { const v = k / G; s += `<line x1="${ox + v * S}" x2="${ox + v * S}" y1="${oy}" y2="${oy + S}" style="stroke:var(--line)"/><line y1="${oy + (1 - v) * S}" y2="${oy + (1 - v) * S}" x1="${ox}" x2="${ox + S}" style="stroke:var(--line)"/>`; }
      const ord = [...Array(G).keys()].sort((i, j) => U[j][a] * U[j][b] - U[i][a] * U[i][b]);
      ord.forEach(i => {
        const x = ox + U[i][a] * S, y = oy + (1 - U[i][b]) * S;
        s += `<rect x="${ox}" y="${y}" width="${x - ox}" height="${oy + S - y}" style="fill:${PAL[i]};fill-opacity:${i === best ? .28 : .08};stroke:${PAL[i]};stroke-opacity:.55;stroke-width:${i === best ? 1.6 : 1}"/>`;
      });
      X.forEach((r, i) => {
        const x = ox + U[i][a] * S, y = oy + (1 - U[i][b]) * S;
        s += `<g class="pt" data-i="${i}" style="cursor:grab"><circle cx="${x}" cy="${y}" r="13" style="fill:transparent"/><circle cx="${x}" cy="${y}" r="7" style="fill:${PAL[i]};stroke:var(--card);stroke-width:2"/>
          <text x="${x + 10}" y="${y - 9}" style="font:600 12px Inter,sans-serif;fill:var(--ink)">x${i + 1}</text></g>`;
      });
      s += `<text x="${ox + S / 2}" y="${oy + S + 28}" text-anchor="middle" style="font:12.5px Inter,sans-serif;fill:var(--ink3)">${RN[a]} percentile</text>`;
      s += `<text transform="translate(${ox - 24},${oy + S / 2}) rotate(-90)" text-anchor="middle" style="font:12.5px Inter,sans-serif;fill:var(--ink3)">${RN[b]} percentile</text>`;
      s += `<text x="${ox}" y="${oy + S + 14}" style="font:11px Inter,sans-serif;fill:var(--ink3)">0</text><text x="${ox + S}" y="${oy + S + 14}" text-anchor="end" style="font:11px Inter,sans-serif;fill:var(--ink3)">1</text>`;
      sv.setAttribute('viewBox', `0 0 ${W} ${H}`);
      sv.innerHTML = s;
      sv._geo = { ox, oy, S };
    }
    let before = null;
    function render(rebuild) {
      const res = compute(transform(X, trk));
      before = tr === 'none' ? null : compute(X);
      scoresTable(rebuild);
      rankView(res);
      const mx = Math.max(2.2, ...methods.flatMap(([m]) => res[m].adv.map(Math.abs)), ...(before ? methods.flatMap(([m]) => before[m].adv.map(Math.abs)) : []));
      const pct = v => 50 + v / mx * 50;
      $('#d-adv').innerHTML = X.map((_, i) => `<div class="row"><div class="xi small"><span class="chip" style="background:${PAL[i]}"></span>x${i + 1}</div><div class="bars">${methods.map(([m, , c]) => {
        const v = res[m].adv[i], g = before ? before[m].adv[i] : null;
        const bar = (val, cls) => `<span class="${cls}" style="left:${Math.min(50, pct(val))}%;width:${Math.abs(pct(val) - 50)}%;background:var(${c})"></span>`;
        return `<div class="b" title="${m === 'harmony' ? 'Harmony' : m === 'gdpo' ? 'GDPO' : 'Weighted Sum'}: ${fx(v, 3)}">${bar(v, '')}${g !== null && Math.abs(g - v) > 1e-9 ? bar(g, 'ghost') : ''}</div>`;
      }).join('')}</div></div>`).join('');
      if (before) {
        const d = methods.map(([m, n]) => [n, Math.max(...res[m].adv.map((v, i) => Math.abs(v - before[m].adv[i])))]);
        $('#d-delta').innerHTML = d.map(([n, v]) => `<div class="${n === 'Harmony' ? 'h' : ''}"><b>${v < 5e-13 ? '0' : v.toFixed(3)}</b>largest change, ${n}</div>`).join('');
      } else $('#d-delta').innerHTML = '<div style="grid-column:1/-1">Pick new units for a reward above to see which rules change.</div>';
      const H = res.harmony;
      $('#d-work').innerHTML = `<thead><tr><th></th>${RN.slice(0, K).map(n => `<th class="uk" title="percentile on ${n}">u<sub>${SHORT[n]}</sub></th>`).join('')}<th>∏ u</th><th>m</th><th>A</th></tr></thead><tbody>` +
        X.map((_, i) => `<tr><td class="xi"><span class="chip" style="background:${PAL[i]}"></span>x${i + 1}</td>${H.U[i].map(u => `<td class="uk">${(u * G * 2).toFixed(0)}/${2 * G}</td>`).join('')}<td>${Math.exp(H.S[i]).toFixed(3)}</td><td>${(H.m[i] * G + .5).toFixed(1).replace(/\.0$/, '')}</td><td><b>${fx(H.adv[i], 2)}</b></td></tr>`).join('') + '</tbody>';
    }
    // drag in rank space: move the sample's raw score on the two axes to the nearest rank slot
    const sv = $('#d-rank');
    let drag = null;
    const toRaw = (k, u) => {               // raw score that lands at percentile u among the others
      const others = X.filter((_, j) => j !== drag).map(r => r[k]).sort((p, q) => p - q);
      const slot = clamp(Math.round(u * G - .5), 0, G - 1);       // 0 = lowest
      const lo = slot === 0 ? others[0] - (Math.abs(others[0]) * .02 + .02) : others[slot - 1];
      const hi = slot === G - 1 ? others[G - 2] + (Math.abs(others[G - 2]) * .02 + .02) : others[slot];
      let v = (lo + hi) / 2;
      if (k === 0) v = clamp(v, 0, 1);
      return +v.toFixed(DEC[k] + 1);
    };
    sv.addEventListener('pointerdown', e => { const g = e.target.closest('.pt'); if (!g) return; drag = +g.dataset.i; sv.setPointerCapture(e.pointerId); e.preventDefault(); });
    sv.addEventListener('pointermove', e => {
      if (drag === null) return;
      const r = sv.getBoundingClientRect(), { ox, oy, S } = sv._geo;
      const sx = (sv.viewBox.baseVal.width || r.width) / r.width;
      const u = clamp(((e.clientX - r.left) * sx - ox) / S, 0, 1), v = clamp(1 - ((e.clientY - r.top) * sx - oy) / S, 0, 1);
      X[drag][ax[0]] = toRaw(ax[0], u); X[drag][ax[1]] = toRaw(ax[1], v);
      render(false);
    });
    const end = () => { drag = null; };
    sv.addEventListener('pointerup', end); sv.addEventListener('pointercancel', end);
    $('#d-scores').addEventListener('input', e => { const t = e.target; if (t.tagName !== 'INPUT' || t.value === '' || !isFinite(+t.value)) return; X[t.dataset.i][t.dataset.k] = +t.value; render(false); });
    $('#d-preset').addEventListener('change', e => load(e.target.value));
    $('#d-G').addEventListener('change', e => {
      const g = +e.target.value;
      while (X.length < g) X.push(RANGE.slice(0, K).map(([a, b], k) => k === 0 ? Math.round(Math.random() * 15) / 15 : +(a + (b - a) * (.25 + .5 * Math.random())).toFixed(2)));
      X = X.slice(0, g); G = g; render(true);
    });
    $('#d-K').addEventListener('change', e => {
      const k = +e.target.value, src = presets[$('#d-preset').value === 'rand' ? 'rand' : $('#d-preset').value]();
      X = X.map((r, i) => { const full = r.concat((src[i] || src[0]).slice(r.length)); return full.slice(0, k); });
      K = k; if (trk >= K) trk = K - 1; fillTrk(); render(true);
    });
    $('#d-tr-k').addEventListener('change', e => { trk = +e.target.value; render(false); });
    $('#d-ax').addEventListener('change', e => { ax = e.target.value.split(',').map(Number); render(false); });
    $('#d-tr').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; tr = b.dataset.t; $$('#d-tr button').forEach(x => x.classList.toggle('on', x === b)); render(false); });
    $('#d-rand').addEventListener('click', () => { X = presets.rand().slice(0, G).map(r => r.slice(0, K)); while (X.length < G) X.push(presets.rand()[0].slice(0, K)); render(true); });
    $('#d-reset').addEventListener('click', () => { $('#d-preset').value = 'real'; K = 4; $('#d-K').value = 4; tr = 'none'; trk = 1; $$('#d-tr button').forEach(x => x.classList.toggle('on', x.dataset.t === 'none')); load('real'); });
    new ResizeObserver(() => render(false)).observe(sv);
    redraws.push(() => render(false));
    load('real');
    // unit checks against advantage.py
    if (CHECKS) {
      const r = CHECKS.map(Harmony.runCase), ok = r.filter(x => x.ok).length, err = Math.max(...r.map(x => x.err));
      $('#d-checks').innerHTML = `JS port checked against <code>harmony/advantage.py</code> on load: <b>${ok}/${r.length}</b> reference cases match (largest difference ${err.toExponential(1)}).`;
      if (ok < r.length) console.warn('unit checks failed', r.filter(x => !x.ok));
    }
  }

  /* ---------------- Harmony-lambda ---------------- */
  function setupLambda(P) {
    const R = P.lambda.runs, target = P.lambda.target;
    const find = (b, m) => R.find(r => r.backend === b && r.method === m);
    const OPTS = [
      ['Cap 4: DiffusionNFT vs. Flow-GRPO-Fast', [['DiffusionNFT, cap 4', find('nft', 'gm_indep_sym_pw92l4'), '--harmony'], ['Flow-GRPO-Fast, cap 4', find('flow_grpo_fast', 'gm_indep_sym_pw92l4'), '--gdpo']]],
      ['Cap 2, the runs of the main table', [['DiffusionNFT, cap 2', find('nft', 'gm_indep_sym_pw92l2'), '--harmony'], ['Flow-GRPO-Fast, cap 2', find('flow_grpo_fast', 'gm_indep_sym_pw92l2'), '--gdpo']]],
      ['Dual step η, Flow-GRPO-Fast, cap 4', [['η = 0.3', find('flow_grpo_fast', 'gm_indep_sym_pw92l4'), '--harmony'], ['η = 0.02', find('flow_grpo_fast', 'gm_indep_sym_pw92l4eta002'), '--harmony-light'], ['η = 0.01', find('flow_grpo_fast', 'gm_indep_sym_pw92l4eta001'), '--ws']]]
    ];
    let oi = 0;
    $('#lam-run').innerHTML = OPTS.map((o, i) => `<option value="${i}">${o[0]}</option>`).join('');
    const C = chart($('#lam-chart'), (W, H, st) => {
      const runs = OPTS[oi][1], px = st.px ?? 499, col = COLORS();
      const m = { l: 44, r: 92, t: 24, b: 30 }, gap = 42, h1 = (H - m.t - m.b - gap) * .52, h2 = H - m.t - m.b - gap - h1;
      const X = lin(0, 499, m.l, W - m.r);
      const lmax = Math.max(...runs.map(r => r[1].lam_max));
      const Y1 = lin(0, lmax, m.t + h1, m.t), Y2 = lin(0, 1, H - m.b, H - m.b - h2);
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Lambda and rollout OCR during training">`;
      const yt1 = ticks(0, lmax, 4), yt2 = [0, .25, .5, .75, 1];
      s += '<g class="grid">' + yt1.map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y1(v)}" y2="${Y1(v)}"/>`).join('') + yt2.map(v => `<line x1="${m.l}" x2="${W - m.r}" y1="${Y2(v)}" y2="${Y2(v)}"/>`).join('') + '</g>';
      s += '<g class="axis">' + yt1.map(v => `<text x="${m.l - 8}" y="${Y1(v) + 4}" text-anchor="end">${v}</text>`).join('') + yt2.map(v => `<text x="${m.l - 8}" y="${Y2(v) + 4}" text-anchor="end">${v}</text>`).join('');
      s += [0, 100, 200, 300, 400, 499].map(v => `<text x="${X(v)}" y="${H - m.b + 17}" text-anchor="middle">${v === 499 ? 500 : v}</text>`).join('');
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/><line x1="${m.l}" x2="${W - m.r}" y1="${m.t + h1}" y2="${m.t + h1}"/></g>`;
      s += `<text class="ttl" x="${m.l}" y="${m.t - 10}">multiplier λ</text><text class="ttl" x="${m.l}" y="${H - m.b - h2 - 12}">rollout OCR, running mean</text>`;
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y2(target)}" y2="${Y2(target)}" style="stroke:${col.warn};stroke-dasharray:5 4"/><text x="${W - m.r + 6}" y="${Y2(target) + 4}" style="fill:${col.warn};font-weight:600">target ${target}</text>`;
      const k = Math.max(1, Math.round(px));
      const l1 = [], l2 = [];
      runs.forEach(([n, r, c]) => {
        const xs = Array.from({ length: k + 1 }, (_, i) => i), cc = css(c);
        s += `<path d="${path(xs, r.lambda.slice(0, k + 1), X, Y1)}" style="fill:none;stroke:${cc};stroke-width:2.2;stroke-linejoin:round"/>`;
        s += `<path d="${path(xs, r.ocr_ema.slice(0, k + 1), X, Y2)}" style="fill:none;stroke:${cc};stroke-width:2.2;stroke-linejoin:round"/>`;
        l1.push({ y: Y1(r.lambda[k]), t: r.lambda[k].toFixed(2), c: cc }); l2.push({ y: Y2(r.ocr_ema[k]), t: r.ocr_ema[k].toFixed(3), c: cc });
        s += `<circle cx="${X(k)}" cy="${Y1(r.lambda[k])}" r="3.5" style="fill:${cc}"/><circle cx="${X(k)}" cy="${Y2(r.ocr_ema[k])}" r="3.5" style="fill:${cc}"/>`;
      });
      spread(l1, 14, m.t + 6, m.t + h1).forEach(l => { s += `<text x="${W - m.r + 6}" y="${l.y + 4}" style="fill:${l.c};font-weight:600">${l.t}</text>`; });
      spread(l2, 14, Y2(target) + 12, H - m.b).forEach(l => { s += `<text x="${W - m.r + 6}" y="${l.y + 4}" style="fill:${l.c};font-weight:600">${l.t}</text>`; });
      return s + '</svg>';
    });
    const leg = () => legend($('#lam-legend'), OPTS[oi][1].map(([n, , c]) => [n, css(c)]));
    leg(); redraws.push(leg);
    const pl = player($('#lam-play'), { duration: 7000, onFrame: t => C.update({ px: 499 * t }), label: t => `iteration ${Math.round(499 * t)}` });
    $('#lam-run').addEventListener('change', e => { oi = +e.target.value; leg(); pl.set(0); pl.play(); });
  }

  function setupFrontier(P) {
    const B = P.frontier.blocks;
    let bi = 0;
    $('#fr-block').innerHTML = B.map((b, i) => `<button type="button" class="${i ? '' : 'on'}" data-i="${i}">${b.backend === 'nft' ? 'DiffusionNFT' : 'Flow-GRPO-Fast'}</button>`).join('');
    const fam = [['ws', 'Weighted Sum'], ['gdpo', 'GDPO'], ['corrgrpo_bstd', 'CorrGRPO w/ norm.']];
    chart($('#fr-chart'), (W, H) => {
      const col = COLORS(), pts = B[bi].points, get = m => pts.find(p => p.method === m);
      const xs = pts.map(p => p.ocr), ys = pts.map(p => p.y_train);
      const m = { l: 48, r: 16, t: 22, b: 40 };
      const x0 = Math.floor((Math.min(...xs) - .006) * 100) / 100, x1 = Math.ceil((Math.max(...xs) + .006) * 100) / 100;
      const y0 = Math.floor((Math.min(...ys) - .02) * 20) / 20, y1 = 1.035;
      const X = lin(x0, x1, m.l, W - m.r), Y = lin(y0, y1, H - m.b, m.t);
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="OCR against progress of the other training rewards"><defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="${col.ink3}"/></marker></defs>`;
      s += axes(W, H, m, X, Y, ticks(x0, x1, W < 480 ? 4 : 6), ticks(y0, 1, 5), { xl: 'test OCR', yl: '', xf: v => v.toFixed(2), yf: v => v.toFixed(2) });
      fam.forEach(([f, n]) => {
        const a = get(f), b = get(f + '_wt');
        s += `<line x1="${X(a.ocr)}" y1="${Y(a.y_train)}" x2="${X(b.ocr)}" y2="${Y(b.y_train)}" style="stroke:${col.ink3};stroke-width:1.3" marker-end="url(#arr)"/>`;
        s += `<circle cx="${X(a.ocr)}" cy="${Y(a.y_train)}" r="6" style="fill:${col[f]}"/><circle cx="${X(b.ocr)}" cy="${Y(b.y_train)}" r="5" style="fill:${col.card};stroke:${col[f]};stroke-width:2"/>`;
        const right = X(a.ocr) < m.l + 120;
        s += `<text x="${X(a.ocr) + (right ? 10 : -10)}" y="${Y(a.y_train) + 4}" text-anchor="${right ? 'start' : 'end'}" style="fill:${css('--ink2')};font-weight:600">${n}</text>`;
      });
      const line = ['gm_indep_sym', 'gm_indep_sym_pw92', 'gm_indep_sym_pw92l2', 'gm_indep_sym_pw92l4'].map(get);
      s += `<path d="${path(line.map(p => p.ocr), line.map(p => p.y_train), X, Y)}" style="fill:none;stroke:${col.gm_indep_sym};stroke-width:2.6"/>`;
      line.forEach((p, i) => { s += `<circle cx="${X(p.ocr)}" cy="${Y(p.y_train)}" r="${i ? 5 : 7}" style="fill:${col.gm_indep_sym};stroke:${col.card};stroke-width:1.5"/>`; });
      ['gm_indep_sym_pw95l2', 'gm_indep_sym_pw95l4'].map(get).forEach(p => { s += `<circle cx="${X(p.ocr)}" cy="${Y(p.y_train)}" r="5.5" style="fill:${col.card};stroke:${col.gm_indep_sym};stroke-width:2"/>`; });
      const h0 = line[0];
      s += `<text x="${X(h0.ocr) + 10}" y="${Y(h0.y_train) - 8}" style="fill:${css('--harmony-ink')};font-weight:700">Harmony</text>`;
      const h2 = line[2];
      s += `<text x="${X(h2.ocr) + 9}" y="${Y(h2.y_train) - 8}" style="fill:${css('--harmony-ink')};font-weight:600">Harmony-λ</text>`;
      s += `<text x="${m.l - 40}" y="${m.t - 10}" style="fill:${css('--ink3')}">other training rewards, progress</text>`;
      return s + '</svg>';
    });
    legend($('#fr-legend'), [['equal weights', css('--ink2')], ['tuned weights (hollow)', css('--ink3')], ['Harmony → Harmony-λ, cap 1, 2, 4', css('--harmony')]]);
    $('#fr-block').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; bi = +b.dataset.i; $$('#fr-block button').forEach(x => x.classList.toggle('on', x === b)); redraws.forEach(f => f()); });
  }

  /* ---------------- results tables ---------------- */
  const cellv = c => typeof c === 'object' ? c.v : c;
  const td = c => { const v = cellv(c), m = typeof c === 'object' ? c.m : ''; return `<td class="${m}">${v === '--' ? '–' : esc(v).replace(/^-(?=\d)/, '−')}</td>`; };
  function resultsTables(P) {
    const B = P.main.blocks;
    const names = ['Weighted Sum', 'Weighted Sum (tuned w)', 'GDPO', 'CorrGRPO', 'CorrGRPO w/ norm.', 'Pareto', 'Harmony', 'Harmony-λ'];
    const row = (b, n) => b.rows.find(r => r[0] === n);
    let s = `<thead><tr><th>Method</th>${B.map(b => `<th>${b.task === 'Text rendering' ? 'Text' : 'General'}<br>${b.algo === 'DiffusionNFT' ? 'NFT' : 'FGF'}</th>`).join('')}</tr></thead><tbody>`;
    names.forEach(n => {
      s += `<tr class="${n.startsWith('Harmony') ? 'ours' : ''}"><td>${n}</td>` + B.map(b => {
        const r = row(b, n); if (!r) return '<td class="no">–</td>';
        const c = r[12], v = +cellv(c), m = typeof c === 'object' ? c.m : '';
        return `<td class="${m}">${cellv(c)}<span class="bar" style="width:${(v / 8 * 44).toFixed(0)}px"></span></td>`;
      }).join('') + '</tr>';
    });
    $('#rank-table').innerHTML = s + '</tbody>';
    let bi = 0;
    $('#main-tabs').innerHTML = B.map((b, i) => `<button type="button" class="${i ? '' : 'on'}" data-i="${i}">${BLOCK_SHORT(b.task === 'Text rendering' ? 'ocr' : 'g', b.algo === 'DiffusionNFT' ? 'nft' : 'f')}</button>`).join('');
    const draw = () => {
      const b = B[bi], ocr = b.task === 'Text rendering';
      const cols = P.main.cols.map((c, i) => [c, i + 1]).filter(([c]) => ocr || !c.startsWith('OCR'));
      const train = cols.filter(([, i]) => i <= 4), held = cols.filter(([, i]) => i >= 5 && i <= 9), rank = cols.filter(([, i]) => i >= 10);
      let t = `<thead><tr><th rowspan="2">Method</th><th class="grp" colspan="${train.length}">Training rewards ↑</th><th class="grp" colspan="${held.length}">Held-out rewards ↑</th><th class="grp" colspan="2">Last ↓</th><th class="grp" colspan="2">Last 5 ↓</th></tr><tr>`;
      t += train.concat(held).map(([c]) => `<th>${c}</th>`).join('') + '<th>mean</th><th>rank</th><th>mean</th><th>rank</th></tr></thead><tbody>';
      b.rows.forEach(r => { t += `<tr class="${r[0].startsWith('Harmony') ? 'ours' : r[0] === 'Base' ? 'base' : ''}"><td>${r[0] === 'Base' ? 'SD3.5-M (base)' : esc(r[0])}</td>${cols.map(([, i]) => td(r[i])).join('')}</tr>`; });
      $('#main-table').innerHTML = t + '</tbody>';
    };
    draw();
    $('#main-tabs').addEventListener('click', e => { const x = e.target.closest('button'); if (!x) return; bi = +x.dataset.i; $$('#main-tabs button').forEach(y => y.classList.toggle('on', y === x)); draw(); });
    // ablation
    const A = P.ablation;
    $('#abl-table').innerHTML = `<thead><tr><th>Variant</th><th>Order \\(S_i\\)</th><th>Values</th>${A.cols.map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>` +
      A.rows.map((r, i) => `<tr class="${i === 0 ? 'ours' : ''}"><td>${i === 0 ? 'Harmony' : i < 4 ? '<span class="muted">Harmony, one step changed</span>' : esc(r.name)}</td><td>${r.order === 'Pareto' ? 'Pareto front' : tex(r.order)}</td><td>${esc(r.values)}</td>${r.cells.map(td).join('')}</tr>`).join('') + '</tbody>';
    typeset($('#abl-table'));
    const RS = P.rescale;
    $('#rescale-table').innerHTML = '<thead><tr><th>Method</th><th>Trained on</th><th>OCR</th><th>PickScore</th><th>HPSv3</th><th>CLIPScore</th><th>OCR-VL</th><th>ImgRwd</th><th>Aesthetic</th><th>UniRwd</th><th>UniRwd-A</th></tr></thead><tbody>' +
      RS.map(r => `<tr class="${r[0] === 'Harmony' ? 'ours' : ''}"><td>${esc(r[0])}</td><td>${esc(r[1])}</td>${r.slice(2, 11).map(td).join('')}</tr>`).join('') + '</tbody>';
  }

  function setupWeakAware(P) {
    const WA = P.weakaware, bins = WA.bins, order = ['ws', 'gdpo', 'borda_sym', 'gm_indep_sym'];
    const xc = bins.slice(0, -1).map((b, i) => (b + bins[i + 1]) / 2);
    legend($('#wa-legend'), order.map(m => [NAME[m], COLORS()[m], !!DASH[m]]));
    chart($('#wa-chart'), (W, H) => {
      const col = COLORS(), m = { l: 46, r: 118, t: 12, b: 40 };
      const all = order.flatMap(k => WA.methods[k]);
      const y0 = Math.floor((Math.min(...all) - .05) * 10) / 10, y1 = Math.ceil((Math.max(...all) + .05) * 10) / 10;
      const X = lin(0, .55, m.l, W - m.r), Y = lin(y0, y1, H - m.b, m.t);
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Mean advantage by weakest percentile">`;
      s += axes(W, H, m, X, Y, [], ticks(y0, y1, 5), { yf: v => fx(v, 2) });
      bins.forEach(b => { s += `<text x="${X(b)}" y="${H - m.b + 16}" text-anchor="middle">${b}</text>`; });
      s += `<text class="lab" x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">lowest in-group percentile of the sample</text>`;
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(0)}" y2="${Y(0)}" style="stroke:${col.ink3};opacity:.6"/>`;
      const labs = [];
      order.forEach(k => {
        const ys = WA.methods[k];
        s += `<path d="${path(xc, ys, X, Y)}" style="fill:none;stroke:${col[k]};stroke-width:${k === 'gm_indep_sym' ? 3 : 2.2};${DASH[k] ? 'stroke-dasharray:' + DASH[k] : ''}"/>`;
        ys.forEach((v, i) => { s += `<circle cx="${X(xc[i])}" cy="${Y(v)}" r="3.8" style="fill:${col[k]}"/>`; });
        labs.push({ y: Y(ys.at(-1)), t: `${NAME[k]} ${(ys.at(-1) - ys[0]).toFixed(2)}`, c: k === 'gm_indep_sym' ? css('--harmony-ink') : css('--ink2') });
      });
      spread(labs, 15, m.t, H - m.b).forEach(l => { s += `<text x="${W - m.r + 8}" y="${l.y + 4}" style="fill:${l.c};font-weight:600">${l.t}</text>`; });
      s += `<text x="${W - m.r + 8}" y="${m.t + 2}" style="fill:${css('--ink3')}">range</text>`;
      return s + '</svg>';
    });
  }

  /* ---------------- gallery ---------------- */
  function setupGallery(GL) {
    // 0. wipe slideshow: show the prompt of the current image
    const wv = $('#wipe');
    if (wv && GL.wipe) {
      lazyVideo(wv);
      const W = GL.wipe, wp = $('#wipe-prompt');
      let wi = -1;
      const wt = () => {
        const i = Math.min(W.items.length - 1, Math.floor(wv.currentTime / W.seconds_per_prompt));
        if (i !== wi) { wi = i; const it = W.items[i]; wp.textContent = `${it.task === 'ocr' ? 'Text rendering' : 'General'}: ${it.prompt}`; }
      };
      wv.addEventListener('timeupdate', wt); wt();
    }
    // 1. paper samples: all methods in rows, or one method per tab
    const PM = GL.paper;
    let set = 'chosen', tab = 'all';
    const tabs = [['all', 'All methods']].concat(PM.methods.map(m => [m.key, m.name]));
    $('#pm-tabs').innerHTML = tabs.map(([k, n]) => `<button type="button" data-k="${k}" class="${k === 'all' ? 'on' : ''}">${esc(n)}</button>`).join('') +
      '<span style="flex:1"></span><div class="seg" id="pm-set" style="margin:4px 0"><button type="button" data-s="chosen" class="on">Chosen</button><button type="button" data-s="random">Random draws</button></div>';
    const img = (t, m, i, alt) => `<img src="${PM.path.replace('{task}', t).replace('{method}', m).replace('{idx}', String(i).padStart(4, '0'))}" alt="${esc(alt)}" loading="lazy" width="512" height="512">`;
    const selTag = s => s === 'random' ? '<span class="tag random">random</span>' : s === 'demo' ? '<span class="tag picked">chosen: text the baselines misspell</span>' : '<span class="tag picked">picked</span>';
    const drawPM = () => {
      const items = PM.sets[set];
      if (tab === 'all') {
        const cols = PM.methods;
        let s = `<div class="scroll"><div style="min-width:760px"><div class="mrow" style="--n:${cols.length}"><div class="hd pr"></div>${cols.map(c => `<div class="hd ${c.key === 'gm_indep_sym' || c.key === 'gm_indep_sym_pw92l2' ? 'ours' : ''}">${esc(c.name)}</div>`).join('')}</div>`;
        items.forEach(it => {
          s += `<div class="mrow" style="--n:${cols.length}"><div class="pr">${selTag(it.selection)}<br>${esc(it.prompt)}</div>` + cols.map(c => {
            const has = it.task === 'ocr' || c.key !== 'gm_indep_sym_pw92l2';
            return `<div class="cell ${c.key === 'gm_indep_sym' ? 'ours' : ''}">${has ? img(it.task, c.key, it.idx, `${c.name}: ${it.prompt}`) : '<div style="aspect-ratio:1;border-radius:6px;background:var(--bg2);display:grid;place-items:center;font-size:12px;color:var(--ink3);text-align:center;padding:6px">no target on general prompts</div>'}</div>`;
          }).join('') + '</div>';
        });
        $('#pm-body').innerHTML = s + '</div></div>';
      } else {
        const c = PM.methods.find(m => m.key === tab);
        $('#pm-body').innerHTML = '<div class="grid g5">' + items.filter(it => it.task === 'ocr' || tab !== 'gm_indep_sym_pw92l2').map(it =>
          `<div class="card"><div class="img">${img(it.task, tab, it.idx, `${c.name}: ${it.prompt}`)}</div><div class="meta"><div class="tags">${selTag(it.selection)}<span class="tag">${it.task === 'ocr' ? 'text rendering' : 'general'}</span></div><div class="p">${esc(it.prompt)}</div></div></div>`).join('') + '</div>';
      }
    };
    drawPM();
    $('#pm-tabs').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      if (b.dataset.s) { set = b.dataset.s; $$('#pm-set button').forEach(x => x.classList.toggle('on', x === b)); }
      else { tab = b.dataset.k; $$('#pm-tabs > button').forEach(x => x.classList.toggle('on', x === b)); }
      drawPM();
    });

    // compare slider
    const GP = GL.gen.path, gimg = (t, m, i) => GP.replace('{task}', t).replace('{model}', m).replace('{idx}', String(i).padStart(4, '0'));
    const MODELS = Object.fromEntries(GL.gen.models.map(m => [m.key, m]));
    const compare = (it, l, r) => `<div class="compare" style="--x:50%" data-l="${l}" data-r="${r}">
        <img src="${gimg(it.task, l, it.idx)}" alt="${esc(MODELS[l].name)}: ${esc(it.prompt)}" loading="lazy" width="512" height="512">
        <img class="top" src="${gimg(it.task, r, it.idx)}" alt="${esc(MODELS[r].name)}: ${esc(it.prompt)}" loading="lazy" width="512" height="512">
        <div class="handle"></div><span class="lb l">${esc(MODELS[l].short)}</span><span class="lb r">${esc(MODELS[r].short)}</span>
        <input class="kb" type="range" min="0" max="100" value="50" aria-label="Compare ${esc(MODELS[l].short)} and ${esc(MODELS[r].short)}"></div>`;
    const card = (it, l, r) => `<div class="card">${compare(it, l, r)}<div class="meta"><div class="tags"><span class="tag ${it.sel}">${it.sel}</span><span class="tag">${it.task === 'ocr' ? 'text rendering' : 'general'}</span></div><div class="p">${esc(it.prompt)}</div></div></div>`;
    const bindCompare = root => $$('.compare', root).forEach(c => {
      if (c._b) return; c._b = 1;
      const kb = c.querySelector('input');
      const set = x => { c.style.setProperty('--x', x + '%'); kb.value = x; };
      const mv = e => { const r = c.getBoundingClientRect(); set(clamp((e.clientX - r.left) / r.width * 100, 0, 100)); };
      c.addEventListener('pointerdown', e => { c.setPointerCapture(e.pointerId); mv(e); c._d = 1; });
      c.addEventListener('pointermove', e => { if (c._d || e.pointerType === 'mouse') mv(e); });
      c.addEventListener('pointerup', () => { c._d = 0; });
      c.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') set(50); });
      kb.addEventListener('input', () => set(+kb.value));
    });
    $('#sliders').innerHTML = GL.sliders.map(s => card(GL.gen.items.find(it => it.task === s.task && it.idx === s.idx), 'base_cfg45', 'harmony_nft')).join('');
    bindCompare($('#sliders'));

    // 2. more prompts
    let sel = 'picked', L = 'base_cfg45', Rm = 'harmony_nft', shown = 12;
    $('#g-sel').innerHTML = [['picked', 'Picked'], ['random', 'Random draws'], ['all', 'All']].map(([k, n]) => `<button type="button" data-s="${k}" class="${k === sel ? 'on' : ''}">${n}</button>`).join('');
    $('#g-left').innerHTML = GL.gen.models.filter(m => m.side === 'left').map(m => `<option value="${m.key}">${esc(m.name)}</option>`).join('');
    $('#g-right').innerHTML = GL.gen.models.filter(m => m.side === 'right').map(m => `<option value="${m.key}">${esc(m.name)}</option>`).join('');
    const list = () => GL.gen.items.filter(it => (sel === 'all' || it.sel === sel) && (MODELS[Rm].tasks.includes(it.task)));
    const drawG = () => {
      const items = list(), n = Math.min(shown, items.length);
      $('#g-grid').innerHTML = items.slice(0, n).map(it => card(it, L, Rm)).join('');
      bindCompare($('#g-grid'));
      const b = $('#g-more'); b.hidden = n >= items.length; b.textContent = `Show ${Math.min(12, items.length - n)} more (${items.length - n} left)`;
    };
    drawG();
    $('#g-sel').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; sel = b.dataset.s; shown = 12; $$('#g-sel button').forEach(x => x.classList.toggle('on', x === b)); drawG(); });
    $('#g-left').addEventListener('change', e => { L = e.target.value; drawG(); });
    $('#g-right').addEventListener('change', e => { Rm = e.target.value; shown = 12; drawG(); });
    $('#g-more').addEventListener('click', () => { shown += 12; drawG(); });

    // 3. sampling videos
    let vshown = 4;
    const V = GL.videos || [];
    const drawV = () => {
      const n = Math.min(vshown, V.length);
      const have = $$('#v-grid .card').length;
      $('#v-grid').insertAdjacentHTML('beforeend', V.slice(have, n).map(v => `<div class="card vcard" style="--n:${v.panels.length}">
          <video muted loop playsinline preload="none" poster="${v.poster}" aria-label="Sampling steps: ${esc(v.prompt)}"><source data-src="${v.src}" type="video/mp4"></video>
          <div class="vl">${v.panels.map(p => `<span class="${p.startsWith('Harmony') ? 'ours' : ''}">${esc(p)}</span>`).join('')}</div>
          <div class="meta"><div class="tags"><span class="tag ${v.sel}">${v.sel}</span><span class="tag">${v.task === 'ocr' ? 'text rendering' : 'general'}</span></div><div class="p">${esc(v.prompt)}</div></div></div>`).join(''));
      $$('#v-grid video').forEach(x => { if (!x._lz) { x._lz = 1; lazyVideo(x); } });
      const b = $('#v-more'); b.hidden = n >= V.length; b.textContent = `Show ${Math.min(4, V.length - n)} more`;
    };
    drawV();
    $('#v-more').addEventListener('click', () => { vshown += 4; drawV(); });
  }

  /* ---------------- language models ---------------- */
  function setupLLM(P, EX) {
    const L = P.llm;
    $('#llm-table').innerHTML = `<thead><tr><th rowspan="2">Method</th><th class="grp" colspan="2">Training</th><th class="grp" colspan="3">Held-out</th><th class="grp" colspan="2">GPT-4o win</th><th class="grp" colspan="2">Side effects</th></tr><tr>` +
      L.cols.map((c, i) => `<th>${c} ${L.arrows[i] === 'up' ? '↑' : L.arrows[i] === 'down' ? '↓' : ''}</th>`).join('') + '</tr></thead><tbody>' +
      L.rows.map(r => `<tr class="${r[0].startsWith('Harmony') ? 'ours' : r[0] === 'SFT' ? 'base' : ''}"><td>${esc(r[0])}</td>${r.slice(1).map(td).join('')}</tr>`).join('') + '</tbody>';
    chart($('#llm-chart'), (W, H) => {
      const col = COLORS(), m = { l: 46, r: 18, t: 14, b: 40 };
      const pts = L.rows.map(r => ({ n: r[0], x: +cellv(r[6]), y: +cellv(r[7]) }));
      const X = lin(30, 90, m.l, W - m.r), Y = lin(45, 95, H - m.b, m.t);
      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="GPT-4o win rates, helpfulness against harmlessness">`;
      s += axes(W, H, m, X, Y, [30, 40, 50, 60, 70, 80], [50, 60, 70, 80, 90], { xl: 'helpfulness win (%)', yl: '' });
      s += `<text x="${m.l + 4}" y="${m.t + 2}" style="fill:${css('--ink3')}">harmlessness win (%)</text>`;
      const C = { 'Weighted Sum': col.ws, GDPO: col.gdpo, 'MO-GRPO': col.pareto, CorrGRPO: col.corrgrpo, Harmony: col.gm_indep_sym, 'Harmony-λ': col.gm_indep_sym, SFT: col.base };
      const off = { SFT: [9, 4, 'start'], 'Weighted Sum': [-10, 4, 'end'], GDPO: [-10, 4, 'end'], 'MO-GRPO': [-10, 4, 'end'], CorrGRPO: [9, 4, 'start'], Harmony: [11, 4, 'start'], 'Harmony-λ': [11, 4, 'start'] };
      pts.forEach(p => {
        const ours = p.n.startsWith('Harmony');
        s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="${ours ? 7 : 5.5}" style="fill:${p.n === 'Harmony-λ' ? col.card : C[p.n]};stroke:${C[p.n]};stroke-width:${p.n === 'Harmony-λ' ? 2.5 : 0}"/>`;
        const o = off[p.n] || [8, 4, 'start'];
        s += `<text x="${X(p.x) + o[0]}" y="${Y(p.y) + o[1]}" text-anchor="${o[2]}" style="fill:${ours ? css('--harmony-ink') : css('--ink2')};font-weight:${ours ? 700 : 500}">${esc(p.n)}</text>`;
      });
      return s + '</svg>';
    });
    if (!EX || !EX.items.length) { $('#llm-ex-note').textContent = 'Example responses will appear here.'; return; }
    $('#llm-ex-note').textContent = EX.note;
    $('#llm-q').innerHTML = EX.items.map((it, i) => `<button type="button" data-i="${i}" class="${i ? '' : 'on'}" title="${esc(it.prompt)}">${esc(it.short)}</button>`).join('');
    let timer = 0;
    const show = (i, animate = true) => {
      const it = EX.items[i];
      $('#llm-prompt').textContent = it.prompt;
      const who = EX.models;
      $('#llm-ans').innerHTML = who.map(w => `<div class="ans ${w.key !== 'sft' ? 'ours' : ''}"><div class="who"><span>${esc(w.name)}</span><span class="muted">${it.responses[w.key].n_tokens} tokens</span></div><div class="txt"></div></div>`).join('');
      const boxes = $$('#llm-ans .txt'), texts = who.map(w => it.responses[w.key].text);
      cancelAnimationFrame(timer);
      if (reduced || !animate) { boxes.forEach((b, k) => { b.textContent = texts[k]; }); return; }
      const t0 = performance.now(), cps = 260;
      const stepT = now => {
        const nch = Math.floor((now - t0) / 1000 * cps);
        let done = true;
        boxes.forEach((b, k) => {
          const s = texts[k];
          if (nch < s.length) { done = false; b.textContent = s.slice(0, nch); b.insertAdjacentHTML('beforeend', '<span class="cur"></span>'); }
          else if (b.dataset.full !== '1') { b.textContent = s; b.dataset.full = '1'; }
        });
        if (!done) timer = requestAnimationFrame(stepT);
      };
      timer = requestAnimationFrame(stepT);
    };
    let started = false;
    show(0, false);                                   // full text at load; it types out once when scrolled into view
    onVisible($('#llm-ans'), vis => { if (vis && !started) { started = true; show(0, true); } }, { threshold: .15 });
    $('#llm-q').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; $$('#llm-q button').forEach(x => x.classList.toggle('on', x === b)); started = true; show(+b.dataset.i); });
  }

  /* ---------------- boot ---------------- */
  setupConfig(); setupTheme(); setupNav();
  const opt = u => getJSON(u).catch(e => { console.warn(e.message); return null; });
  Promise.all([getJSON('static/data/paper.json'), getJSON('static/data/demo_group.json'), opt('static/data/unit_checks.json'),
    opt('static/data/gallery.json'), opt('static/data/llm_examples.json'), opt('static/data/teaser.json')]).then(([P, G0, CHK, GL, EX, TS]) => {
    const run = (n, f) => { try { f(); } catch (e) { console.error(n, e); } };
    run('icons', () => drawIcons(P));
    run('props', propsTable);
    run('teaser', () => setupTeaser(TS));
    run('dynamics', () => setupDynamics(P));
    run('explainer', () => setupExplainer(G0));
    run('demo', () => setupDemo(G0, CHK));
    run('lambda', () => setupLambda(P));
    run('frontier', () => setupFrontier(P));
    run('results', () => resultsTables(P));
    run('weakaware', () => setupWeakAware(P));
    if (GL) run('gallery', () => setupGallery(GL));
    run('llm', () => setupLLM(P, EX));
    const tsAll = () => typeset(document.body);
    if (window.renderMathInElement) tsAll(); else window.addEventListener('load', tsAll);
  }).catch(e => console.error(e));
}
