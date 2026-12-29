// New run: choose sizes, memories and settings, see what the run costs, get missing data, and start it.
// The server computes the plan of every draft; this script only keeps the draft and draws the answer.

// Makes the content of `old` like that of `fresh`, and keeps each element that is still right. So an answer
// that comes in while somebody clicks, types or has a list open does not take the element away.
function renewContent(old, fresh) {
  const before = [...old.childNodes], after = [...fresh.childNodes];
  after.forEach((to, i) => {
    const from = before[i];
    if (!from) old.append(to);
    else if (from.nodeName !== to.nodeName || from.id !== to.id) from.replaceWith(to);
    else if (to.nodeType !== Node.ELEMENT_NODE) { if (from.data !== to.data) from.data = to.data; }
    else {
      for (const { name } of [...from.attributes]) if (!to.hasAttribute(name)) from.removeAttribute(name);
      for (const { name, value } of to.attributes) if (from.getAttribute(name) !== value) from.setAttribute(name, value);
      renewContent(from, to);
      if (to.nodeName === 'INPUT') from.checked = to.checked;
      if (to.nodeName === 'SELECT') from.value = to.value;
    }
  });
  before.slice(after.length).forEach(node => node.remove());
}
const fillWith = (el, html) => { const box = document.createElement('template'); box.innerHTML = html; renewContent(el, box.content); };

SCREENS.new = (state, main) => {
  const KEPT = 'new-run', PARTS = [['Reading', 'read', 'The agent reads the material and saves notes'], ['Answering', 'answer', 'The agent answers from its memory'], ['Judging', 'judge', 'The judge labels the answers']];
  const arms = state.arms.map(a => a.id);
  let { benchmarks, plan } = state;
  const open = () => benchmarks.filter(b => b.data !== 'not_generated').map(b => b.id); // what can be chosen

  // ---------- the draft ----------
  // Unlike the draft for the server, this one also remembers the sizes of the benchmarks that are not chosen.
  const first = { on: Object.keys(state.draft.sizes), sizes: Object.fromEntries(benchmarks.map(b => [b.id, state.draft.sizes[b.id] ?? 'small'])), arms: state.draft.arms, repeats: state.draft.repeats, judging: state.draft.judging, yaml: false };
  const texts = list => Array.isArray(list) && list.every(x => typeof x === 'string');
  // `known` and `knownArms` are what could be chosen when the draft was kept.
  const isDraft = d => [d?.on, d?.arms, d?.known, d?.knownArms].every(texts) && Object.values(d.sizes ?? {}).every(size => state.sizes.some(s => s.id === size)) && [1, 2, 3].includes(d.repeats) && ['during', 'after'].includes(d.judging) && typeof d.yaml === 'boolean';
  const kept = (() => { try { const d = JSON.parse(sessionStorage.getItem(KEPT)); return isDraft(d) ? d : null; } catch { return null; /* storage is switched off, or holds something else */ } })();
  const draft = { ...first };
  if (kept) { // the configuration may be another one by now: what is new in it is as in the first draft
    const merged = (ids, known, before, now) => ids.filter(id => (known.includes(id) ? before : now).includes(id));
    Object.assign(draft, { repeats: kept.repeats, judging: kept.judging, yaml: kept.yaml, on: merged(open(), kept.known, kept.on, first.on), arms: merged(arms, kept.knownArms, kept.arms, first.arms) });
    draft.sizes = Object.fromEntries(benchmarks.map(({ id }) => [id, kept.known.includes(id) ? kept.sizes?.[id] ?? first.sizes[id] : first.sizes[id]]));
  }
  const chosen = () => benchmarks.filter(b => draft.on.includes(b.id));
  const sent = () => ({ name: state.draft.name, sizes: Object.fromEntries(chosen().map(b => [b.id, draft.sizes[b.id]])), arms: arms.filter(id => draft.arms.includes(id)), repeats: draft.repeats, judging: draft.judging });
  const flip = (list, id, on) => on ? [...list, id] : list.filter(x => x !== id);

  // ---------- the plan ----------
  let asked = 0, settled = 0, pending = Promise.resolve(); // settled < asked: an answer is under way
  let stale = false, problem = '', starting = false; // stale: the numbers are of an older draft
  function ask() {
    const turn = ++asked;
    pending = api('/api/plan', sent()).then(answer => { if (turn === asked) { plan = answer; stale = false; problem = ''; } }, error => { if (turn === asked) problem = error.message; }).then(() => { if (turn === asked) { settled = turn; draw(); } });
  }
  const replan = () => { stale = true; problem = ''; draw(); ask(); };
  // What keeps a run from starting can end without a change here: another run, or a server that was off.
  const askAgain = () => { if (!document.hidden && !starting && settled === asked && (stale || (state.models && !plan.start.ok))) ask(); };
  const keep = () => { try { sessionStorage.setItem(KEPT, JSON.stringify({ ...draft, known: open(), knownArms: arms })); } catch { /* storage is switched off */ } };
  const change = () => { keep(); replan(); };
  async function start() {
    starting = true; problem = ''; draw();
    for (let turn = -1; turn !== asked;) { turn = asked; await pending; } // the last change counts here too
    if (plan.start.ok && !stale) {
      try { await api('/api/runs', sent()); location.href = '/live'; return; } catch (error) { problem = error.message; }
    }
    starting = false; draw(); $('#start').focus();
  }

  // ---------- downloads ----------
  let downloads = {}, watching = false, again = false; // {benchmark: {state, error}}, with `refused` if it never began
  let ended = false, lost = ''; // ended: there is new data that the page does not show yet; lost: why nothing is known of the downloads
  const posting = new Set(); // the benchmarks whose download the server is just being asked for
  const going = d => d?.state === 'waiting' || d?.state === 'running', some = () => Object.values(downloads).some(going);
  // Which data is there stands only in the state of the page.
  async function renewData() {
    try {
      const page = new DOMParser().parseFromString(await (await fetch('/new')).text(), 'text/html');
      benchmarks = JSON.parse($('#state', page).textContent).benchmarks;
    } catch { throw new Error('The data was downloaded, but the page does not know it yet. It tries again.'); }
  }
  async function look() {
    const before = { ...downloads }, answer = await api('/api/data');
    // The answer knows nothing of a click that came after the question, nor of a request that was refused.
    for (const id in downloads) if (posting.has(id) || downloads[id] !== before[id] || (downloads[id].refused && !going(answer[id]))) answer[id] = downloads[id];
    downloads = answer;
    if (Object.keys(answer).some(id => going(before[id]) && answer[id].state === 'done')) ended = true;
    if (ended) { await renewData(); ended = false; replan(); }
  }
  async function watch() {
    again = true; // also if an answer is under way that does not know the newest download
    if (watching) return;
    watching = true;
    while (again || ended || some()) {
      again = false;
      try { await look(); lost = ''; } catch (error) { lost = ended || some() ? error.message : ''; }
      draw();
      if (ended || some()) await new Promise(ok => setTimeout(ok, lost ? 5000 : 1000));
    }
    watching = false;
  }
  async function download(id) {
    $(`#s-${id}`).focus({ preventScroll: true }); // the button is switched off now, and gone at the end
    posting.add(id); downloads[id] = { state: 'waiting', error: null }; draw();
    let result = { state: 'waiting', error: null };
    try { await api(`/api/data/${encodeURIComponent(id)}?size=${encodeURIComponent(draft.sizes[id])}`, {}); } catch (error) { result = { state: 'failed', error: error.message, refused: true }; }
    posting.delete(id); downloads[id] = result;
    watch(); // also after a refusal, because the data may be on its way already
  }

  // ---------- drawing ----------
  const old = () => stale ? 'muted' : '';
  function getHtml(b, { data, download_mb: mb }) {
    if (data !== 'missing') return '';
    const d = downloads[b.id], tip = d?.state === 'failed' ? `data-tip="${esc(d.error)}" aria-description="${esc(d.error)}"` : '';
    return `<button type="button" class="button small" id="d-${esc(b.id)}" data-get="${esc(b.id)}" ${tip} ${going(d) ? 'disabled' : ''}>${going(d) ? 'Downloading' : `Download${mb == null ? '' : ` ${many(mb)} MB`}`}</button>`;
  }
  function benchmarkHtml(b) {
    if (b.data === 'not_generated') return `<div class="pick" data-off><input class="check" type="checkbox" disabled aria-label="${esc(b.name)}"><span class="lead">${esc(b.name)}</span><span class="small coverage-cell clip" data-tip="Not generated yet. Run memh gen once, then it can be chosen here.">Not generated yet</span><span></span><span></span><span class="pick-time">–</span></div>`;
    const id = esc(b.id), on = draft.on.includes(b.id), size = draft.sizes[b.id], cut = b.sizes[size];
    // The plan has the time of a benchmark that is not chosen only for the smallest size.
    const time = on || size === 'small' ? plan.seconds[b.id]?.total : 0, strokes = '<i></i>'.repeat(Math.min(Math.ceil(cut.questions / b.types.length), 6));
    return `<label class="pick" ${on ? '' : 'data-off'}><input class="check" type="checkbox" data-bench="${id}" id="b-${id}" aria-label="${esc(b.name)}" ${on ? 'checked' : ''}>
      <div><div class="lead">${esc(b.name)}</div><div class="small muted clip" data-tip="${esc(b.tests)}">${esc(b.tests)}</div></div>
      <div class="coverage coverage-cell" aria-hidden="true">${cut.questions ? b.types.map(type => `<span class="coverage-type" data-tip="${esc(type)}">${strokes}</span>`).join('') : ''}</div>
      <div class="small muted coverage-cell"><div>${esc(cut.how)}</div>${getHtml(b, cut)}</div>
      <select class="select small" data-size="${id}" id="s-${id}" aria-label="Size of ${esc(b.name)}">${state.sizes.map(s => `<option value="${esc(s.id)}" ${s.id === size ? 'selected' : ''}>${esc(s.name)}</option>`).join('')}</select>
      <span class="pick-time num ${old()}">${time ? dur(time) : '–'}</span></label>`;
  }
  const armHtml = a => `<label class="pick pick-arm" ${draft.arms.includes(a.id) ? '' : 'data-off'} data-tip="${esc(a.text)}"><input class="check" type="checkbox" data-arm="${esc(a.id)}" ${draft.arms.includes(a.id) ? 'checked' : ''}><span class="dot" style="--tone:${tone(arms, a.id)}"></span><span class="lead clip">${esc(a.id)}</span>${a.external ? badge('Connected', 'good') : badge('Built in')}</label>`;
  function yamlHtml() {
    if (!state.models) return '<p class="small muted">There is no run.yaml. Start memh ui with one, and the settings of this run are shown here.</p>';
    return plan.yaml ? `<pre class="code ${old()}" tabindex="0">${esc(plan.yaml)}</pre>` : '<p class="small muted">Nothing to run yet. Choose a benchmark and a memory.</p>';
  }
  function estimateHtml() {
    const { sum, questions, download_mb: mb } = plan, { total } = sum, count = draft.arms.length;
    const get = mb == null ? ', data to download' : mb ? `, ${many(mb)} MB to download` : '';
    return `<div class="stat"><span class="stat-hero num ${old()}">${total ? dur(total) : '–'}</span><span class="small muted num">${total ? `Started now, done ${clock(Date.now() + total * 1e3)}` : 'Choose a benchmark and a memory'}</span></div>
      <div class="stack stack-tight">${PARTS.map(([name, k, tip]) => `<div class="small" data-tip="${tip}"><div class="spread"><span>${name}</span><span class="num muted">${total ? dur(sum[k]) : '–'}</span></div><div class="bar bar-thin"><span class="bar-fill" style="--share:${total ? sum[k] / total * 100 : 0}"></span></div></div>`).join('')}</div>
      <div class="small muted num">${many(questions)} questions on ${count} ${count === 1 ? 'memory' : 'memories'}${get}</div>
      ${plan.notices.map(text => `<p class="notice">${esc(text)}</p>`).join('')}`;
  }
  function draw() {
    const on = chosen(), used = new Set((on.length ? on : benchmarks.filter(b => b.data !== 'not_generated')).map(b => draft.sizes[b.id]));
    fillWith($('#sizes'), state.sizes.map(s => `<button type="button" class="size-option" role="radio" data-all="${esc(s.id)}" aria-checked="${used.size === 1 && used.has(s.id)}"><span class="spread"><strong>${esc(s.name)}</strong><span class="small">${esc(s.time)}</span></span><span class="small muted">${esc(s.text)}</span></button>`).join(''));
    fillWith($('#benchmarks'), benchmarks.map(benchmarkHtml).join(''));
    fillWith($('#memories'), state.arms.map(armHtml).join(''));
    fillWith($('#estimate'), draft.yaml ? yamlHtml() : estimateHtml());
    $('#toggle-all').textContent = on.length === open().length ? 'Clear all' : 'Choose all';
    $('#yaml').textContent = `${draft.yaml ? 'Hide' : 'Show'} run.yaml`;
    const { ok, reason } = plan.start, warning = problem || lost;
    fillWith($('#why'), `${warning ? `<p class="notice notice-warn" role="alert">${esc(warning)}</p>` : ''}${ok ? '' : `<p class="small muted">${esc(reason)}</p>`}`);
    $('#why').hidden = ok && !warning;
    $('#start').disabled = starting || !ok || (problem !== '' && stale);
    $('#start').textContent = starting ? 'Starting' : 'Start run';
  }

  // ---------- the page ----------
  main.innerHTML = `<div class="board"><div class="size" role="radiogroup" aria-label="Size of all benchmarks" id="sizes"></div>
    <div class="board-new">
      <section class="panel board-panel"><div class="panel-head spread"><h1 class="title">Benchmarks</h1><span class="row"><span class="small muted">One group of strokes is one question type. Every size covers every type.</span><button type="button" class="button button-quiet" id="toggle-all"></button></span></div><div class="board-scroll" id="benchmarks"></div></section>
      <div class="board-side">
        <section class="panel"><div class="panel-head row"><h2 class="title">Memories</h2></div><div id="memories"></div>
          <div class="panel-foot spread"><span>Answers per question</span><span class="segmented" role="radiogroup" aria-label="Answers per question" id="repeats"></span></div>
          <div class="panel-foot spread"><span data-tip="During: accuracy grows while you watch, but agent and judge must both be reachable all the time. After: all answers are judged at the end. The labels are the same.">Judge the answers</span><span class="segmented" role="radiogroup" aria-label="When the answers are judged" id="judging"></span></div></section>
        <section class="panel board-panel board-grow"><div class="panel-head spread"><h2 class="title">Estimated time</h2><button type="button" class="link small" id="yaml"></button></div><div class="board-scroll panel-body stack" id="estimate"></div>
          <div class="panel-foot stack stack-tight"><div class="stack stack-tight" id="why"></div><button type="button" class="button button-primary button-wide" id="start"></button></div></section>
      </div></div></div>`;
  radio($('#repeats'), [1, 2, 3].map(n => [n, n]), () => draft.repeats, v => { draft.repeats = Number(v); change(); });
  radio($('#judging'), [['during', 'During the run'], ['after', 'After it']], () => draft.judging, v => { draft.judging = v; change(); });
  $('#benchmarks').onchange = ({ target: { dataset, checked, value } }) => {
    if (dataset.bench) draft.on = flip(draft.on, dataset.bench, checked); else draft.sizes[dataset.size] = value;
    change();
  };
  $('#benchmarks').onclick = e => { const button = e.target.closest('[data-get]'); if (button) download(button.dataset.get); };
  $('#memories').onchange = ({ target }) => { draft.arms = flip(draft.arms, target.dataset.arm, target.checked); change(); };
  $('#sizes').onclick = e => { const size = e.target.closest('[data-all]')?.dataset.all; if (size) { for (const b of benchmarks) draft.sizes[b.id] = size; change(); } };
  $('#toggle-all').onclick = () => { draft.on = chosen().length === open().length ? [] : open(); change(); };
  $('#yaml').onclick = () => { draft.yaml = !draft.yaml; keep(); draw(); };
  $('#start').onclick = start;
  // The browser can show the page as it was left, with a plan from before the run.
  addEventListener('pageshow', e => { if (e.persisted) location.reload(); });
  setInterval(askAgain, 10000);
  document.addEventListener('visibilitychange', askAgain);

  if (kept) replan(); else draw();
  if (benchmarks.some(b => Object.values(b.sizes).some(s => s.data === 'missing'))) watch(); // a download may be going on
};
