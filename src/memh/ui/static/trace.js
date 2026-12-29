// A trace: one question answered by one arm, or one source being read, as a path that grows downwards.
//   traceHtml(trace, color)   a trace that does not change; call drawPaths() once it is on the page
//   new TraceView(box)        the window that is updated in place

// ---------- steps ----------
const argText = args => typeof args === 'string' ? args : Object.entries(args ?? {}).map(([k, v]) => `${k}: ${JSON.stringify(v)}`).join(', ');
const node = (kind, inner = '') => `<i class="trace-node" data-n="${kind}">${inner}</i>`;
const secsText = secs => `${secs.toFixed(1)} s`;
// The seconds of a span: those of the model and, for a call, those of the memory.
const spanSecs = s => (s.secs ?? 0) + (s.tool_ms ?? 0) / 1e3;
const tokensOf = s => (s.tokens_in ?? 0) + (s.tokens_out ?? 0);
const sumOf = numbers => numbers.reduce((a, b) => a + b, 0);
// Every step with the second at which it begins, and whether the memory was called before it.
const timed = steps => { let end = 0, called = false; return steps.map(s => { const from = end; end += spanSecs(s); called ||= s.kind === 'tool'; return { s, from, called }; }); };

const headHtml = name => `<span class="trace-span muted"><span>${name}</span><span></span><span class="num">Time</span><span class="num">Tokens</span></span>`;
// The first line of a span: name (HTML), bar on the time axis of the whole trace, seconds, tokens.
function spanHtml(name, { s, from }) {
  const judge = s.kind === 'judge', call = s.kind === 'tool', secs = s.secs ?? 0, tokens = tokensOf(s);
  const took = `${judge ? s.by_rule ? 'The rule' : 'The judge' : 'The model'} took ${secsText(secs)}${call ? `, the memory ${many(Math.round(s.tool_ms ?? 0))} ms` : ''}`;
  const split = `${many(s.tokens_in ?? 0)} tokens read, ${many(s.tokens_out ?? 0)} written${judge ? '. The judge does not count into the tokens per question.' : ''}`;
  return `<span class="trace-span"><span>${name}</span><span class="trace-track" style="--low:${from.toFixed(2)};--high:${(from + secs).toFixed(2)}" data-tip="${took}"><i></i>${call ? '<i class="trace-call"></i>' : ''}</span><span class="num">${secsText(spanSecs(s))}</span><span class="num muted" data-tip="${split}">${tokens ? brief(tokens) : '–'}</span></span>`;
}
const LABEL_KIND = { correct: 'good', abstained_ok: 'good', incorrect: 'bad', hallucinated_premise: 'bad' };
const STEP = {
  ask: ({ s }) => `${headHtml('Question')}<strong>${esc(s.text)}</strong>`,
  source: ({ s }) => `${headHtml('New source')}<span><span class="mono">${esc(s.id)}</span>, ${esc(s.platform)}: ${esc(s.text)}</span>`,
  tool: p => `${spanHtml(`<strong class="mono">${esc(p.s.name)}</strong>`, p)}<span class="mono">${esc(argText(p.s.args))}</span>${p.s.error ? `<span>${badge('Failed', 'warn')}</span>` : ''}<div class="mono step-result" data-fold tabindex="0" role="button" aria-expanded="false">${esc(p.s.result ?? '')}</div>`,
  say: p => `${spanHtml('Reply', p)}<span>${esc(p.s.text)}</span>`,
  answer: p => `${spanHtml(p.s.declined ? 'Declined' : 'Answer', p)}<strong>${esc(p.s.text)}</strong>${p.called ? '' : '<span class="muted">The memory was not called.</span>'}${p.s.cites.length ? `<span class="muted">Cites ${esc(p.s.cites.join(', '))}</span>` : ''}`,
  judge: p => `${spanHtml(p.s.by_rule ? 'Rule' : 'Judge', p)}<span>${badge(LABEL[p.s.label] ?? LABEL.error, LABEL_KIND[p.s.label] ?? 'warn')} ${esc(p.s.why || WHY[p.s.label] || '')}</span><span class="muted">Right answer: ${esc([p.s.gold ?? []].flat().join(', ') || 'Cannot be answered from the material')}</span>`,
};
const stepHtml = p => `<div class="step">${node(esc(p.s.kind), p.s.kind === 'judge' ? `<i class="cell" data-s="${esc(p.s.label ?? 'error')}"></i>` : '')}${STEP[p.s.kind](p)}</div>`;

// ---------- the leading end ----------
// What happens now, in a few words, and the text as it is written.
function edgeOf(trace) {
  const { doing, tool, text, since } = trace.live, calls = doing === 'write' && tool;
  const read = trace.steps.at(-1)?.kind === 'tool' ? 'Reading what came back' : trace.kind === 'source' ? 'Reading the new material' : 'Reading the question';
  const say = { read, think: 'Thinking', write: calls ? `Calling ${tool}` : trace.kind === 'source' ? 'Writing' : 'Writing the answer', call: `Waiting for ${trace.arm}`, judge: 'Judging the answer' }[doing];
  return { say, text: text ?? '', rail: doing === 'call' ? 1 : 0, writes: doing === 'write' || doing === 'think', mono: Boolean(calls) || doing === 'call', secs: Math.max(0, (Date.now() - Date.parse(since)) / 1e3) || 0 };
}
const edgeHtml = (e, from) => `<div class="step trace-edge"><i class="trace-node" data-n="edge" data-rail="${e.rail}"></i><span class="trace-span"><span class="lead">Now</span><span class="trace-track" style="--low:${from};--high:${from + e.secs}"><i></i></span><span class="num" data-secs>${secsText(e.secs)}</span><span class="num muted">–</span></span><div class="trace-edge-card"><strong data-say>${esc(e.say)}</strong><span class="${e.mono ? 'mono' : ''}" data-text><span>${esc(e.text)}</span><i class="trace-caret pulse" ${e.writes ? '' : 'hidden'}></i></span></div></div>`;
function moveEdge(path, e, from) { // the same element all the time, so that its animation runs on
  const el = $('.trace-edge', path);
  if (!e) return el?.remove();
  if (!el) return path.insertAdjacentHTML('beforeend', edgeHtml(e, from));
  $('.trace-node', el).dataset.rail = e.rail; $('[data-say]', el).textContent = e.say; $('[data-secs]', el).textContent = secsText(e.secs);
  const track = $('.trace-track', el); track.style.setProperty('--low', from); track.style.setProperty('--high', from + e.secs);
  const text = $('[data-text]', el); text.className = e.mono ? 'mono' : ''; text.firstElementChild.textContent = e.text; text.lastElementChild.hidden = !e.writes;
}

// ---------- the line: down the agent's rail, across to the memory for every call, and back ----------
const pathHtml = (steps = '') => `<div class="trace-path"><svg class="trace-rails" aria-hidden="true"></svg>${steps}</div>`;
function drawRails(path) {
  if (!path.offsetHeight) return;
  const spots = $$('.trace-node', path).map(n => ({ x: n.offsetLeft + n.offsetWidth / 2, y: n.offsetParent.offsetTop + n.offsetTop + n.offsetHeight / 2, live: n.dataset.n === 'edge' }));
  if (!spots.length) return;
  const A = spots[0].x, M = A + parseFloat(getComputedStyle(path).getPropertyValue('--space-5')), end = path.offsetHeight;
  const go = (a, b) => a.x === b.x ? `L${b.x} ${b.y}` : `C${a.x} ${(a.y + b.y) / 2} ${b.x} ${(a.y + b.y) / 2} ${b.x} ${b.y}`;
  let out = [A, M].map(x => `<line class="trace-rail ${x === M ? 'trace-rail-memory' : ''}" x1="${x}" x2="${x}" y1="${spots[0].y}" y2="${end}"/>`).join('');
  spots.slice(1).forEach((b, i) => {
    const a = spots[i], back = a.x === M && b.x === M ? { x: A, y: (a.y + b.y) / 2 } : null;
    out += `<path class="trace-line ${b.live ? 'trace-line-live' : a.x === M || b.x === M ? 'trace-line-memory' : ''}" d="M${a.x} ${a.y}${back ? go(a, back) + go(back, b) : go(a, b)}"/>${back ? `<circle class="trace-turn" r="3" cx="${back.x}" cy="${back.y}"/>` : ''}`;
  });
  const svg = $('.trace-rails', path); if (svg.drawn !== out) svg.innerHTML = svg.drawn = out;
}
// Draws the line of every path below `root`, now and whenever a path changes its size.
const sized = new ResizeObserver(entries => entries.forEach(e => drawRails(e.target)));
const drawPaths = (root = document) => $$('.trace-path', root).forEach(path => sized.observe(path));

const unfold = el => el.setAttribute('aria-expanded', el.toggleAttribute('data-open'));
document.addEventListener('click', e => { const el = e.target.closest('[data-fold]'); if (el) unfold(el); });
document.addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('[data-fold]')) { e.preventDefault(); unfold(e.target); } });

// ---------- a whole trace ----------
const traceKey = (arm, color, count = '') => `<div class="spread"><div class="legend"><span><span class="dot" style="--tone:var(--color-ink)"></span>Agent</span><span><span class="dot" style="--tone:${color}"></span>${esc(arm)}</span></div><span class="small muted num">${esc(count)}</span></div>`;
function traceHtml(trace, color) {
  const edge = trace.live ? edgeOf(trace) : null, total = sumOf(trace.steps.map(spanSecs));
  return `<div data-trail style="--tone:${color};--top:${total + (edge?.secs ?? 0) || 1}">${pathHtml(timed(trace.steps).map(stepHtml).join('') + (edge ? edgeHtml(edge, total) : ''))}</div>`;
}
// The end of the time axis while a trace grows, so that the bars do not shrink all the time.
const axis = secs => [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600, 1200, 3600].find(n => n >= secs) ?? secs;
// The whole trace in two bars, one part for each span: where the time went, and where the tokens went.
function sumHtml(steps, edge) {
  const spans = steps.filter(spanSecs), time = [...spans.map(s => [spanSecs(s), s.kind]), ...(edge ? [[edge.secs, 'edge']] : [])], agent = steps.filter(s => ['tool', 'say', 'answer'].includes(s.kind)), tokens = agent.map(s => [tokensOf(s), s.kind]);
  const sum = parts => sumOf(parts.map(p => p[0])), bar = (parts, top) => `<span class="trace-parts">${parts.map(([v, kind]) => `<i data-k="${esc(kind)}" style="--share:${top ? v / top * 100 : 0}"></i>`).join('')}</span>`;
  // A turn with several calls is one step for each; only the first has the time and the tokens of the model.
  const turns = agent.filter(s => s.secs || tokensOf(s)).length, calls = agent.filter(s => s.kind === 'tool').length;
  return `<span>Time</span>${bar(time, axis(sum(time)))}<strong class="num">${secsText(sum(time))}</strong><span>Tokens</span>${bar(tokens, sum(tokens) ? roundUp(sum(tokens)) : 0)}<strong class="num">${brief(sum(tokens))}</strong><span class="muted num trace-total">${turns} ${turns === 1 ? 'turn' : 'turns'}, ${calls} ${calls === 1 ? 'call' : 'calls'} to the memory</span>`;
}

// The window that shows what the agent does. `box` is an empty `panel trace`.
//   show(trace, color)   the trace of the run as it goes on, or null between two questions
//   hold(trace, color)   a trace that the user picked: shown from its beginning, until follow()
//   follow()             back to the run
// The window stands still while a picked trace is shown, and once the user scrolls up. `onstill(still)` tells the screen, which can then offer
// to follow again; `mode` is the place for that at the right end of the head.
class TraceView {
  constructor(box) {
    box.innerHTML = '<div class="panel-head spread"><div class="row"><h2 class="title">Trace</h2><span class="small muted" data-where></span></div><span data-mode></span></div><div class="trace-key"></div><div class="trace-body" tabindex="0" role="group" aria-label="Steps"></div><div class="panel-foot small trace-sum"></div>';
    this.where = $('[data-where]', box); this.mode = $('[data-mode]', box); this.key = $('.trace-key', box); this.body = $('.trace-body', box); this.sum = $('.trace-sum', box);
    this.still = false; this.onstill = () => {};
    this.run = null; this.between = false; // the last [trace, color] of show(), and whether a null came after it
    this.trace = null; this.id = null; this.steps = []; // what is drawn: the trace, whose it is, and {html, el} for each step
    this.clear();
    let before = 0;
    this.body.addEventListener('scroll', () => {
      const { scrollTop, scrollHeight, clientHeight } = this.body, up = scrollTop < before, atEnd = scrollTop + clientHeight >= scrollHeight - 2;
      before = scrollTop; if (up && !atEnd && !this.still) this.stand(true);
    });
  }
  show(trace, color) { if (trace) this.run = [trace, color]; this.between = !trace; if (!this.still) this.catchUp(); }
  hold(trace, color) { const id = this.id; this.stand(true); this.draw(trace, color); if (id !== this.id) this.body.scrollTop = 0; }
  follow() { this.stand(false); this.catchUp(); }

  catchUp() { // between two questions the last one stays, without its leading end
    if (!this.run) return this.clear();
    const [trace, color] = this.run; this.draw(this.between ? { ...trace, live: null } : trace, color);
  }
  clear() {
    clearInterval(this.timer); this.trace = null; this.id = null; this.steps = [];
    this.where.textContent = ''; this.key.hidden = this.sum.hidden = true; this.body.innerHTML = '<p class="small muted">The next question appears here.</p>';
  }
  stand(still) { clearInterval(this.timer); if (this.still !== still) { this.still = still; this.onstill(still); } }
  draw(trace, color) {
    clearInterval(this.timer);
    const reads = trace.kind === 'source', id = JSON.stringify([trace.kind, trace.instance, trace.arm, trace.probe, trace.repeat, trace.source]);
    if (id !== this.id) { this.id = id; this.steps = []; this.body.innerHTML = pathHtml(); drawPaths(this.body); }
    this.trace = trace; this.body.style.setProperty('--tone', color);
    this.key.hidden = this.sum.hidden = false;
    this.where.textContent = `${trace.benchmark} · ${reads ? 'reading' : trace.type}`;
    this.key.innerHTML = traceKey(trace.arm, color, `${reads ? 'Source' : 'Question'} ${many(trace.position)}${trace.of ? ` of ${many(trace.of)}` : ''}`);
    const path = $('.trace-path', this.body);
    timed(trace.steps).forEach((p, i) => {
      const html = stepHtml(p), old = this.steps[i]; if (old?.html === html) return;
      const holder = document.createElement('template'); holder.innerHTML = html; const el = holder.content.firstElementChild;
      if (old) old.el.replaceWith(el); else { if (!this.still) el.dataset.new = ''; path.insertBefore(el, $('.trace-edge', path)); }
      this.steps[i] = { html, el };
    });
    this.steps.splice(trace.steps.length).forEach(step => step.el.remove()); // a second try begins again
    this.move();
    if (trace.live) this.timer = setInterval(() => this.move(), 100);
  }
  move() { // only the leading end and the sums, which grow by the clock
    const { trace, body } = this, path = $('.trace-path', body), edge = trace.live ? edgeOf(trace) : null, total = sumOf(trace.steps.map(spanSecs));
    moveEdge(path, edge, total); body.style.setProperty('--top', axis(total + (edge?.secs ?? 0)));
    this.sum.innerHTML = sumHtml(trace.steps, edge); drawRails(path);
    if (!this.still) body.scrollTop = body.scrollHeight;
  }
}
