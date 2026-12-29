// The report of a run in five tabs, and its comparison with another run.
// The stored report.html uses this script too, with `data-stored` on the body: then it leaves out all that needs a server.

const REPORT_TABS = [['overview', 'Overview'], ['types', 'Question types'], ['disagree', 'Disagreements'], ['about', 'Judge and run'], ['tables', 'All tables']];
const TRUST = ['accuracy', 'false_statement_rate', 'contradiction_surfacing', 'abstention_f1', 'citation_precision', 'citation_recall'];
// The last four are only in a verdict, if the settings of the run name them; metrics.js does not explain them.
const SHARES = [...TRUST, 'from_memory', 'lenient_accuracy', 'abstention_precision', 'abstention_recall', 'attribution_accuracy'];
const OUTCOME = {
  WIN: ['good', 'More trustworthy, and cheaper or faster'], LOSS: ['bad', 'Less trustworthy than a plain folder'],
  INCONCLUSIVE: ['warn', 'Not enough difference, or not enough data'], WITHHELD: ['warn', 'The judge cannot be trusted enough for a verdict'],
};
const RUN_STATE = { finished: ['Finished', 'good'], stopped: ['Stopped', 'warn'], failed: ['Failed', 'bad'] };
const JUDGE_STATE = { passed: ['Passed', 'good'], failed: ['Failed', 'bad'], by_rule: ['Scored by rule'] };
const RIGHT = ['correct', 'abstained_ok']; // an answer that is partly right counts as wrong

// ---------- numbers and words ----------
const titled = text => text.charAt(0).toUpperCase() + text.slice(1);
const sizeName = size => size == null ? 'Unknown size' : size === 'mixed' ? 'Mixed sizes' : titled(size);
const figure = (m, v) => v == null ? '–' : SHARES.includes(m) ? `${(v * 100).toFixed(1)}%` : m === 'tokens' || v >= 100 ? fmt(v) : v.toFixed(1);
const figureShort = (m, v) => m === 'accuracy' ? pct(v) : figure(m, v);
// A difference with its sign, which is left out if it rounds to zero. That of two shares is in points.
const change = (m, v, unit = SHARES.includes(m) ? ' pts' : '') => {
  if (v == null) return '–';
  const text = figure(m, Math.abs(v)).replace('%', '');
  return `${/[1-9]/.test(text) ? v > 0 ? '+' : '−' : ''}${text}${unit}`;
};

// `title` and `text` are HTML, as is `body`.
const reportPanel = (title, text, body, extra = '') => `<section class="panel board-panel ${extra}"><div class="panel-head spread"><h2 class="title">${title}</h2><span class="small muted">${text}</span></div><div class="board-scroll">${body}</div></section>`;

// ---------- overview ----------
const verdictRow = row => `<tr><td>${row.metric in METRICS ? metric(row.metric) : `<span class="mono">${esc(row.metric)}</span>`}</td><td class="num"><strong>${figure(row.metric, row.value)}</strong></td><td data-tip="${esc(row.base_arm)}">${figure(row.metric, row.base)}</td><td>${change(row.metric, row.difference)}</td><td class="muted">${row.low == null ? '–' : `${change(row.metric, row.low, '')} to ${change(row.metric, row.high, '')}`}</td><td>${row.better ? badge('Better', 'good') : row.worse ? badge('Worse', 'bad') : badge('Unclear')}</td></tr>`;
// The name of a metric inside a sentence: "false statements", "abstention F1".
const metricWords = id => { const name = METRICS[id]?.name; return name ? name.charAt(0).toLowerCase() + name.slice(1) : id; };
const verdictText = ({ reasons, rows }) => {
  const list = (words, found) => found.length ? [`${words}: ${found.map(row => metricWords(row.metric)).join(', ')}`] : [];
  return [
    ...list('Clearly better', rows.filter(row => row.better)), ...list('Clearly worse', rows.filter(row => row.worse)),
    ...list('Not measured', rows.filter(row => row.value == null)), ...reasons.map(titled),
  ].map(sentence => `${sentence.replace(/\.$/, '')}.`).join(' ');
};
const verdictCard = verdict => {
  const { arm, outcome, level, rows } = verdict, [kind, said] = OUTCOME[outcome], text = verdictText(verdict);
  return `<section class="panel verdict"><div class="panel-body stack stack-tight"><div class="spread"><span class="row"><span class="stat-hero verdict-${kind}">${esc(outcome)}</span><span>${said}</span></span><span class="small muted">${esc(arm)} against the better folder</span></div>${text ? `<p class="small muted">${esc(text)}</p>` : ''}</div>
    ${tight(['', esc(arm), 'Folder', 'Difference', `${Number((level * 100).toFixed(4))}% interval`, ''], rows.map(verdictRow))}</section>`;
};
const noVerdict = ({ run, external }) => {
  const [title, text] = run.judging == null ? ['Nothing was judged', 'The answers of this run have no labels, so it shows only tokens and turns.']
    : !external.length ? ['No verdict', 'This run compares only the two folders. Add a memory of your own to get one.']
    : ['No verdict', 'This run has none. It is worked out at the end of a run.'];
  return `<section class="panel panel-body"><span class="lead">${title}</span><p class="small muted">${text}</p></section>`;
};
const verdictHtml = state => {
  const cards = state.verdicts.map(verdictCard);
  return cards.length > 1 ? `<div class="board-scroll stack">${cards.join('')}</div>` : cards[0] ?? noVerdict(state);
};

// What the small numbers beside the others are. The compared run can lack a memory, which then keeps its interval.
function numbersNote({ run, arms, numbers, compare }) {
  if (!compare) return run.judging == null ? '' : 'Small: 95% interval';
  const alone = arms.some(arm => TRUST.some(m => numbers[m]?.[arm]?.low != null && compare.numbers[m]?.[arm]?.value == null));
  return `Small: difference to ${esc(compare.name)}${alone ? ', or 95% interval' : ''}`;
}
// Every number of the run: one row for each metric, one column for each memory.
function numbersHtml({ run, arms, numbers, compare }) {
  const row = (m, cell) => `<tr><td>${metric(m)}</td>${arms.map(arm => `<td class="num">${cell(numbers[m]?.[arm], arm)}</td>`).join('')}</tr>`;
  const line = m => row(m, (one, arm) => {
    const before = compare?.numbers[m]?.[arm]?.value, beside = (tip, text) => ` <span class="small muted" data-tip="${esc(tip)}">${text}</span>`;
    const extra = one?.value == null ? '' : before != null ? beside(`Difference to ${compare.name}`, change(m, one.value - before))
      : one.low == null ? '' : beside('95% interval', `${(one.low * 100).toFixed(0)}–${(one.high * 100).toFixed(0)}`);
    return `<strong>${figure(m, one?.value)}</strong>${extra}`;
  });
  const read = (m, show) => row(m, one => one?.value == null ? 'none' : show(one.value));
  return tight(['', ...arms.map(arm => armName(arms, arm))], [
    ...(run.judging == null ? [] : TRUST), 'tokens', 'turns'].map(line).concat(
    `<tr class="table-group"><td colspan="${arms.length + 1}">Reading, never part of the verdict</td></tr>`,
    read('reading_tokens', fmt), read('reading_time', dur), row('from_memory', one => figure('from_memory', one?.value))));
}

// One row for each benchmark, all memories on one scale.
function matrixHtml({ run, arms, benchmarks, matrix }) {
  const metrics = run.judging == null ? ['tokens', 'turns'] : ['accuracy', 'tokens', 'turns'];
  const tops = Object.fromEntries(metrics.map(m => [m, m === 'accuracy' ? 1 : roundUp(Math.max(...matrix.filter(e => e.metric === m).map(e => Math.max(e.value, e.high))) || 1)]));
  const one = ({ metric: m, arm, value, low, high }) => {
    const spread = low == null ? '' : `, ${m === 'accuracy' ? '95% interval' : 'middle half'} ${figureShort(m, low)} to ${figureShort(m, high)}`;
    return interval({ value, low, high }, tops[m], tone(arms, arm), figureShort(m, value), `${arm}: ${figureShort(m, value)}${spread}`);
  };
  return tight(['', ...metrics.map(m => metric(m, true))], benchmarks.map(b => `<tr><td><div class="lead">${esc(b.name)}</div><div class="small muted num">${many(b.questions)} ${esc(b.unit)}</div></td>${metrics.map(m => `<td>${intervalSet(matrix.filter(e => e.benchmark === b.id && e.metric === m).map(one))}</td>`).join('')}</tr>`));
}

// ---------- the other tabs ----------
const typesHtml = ({ arms, benchmarks, types }) => `<div class="board-scroll"><div class="spread panel-body">${armLegend(arms)}<span class="small muted">Accuracy ${info('accuracy')} by question type. Grey numbers rest on fewer than 30 questions (n) and can be chance.</span></div><div class="board-columns">${types.map(({ benchmark, rows }) => `<section class="panel"><div class="panel-head row"><h2 class="title">${esc(benchmarks.find(b => b.id === benchmark).name)}</h2></div>${tight(['', ...arms.map(arm => `<span class="dot" style="--tone:${tone(arms, arm)}" data-tip="${esc(arm)}"></span>`), 'n'], rows.map(({ name, n, values }) => `<tr><td>${esc(name)}</td>${arms.map(arm => `<td>${few(n, pct(values[arm]))}</td>`).join('')}<td class="muted">${many(n)}</td></tr>`))}</section>`).join('')}</div></div>`;

function aboutHtml({ run, benchmarks, judge }) {
  const facts = { 'Run ID': run.id, Agent: run.agent, Judge: run.judge, Size: sizeName(run.size), Seed: run.seed, 'Answers per question': run.repeats, Harness: run.version, 'Technical errors': run.errors };
  const name = id => esc(benchmarks.find(b => b.id === id).name), reasons = judge.filter(one => one.reason);
  // A path has no spaces, so it gets places where its line can break.
  const stored = `<div class="spread"><dt class="muted">Stored</dt><dd class="mono">${esc(run.at).replace(/[/\\]/g, '$&<wbr>')}</dd></div>`;
  const checks = judge.map(({ benchmark, status, false_accept, false_reject }) => `<tr><td>${name(benchmark)}</td><td>${pct(false_accept)}</td><td>${pct(false_reject)}</td><td>${badge(...JUDGE_STATE[status] ?? ['Not tested'])}</td></tr>`);
  return `<div class="board-list board-grow">${reportPanel('This run', '', `<div class="panel-body stack"><dl class="stack stack-tight">${Object.entries(facts).map(([k, v]) => `<div class="spread"><dt class="muted">${k}</dt><dd class="mono">${esc(v)}</dd></div>`).join('')}${stored}</dl>${run.notes.map(note => `<p class="notice">${esc(note)}</p>`).join('')}</div>`)}
    ${reportPanel('Can the judge be trusted?', 'Tested before the run with answers whose label is known', `${judge.length ? table(['', metric('false_accept'), metric('false_reject'), ''], checks) : '<p class="panel-body muted">Nothing was judged in this run.</p>'}${reasons.length ? `<div class="panel-body stack stack-tight">${reasons.map(one => `<p class="notice notice-warn"><span>${name(one.benchmark)}: ${esc(one.reason)}</span></p>`).join('')}</div>` : ''}`)}</div>`;
}

const tableHtml = ({ section, caption, rows: [head, ...rows] }) => `<section class="panel"><div class="panel-head spread"><h2 class="title">${esc(caption)}</h2><span class="small muted">${esc(titled(section))}</span></div>${tight(head.map(esc), rows.map(row => `<tr>${row.map(cell => `<td>${esc(cell)}</td>`).join('')}</tr>`))}</section>`;
const tablesHtml = ({ tables }) => `<div class="board-scroll stack"><p class="small muted">${tables ? 'Every table of the report, one below the other. The CSV files hold the same tables.' : 'The tables are not here. The stored report has them.'}</p>${(tables ?? []).map(tableHtml).join('')}</div>`;

// ---------- the screen ----------
SCREENS.report = (state, main) => {
  const { run, arms, benchmarks, compare, disagreements } = state, { items } = disagreements;
  const stored = document.body.dataset.stored !== undefined, judged = run.judging != null;
  const benchName = id => benchmarks.find(b => b.id === id).name;
  const fromAddress = () => REPORT_TABS.find(([id]) => `#${id}` === location.hash)?.[0] ?? 'overview';
  let tab = fromAddress(), filter = { bench: '', arm: '' }, picked = 0; // the place of the picked question in `items`
  let runs = null, problem = ''; // the runs of GET /api/runs, and what went wrong with a request

  // ---------- strip and notices ----------
  const actions = `<div class="strip-cell strip-line"><select class="select small" id="against" aria-label="Compare with another run"></select><a class="button" href="/files/${encodeURIComponent(run.id)}/report.html" target="_blank" rel="noopener">File</a><a class="button" href="/files/${encodeURIComponent(run.id)}/tables.zip">CSV</a></div>`;
  const took = [run.started && clock(run.started), run.took_s != null && `ran ${dur(run.took_s)}`].filter(Boolean).join(', ');
  main.innerHTML = `<div class="board"><div class="board-side">
      <section class="panel strip"><div class="strip-cell strip-line"><h1 class="title">${esc(run.name)}</h1>${run.state in RUN_STATE ? badge(...RUN_STATE[run.state]) : ''}</div>
        <div class="strip-cell"><span class="small num">${esc(sizeName(run.size))}, ${benchmarks.length} ${benchmarks.length === 1 ? 'benchmark' : 'benchmarks'}</span><span class="small muted num">${esc(took)}</span></div>
        <div class="strip-cell strip-line strip-wide"><span class="segmented" role="radiogroup" aria-label="Part of the report" id="tabs"></span></div>
        ${stored ? '' : actions}</section>
      <div class="board-side" id="notices" role="status"></div></div>
    <div class="board-side" id="part"></div></div>`;
  const part = $('#part'), notices = $('#notices');

  function drawNotices() {
    const mine = runs?.find(r => r.id === run.id), busy = runs?.some(r => ['running', 'stopping'].includes(r.state)), out = [];
    if (run.state === 'stopped' || run.state === 'failed') {
      const at = run.share == null ? '' : ` at ${Math.floor(run.share * 100)}%`;
      const resume = stored || !mine?.can_resume ? '' : `<span class="row">${busy ? '<span>Another run is in progress.</span>' : ''}<button type="button" class="button" id="resume" ${busy ? 'disabled' : ''}>Resume run</button></span>`;
      out.push(`<div class="notice notice-warn"><span>${RUN_STATE[run.state][0]}${at}. The report covers what was finished; nothing is lost.</span>${resume}</div>`);
    }
    if (compare?.differences.length) out.push(`<p class="notice notice-warn"><span>These runs are not alike, so a difference can have other reasons than the memory. ${esc(compare.differences.join('; '))}.</span></p>`);
    if (problem) out.push(`<p class="notice notice-warn"><span>${esc(problem)}</span></p>`);
    notices.innerHTML = out.join(''); notices.hidden = !out.length;
    if ($('#resume')) $('#resume').onclick = resumeRun;
  }
  async function resumeRun() {
    $('#resume').disabled = true; problem = '';
    try { await api(`/api/runs/${encodeURIComponent(run.id)}/resume`, {}); location.href = '/live'; } catch (error) { problem = error.message; drawNotices(); $('#resume').focus(); }
  }

  function drawChoices() {
    const choices = (runs ?? []).filter(r => r.id !== run.id && ['finished', 'stopped'].includes(r.state) && !r.problem);
    if (compare && !choices.some(r => r.id === compare.run)) choices.unshift({ id: compare.run, name: compare.name });
    $('#against').innerHTML = `<option value="">Compare with…</option>${choices.map(r => `<option value="${esc(r.id)}" ${r.id === compare?.run ? 'selected' : ''}>${esc(r.name)}</option>`).join('')}`;
  }
  function compareWith(e) {
    const other = e.target.value;
    e.target.value = compare?.run ?? ''; // so that it is right when the user comes back to this page
    location.href = `${location.pathname}${other ? `?compare=${encodeURIComponent(other)}` : ''}${location.hash}`;
  }

  // ---------- disagreements ----------
  const item = (g, tall) => feedItem({ key: items.indexOf(g), cells: g.answers.map(a => [a.label, tone(arms, a.arm)]), question: g.question, benchmark: benchName(g.benchmark) }, { tall, current: tall && items.indexOf(g) === picked });
  const listed = () => items.filter(g => (!filter.bench || g.benchmark === filter.bench) && (!filter.arm || g.answers.some(a => a.arm === filter.arm && !RIGHT.includes(a.label))));
  const NONE = '<p class="panel-body muted">Nothing matches this filter.</p>', ALIKE = '<p class="panel-body muted">There is no question that one memory gets right and another one wrong.</p>';
  const all = disagreements.count > items.length ? ` of the first ${many(items.length)} of ${many(disagreements.count)}` : '';

  const overview = () => `<div class="board-report board-grow"><div class="board-side">${verdictHtml(state)}${reportPanel('All numbers', numbersNote(state), numbersHtml(state), 'board-grow')}</div>
    <div class="board-side">${reportPanel('By benchmark', `<span data-tip="Dot: the value. Line: ${judged ? 'the 95% interval of accuracy, or ' : ''}the middle half of the questions for tokens and turns.">${armLegend(arms)}</span>`, matrixHtml(state))}${judged ? `<section class="panel board-keep"><div class="panel-head spread"><h2 class="title">Where the memories disagree</h2><button type="button" class="link small" data-tab="disagree">All ${many(disagreements.count)}</button></div><div class="feed">${items.slice(0, 5).map(g => item(g)).join('') || ALIKE}</div></section>` : ''}</div></div>`;
  const disagree = () => `<div class="board-list board-grow"><section class="panel board-panel"><div class="panel-head row row-tight"><select class="select small" id="f-bench" aria-label="Benchmark"><option value="">All benchmarks</option>${benchmarks.map(b => `<option value="${esc(b.id)}" ${filter.bench === b.id ? 'selected' : ''}>${esc(b.name)}</option>`).join('')}</select><select class="select small" id="f-arm" aria-label="Failed by"><option value="">Failed by any</option>${arms.map(a => `<option value="${esc(a)}" ${filter.arm === a ? 'selected' : ''}>Failed by ${esc(a)}</option>`).join('')}</select><span class="small muted num" id="listed"></span></div><div class="feed board-scroll" id="list"></div></section><section class="panel board-panel" id="question"></section></div>`;

  function drawList() {
    const found = listed();
    if (!found.includes(items[picked])) picked = Math.max(0, items.indexOf(found[0]));
    $('#listed').textContent = `${many(found.length)}${all}`;
    $('#list').innerHTML = found.map(g => item(g, true)).join('') || (items.length ? NONE : ALIKE);
    drawQuestion(found.length ? items[picked] : null);
  }
  function drawQuestion(g) {
    const box = $('#question'); box.hidden = !g; if (!g) return;
    box.innerHTML = `<div class="panel-head spread"><h2 class="title clip" data-tip="${esc(g.question)}">${esc(g.question)}</h2><span class="small muted">${esc(benchName(g.benchmark))}, ${esc(g.type)}</span></div><div class="board-scroll"><div class="panel-body stack"><p>Right answer: <strong>${esc(g.gold.join(', ') || 'cannot be answered from the material')}</strong></p><div class="grid grid-wide">${g.answers.map(a => `<div class="stack stack-tight">${armName(arms, a.arm)}<div data-answer="${esc(a.arm)}"></div></div>`).join('')}</div></div></div>`;
    g.answers.forEach(a => drawAnswer(g, a));
  }
  const failed = new Map(); // the text of the error for each `key` whose trace could not be fetched
  function drawAnswer(g, { arm, key }) {
    const box = $$('[data-answer]', main).find(el => el.dataset.answer === arm); if (!box || items[picked] !== g) return;
    const trace = g.traces[arm], known = arm in g.traces;
    const text = failed.get(key) ?? (known ? 'The run has no trace of this answer.' : stored ? 'This file does not hold the trace. memh ui shows it.' : 'Loading the trace…');
    box.innerHTML = trace ? traceHtml(trace, tone(arms, arm)) : `<p class="small muted">${esc(text)}</p>`;
    if (trace) drawPaths(box);
    else if (!known && !stored && !failed.has(key)) fetchTrace(g, { arm, key });
  }
  const asked = new Set();
  async function fetchTrace(g, { arm, key }) {
    if (asked.has(key)) return;
    asked.add(key);
    // The key is instance|arm|probe|repeat.
    const middle = key.indexOf(`|${arm}|`), last = key.lastIndexOf('|');
    const query = new URLSearchParams({ run: run.id, instance: key.slice(0, middle), arm, probe: key.slice(middle + arm.length + 2, last), repeat: key.slice(last + 1) });
    try { g.traces[arm] = await api(`/api/trace?${query}`); } catch (error) { failed.set(key, error.message); }
    drawAnswer(g, { arm, key });
    asked.delete(key); failed.delete(key); // picked again, it is asked for again if it did not come
  }
  function pick(place) {
    picked = place;
    $$('#list [data-feed]').forEach(el => { if (+el.dataset.feed === place) el.setAttribute('aria-current', 'true'); else el.removeAttribute('aria-current'); });
    drawQuestion(items[place]); $('#question').scrollIntoView({ block: 'nearest' });
  }

  // ---------- tabs ----------
  const PARTS = { overview, disagree, types: () => typesHtml(state), about: () => aboutHtml(state), tables: () => tablesHtml(state) };
  const drawTabs = () => radio($('#tabs'), REPORT_TABS, () => tab, go);
  const panels = stored ? $('#panels') : null; // the stored file has them as HTML, in place of the tables
  panels?.remove(); // until its tab is shown
  const drawPart = () => { hide(); fill(part, tab); };
  function fill(box, id) {
    const bare = !judged && ['types', 'disagree'].includes(id);
    if (panels && id === 'tables') return box.replaceChildren(panels);
    box.innerHTML = bare ? empty('Nothing was judged', 'The answers of this run have no labels, so nobody knows which of them are right.') : PARTS[id]();
    if (id !== 'disagree' || bare) return;
    $('#f-bench').onchange = e => { filter.bench = e.target.value; drawList(); };
    $('#f-arm').onchange = e => { filter.arm = e.target.value; drawList(); };
    drawList();
  }
  function go(next) { tab = next; history.replaceState(null, '', `#${tab}`); drawPart(); }
  part.addEventListener('click', e => {
    const link = e.target.closest('[data-tab]'), line = e.target.closest('[data-feed]');
    if (link) { picked = 0; go(link.dataset.tab); drawTabs(); $(`#tabs [data-v="${tab}"]`).focus({ preventScroll: true }); }
    else if (line && tab === 'disagree') pick(+line.dataset.feed);
    else if (line) { filter = { bench: '', arm: '' }; picked = +line.dataset.feed; go('disagree'); drawTabs(); $(`#list [data-feed="${picked}"]`).focus({ preventScroll: true }); $('#question').scrollIntoView({ block: 'nearest' }); }
  });
  addEventListener('hashchange', () => { tab = fromAddress(); drawTabs(); drawPart(); });

  // The stored file is printed with all parts, one below the other. The styles for that go by `data-print`.
  const sheets = [];
  function unfoldParts() {
    foldParts(); document.documentElement.dataset.print = '';
    for (const [id, name] of REPORT_TABS) {
      if (id === tab) { part.dataset.part = name; continue; }
      const box = document.createElement('div'); box.className = 'board-side'; box.dataset.part = name; sheets.push(box);
      if (part.dataset.part) part.parentElement.append(box); else part.before(box);
      fill(box, id);
    }
    $$('.trace-path', main).forEach(drawRails);
  }
  function foldParts() { delete document.documentElement.dataset.print; delete part.dataset.part; sheets.splice(0).forEach(box => box.remove()); }

  drawTabs(); drawPart(); drawNotices();
  if (stored) { addEventListener('beforeprint', unfoldParts); addEventListener('afterprint', foldParts); return; }
  $('#against').onchange = compareWith; drawChoices();
  api('/api/runs').then(found => { runs = found; }, error => { problem = error.message; }).then(() => { drawChoices(); drawNotices(); });
};
