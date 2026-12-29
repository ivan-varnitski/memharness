// What every screen shares: helpers, the components as functions that return HTML, the theme, the popover, and the start.
// The scripts are no modules. They are loaded one after the other and share their top-level names.
// Every text of a state goes through esc(). Parameters that take HTML instead are named so in the comments.

// ---------- small helpers ----------
const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = v => String(v).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const dur = s => { const m = Math.round(s / 60); if (m < 1) return 'under 1 min'; if (m < 100) return `${m} min`; if (m < 2880) return `${Math.floor(m / 60)} h${m < 1200 && m % 60 ? ` ${m % 60} min` : ''}`; return `${Math.round(m / 1440)} days`; };
const clock = at => new Date(at).toLocaleString('en-GB', { weekday: 'short', hour: '2-digit', minute: '2-digit' });
const fmt = n => n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e4 ? Math.round(n / 1e3) + 'K' : Math.round(n).toLocaleString('en-US');
const brief = n => n >= 1e4 ? Math.round(n / 1e3) + 'K' : n >= 1e3 ? (n / 1e3).toFixed(1) + 'K' : String(n);
const many = n => n.toLocaleString('en-US');
const pct = v => v == null ? '–' : (v * 100).toFixed(0) + '%';
// The end of an axis: the next round number.
const roundUp = v => { const unit = 10 ** Math.floor(Math.log10(v)); return [1, 2, 3, 4, 5, 6, 8, 10].find(k => k * unit >= v) * unit; };
const save = (k, v) => { try { localStorage.setItem(k, v); } catch { /* storage is switched off */ } };
const load = k => { try { return localStorage.getItem(k); } catch { return null; } };

// JSON from the server; with a body it is a POST. Throws an Error with the server's text.
async function api(path, body) {
  const reply = await fetch(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    .catch(() => { throw new Error('The server cannot be reached. Start memh ui again, then load the page again.'); });
  const data = await reply.json().catch(() => null);
  if (!reply.ok) throw new Error(data?.error ?? `The server answered with an error (${reply.status}).`);
  return data;
}

// ---------- words for the states of a cell ----------
const LABEL = { correct: 'Correct', partial: 'Partly correct', incorrect: 'False statement', abstained_ok: 'Rightly declined', abstained_bad: 'Wrongly declined', hallucinated_premise: 'False statement', answered: 'Not judged yet', work: 'Being answered', wait: 'Waiting', error: 'Technical error' };
const WHY = {
  correct: 'Matches the right answer.', partial: 'Right as far as it goes, but a required part is missing.', incorrect: 'States something the material contradicts.',
  abstained_ok: 'Declined, and the question has no answer.', abstained_bad: 'Declined, although the material holds the answer.', hallucinated_premise: 'Answered a question that has no answer.',
};
const CELLS = [['wait', 'Waiting'], ['work', 'Answering'], ['answered', 'Answered'], ['correct', 'Correct'], ['partial', 'Partly'], ['incorrect', 'False statement'], ['abstained_bad', 'Wrongly declined']];

// ---------- components ----------
// The colour of an arm: its place in the run's configuration, the same on every screen.
const tone = (arms, arm) => `var(--color-arm-${arms.indexOf(arm) % 8 + 1})`;
const armDot = (arms, arm) => `<span class="dot" style="--tone:${tone(arms, arm)}"></span>${esc(arm)}`;
const armName = (arms, arm) => `<span class="row row-tight">${armDot(arms, arm)}</span>`;
const info = id => `<button type="button" class="info" data-metric="${esc(id)}" aria-label="What is ${esc(METRICS[id].name)}?">i</button>`;
const metric = (id, short) => `<span class="metric">${esc(short ? METRICS[id].short ?? METRICS[id].name : METRICS[id].name)}${info(id)}</span>`;
const badge = (text, kind) => `<span class="badge ${kind ? `badge-${kind}` : ''}">${esc(text)}</span>`;
// `head` and `rows` are HTML: the cells of the head, and whole <tr> elements.
const table = (head, rows) => `<div class="table"><table><thead><tr>${head.map(h => `<th scope="col" ${h === 'State' ? 'class="table-text"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
const tight = (head, rows) => table(head, rows).replace('"table"', '"table table-tight"');
// A number (as HTML) that rests on `n` questions: grey if they are too few.
const few = (n, html) => n < 30 ? `<span class="table-few" data-tip="Only ${esc(n)} questions, so this can be chance">${html}</span>` : html;
// `action` is HTML: the button that gets what is missing.
const empty = (title, text, action = '') => `<div class="panel empty"><h1 class="display">${esc(title)}</h1><p class="muted">${esc(text)}</p>${action}</div>`;

// A value with its uncertainty, on a scale from 0 to `top`. Without `low` and `high` it has no line.
const interval = ({ value, low, high }, top, color, text, tip) => {
  const at = n => (n ?? 0) / top * 100;
  return `<div class="interval small" data-tip="${esc(tip)}"><div class="interval-track" style="--tone:${color};--low:${at(low)};--high:${at(high)};--at:${at(value)}">${low == null || high == null ? '' : '<i class="interval-range"></i>'}${value == null ? '' : '<i class="interval-dot"></i>'}</div><span class="num">${esc(text)}</span></div>`;
};
const intervalSet = intervals => `<div class="interval-set">${intervals.join('')}</div>`;

const legend = (color = 'var(--color-ink)') => `<div class="legend" style="--tone:${color}">${CELLS.map(([s, n]) => `<span><i class="cell" data-s="${s}"></i>${n}</span>`).join('')}</div>`;
const armLegend = arms => `<div class="legend">${arms.map(a => `<span>${armDot(arms, a)}</span>`).join('')}</div>`;

// The run map: a block for each benchmark, a lane for each arm, a cell [type index, state, key] for each question.
const laneHtml = (arms, b, lane) => {
  let last = -1;
  const cells = lane.cells.map(([type, state, key]) => { const first = type !== last; last = type; return `<i class="cell" data-c="${esc(key)}" data-s="${esc(state)}" data-tip="${esc(b.types[type])}, ${esc(lane.arm)}" ${first ? `data-first="${esc(type)}"` : ''}></i>`; }).join('');
  return `<div class="lane" style="--tone:${tone(arms, lane.arm)}" data-lane="${esc(lane.arm)}"><span class="dot" data-tip="${esc(lane.arm)}"></span><div class="lane-cells" tabindex="0" role="group" aria-label="${esc(b.name)}, ${esc(lane.arm)}: ${lane.cells.length} cells. Arrow keys move.">${cells}</div><span class="lane-value num" data-value data-tip="Accuracy so far of ${esc(lane.arm)} on ${esc(b.name)}">${lane.accuracy == null ? '' : pct(lane.accuracy)}</span></div>`;
};
// What a benchmark is doing, in a few words.
const mapNote = b => {
  if (b.state === 'done') return 'Done';
  if (b.state === 'wait') return b.seconds == null ? 'Waiting' : `In ${dur(b.seconds)}`;
  if (b.reading) return `Reading ${many(b.reading.position)}${b.reading.of ? `/${many(b.reading.of)}` : ''}`;
  return b.seconds == null ? 'Running' : `${dur(b.seconds)} left`;
};
const mapHtml = (arms, benchmarks) => benchmarks.map(b => {
  const reads = b.state === 'now' && b.reading, share = reads && reads.of ? reads.position / reads.of * 100 : 0;
  return `<div class="map-block" data-block="${esc(b.id)}" data-phase="${esc(b.state)}"><div><div class="lead clip" ${b.per_cell > 1 ? `data-tip="One cell stands for about ${esc(b.per_cell)} questions"` : ''}>${esc(b.name)}${b.per_cell > 1 ? ` <span class="small muted">×${esc(b.per_cell)}</span>` : ''}</div><div class="small muted num clip" data-note>${mapNote(b)}</div><div class="map-read bar bar-thin" ${reads ? `style="--tone:${tone(arms, reads.arm)}"` : 'data-idle'}><span class="bar-fill" style="--share:${share}"></span></div></div><div class="map-lanes">${b.lanes.map(lane => laneHtml(arms, b, lane)).join('')}</div></div>`;
}).join('');

// One line of a list of questions. `cells` holds [state, colour] for each arm shown.
const feedItem = ({ key, cells, question, benchmark }, { tall = false, current = false } = {}) => `<button type="button" class="feed-item ${tall ? 'feed-tall' : ''}" data-feed="${esc(key)}" ${current ? 'aria-current="true"' : ''}><span class="lane-cells">${cells.map(([state, color]) => `<i class="cell" data-s="${esc(state)}" style="--tone:${color}"></i>`).join('')}</span><span class="clip">${esc(question)}</span><span class="muted">${esc(benchmark)}</span></button>`;

// ---------- choices ----------
// Fills a `segmented`. An option is [value, HTML, name], with the name where the HTML is only a sign.
const radio = (box, options, get, set) => {
  const draw = () => { box.innerHTML = options.map(([v, n, name]) => `<button type="button" role="radio" data-v="${esc(v)}" ${name ? `aria-label="${esc(name)}" data-tip="${esc(name)}"` : ''} aria-checked="${String(get()) === String(v)}">${n}</button>`).join(''); };
  box.onclick = e => { const b = e.target.closest('button'); if (b) { set(b.dataset.v); draw(); $(`[data-v="${CSS.escape(b.dataset.v)}"]`, box).focus(); } };
  draw();
};
document.addEventListener('keydown', e => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key], b = e.target.closest?.('[role="radiogroup"] button'); if (!step || !b) return;
  const all = $$('button', b.parentElement), next = all[(all.indexOf(b) + step + all.length) % all.length];
  e.preventDefault(); next.focus(); next.click();
});

// ---------- theme (theme.js has set the kept one already) ----------
let theme = load('theme') ?? 'system';
const setTheme = v => { theme = v; if (v === 'system') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = v; save('theme', v); };
const icon = path => `<svg class="icon" viewBox="0 0 16 16" aria-hidden="true">${path}</svg>`;
const ICONS = {
  system: icon('<rect x="1.75" y="2.5" width="12.5" height="8.5" rx="1.5"/><path d="M5.5 13.75h5M8 11v2.75"/>'),
  light: icon('<circle cx="8" cy="8" r="2.75"/><path d="M8 1.25v1.5M8 13.25v1.5M1.25 8h1.5M13.25 8h1.5M3.2 3.2l1.1 1.1M11.7 11.7l1.1 1.1M3.2 12.8l1.1-1.1M11.7 4.3l1.1-1.1"/>'),
  dark: icon('<path d="M13.5 9.6A5.9 5.9 0 0 1 6.4 2.5a5.9 5.9 0 1 0 7.1 7.1z"/>'),
};
if ($('#theme')) radio($('#theme'), [['system', ICONS.system, 'Theme of the system'], ['light', ICONS.light, 'Light theme'], ['dark', ICONS.dark, 'Dark theme']], () => theme, setTheme);

// The badge at Live in the menu bar: the share of the run that is done, or null without a run.
const liveBadge = share => { const el = $('#nav-live'); el.hidden = share == null; el.textContent = share == null ? '' : `${Math.floor(share * 100)}%`; };

// The other screens ask for the share themselves; an error leaves the badge as it is.
const askLive = async () => {
  if (document.hidden) return;
  try { const run = (await api('/api/live'))?.run; liveBadge(['running', 'stopping'].includes(run?.state) ? run.share : null); } catch { /* the next time */ }
};

// ---------- popover: one element for all ----------
const pop = $('#pop'), hide = () => { pop.hidden = true; };
function place(x, bottom, top) {
  pop.hidden = false; const p = pop.getBoundingClientRect(), below = bottom + p.height + 16 < innerHeight;
  pop.style.setProperty('--x', `${Math.max(8, Math.min(innerWidth - p.width - 8, x - p.width / 2))}px`); pop.style.setProperty('--y', `${below ? bottom + 8 : top - p.height - 8}px`);
}
function tip(el) {
  const m = METRICS[el.dataset.metric], text = esc(el.dataset.tip ?? '');
  pop.innerHTML = m ? `<strong>${esc(m.name)}</strong><p>${esc(m.text)}</p>${m.better === 'neither' ? '' : `<p class="muted">${m.better === 'higher' ? 'Higher' : 'Lower'} is better.</p>`}`
    : el.dataset.c == null ? text : `<strong>${esc(LABEL[el.dataset.s])}</strong><p class="muted">${text}</p>`;
  const r = el.getBoundingClientRect(); place(r.left + r.width / 2, r.bottom, r.top);
}
// A chart places the popover itself, so moving over it does not close it.
document.addEventListener('pointerover', e => { const el = e.target.closest?.('[data-metric],[data-tip]'); if (el) tip(el); else if (!e.target.closest?.('.chart')) hide(); });
document.addEventListener('focusin', e => { const el = e.target.closest('.info'); if (el) tip(el); });
document.addEventListener('focusout', hide);
document.addEventListener('keydown', e => { if (e.key === 'Escape') hide(); });
document.addEventListener('click', e => { const el = e.target.closest('.info'); if (el) { e.preventDefault(); tip(el); } });

// ---------- start ----------
// Each screen's script adds itself: SCREENS.<name> = (state, main) => { … }
const SCREENS = {};
const NEW_RUN = '<a class="button button-primary" href="/new">New run</a>';
const NOTHING = {
  live: ['No run in progress', 'Start one, and you can watch every question being answered here.', NEW_RUN],
  report: ['No report yet', 'The report of a run is here as soon as it has results.', NEW_RUN],
};
document.addEventListener('DOMContentLoaded', () => {
  const screen = document.body.dataset.screen, main = $('#main'), state = JSON.parse($('#state').textContent), draw = SCREENS[screen];
  if (screen !== 'live' && document.body.dataset.stored === undefined) { askLive(); setInterval(askLive, 5000); }
  if (main.firstElementChild) return; // the server has written there what went wrong
  if (state === null && !['style', 'live'].includes(screen)) main.innerHTML = empty(...NOTHING[screen] ?? ['Nothing here yet', 'The server has nothing to show on this screen.']);
  else if (!draw) main.innerHTML = empty('This screen is not there yet', 'It comes with a later version.');
  else draw(state, main);
});
