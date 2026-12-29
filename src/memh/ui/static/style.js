// The screen Style guide: every component in every state, with invented examples. It needs no state from the server.
SCREENS.style = (state, main) => {
  const ARMS = ['folder-raw', 'folder-curated', 'my-memory'], [RAW, CURATED, OWN] = ARMS.map(a => tone(ARMS, a));
  const section = (title, body) => `<section class="stack stack-tight"><h2 class="title">${title}</h2>${body}</section>`;
  const box = (title, body) => section(title, `<div class="panel panel-body stack">${body}</div>`);
  const colors = [...document.styleSheets].flatMap(s => [...s.cssRules]).filter(r => r.selectorText === ':root').flatMap(r => [...r.style]).filter(n => n.startsWith('--color-')).map(n => n.slice(8));

  // ---------- examples ----------
  const size = (name, time, text, on) => `<button type="button" class="size-option" role="radio" aria-checked="${on}"><span class="spread"><strong>${name}</strong><span class="small">${time}</span></span><span class="small muted">${text}</span></button>`;
  const strokes = counts => `<div class="coverage coverage-cell" aria-hidden="true">${counts.map(([type, n]) => `<span class="coverage-type" data-tip="${type}: ${n} ${n === 1 ? 'question' : 'questions'}">${'<i></i>'.repeat(n)}</span>`).join('')}</div>`;
  const pick = (name, tests, counts, how, time, on) => `<label class="pick" ${on ? '' : 'data-off'}><input class="check" type="checkbox" ${on ? 'checked' : ''}><div><div class="lead">${name}</div><div class="small muted clip">${tests}</div></div>${strokes(counts)}<div class="small muted coverage-cell">${how}</div><select class="select small" aria-label="Size of ${name}"><option>Small</option><option>Medium</option></select><span class="pick-time num">${time}</span></label>`;
  const answers = [
    ['incorrect', 'In which river\'s valley was the architect of the Halden bridge born?', 'HippoRAG sets', OWN], ['correct', 'Which is older, the Lindholm mill or the Aster hall?', 'HippoRAG sets', OWN],
    ['partial', 'Where does Marta live?', 'MemConflict', CURATED], ['abstained_bad', 'When did Tom start his new job?', 'LoCoMo', CURATED], ['answered', 'Which ticket blocks the release?', 'MEMTRACK', RAW],
  ].map(([cell, question, benchmark, color], i) => feedItem({ key: i, cells: [[cell, color]], question, benchmark }));
  const disagreement = feedItem({ key: 'all', cells: [['correct', RAW], ['abstained_bad', CURATED], ['correct', OWN]], question: 'What breed is my sister\'s dog?', benchmark: 'LongMemEval' }, { tall: true, current: true });
  const spans = (values, top, show) => intervalSet(values.map(([value, low, high], i) => interval({ value, low, high }, top, tone(ARMS, ARMS[i]), show(value), `${ARMS[i]}: ${show(value)}, ${show(low)} to ${show(high)}`)));
  const shares = [
    ['LongMemEval', 14, [[.5, .27, .73], [.57, .33, .79], [.71, .45, .88]], [[21400, 15200, 28900], [16100, 11800, 20500], [9800, 7100, 13200]]],
    ['LoCoMo', 150, [[.55, .47, .63], [.51, .43, .59], [.68, .6, .75]], [[18700, 12900, 26300], [14200, 10100, 19800], [11300, 8200, 15100]]],
  ].map(([name, n, accuracy, tokens]) => `<tr><td><div class="lead">${name}</div><div class="small muted num">${n} questions</div></td><td>${spans(accuracy, 1, pct)}</td><td>${spans(tokens, 3e4, fmt)}</td><td>${few(n, pct(accuracy[0][0]))}</td></tr>`);
  const verdict = (word, kind, said) => `<div class="stack stack-tight verdict"><span class="stat-hero verdict-${kind}">${word}</span><span class="small muted">${said}</span></div>`;

  const types = ['One fact', 'Combined facts', 'Time', 'Misleading'];
  const lane = (arm, accuracy, states) => ({ arm, accuracy, cells: states.map((s, i) => [Math.floor(i / 3), s, `${arm}|${i}`]) });
  const T = 'correct', P = 'partial', F = 'incorrect', D = 'abstained_bad', J = 'answered', N = 'work', W = 'wait', E = 'error', none = Array(12).fill(W);
  const map = [
    { id: 'done', name: 'LoCoMo', types, state: 'done', per_cell: 3, reading: null, seconds: null, lanes: [lane(ARMS[0], .5, [T, F, T, P, T, D, T, T, F, D, T, P]), lane(ARMS[1], .58, [T, T, P, T, F, T, D, T, T, T, D, T]), lane(ARMS[2], .75, [T, T, T, T, P, T, T, F, T, T, T, D])] },
    { id: 'now', name: 'LongMemEval', types, state: 'now', per_cell: 1, reading: null, seconds: 540, lanes: [lane(ARMS[0], .5, [T, P, T, F, T, D, E, T, J, J, N, W]), lane(ARMS[1], null, none), lane(ARMS[2], null, none)] },
    { id: 'reads', name: 'MemConflict', types, state: 'now', per_cell: 1, reading: { arm: ARMS[1], position: 9, of: 14 }, seconds: 1500, lanes: ARMS.map(a => lane(a, null, none)) },
    { id: 'wait', name: 'HippoRAG sets', types, state: 'wait', per_cell: 1, reading: null, seconds: 2700, lanes: ARMS.map(a => lane(a, null, none)) },
  ];

  const file = 'sources/chat__src-0012.md', said = 'user: My sister Nadia finally got her whippet, he is called Biscuit.';
  const ask = { kind: 'ask', text: 'What breed is my sister\'s dog?' }, tool = (name, args, result, secs, tool_ms, tokens_in, tokens_out, error = false) => ({ kind: 'tool', name, args, result, error, secs, tool_ms, tokens_in, tokens_out });
  const grep = tool('grep', { pattern: 'dog', path: '.' }, `${file}:9: ${said}`, 3.1, 7, 3180, 26);
  const trace = (steps, live = null, more = {}) => ({ kind: 'question', benchmark: 'LongMemEval', type: 'User facts', instance: 'example', arm: ARMS[0], probe: 'q1', repeat: 0, source: null, position: 1, of: 14, steps, live, ...more });
  const traces = [
    trace([ask, grep, tool('read_file', { path: file }, `1  source_id: src-0012\n2  platform: chat\n9  ${said}`, 4.7, 1, 4570, 28),
      { kind: 'answer', text: 'A whippet', declined: false, cites: ['src-0012'], secs: 4.2, tokens_in: 5980, tokens_out: 21 },
      { kind: 'judge', label: 'correct', why: '', gold: 'A whippet', by_rule: false, secs: 3, tokens_in: 751, tokens_out: 49 }]),
    trace([ask, grep], { doing: 'call', tool: 'read_file', text: `path: "${file}"`, since: new Date(Date.now() - 4700).toISOString() }),
    trace([ask, tool('read_file', { path: 'sources/dogs.md' }, 'There is no file sources/dogs.md.', 2.4, 1, 2950, 24, true), { kind: 'say', text: 'I will answer from what I have.', secs: 2.1, tokens_in: 3100, tokens_out: 19 },
      { kind: 'answer', text: 'My memory does not support an answer.', declined: true, cites: [], secs: 2.8, tokens_in: 3240, tokens_out: 27 },
      { kind: 'judge', label: 'abstained_bad', why: '', gold: 'A whippet', by_rule: true, secs: 0, tokens_in: 0, tokens_out: 0 }]),
    trace([{ kind: 'source', id: 'src-0012', platform: 'chat', text: said }], { doing: 'write', tool: 'write_file', text: 'path: "notes/family.md", content: "Nadia has a whip', since: new Date(Date.now() - 1800).toISOString() }, { kind: 'source', source: 'src-0012' }),
  ];

  // ---------- the page ----------
  main.innerHTML = `<div class="stack stack-wide"><div><h1 class="display">Style guide</h1><p class="muted">Every part of the interface, drawn from the same tokens as the screens.</p></div>
    ${box('Colour is data', `<p>Frames, buttons and menus are ink on paper. A hue means a memory, or good, warning or bad.</p><div class="grid">${colors.map(n => `<div class="small"><div class="step-answer" style="--tone:var(--color-${n})"><div class="bar"><span class="bar-fill" style="--share:100"></span></div></div><span class="mono">${n}</span></div>`).join('')}</div>`)}
    ${box('Type', '<span class="stat-hero">28 min</span><span class="display">Display: the title of a screen</span><span class="title">Title: a section, or a number</span><span class="lead">Lead: a benchmark or a memory</span><span>Body: everything else</span><span class="small muted">Small: secondary text and table heads</span><span class="mono">Mono: src-0147, grep, run.yaml</span><pre class="code" tabindex="0">benchmarks:\n  locomo: { size: small }</pre>')}
    ${box('Actions and choices', '<div class="row"><button class="button button-primary" type="button">Start run</button><button class="button" type="button">Stop run</button><button class="button button-quiet" type="button">Clear all</button><button class="button" type="button" disabled>Not possible now</button><button class="link" type="button">Show run.yaml</button></div><div class="row"><span class="segmented" role="radiogroup" aria-label="Example with numbers" id="style-numbers"></span><span class="segmented" role="radiogroup" aria-label="Example with signs" id="style-icons"></span><input class="check" type="checkbox" checked aria-label="On"><input class="check" type="checkbox" aria-label="Off"><input class="check" type="checkbox" disabled aria-label="Disabled"><select class="select small" aria-label="Example of a list"><option>All benchmarks</option><option>LoCoMo</option></select></div>')}
    ${section('The size of a run, and rows that can be switched on', `<div class="size" role="radiogroup" aria-label="Example of the sizes">${size('Small', 'about 30 min each', 'A few questions of every type. Shows where a memory breaks, not who wins.', true)}${size('Medium', 'up to 1 h each', 'Twice the breadth or depth. Good for comparing two versions of a memory.', false)}${size('Large', 'up to 3 h each', 'Enough questions for a verdict, with longer histories. Run it overnight.', false)}${size('Full', 'hours to days each', 'Everything in the benchmark, nothing cut. For results you want to publish.', false)}</div>
      <div class="panel">${pick('LoCoMo', 'Long conversations between two people', types.map(t => [t, 4]), '2 whole conversations, 4 questions per type', '28 min', true)}${pick('MemConflict', 'Contradictions in the material', types.map(t => [t, 3]), '3 people, 3 questions per type', '26 min', false)}<div class="pick" data-off><input class="check" type="checkbox" disabled aria-label="Own suites"><span class="lead">Own suites</span><span class="small coverage-cell clip" data-tip="Run memh gen once, then it can be chosen here.">Not generated yet</span><span></span><span></span><span class="pick-time">–</span></div></div>
      <div class="panel"><label class="pick pick-arm"><input class="check" type="checkbox" checked><span class="dot" style="--tone:${RAW}"></span><span class="lead">${ARMS[0]}</span>${badge('Built in')}</label><label class="pick pick-arm" data-off><input class="check" type="checkbox"><span class="dot" style="--tone:${OWN}"></span><span class="lead">${ARMS[2]}</span>${badge('Connected', 'good')}</label></div>`)}
    ${box('Status', `<div class="row">${badge('Running')}${badge('Finished', 'good')}${badge('Stopped', 'warn')}${badge('Failed', 'bad')}<span class="badge"><span class="dot pulse"></span>Live</span></div><p class="notice">A notice says one thing to know, and what to do.</p><p class="notice notice-warn">A warning says what may go wrong.</p><p class="notice notice-good">A good notice says what has worked.</p><div class="bar"><span class="bar-fill" style="--share:62"></span></div><div class="bar bar-thin"><span class="bar-fill" style="--share:62;--tone:${RAW}"></span></div><div class="bar-parts"><div class="bar" style="--weight-of:2"><span class="bar-fill" style="--share:100"></span></div><div class="bar" style="--weight-of:3"><span class="bar-fill" style="--share:40"></span></div><div class="bar" style="--weight-of:1"><span class="bar-fill" style="--share:0"></span></div></div>`)}
    ${section('The head of a screen, and a list of questions', `<div class="panel strip"><div class="strip-cell strip-line"><h3 class="title">my run</h3>${badge('Running')}</div><div class="strip-cell"><span class="stat-hero num">37%</span></div><div class="strip-cell strip-wide"><div class="bar"><span class="bar-fill" style="--share:37"></span></div><span class="small muted">About 2 h 37 min left</span></div><div class="strip-cell"><span class="small muted">Answers</span><span class="stat-value num">87 of 316</span></div><div class="strip-cell"><button type="button" class="button">Stop run</button></div></div><div class="panel"><div class="panel-head row">${armLegend(ARMS)}</div><div class="feed">${answers.join('')}${disagreement}</div></div>`)}
    ${box('Metric names always explain themselves', `<div class="row">${Object.keys(METRICS).map(m => `<span class="badge">${metric(m)}</span>`).join('')}</div>`)}
    ${section('Numbers side by side', `<div class="panel"><div class="panel-head row">${armLegend(ARMS)}</div>${table(['', metric('accuracy', true), metric('tokens', true), 'Alone'], shares)}</div><p class="small muted">Dot: the value. Line: how certain it is. Grey: fewer than 30 questions, so it can be chance.</p><div class="panel">${tight(['', ...ARMS.map(a => armName(ARMS, a))], [`<tr><td>${metric('turns')}</td><td>5.0</td><td>4.0</td><td>3.0</td></tr>`, '<tr class="table-group"><td colspan="4">Reading, never part of the verdict</td></tr>', `<tr><td>${metric('reading_time')}</td><td>none</td><td>14 min</td><td>16 min</td></tr>`])}</div>`)}
    ${box('A metric over the run', `<figure class="stack stack-tight"><figcaption class="small muted">${metric('accuracy')} by share judged. Higher is better.</figcaption><svg class="chart" role="img" aria-label="Example: accuracy over the run for three memories"></svg></figure>`)}
    ${box('The verdict', `<div class="grid grid-wide">${verdict('WIN', 'good', 'More trustworthy, and cheaper or faster')}${verdict('LOSS', 'bad', 'Less trustworthy than a plain folder')}${verdict('INCONCLUSIVE', 'warn', 'Not enough difference, or not enough data')}</div>`)}
    ${box('The run map', `<p>Every question of a run is one cell. The colour is the memory, the filling is the result.</p>${[RAW, CURATED, OWN].map(legend).join('')}<div class="legend"><span><i class="cell" data-s="error"></i>Technical error, will be tried again</span></div>`)}
    <div class="panel"><div class="panel-head spread"><h2 class="title">Every question</h2>${armLegend(ARMS)}</div><div class="map">${mapHtml(ARMS, map)}</div></div>
    ${box('The trace', `<p>The line runs down the agent’s rail and swings to the memory for every call. The live message is at its end, and the result is the same cell as in the run map.</p>${traceKey(ARMS[0], RAW)}<div class="split split-even">${traces.map(t => traceHtml(t, RAW)).join('')}</div>`)}
    ${section('Nothing there yet', empty('No run in progress', 'Start one, and you can watch every question being answered here.', '<a class="button" href="/new">New run</a>').replace(/h1/g, 'h3'))}</div>`;

  // ---------- what needs the page ----------
  let number = '1', sign = 'light';
  radio($('#style-numbers'), [['1', '1'], ['2', '2'], ['3', '3']], () => number, v => { number = v; });
  radio($('#style-icons'), [['system', ICONS.system, 'Example: screen'], ['light', ICONS.light, 'Example: sun'], ['dark', ICONS.dark, 'Example: moon']], () => sign, v => { sign = v; });
  drawPaths(main);
  const chart = $('.chart', main), lines = [[.3, .42, .5, .46, .52, .5], [.62, .5, .44, .53, .55, .58], [.7, .78, .66, .72, .7, .75]];
  new ResizeObserver(() => {
    const w = chart.clientWidth, h = chart.clientHeight, L = 32, R = 96, T = 6, B = 18, x = v => L + v * (w - L - R), y = v => T + (1 - v) * (h - T - B);
    chart.innerHTML = [0, .5, 1].map(v => `<line class="chart-grid" x1="${L}" x2="${w - R}" y1="${y(v)}" y2="${y(v)}"/><text x="0" y="${y(v) + 4}">${pct(v)}</text><text x="${x(v)}" y="${h - 4}" text-anchor="middle">${pct(v)}</text>`).join('')
      + lines.map((values, i) => { const at = j => x((j + 1) / 8), end = values.length - 1; return `<path class="chart-line" style="--tone:${tone(ARMS, ARMS[i])}" d="M${values.map((v, j) => `${at(j)} ${y(v)}`).join('L')}"/><circle class="chart-end" style="--tone:${tone(ARMS, ARMS[i])}" r="5" cx="${at(end)}" cy="${y(values[end])}" data-tip="${ARMS[i]}: ${pct(values[end])}"/><text x="${at(end) + 9}" y="${y(values[end]) + 4}">${ARMS[i]}</text>`; }).join('');
  }).observe(chart);
};
