// The screen Live: a run as it goes on. The server sends its state and the trace of what it does now;
// each new state changes only what is different on the page, so hover, focus and scrolling survive.
SCREENS.live = (first, main) => {
  const JUDGED = ['accuracy', 'false_statement_rate'], SCORES = [...JUDGED, 'tokens', 'turns'];
  const STATE = { running: ['Running'], stopping: ['Stopping', 'warn'], stopped: ['Stopped', 'warn'], failed: ['Failed', 'bad'], finished: ['Finished', 'good'] };
  const numberText = (m, v) => v == null ? '–' : m === 'tokens' ? fmt(v) : m === 'turns' ? v.toFixed(1) : pct(v);
  const setText = (el, text) => { if (el.textContent !== text) el.textContent = text; };
  const setHtml = (el, html) => { if (el.drawn !== html) el.innerHTML = el.drawn = html; };
  const setData = (el, name, value) => { if (el.dataset[name] !== String(value)) el.dataset[name] = value; };

  let live = null, cameAt = 0; // the last state, and when it came
  let view = null; // the window of the trace
  let picked = null, pickedState = null, asked = 0; // the key of the question that the user picked, its state, and a count of the requests for traces
  let plotted = null; // the metric in the chart
  let asks = false, waitsFrom = null, problem = '', lost = false; // the question before a stop, the state in which a button was pressed, and what went wrong
  let seen = null; // the run that was seen going on

  const goesOn = () => ['running', 'stopping'].includes(live.run.state);
  const benchName = id => live.benchmarks.find(b => b.id === id)?.name ?? id;
  // The state of a question. One that shares its cell with newer ones is known only while it is among the last answers, where each change puts it again.
  const stateOf = key => { for (const b of live.benchmarks) for (const lane of b.lanes) for (const [, state, own] of lane.cells) if (own === key) return state; return live.last.find(one => one.key === key)?.state ?? null; };
  // Why a metric has no value yet, if that is because of the judging.
  const unjudged = m => JUDGED.includes(m) && live.run.judging !== 'during' && live.arms.every(a => live.scores[m]?.[a] == null) ? live.run.judging === 'after' ? 'Judged at the end' : 'Not judged' : '';

  // ---------- the frame, drawn once for each run ----------
  function frame() {
    const stat = (name, id, about) => `<div class="strip-cell" ${about ? `data-tip="${esc(about)}"` : ''}><span class="small muted">${name}</span><span class="stat-value num" id="${id}"></span></div>`;
    main.innerHTML = `<div class="board"><div class="board-side"><div class="stack stack-tight" id="notices" role="status" hidden></div>
      <section class="panel board-panel"><div class="strip"><div class="strip-cell"><h1 class="title">${esc(live.run.name)}</h1><span id="run-state"></span></div><div class="strip-cell"><span class="stat-hero num" id="percent"></span></div>
        <div class="strip-cell strip-wide"><div class="bar-parts" id="parts"></div><span class="small muted num" id="left"></span></div>
        ${stat('Answers', 'count')}${stat('Running for', 'elapsed')}${stat('Model speed', 'rate', "Tokens the agent's model writes per second")}<div class="strip-cell strip-line" id="actions"></div></div>
        <div class="notice notice-strip" id="sure" role="group" aria-labelledby="sure-text" hidden><span id="sure-text">Stop the run? The question that is being answered is finished first, and you can resume later.</span><span class="row row-tight"><button type="button" class="button" id="stop-now">Stop run</button><button type="button" class="button" id="keep-going">Keep going</button></span></div></section></div>
      <div class="board-live"><div class="board-side">
          <section class="panel"><div class="panel-head spread"><h2 class="title">So far</h2><span class="small muted" id="moves"></span></div><div id="scores">${tight(['', ...live.arms.map(a => armDot(live.arms, a))], SCORES.map(m => `<tr><td>${metric(m)}</td></tr>`)).replace('table-tight', 'table-tight table-narrow')}</div></section>
          <section class="panel board-panel board-scroll"><figure class="chart-box"><div><span class="segmented" role="radiogroup" aria-label="Metric in the chart" id="plotted"></span></div><figcaption class="small muted" id="line-name"></figcaption><svg class="chart chart-fill" id="line" role="img"></svg></figure></section>
        </div>
        <section class="panel board-panel"><div class="panel-head spread"><h2 class="title">Every question</h2>${armLegend(live.arms)}</div><div class="map board-scroll" id="map"></div><div class="panel-foot">${legend()}</div></section>
        <div class="board-side"><section class="panel board-keep"><div class="panel-head row"><h2 class="title">Last answers</h2></div><div class="feed" id="feed"></div></section>
          <aside class="panel trace" aria-label="Trace" id="trace"></aside></div></div></div>`;
    asks = false; waitsFrom = null; problem = ''; picked = pickedState = null; asked++;
    view?.clear(); view = new TraceView($('#trace')); view.onstill = drawMode;
    view.mode.onclick = e => { if (e.target.closest('button')) follow(); };

    $('#actions').onclick = e => { const b = e.target.closest('button'); if (b?.id === 'stop') { asks = true; drawActions(); $('#keep-going').focus(); } else if (b) send('resume'); };
    const keepGoing = () => { asks = false; drawActions(); $('#stop')?.focus(); };
    $('#keep-going').onclick = keepGoing; $('#stop-now').onclick = () => send('stop');
    $('#sure').onkeydown = e => { if (e.key === 'Escape') keepGoing(); };

    plotted = live.run.judging === 'during' ? SCORES[0] : 'tokens';
    radio($('#plotted'), SCORES.map(m => [m, METRICS[m].short]), () => plotted, m => { plotted = m; drawChart(); });
    new ResizeObserver(() => drawChart()).observe($('#line'));
    $('#line').onpointermove = pointAt; $('#line').onpointerleave = hide;

    $('#map').onclick = e => { const c = e.target.closest('[data-c]'); if (c) pick(c.dataset.c); };
    $('#feed').onclick = e => { const c = e.target.closest('[data-feed]'); if (c) pick(c.dataset.feed); };
    $('#map').onkeydown = e => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!step || !e.target.matches('.lane-cells')) return;
      e.preventDefault(); const list = [...e.target.children], at = list.findIndex(c => c.hasAttribute('aria-current')); pick(list[Math.max(0, Math.min(list.length - 1, at + step))].dataset.c);
    };
  }

  // ---------- a new state ----------
  function take(state) {
    if (!state) {
      if (live || !main.firstElementChild) main.innerHTML = `<div class="board-side"><div class="stack stack-tight" id="notices" role="status" hidden></div>${empty(...NOTHING.live)}</div>`;
      view?.clear(); live = view = picked = null; problem = ''; asked++; // an answer that is still to come belongs to no window
      drawNotices(); return liveBadge(null);
    }
    const same = live && live.run.id === state.run.id && live.arms.join('|') === state.arms.join('|');
    live = state; cameAt = performance.now();
    if (!same) frame();
    const { run } = live, going = goesOn();
    liveBadge(going ? run.share : null);
    if (going) seen = run.id;
    else if (run.state === 'finished' && seen === run.id) { seen = null; location.href = `/report/${encodeURIComponent(run.id)}`; }
    if (run.state !== 'running') asks = false;
    if (run.state !== waitsFrom) waitsFrom = null;
    setHtml($('#run-state'), badge(...STATE[run.state])); setText($('#percent'), `${Math.floor(run.share * 100)}%`);
    setText($('#count'), `${many(run.answers.done)} of ${many(run.answers.of)}`); setText($('#rate'), run.tokens_per_s == null ? '–' : `${Math.round(run.tokens_per_s)} /s`);
    setText($('#moves'), going ? 'Moves until the run ends' : '');
    $('#trace').toggleAttribute('data-still', !going);
    drawClocks(); drawActions(); drawNotices(); drawScores(); drawMap(); drawFeed(); drawChart(); drawMode();
    if (picked && stateOf(picked) !== pickedState) askTrace(); // it has been answered or judged since
  }

  // Between two states the clocks go on.
  function drawClocks() {
    const { run, now } = live, since = goesOn() && now ? (performance.now() - cameAt) / 1e3 : 0, left = Math.max(0, (run.left_s ?? 0) - since);
    // Until the first question there is nothing else to see, which must not look like a standstill.
    const check = run.phase !== 'check' ? '' : `Checking the judge${run.answers.done ? '' : ' before the first question'}: ${run.checked} of ${live.benchmarks.length} benchmarks done. `;
    const running = `${check}${run.left_s == null ? '' : `About ${dur(left)} left, done ${clock(Date.now() + left * 1e3)}.`}${now ? ` Now ${benchName(now.benchmark)}.` : ''}`;
    setText($('#left'), { running, stopping: 'The question that is being answered is finished first.', finished: 'All questions are done.' }[run.state] ?? 'What was finished is kept.');
    setText($('#elapsed'), dur(run.elapsed_s + since));
    if (!view.trace) setText(view.body.firstElementChild, check ? 'The judge is being checked. After that the next question appears here.' : 'The next question appears here.');
  }

  function drawActions() {
    const { id, state } = live.run, box = $('#actions'), waits = waitsFrom === state, had = [box, $('#sure')].some(el => el.contains(document.activeElement));
    const report = `<a class="button" href="/report/${esc(encodeURIComponent(id))}">Open report</a>`;
    $('#sure').hidden = !asks;
    setHtml(box, goesOn() ? `<button type="button" class="button" id="stop" ${asks || waits || state === 'stopping' ? 'disabled' : ''}>Stop run</button>`
      : state === 'finished' ? report : `<button type="button" class="button button-primary" id="resume" ${waits ? 'disabled' : ''}>${waits ? 'Resuming' : 'Resume'}</button>${report}`);
    if (had && !asks && !box.contains(document.activeElement)) ($('button:enabled', box) ?? main).focus();
  }

  // Stops or resumes the run. Until its state says so, the button waits.
  async function send(what) {
    const { id, state } = live.run, over = () => { if (live?.run.id !== id || waitsFrom !== state) return false; waitsFrom = null; drawActions(); return true; };
    asks = false; problem = ''; waitsFrom = state; drawActions(); drawNotices();
    try {
      await api(`/api/runs/${encodeURIComponent(id)}/${what}`, {});
      if (what === 'resume' && live?.run.id === id) follow();
      setTimeout(over, 15000); // in case the process has ended at once
    } catch (error) { if (over()) { problem = error.message; drawNotices(); } }
  }

  function drawNotices() {
    const box = $('#notices'); if (!box) return;
    const { message, notices } = live?.run ?? { message: null, notices: [] }, say = (text, kind = '') => `<p class="notice ${kind}"><span>${esc(text)}</span></p>`;
    // Those of the run share one notice, because there can be one for each benchmark and the board needs the height.
    const html = (lost ? say(`No connection to memh ui.${live ? ' The run itself goes on.' : ''}`, 'notice-warn') : '') + (problem ? say(problem, 'notice-warn') : '') + (message ? say(message) : '') + (notices.length ? say(notices.join(' '), 'notice-warn') : '');
    box.hidden = !html; setHtml(box, html);
  }

  function drawScores() {
    $$('#scores tbody tr').forEach((row, i) => { // the name stays, because the focus can be on its `info`
      const m = SCORES[i], why = unjudged(m), html = why ? `<td class="num" colspan="${live.arms.length}">– <span class="small muted">${why}</span></td>` : live.arms.map(a => `<td class="lead num">${numberText(m, live.scores[m]?.[a])}</td>`).join('');
      if (row.drawn === html) return;
      while (row.children.length > 1) row.lastElementChild.remove();
      row.insertAdjacentHTML('beforeend', html); row.drawn = html;
    });
  }

  function drawMap() {
    const box = $('#map'), shape = JSON.stringify(live.benchmarks.map(b => [b.id, b.name, b.types, b.per_cell, b.lanes.map(lane => [lane.arm, lane.cells.length])]));
    if (box.shape !== shape) {
      const focused = $$('.lane-cells', box).indexOf(document.activeElement);
      box.shape = shape; box.innerHTML = mapHtml(live.arms, live.benchmarks); $$('.lane-cells', box)[focused]?.focus();
      $('#parts').innerHTML = live.benchmarks.map(b => `<div class="bar" style="--weight-of:${b.weight * 100}"><span class="bar-fill"></span></div>`).join('');
    }
    const blocks = $$('.map-block', box), parts = $('#parts').children;
    live.benchmarks.forEach((b, i) => {
      const block = blocks[i], bar = $('.map-read', block), reads = b.state === 'now' && b.reading;
      setData(parts[i], 'tip', `${b.name}: ${Math.floor(b.share * 100)}%`); parts[i].firstElementChild.style.setProperty('--share', b.share * 100);
      setData(block, 'phase', b.state); setText($('[data-note]', block), mapNote(b)); bar.toggleAttribute('data-idle', !reads);
      if (reads) { bar.style.setProperty('--tone', tone(live.arms, reads.arm)); bar.firstElementChild.style.setProperty('--share', reads.of ? reads.position / reads.of * 100 : 0); }
      $$('.lane', block).forEach((el, j) => {
        const lane = b.lanes[j], cells = $('.lane-cells', el).children;
        setText($('[data-value]', el), lane.accuracy == null ? '' : pct(lane.accuracy));
        lane.cells.forEach(([, state, key], k) => {
          const cell = cells[k]; setData(cell, 'c', key); if (cell.dataset.s === state) return;
          cell.dataset.s = state; if (!pop.hidden && cell.matches(':hover')) tip(cell);
        });
      });
    });
    mark(); // a cell that stands for several questions can show another one now
  }

  function drawFeed() {
    const box = $('#feed'), focused = document.activeElement.closest('[data-feed]')?.dataset.feed;
    setHtml(box, live.last.map(({ key, benchmark, arm, state, question }) => feedItem({ key, cells: [[state, tone(live.arms, arm)]], question, benchmark: benchName(benchmark) }, { current: key === picked })).join('')
      || '<p class="panel-body small muted">The first answer appears here.</p>');
    if (focused != null && !box.contains(document.activeElement)) ($(`[data-feed="${CSS.escape(focused)}"]`, box) ?? box.lastElementChild).focus({ preventScroll: true });
  }

  // ---------- the chart: one metric over the share of each memory's answers ----------
  const EDGE = { left: 32, right: 96, top: 6, bottom: 18 };
  const plottedLines = () => live.arms.map(arm => ({ arm, points: live.lines[plotted]?.[arm] ?? [] })).filter(line => line.points.length);
  function drawChart() {
    const svg = $('#line'); if (!svg || !live) return;
    const { name, better } = METRICS[plotted], w = svg.clientWidth, h = svg.clientHeight, lines = plottedLines(), shares = JUDGED.includes(plotted);
    setHtml($('#line-name'), `${metric(plotted)} by share ${shares ? 'judged' : 'answered'}. ${better === 'higher' ? 'Higher' : 'Lower'} is better.`);
    const top = shares || !lines.length ? 1 : roundUp(Math.max(...lines.flatMap(line => line.points.map(p => p[1]))) || 1);
    const x = v => EDGE.left + v * (w - EDGE.left - EDGE.right), y = v => EDGE.top + (1 - v / top) * (h - EDGE.top - EDGE.bottom), tick = v => shares ? pct(v) : v < 10 ? String(v) : fmt(v);
    let out = (shares || lines.length ? [0, top / 2, top] : [0]).map(v => `<line class="chart-grid" x1="${EDGE.left}" x2="${w - EDGE.right}" y1="${y(v)}" y2="${y(v)}"/><text x="0" y="${y(v) + 4}">${tick(v)}</text>`).join('')
      + [0, .5, 1].map(v => `<text x="${x(v)}" y="${h - 4}" text-anchor="middle">${pct(v)}</text>`).join('');
    const ends = lines.map(({ arm, points }) => ({ arm, points, x: x(points.at(-1)[0]), y: y(points.at(-1)[1]) })).sort((a, b) => a.y - b.y);
    for (const { arm, points } of ends) out += `<path class="chart-line" style="--tone:${tone(live.arms, arm)}" d="M${points.map(([a, v]) => `${x(a).toFixed(1)},${y(v).toFixed(1)}`).join('L')}"/>`;
    let floor = -Infinity;
    ends.forEach((end, i) => { // the names keep a line's distance, and stay above the axis
      floor = Math.max(Math.min(end.y, h - EDGE.bottom - 13 * (ends.length - 1 - i)), floor + 13);
      out += `<circle class="chart-end" style="--tone:${tone(live.arms, end.arm)}" r="5" cx="${end.x}" cy="${end.y}"/><text x="${end.x + 9}" y="${floor + 4}">${esc(end.arm)}</text>`;
    });
    if (!lines.length) out += `<text x="${(EDGE.left + w - EDGE.right) / 2}" y="${h / 2}" text-anchor="middle">${unjudged(plotted) || 'Starts with the first answers'}</text>`;
    svg.setAttribute('aria-label', `${name} so far for each memory`); setHtml(svg, out);
  }
  function pointAt(e) {
    const svg = $('#line'), width = svg.clientWidth - EDGE.left - EDGE.right, at = (e.clientX - svg.getBoundingClientRect().left - EDGE.left) / width, lines = plottedLines();
    const near = lines.flatMap(line => line.points.map(p => p[0])).reduce((a, b) => Math.abs(b - at) < Math.abs(a - at) ? b : a, Infinity);
    // The value of each memory that has got so far: that of its last point up to there.
    const here = lines.filter(line => line.points.at(-1)[0] >= near).map(({ arm, points }) => ({ arm, value: points.findLast(p => p[0] <= near)?.[1] })).filter(one => one.value != null);
    if (at < 0 || Math.abs(near - at) * width > 16 || !here.length) return hide();
    pop.innerHTML = `<span class="muted">${esc(METRICS[plotted].name)} at ${pct(near)}</span>${here.map(({ arm, value }) => `<div class="row row-tight"><strong class="num">${numberText(plotted, value)}</strong>${armDot(live.arms, arm)}</div>`).join('')}`;
    place(e.clientX, e.clientY + 8, e.clientY - 8);
  }

  // ---------- the trace: of the run, or of the question that the user picked ----------
  const named = trace => [{ ...trace, benchmark: benchName(trace.benchmark) }, tone(live.arms, trace.arm)];
  const keyOf = trace => trace.kind === 'question' ? [trace.instance, trace.arm, trace.probe, trace.repeat].join('|') : null;
  function takeTrace(trace) {
    if (!view) return;
    if (trace) view.show(...named(trace)); else view.show(null);
    if (picked && trace && keyOf(trace) === picked) view.hold(...named(trace)); // the picked question goes on
    explain();
  }
  // Says why a picked question has nothing to show.
  function explain() {
    $('.trace-wait', view.body)?.remove();
    if (!picked || !view.still || !view.trace || view.trace.steps.length || view.trace.live) return;
    $('.trace-path', view.body).insertAdjacentHTML('beforeend', `<p class="trace-wait small muted">${stateOf(picked) === 'wait' ? 'This question has not been asked yet.' : 'There is no record of this question.'}</p>`);
  }
  function drawMode() {
    const going = goesOn();
    setHtml(view.mode, view.still ? '<button type="button" class="button">Follow live</button>' : `<span class="badge">${going ? '<span class="dot pulse"></span>Live' : STATE[live.run.state][0]}</span>`);
  }
  function mark() {
    $$('#map .cell[aria-current]').forEach(c => c.removeAttribute('aria-current'));
    if (picked) $(`#map [data-c="${CSS.escape(picked)}"]`)?.setAttribute('aria-current', 'true');
  }
  function pick(key) { picked = key; if (problem) { problem = ''; drawNotices(); } mark(); drawFeed(); askTrace(); }
  async function askTrace() {
    const mine = ++asked, [instance, arm, probe, repeat] = picked.split('|'); pickedState = stateOf(picked);
    try {
      const trace = await api(`/api/trace?${new URLSearchParams({ run: live.run.id, instance, arm, probe, repeat })}`);
      if (mine === asked) { view.hold(...named(trace)); explain(); }
    } catch (error) { if (mine === asked) { picked = null; mark(); drawFeed(); problem = error.message; drawNotices(); } }
  }
  function follow() {
    const had = view.mode.contains(document.activeElement);
    asked++; picked = null; mark(); drawFeed(); view.follow(); explain();
    if (had) view.body.focus({ preventScroll: true });
  }

  // ---------- the stream ----------
  let silence = null;
  const missed = () => { silence ??= setTimeout(() => { lost = true; drawNotices(); }, 5000); };
  function connect() {
    const source = new EventSource('/api/stream');
    source.addEventListener('live', e => take(JSON.parse(e.data)));
    source.addEventListener('trace', e => takeTrace(JSON.parse(e.data)));
    source.onopen = () => { clearTimeout(silence); silence = null; lost = false; drawNotices(); };
    source.onerror = () => { missed(); if (source.readyState === EventSource.CLOSED) setTimeout(connect, 3000); }; // otherwise the browser tries again by itself
  }
  take(first); missed(); connect();
  setInterval(() => { if (live) drawClocks(); }, 1000);
};
