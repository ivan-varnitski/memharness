// The list of all runs, with their state, size, best memory and verdict.

// ---------- Runs screen ----------
SCREENS.runs = (state, main) => {
  if (state.length === 0) {
    main.innerHTML = empty('No runs yet', 'Every run is kept here, also those started from the terminal.', NEW_RUN);
    return;
  }

  const noRunning = !state.some(x => x.state === 'running' || x.state === 'stopping');

  const rows = state.map(r => {
    // A row with a problem: no link, muted, problem shown under the name, other cells –.
    if (r.problem) {
      return `<tr><td class="muted"><span class="lead">${esc(r.name)}</span><div class="small">${esc(r.problem)}</div></td><td class="table-text">–</td><td>–</td><td>–</td><td>–</td><td>–</td><td>–</td></tr>`;
    }

    // State badge text and kind.
    const s = r.state;
    const share = r.share != null ? Math.floor(r.share * 100) : null;
    let stateText, stateKind;
    if (s === 'running') {
      stateText = share != null ? `Running, ${share}%` : 'Running';
      stateKind = '';
    } else if (s === 'stopping') {
      stateText = 'Stopping';
      stateKind = '';
    } else if (s === 'finished') {
      stateText = 'Finished';
      stateKind = 'good';
    } else if (s === 'stopped') {
      stateText = share != null ? `Stopped at ${share}%` : 'Stopped';
      stateKind = 'warn';
    } else if (s === 'failed') {
      stateText = 'Failed';
      stateKind = 'bad';
    } else {
      stateText = s;
      stateKind = '';
    }

    // Resume button: only if can_resume and no entry is running/stopping.
    const resumeBtn = (r.can_resume && noRunning) ? `<button type="button" class="button button-quiet" data-resume="${esc(r.id)}">Resume</button>` : '';

    // Size: Small, Medium, Large, Full, Mixed, or Own for null.
    const sizeNames = { small: 'Small', medium: 'Medium', large: 'Large', full: 'Full', mixed: 'Mixed' };
    const sizeText = r.size == null ? 'Own' : esc(sizeNames[r.size] ?? r.size);

    // Best: accuracy and arm, or –.
    const bestText = r.best != null ? `${pct(r.best.accuracy)} <span class="small muted">${esc(r.best.arm)}</span>` : '\u2013';

    // Verdict: badge with word and kind, or muted –.
    const verdict = r.verdict != null ? (() => {
      const kindMap = { WIN: 'good', LOSS: 'bad', INCONCLUSIVE: 'warn', WITHHELD: 'warn' };
      return badge(r.verdict, kindMap[r.verdict] ?? '');
    })() : '<span class="muted">–</span>';

    // Link: /live for running/stopping, /report/<id> for others.
    const isGoing = s === 'running' || s === 'stopping';
    const href = isGoing ? '/live' : `/report/${encodeURIComponent(r.id)}`;

    // Time: clock(r.started) or –.
    const timeText = r.started != null ? clock(r.started) : '\u2013';

    // Took: dur(r.took_s) or –.
    const tookText = r.took_s != null ? dur(r.took_s) : '\u2013';

    return `<tr data-href="${href}"><td><a href="${href}" class="lead">${esc(r.name)}</a><div class="small muted">${timeText}</div></td><td class="table-text">${badge(stateText, stateKind)} ${resumeBtn}</td><td>${sizeText}</td><td>${r.benchmarks ?? '–'}</td><td>${tookText}</td><td>${bestText}</td><td>${verdict}</td></tr>`;
  });

  const head = ['Run', 'State', 'Size', 'Benchmarks', 'Took', `Best ${metric('accuracy')}`, 'Verdict'];
  main.innerHTML = `<div class="board"><div class="board-side" id="runs-head"><div class="spread"><div class="row"><h1 class="display">Runs</h1><span class="muted">Every report is kept in the folder <span class="mono">runs/</span>, also those started from the terminal.</span></div><a class="button button-primary" href="/new">New run</a></div></div><section class="panel board-panel"><div class="board-scroll">${table(head, rows)}</div></section></div>`;
  $$('tr[data-href]').forEach(row => { row.onclick = event => { if (!event.target.closest('a, button')) location.href = row.dataset.href; }; });

  // Resume button handling.
  $$('button[data-resume]').forEach(btn => {
    btn.addEventListener('click', async () => {
      const id = btn.dataset.resume;
      btn.disabled = true;
      try {
        await api(`/api/runs/${encodeURIComponent(id)}/resume`, {});
        location.href = '/live';
      } catch (err) {
        btn.disabled = false;
        btn.focus();
        let notice = $('#resume-error');
        if (!notice) {
          notice = document.createElement('p');
          notice.className = 'notice notice-warn';
          notice.id = 'resume-error';
          $('#runs-head').append(notice);
        }
        notice.textContent = err.message;
      }
    });
  });
};
