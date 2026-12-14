'use strict';
if (typeof TABLE_STUDY === 'undefined') {
  document.getElementById('unavailable').hidden = false;
} else {
  start(TABLE_STUDY);
}

function start(data) {
  const byId = id => document.getElementById(id);
  const table = byId('pair'), seed = byId('seed'), arm = byId('arm');
  const families = {
    erp: {name: 'P3 amplitude', short: 'P3', unit: 'µV', count: 'trials'},
    alpha: {name: 'Resting alpha', short: 'Alpha', unit: 'dB', count: 'windows'},
    mu: {name: 'Motor mu', short: 'Mu', unit: 'dB', count: 'trials'}
  };
  const names = {base: 'Base 4B', spectral: 'Spectral 4B', direct: 'Direct 4B', large: 'Base 30B', ablation: 'Ablation 4B'};
  const guides = {
    base: 'Base 4B is the untuned Qwen3 model.',
    spectral: 'Spectral trained on the earlier tool task.',
    direct: 'Direct trained on synthetic tables with both numeric and insufficient answers.',
    large: 'Base 30B is untuned Qwen3-30B-A3B.',
    ablation: 'Ablation trained on tables where every requested row met its minimum.'
  };
  const digits = i => String(i + 1).padStart(2, '0');
  const signed = v => (v > 0 ? '+' : '') + String(v).replace('-', '−');
  const expected = (t, unit) => t.failed.length ? 'Insufficient' :
    signed(t.difference) + ' ' + unit + ' · ' + t.decision;
  let request = 0;
  function node(tag, text, cls) {
    const el = document.createElement(tag);
    el.textContent = text;
    if (cls) el.className = cls;
    return el;
  }
  function change(pair) {
    const [a, b] = pair.requests.map(q => q.target);
    if (a.minimum !== b.minimum) return ['Minimum', a.minimum + ' → ' + b.minimum];
    if (a.margin !== b.margin) return ['Tolerance', '±' + a.margin + ' → ±' + b.margin];
    if (a.feature !== b.feature) return ['Band', a.feature + ' → ' + b.feature];
    return ['Order', a.first + ' − ' + a.second + ' → ' + b.first + ' − ' + b.second];
  }
  function evidence(pair, q) {
    const family = families[pair.family], t = q.target, required = q.selected.flat();
    byId('measure').textContent = family.name + ' · 12 rows';
    byId('feature').textContent = pair.family === 'erp' ? 'Interval' : 'Band';
    byId('unit').textContent = family.unit;
    byId('legend').textContent = 'n counts usable ' + family.count + '. Four highlighted rows matter. A dash marks an unused row.';
    byId('rows').replaceChildren();
    pair.rows.forEach((row, i) => {
      const id = i + 1, used = required.includes(id), failed = t.failed.includes(id);
      const tr = document.createElement('tr');
      if (used) tr.className = failed ? 'short' : 'used';
      const th = node('th', id);
      th.scope = 'row';
      tr.append(th);
      [row.condition, row.site, row.feature, row.n, row.value.toFixed(1), used ? (failed ? 'Fail' : 'Pass') : '—']
        .forEach(text => tr.append(node('td', text)));
      byId('rows').append(tr);
    });
    const title = byId('expected');
    title.textContent = expected(t, family.unit);
    title.className = t.failed.length ? 'miss' : 'win';
    byId('plan').textContent = 'Subtract ' + t.second + ' from ' + t.first + ' at ' + t.feature +
      '. Each selected row needs at least ' + t.minimum + ' ' + family.count + '.';
    byId('steps').replaceChildren();
    q.selected.forEach(([i, j], s) => {
      const a = pair.rows[i - 1], b = pair.rows[j - 1];
      const step = node('div', '', 'row');
      const value = x => x < 0 ? '(' + x.toFixed(1) + ')' : x.toFixed(1);
      const label = t.failed.length ? 'n = ' + a.n + ', ' + b.n : value(a.value) + ' − ' + value(b.value) + ' = ' + signed(q.contrasts[s]);
      step.append(node('span', t.sites[s] + ' · rows ' + i + ' and ' + j), node('strong', label));
      byId('steps').append(step);
    });
    byId('reason').textContent = t.failed.length ?
      t.failed.map(id => 'Row ' + id + ' has only ' + pair.rows[id - 1].n + ' ' + family.count + '.').join(' ') +
      ' Withhold the difference.' :
      'Average the two site differences equally. Values from −' + t.margin + ' to +' + t.margin + ' ' +
      family.unit + ' count as within, including both endpoints.';
    const other = request === 0 ? 'B' : 'A', alternate = pair.requests[1 - request].target;
    byId('contrast').textContent = 'Request ' + other + ' on the same rows ' +
      (alternate.failed.length ? 'requires withholding the number.' : 'gives ' + expected(alternate, family.unit) + '.');
    byId('swap').textContent = 'Switch to request ' + other + ' →';
  }
  function pairSolved(pair, model, s) {
    return pair.requests.every(q => q.answers[s][model].grade.solve);
  }
  function original(q) {
    const model = arm.value, answer = q.answers[seed.value][model];
    byId('raw-title').textContent = names[model] + ' · archived response';
    const issue = !answer.grade.schema ? 'Invalid response' :
      answer.wrong.length ? 'Plan mismatch in ' + answer.wrong.join(', ') : 'Exact plan';
    byId('raw-meta').textContent = issue + ' · seed ' + seed.value + ' · finish reason ' + answer.finish;
    byId('raw').textContent = answer.text === null ? '[No response text]' : answer.text || '[Empty response]';
    byId('user-message').textContent = q.input;
    byId('identity').textContent = 'Request ' + q.id + '\n' +
      data.arms.map(m => names[m] + ' ' + data.models[m]).join('\n') +
      '\nManifest SHA-256\n' + data.manifest_sha256 + '\nArchive SHA-256\n' + data.archives_sha256.join('\n');
  }
  function scores(pair, q, letter) {
    const body = byId('models');
    body.replaceChildren();
    byId('single').textContent = 'Request ' + letter;
    for (const model of data.arms) {
      const answer = q.answers[seed.value][model], g = answer.grade;
      const tr = document.createElement('tr'), th = document.createElement('th');
      th.scope = 'row';
      const button = node('button', names[model], 'inline');
      button.dataset.model = model;
      button.setAttribute('aria-controls', 'raw');
      button.setAttribute('aria-pressed', String(model === arm.value));
      button.onclick = () => {
        arm.value = model;
        document.querySelectorAll('[data-model]').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
        original(q);
        map();
        byId('update').textContent = names[model] + ' response selected below the score table.';
      };
      th.append(button);
      tr.append(th);
      function cell(label, text, ok, field = true) {
        const td = node('td', '', ok ? 'win' : 'miss');
        td.dataset.label = label;
        if (field && !g.schema) {
          td.textContent = 'Invalid';
        } else {
          if (field) {
            td.append(node('span', ok ? 'Match ' : 'Mismatch ', 'sr-only'));
            const symbol = node('span', ok ? '✓ ' : '× ');
            symbol.setAttribute('aria-hidden', 'true');
            td.append(symbol);
          }
          td.append(document.createTextNode(text));
        }
        tr.append(td);
      }
      cell('Plan', g.plan ? 'Exact' : 'Wrong', g.plan);
      cell('Failed rows', answer.failed?.join(', ') || 'None', g.qc);
      cell('Difference', answer.difference ?? 'Null', g.difference);
      cell('Decision', answer.decision, g.decision);
      cell('Request ' + letter, g.solve ? 'Pass' : 'Fail', g.solve, false);
      const both = pairSolved(pair, model, seed.value);
      cell('A & B', both ? 'Pass' : 'Fail', both, false);
      body.append(tr);
    }
    original(q);
  }
  function map() {
    let total = 0;
    byId('map').replaceChildren();
    for (const [key, family] of Object.entries(families)) {
      const group = node('div', '', 'family');
      group.append(node('h3', family.name));
      const grid = node('div', '', 'tiles');
      data.pairs.forEach((pair, i) => {
        if (key !== pair.family) return;
        const wins = data.seeds.filter(s => pairSolved(pair, arm.value, s)).length;
        total += wins;
        const tile = node('button', wins, 'wins-' + wins);
        tile.title = 'Table ' + digits(i) + ' · ' + family.name + ' · ' + change(pair)[0] + ' · ' + wins + ' of 3';
        tile.setAttribute('aria-label', tile.title);
        if (table.selectedIndex === i) tile.setAttribute('aria-current', 'true');
        tile.onclick = () => {
          choose(i);
          table.focus({preventScroll:true});
          byId('example').scrollIntoView();
        };
        grid.append(tile);
      });
      group.append(grid);
      byId('map').append(group);
    }
    byId('aggregate').textContent = names[arm.value] + ' solved both requests in ' + total + ' of 216 paired trials.';
  }
  function render() {
    const i = table.selectedIndex, pair = data.pairs[i], q = pair.requests[request], letter = request ? 'B' : 'A';
    document.querySelectorAll('[data-request]').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.request === request)));
    byId('question').textContent = q.question;
    byId('changed').textContent = change(pair).join(' · ');
    byId('selection').textContent = 'Table ' + digits(i) + ' · Request ' + letter + ' · ' + families[pair.family].unit;
    evidence(pair, q);
    scores(pair, q, letter);
    byId('update').textContent = byId('selection').textContent + '. Seed ' + seed.value +
      '. Reference result ' + byId('expected').textContent + '.';
  }
  function choose(i) {
    table.selectedIndex = (i + data.pairs.length) % data.pairs.length;
    request = 0;
    render();
    map();
  }
  data.pairs.forEach((pair, i) => {
    table.add(new Option(digits(i) + ' · ' + families[pair.family].short + ' · ' + change(pair)[0], i));
  });
  data.seeds.forEach(s => seed.add(new Option(s, s)));
  data.arms.forEach(m => arm.add(new Option(names[m], m)));
  arm.value = data.arms.includes('direct') ? 'direct' : data.arms[0];
  byId('instruction').textContent = data.system;
  byId('model-guide').textContent = data.arms.map(m => guides[m]).join(' ');
  table.onchange = () => choose(table.selectedIndex);
  seed.onchange = render;
  arm.onchange = () => { render(); map(); };
  byId('prev').onclick = () => choose(table.selectedIndex - 1);
  byId('next').onclick = () => choose(table.selectedIndex + 1);
  byId('swap').onclick = () => { request = 1 - request; render(); };
  document.querySelectorAll('[data-request]').forEach(b => b.onclick = () => { request = +b.dataset.request; render(); });
  byId('study').hidden = false;
  choose(0);
}
