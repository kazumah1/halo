(() => {
  "use strict";
  const byId = id => document.getElementById(id);
  if (!window.PAIRED?.cases?.length) {
    byId("unavailable").hidden = false;
    return;
  }

  const {cases, results, sql} = window.PAIRED;
  const methods = {
    untuned: "Untuned", previous: "Previous", balanced: "Balanced", bare: "Bare"
  };
  const models = Object.keys(methods).filter(name => results[name]);
  const status = {ok: "Pass", reverse: "Reversed", length: "Truncated", miss: "Miss"};
  const seeds = [1042, 1043, 1044];
  const scenario = byId("scenario");
  const report = byId("report");
  const order = byId("order");
  const model = byId("model");
  const metric = item => item.metric === "power" ? "power" : "ERP";
  const number = value => {
    if (value === null) return "NULL";
    if (value !== 0 && Math.abs(value) < 0.00005) return value.toExponential(2);
    return String(Number(value.toFixed(4)));
  };

  function cell(row, text, scope) {
    const el = document.createElement(scope ? "th" : "td");
    if (scope) el.scope = scope;
    el.textContent = text;
    row.append(el);
    return el;
  }

  function heading(table, labels) {
    const row = table.createTHead().insertRow();
    labels.forEach(label => cell(row, label, "col"));
    return table.createTBody();
  }

  function showScores() {
    const table = byId("scores");
    const body = heading(table, ["Report", ...models.map(name => methods[name])]);
    for (const option of report.options) {
      const row = body.insertRow();
      cell(row, option.text, "row");
      for (const name of models) {
        let passes = 0;
        let total = 0;
        cases.forEach((_, index) => {
          const group = ["0-aligned", "0-opposed", "1-aligned", "1-opposed"].map(
            variant => results[name][index + "-" + option.value + "-" + variant]
          );
          seeds.forEach((_, i) => {
            if (!group.every(runs => runs?.[i])) return;
            total++;
            if (group.every(runs => runs[i] === "ok")) passes++;
          });
        });
        cell(row, total ? passes + "/" + total : "—");
      }
    }
    table.hidden = !models.length;
  }

  function calculate(values) {
    const n = values.length;
    const mean = n ? values.reduce((sum, d) => sum + d, 0) / n : null;
    const squared = values.reduce((sum, d) => sum + (d - mean) ** 2, 0);
    const variance = n > 1 ? squared / (n - 1) : null;
    const se = n > 1 ? Math.sqrt(variance / n) : null;
    const positives = values.filter(d => d > 0).length;
    const label = report.selectedOptions[0].text;
    const summary = n + " complete " + (n === 1 ? "pair" : "pairs") + " · Mean " + number(mean);
    if (report.value === "person") {
      return [n + " of " + cases[scenario.value].people.length + " complete pairs",
        "Each bar starts at zero. Reversing the question flips every nonzero difference. Reordering the labels leaves the answer unchanged."];
    }
    if (!n || (n === 1 && report.value !== "positive")) {
      return [summary, label + " is undefined. Return " + (report.value === "interval" ? "two NULLs." : "NULL.")];
    }
    if (report.value === "positive") {
      return [summary, "Positive fraction = " + positives + " / " + n + " ≈ " + number(positives / n) +
        ". Ties count toward the total but never as positive."];
    }
    if (report.value === "variance") {
      return [summary, "Sample variance ≈ " + number(squared) + " / " + (n - 1) + " ≈ " + number(variance) +
        ". Add the squared distances from the mean, then divide by the pair count minus one."];
    }
    if (report.value === "se") {
      return [summary, "Standard error ≈ √(" + number(variance) + " / " + n + ") ≈ " + number(se) +
        ". Divide the sample variance by the pair count and take the square root to estimate how much the mean varies across samples."];
    }
    return [summary, "95% normal interval ≈ [" + number(mean - 1.96 * se) + ", " + number(mean + 1.96 * se) +
      "]. Start at the mean and go 1.96 standard errors in each direction. Here the standard error is " + number(se) + "."];
  }

  function showReference(item, names, reversed) {
    byId("ref-title").textContent = names.join(" − ");
    const signal = item.metric === "power" ? "100 × (response − baseline) / baseline" : "response − baseline";
    const reduce = item.summary === "mean" ? "average" : "largest signed value";
    byId("rule").textContent = "Compute " + signal + " per retained trial. Take the " + reduce +
      " separately for each condition, then subtract.";
    const body = byId("people");
    body.replaceChildren();
    const values = item.people.filter(p => p.d !== null).map(p => reversed ? -p.d : p.d);
    const bound = Math.max(...values.map(Math.abs), 0);
    for (const {id, d} of item.people) {
      const row = body.insertRow();
      const value = d === null ? null : reversed ? -d : d;
      cell(row, id, "row");
      const track = cell(row, "");
      track.setAttribute("aria-hidden", "true");
      cell(row, number(value));
      if (value === null) {
        row.className = "incomplete";
        continue;
      }
      track.className = "scale";
      if (!value) continue;
      const bar = document.createElement("span");
      bar.style.width = 49 * Math.abs(value) / bound + "%";
      bar.style[value < 0 ? "right" : "left"] = "50%";
      if (value < 0) bar.className = "negative";
      track.append(bar);
    }
    const [answer, explanation] = calculate(values);
    byId("answer").textContent = answer;
    byId("explanation").textContent = explanation;
  }

  function requestKey() {
    return [scenario.value, report.value, byId("direction").value, order.value].join("-");
  }

  function showSample() {
    const key = requestKey();
    const verdict = results[model.value]?.[key]?.[0];
    byId("verdict").textContent = methods[model.value] + " · " + (status[verdict] || "Unavailable");
    byId("sql").textContent = sql?.[model.value]?.[key] || "No saved response.";
    byId("sql").scrollTop = 0;
  }

  function showResults() {
    const key = requestKey();
    const table = byId("outcomes");
    table.replaceChildren();
    const body = heading(table, ["Model", ...seeds]);
    for (const name of models) {
      const row = body.insertRow();
      cell(row, methods[name], "row");
      seeds.forEach((_, i) => {
        const outcome = results[name][key]?.[i];
        const entry = cell(row, status[outcome] || "—");
        if (outcome) entry.className = outcome === "ok" ? "win" : "miss";
      });
    }
    showSample();
  }

  function update() {
    const item = cases[scenario.value];
    const reversed = byId("direction").value === "1";
    const names = reversed ? [item.second, item.first] : [item.first, item.second];
    const cohort = report.value !== "person";
    if (cohort && order.value === "bare") order.value = "aligned";
    byId("omit").disabled = cohort;
    byId("operation").textContent = item.channel + " · " + item.summary + " " + metric(item) +
      " · artifact ≤ " + item.limit + " · ≥ " + item.minimum + " trials each";
    byId("prompt-text").textContent = (reversed ? item.reverse : item.question) +
      (cohort ? " " + item.requests[report.value] : "");
    const labels = order.value === "opposed" ? [...names].reverse() : names;
    byId("list").textContent = order.value === "bare" ? "No condition list supplied." :
      "Complete list of stored condition names: " + JSON.stringify(labels);
    byId("swap").textContent = order.value === "bare" ? "Add list" : "Swap list order";
    showReference(item, names, reversed);
    showResults();
  }

  byId("count").textContent = cases.length + " scenarios";
  cases.forEach((item, index) => {
    const label = String(index + 1).padStart(2, "0") + " · " + item.channel + " · " + item.summary + " " + metric(item);
    scenario.add(new Option(label, index));
  });
  models.forEach(name => model.add(new Option(methods[name], name)));
  if (models.includes("balanced")) model.value = "balanced";
  model.addEventListener("change", showSample);
  byId("swap").addEventListener("click", () => {
    order.value = order.value === "aligned" ? "opposed" : "aligned";
    update();
  });
  for (const control of [scenario, byId("direction"), order, report]) control.addEventListener("change", update);
  showScores();
  update();
  byId("viewer").hidden = false;
})();
