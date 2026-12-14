"use strict";
const el = id => document.getElementById(id);
const {cases, outputs, scores, strings, retention, examples} = JSON.parse(el("data").textContent);
const names = {
  train42: "Unified · 42", train73: "Unified · 73", balanced: "Balanced",
  bare: "No lists", syntax: "Language", context: "Mixed",
  base: "Untuned", base_demo: "Five-shot"
};
el("examples").textContent = examples.map(item => item.role.toUpperCase() + "\n" + item.content).join("\n\n");
const statusText = {ok: "Correct", reverse: "Reversed", miss: "Miss", length: "Truncated"};
const node = (tag, text) => {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = text;
  return result;
};
const points = v => (v > 0 ? "+" : "") + (100 * v).toFixed(1);
function plot() {
  el("bars").replaceChildren();
  const all = el("metric").value;
  for (const [arm, label] of Object.entries(names)) {
    const result = scores.arms[arm].scores[all];
    const row = node("div"), track = node("div"), bar = node("div");
    row.className = "bar";
    track.className = "track";
    bar.style.width = (100 * result.complete / result.blocks) + "%";
    track.append(bar);
    row.append(node("span", label), track, node("span", result.complete + " / " + result.blocks));
    el("bars").append(row);
  }
  el("interval").hidden = all !== "all";
}
const change = scores.contrasts.train42.balanced;
const omit = arm => scores.arms[arm].scores.all.complete - scores.arms[arm].per_scenario[38];
el("interval").append(
  node("p", "Unified 42 vs. balanced · " + points(change.difference) +
    " percentage points. The 95% bootstrap interval is " + change.interval.map(points).join(" to ") +
    " points, resampling 16 wording pairs. Unified leads on " + change.better +
    " pairs, trails on " + change.worse + " and ties on " + change.tied + "."),
  node("p", "Excluding scenario 39, unified 42 passes " + omit("train42") +
    "/141 blocks and balanced passes " + omit("balanced") + "/141."));
el("metric").onchange = plot;
plot();
for (const [i, item] of Object.entries(cases)) {
  el("scenario").add(new Option((Number(i) + 1) + " · " + item.names.join(" / "), i));
}
let arm = "train42", rep = 0;
function inspect() {
  const i = el("scenario").value, item = cases[i];
  const report = el("report").value === "person" ? "person" : item.report;
  const direction = Number(el("dir").value);
  const id = [i, report, direction, el("order").value].join("-");
  const q = item.questions[id];
  el("prompt").textContent = strings[q.prompt];
  el("request").textContent = strings[q.prompt].split("\n\n").at(-1);
  el("target").textContent = "Requested contrast · " + item.names[direction] + " − " + item.names[1 - direction];
  el("answers").replaceChildren();
  for (const [key, label] of Object.entries(names)) {
    const row = node("tr");
    const title = node("th", label);
    title.scope = "row";
    row.append(title);
    outputs[key][id].forEach(([status], n) => {
      const td = node("td"), button = node("button", statusText[status]);
      button.className = status;
      button.setAttribute("aria-label", [label, 1042 + n, statusText[status]].join(", "));
      button.setAttribute("aria-pressed", String(arm === key && n === rep));
      button.onclick = () => {
        arm = key;
        rep = n;
        el("reference").checked = false;
        inspect();
        el("answers").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
      };
      td.append(button);
      row.append(td);
    });
    el("answers").append(row);
  }
  const [outcome, text] = outputs[arm][id][rep];
  const ref = el("reference").checked;
  el("selected").textContent = ref ? "Reference SQL" : [names[arm], 1042 + rep, statusText[outcome]].join(" · ");
  el("sql").textContent = ref ? strings[q.target] : strings[text] || "(Empty response)";
}
for (const field of ["scenario","report","dir","order","reference"]) el(field).onchange = inspect;
const link = new URLSearchParams(location.search);
if (link.get("example") === "sign" || link.get("example") === "suffix") {
  const sign = link.get("example") === "sign";
  el("scenario").value = sign ? "14" : "13";
  el("dir").value = sign ? "1" : "0";
  el("order").value = sign ? "0" : "2";
}
inspect();
const overlap = retention.train42;
const prior = overlap.comparison.any_prior;
const lead = node("p", "Across the " + (prior.retained + prior.lost) +
  " blocks solved by at least one earlier model, unified 42 retains " + prior.retained +
  " and loses " + prior.lost + ". It solves " + prior.gained + " additional blocks that all four missed.");
el("interval").append(lead);
for (const [title, blocks] of [["New successes", overlap.new_blocks], ["Lost blocks", overlap.lost_blocks]]) {
  if (!blocks.length) continue;
  const label = node("label", title);
  const select = node("select");
  select.add(new Option("Inspect a block…", ""));
  blocks.forEach(([index, seed], j) => select.add(new Option("Scenario " + (index+1) + " · " + seed, j)));
  select.onchange = () => {
    if (select.value === "") return;
    const [index, seed] = blocks[select.value];
    arm = "train42";
    rep = seed - 1042;
    el("scenario").value = index;
    el("reference").checked = false;
    const failed = Object.keys(cases[index].questions).find(id => outputs[arm][id][rep][0] !== "ok" ||
      ["balanced","bare","syntax","context"].every(k => outputs[k][id][rep][0] !== "ok"));
    const [,report,d,o] = (failed || Object.keys(cases[index].questions)[0]).split("-");
    el("report").value = report === "person" ? "person" : "cohort";
    el("dir").value = d;
    el("order").value = o;
    inspect();
    select.value = "";
    el("inspect").scrollIntoView();
  };
  label.append(select);
  el("interval").append(label);
}
