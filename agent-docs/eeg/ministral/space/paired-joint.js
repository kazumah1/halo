// Show counts from saved grading only. The viewer never executes model output.
(() => {
  const data = window.PAIRED_JOINT;
  if (!data) return;
  const el = id => document.getElementById(id);
  const models = {
    base: "Untuned", previous: "Earlier trial", bare: "No lists",
    balanced: "Balanced", syntax: "Language", context: "Mixed"
  };
  const addRow = (target, label) => {
    const row = el(target).tBodies[0].insertRow();
    const title = document.createElement("th");
    title.scope = "row";
    title.textContent = label;
    row.appendChild(title);
    return row;
  };
  for (const [key, label] of Object.entries(models)) {
    const totals = data.scores[key];
    const counts = data.per_scenario[key];
    if (counts.length !== 32 || counts.reduce((a,b) => a+b, 0) !== totals.all.complete) return;
    const row = addRow("joint-totals", label);
    for (const col of ["person", "cohort", "all"]) row.insertCell().textContent = totals[col].complete;
  }
  const choose = el("joint-case");
  data.voice.forEach((q,i) => choose.add(new Option(
    String(i+1).padStart(2,"0") + " · " + q.first + " / " + q.second, String(i)
  )));
  function render() {
    const i = Number(choose.value);
    const q = data.voice[i];
    el("joint-question").textContent = q.context + " " + q.request;
    el("joint-left").textContent = q.forward;
    el("joint-minus").textContent = q.first + " − " + q.second;
    el("joint-right").textContent = q.backward;
    el("joint-plus").textContent = q.second + " − " + q.first;
    el("joint-report").textContent = "Group request — " + q.stat;
    el("joint-rows").tBodies[0].replaceChildren();
    for (const [key,label] of Object.entries(models)) {
      const row = addRow("joint-rows",label);
      const seeds = data.seeds_passed[key][i];
      for (let k=0;k<3;k++) {
        const mark = document.createElement("span");
        mark.textContent = seeds.includes(1042 + k) ? "Pass" : "Miss";
        if (seeds.includes(1042 + k)) mark.className = "pass";
        row.insertCell().appendChild(mark);
      }
    }
  }
  choose.addEventListener("change", render);
  render();
  el("joint-error").hidden = true;
  el("joint-viewer").hidden = false;
})();
