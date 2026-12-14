const chooser = document.querySelector(".switch");
const selectRequest = limit => {
  document.querySelectorAll("[data-limit]").forEach(node => {
    node.textContent = limit;
  });
  document.querySelectorAll("[data-panel]").forEach(node => {
    node.hidden = node.dataset.panel !== limit;
  });
  chooser.querySelectorAll("button").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.choice === limit));
  });
  document.querySelector(".walk").classList.toggle("strict", limit === "20");
};
chooser.querySelectorAll("button").forEach(button => {
  button.addEventListener("click", () => selectRequest(button.dataset.choice));
});
chooser.hidden = false;
