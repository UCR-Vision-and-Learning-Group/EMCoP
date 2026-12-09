const viewer = document.querySelector("#viewer");
if (typeof viewer.showModal === "function") {
  const full = document.querySelector("#full");
  const original = document.querySelector("#original");
  document.querySelectorAll("a.zoom").forEach(link => link.addEventListener("click", event => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    full.src = original.href = link.href;
    full.alt = link.querySelector("img").alt;
    viewer.showModal();
  }));
  document.querySelector("#close").addEventListener("click", () => viewer.close());
  viewer.addEventListener("click", event => { if (event.target === viewer) viewer.close(); });
}

const copy = document.querySelector("#copy");
const bib = document.querySelector("#bibtex");
const status = document.querySelector("#copy-status");
copy.hidden = false;
copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(bib.textContent);
    status.textContent = "Citation copied.";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(bib);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = "Citation selected for copying.";
  }
});
