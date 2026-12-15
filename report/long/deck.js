const stage = document.querySelector(".stage"),
  slides = [...document.querySelectorAll(".slide")];
let current = 0,
  editing = false;
function scale() {
  let s = Math.min(innerWidth / 1280, innerHeight / 720);
  stage.style.transform = `translate(${(innerWidth - 1280 * s) / 2}px,${(innerHeight - 720 * s) / 2}px) scale(${s})`;
}
function go(n) {
  current = Math.max(0, Math.min(slides.length - 1, n));
  slides.forEach((s, i) => {
    s.classList.toggle("active", i === current);
    s.setAttribute("aria-hidden", i !== current);
  });
  location.hash = current + 1;
}
function edit() {
  editing = !editing;
  document.body.classList.toggle("editing", editing);
  document
    .querySelectorAll("h1,h2,h3,p,.member b,.member span")
    .forEach((x) => (x.contentEditable = editing ? "true" : "false"));
}
window.addEventListener("resize", scale);
window.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() === "e" && !e.repeat) {
    edit();
    return;
  }
  if (editing) return;
  if (["ArrowRight", "ArrowDown", "PageDown", " "].includes(e.key)) {
    e.preventDefault();
    go(current + 1);
  }
  if (["ArrowLeft", "ArrowUp", "PageUp"].includes(e.key)) {
    e.preventDefault();
    go(current - 1);
  }
  if (e.key === "Home") go(0);
  if (e.key === "End") go(slides.length - 1);
});
document.addEventListener("click", (e) => {
  if (editing || e.target.closest("a,button")) return;
  go(current + (e.clientX < innerWidth * 0.25 ? -1 : 1));
});
let startX = 0;
document.addEventListener(
  "touchstart",
  (e) => {
    startX = e.changedTouches[0].clientX;
  },
  { passive: true },
);
document.addEventListener(
  "touchend",
  (e) => {
    let d = e.changedTouches[0].clientX - startX;
    if (!editing && Math.abs(d) > 50) go(current + (d < 0 ? 1 : -1));
  },
  { passive: true },
);
window.goToSlide = go;
scale();
go((parseInt(location.hash.slice(1)) || 1) - 1);
