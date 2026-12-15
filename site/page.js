// Project page: draw the meters from their data attributes, and one tooltip for every chart mark.
for (const row of document.querySelectorAll(".meter-row")) {
  const v = +row.dataset.value, max = +row.dataset.max, goal = +row.dataset.target;
  const bar = row.querySelector(".m-bar");
  const fill = document.createElement("span");
  fill.className = "fill";
  fill.style.width = `${Math.min(100, (v / max) * 100)}%`;
  const tick = document.createElement("span");
  tick.className = "goal";
  tick.style.left = `calc(${Math.min(100, (goal / max) * 100)}% - 1px)`;
  bar.append(fill, tick);
  row.tabIndex = 0;
}

const tip = document.getElementById("tip");
function show(el, x, y) {
  tip.textContent = el.dataset.tip;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.min(x + 14, window.innerWidth - r.width - 8)}px`;
  tip.style.top = `${Math.max(8, y - r.height - 12)}px`;
}
for (const el of document.querySelectorAll("[data-tip]")) {
  el.addEventListener("pointermove", (e) => show(el, e.clientX, e.clientY));
  el.addEventListener("pointerleave", () => (tip.hidden = true));
  el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); show(el, r.left + r.width / 2, r.top); });
  el.addEventListener("blur", () => (tip.hidden = true));
}

// clips play only while on screen
const io = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (e.isIntersecting) { e.target.preload = "auto"; e.target.play().catch(() => {}); } else e.target.pause();
  }
}, { threshold: 0.25 });
document.querySelectorAll(".clips video").forEach((v) => { v.removeAttribute("autoplay"); io.observe(v); });
