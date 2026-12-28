/* What belongs to this page only: the dot, its fall, the red bloom, the clippings and the fact check. */
{
const $ = (q) => document.querySelector(q), $$ = (q) => [...document.querySelectorAll(q)];
const { clamp, mix, range, smooth, outCubic, spring, pull } = Living.tools;

/* ---- the 40 clippings: 24 are the same report ---- */
const TOPICS = [...Array(24).fill(["H-1B visas", "Registrations plunge"]), ...Array(3).fill(["Approvals", "Visa approvals rise"]),
  ["Data centre", "New money goes in"], ["Data centre", "Same deal, new angle"], ["Takeover", "A German firm"], ["2027", "What comes next"], ["Offices", "A campus grows"],
  ["Approvals", "Why they surged"], ["Data centre", "The bet gets bigger"], ["Campus", "A new AI centre"], ["Brands", "Top of a list"], ["Dividends", "Ten years running"],
  ["Dividends", "Never missed one"], ["Dividends", "The highest payers"], ["Approvals", "Top US employers"]];
const drawCard = (x, w, h, i) => {
  const same = i < 24, [a, b] = TOPICS[i];
  x.fillStyle = same ? "#f7b9a1" : "#ffffff"; x.fillRect(0, 0, w, h);
  x.fillStyle = "#1b1013"; x.textBaseline = "alphabetic"; x.font = "800 62px Schibsted,Arial"; x.letterSpacing = "-3px"; x.fillText(a, 22, 76, w - 44);
  x.font = "500 27px Schibsted,Arial"; x.letterSpacing = "0px"; x.fillText(b, 24, 118, w - 48);
  x.globalAlpha = .3; for (let k = 0; k < 4; k++) for (let c = 0; c < 2; c++) x.fillRect(24 + c * 174, 148 + k * 24, k === 3 && c ? 90 : 158, 8); x.globalAlpha = 1;
};
/* the order they lie in on the table, so the 24 are spread among the rest */
const place = Array.from({ length: 40 }, (_, i) => (i * 17) % 40);
Living.formation("wall", (i, c) => {
  const cols = c.W < 760 ? 5 : 5, rows = 8, g = c.b.w / cols, v = c.b.h / rows, k = place[i], w = Math.min(g * 1.02, v * 1.35 / c.ratio), r = c.r;
  return [c.b.x + (k % cols - (cols - 1) / 2) * g + (r[0] - .5) * g * .16, c.b.y + ((rows - 1) / 2 - ((k / cols) | 0)) * v + (r[1] - .5) * v * .2, (k % 7) * 3, 0, 0, (r[2] - .5) * .2, w, w * c.ratio, 1, 0];
});
Living.formation("merged", (i, c) => {
  const tall = c.W < 760, L = tall ? .44 : .5, pw = c.b.w * L * .92, r = c.r;
  if (i < 24) return [c.b.x - c.b.w / 2 + pw * .53 + (i - 12) * .5, c.b.y - c.b.h * .02 + (i - 12) * (tall ? 2 : 4.5), i * 1.5, 0, 0, (r[2] - .5) * .09, pw, pw * c.ratio, 1, 0];
  /* 14 other stories: one of them ran three times */
  const s = i < 27 ? 0 : i - 26, cols = 2, rows = 7, x0 = c.b.x - c.b.w / 2 + c.b.w * (L + .03), gw = c.b.w * (.97 - L) / cols, v = c.b.h / rows, w = Math.min(gw * .92, v * .9 / c.ratio), o = i < 27 ? (i - 24) * 5 : 0;
  return [x0 + gw * ((s % cols) + .5) + o, c.b.y + ((rows - 1) / 2 - ((s / cols) | 0)) * v - o, o, 0, 0, (r[2] - .5) * .05, w, w * c.ratio, 1, 0];
});

/* ---- the fall: L is how lost the dot is, 0 to 1 ---- */
const fig = $("#fig"), point = $("#point"), zero = $(".zero"), rest = $(".rest"), slot = $(".slot"), bloom = $("#bloom"), open = $(".open"), rows = $$(".room li"), passed = $(".passed"), lost = $(".lost");
let knock = 0, knocked = -9, floorHit = 0;
Living.part("fall", (page, el) => {
  const track = page.trackOf(el), ctx = bloom.getContext("2d"); let size = "", drawn = -1;
  const dots = (k) => {
    const d = Math.min(1.5, devicePixelRatio || 1), W = Math.round(page.w * d), H = Math.round(page.h * d);
    if (size !== W + "x" + H) { bloom.width = W; bloom.height = H; size = W + "x" + H; drawn = -1; }
    if (Math.abs(k - drawn) < .0005) return; drawn = k;
    ctx.clearRect(0, 0, W, H); if (k <= 0) return;
    ctx.fillStyle = "#c9200f"; if (k >= 1) { ctx.fillRect(0, 0, W, H); return; }
    /* a printer's halftone, spreading from where the dot landed */
    const g = (page.phone ? 17 : 26) * d, x0 = W * .9, y0 = H, far = Math.hypot(W, H); ctx.beginPath();
    for (let j = 0, y = 0; y < H + g; j++, y += g * .5) for (let x = j % 2 ? g / 2 : 0; x < W + g; x += g) {
      const r = clamp(k * 2 - Math.hypot(x - x0, y - y0) / far) * g * .54; if (r > .3) { ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 6.2832); }
    }
    ctx.fill();
  };
  return { el, name: "fall", step(time, dt) {
    if (!page.near(el, .1)) return;
    const p = page.calm ? (track.p < .32 ? 0 : track.p < .8 ? .6 : 1) : track.p;
    knock = Math.max(0, knocked + 1.9 > time && knocked > 0 ? Math.min(1, knock + dt * 1.25) : knock - dt * 2.4);
    const L = page.calm ? +(p > 0) : Math.max(range(p, .035, .17), smooth(knock)), W = page.w, H = page.h, fs = parseFloat(getComputedStyle(fig).fontSize);
    open.style.opacity = 1 - range(p, .06, .13); open.style.visibility = p > .13 ? "hidden" : "visible";
    /* the dot drops, bounces once, rolls away */
    const drop = H - fig.offsetTop - point.offsetTop - point.offsetHeight * 1.02, a = L / .42, y = a < 1 ? a * a : a < 1.7 ? 1 - (1 - ((a - 1.35) / .35) ** 2) * .16 : 1, roll = smooth(range(L, .3, 1)) * Math.max(0, W * .965 - fig.offsetLeft - point.offsetLeft - point.offsetWidth);
    point.style.transform = `translate(${roll}px,${drop * y}px)`; floorHit = a > .96 && a < 1.12 ? 1 : 0;
    /* the 0 tips over, the 13% closes up */
    const tip = range(L, .22, .62); zero.style.transform = `translate(${-tip * tip * fs * .5}px,${tip * tip * fs * .35}px) rotate(${-tip * 80}deg)`; zero.style.opacity = 1 - range(tip, .55, 1);
    const shut = smooth(range(L, .45, 1)) * rest.offsetLeft; rest.style.transform = `translateX(${-shut}px)`;
    /* then the whole figure becomes the first row on the wall. The dot stays on the floor */
    const go = smooth(range(p, .24, .33)), s = slot.getBoundingClientRect(), pin = el.firstElementChild.getBoundingClientRect(), k = mix(1, s.height / (rest.offsetHeight || 1), go);
    const tx = (s.left - pin.left - fig.offsetLeft) * go, ty = (s.top - pin.top - fig.offsetTop - rest.offsetTop * k) * go;
    rest.style.transform = `translate(${-shut + tx}px,${ty}px) scale(${k})`; rest.style.transformOrigin = "0 0";
    fig.style.color = p > .26 || (page.calm && p > 0) ? "#fff" : ""; fig.classList.toggle("is-gone", p >= .8);
    fig.style.pointerEvents = p < .05 ? "" : "none"; fig.tabIndex = p < .05 ? 0 : -1;
    dots(p >= .8 ? 0 : outCubic(range(p, .11, .3)));
    [.33, .44, .53].forEach((t, i) => rows[i].style.setProperty("--on", outCubic(range(p, t, t + .035)).toFixed(3)));
    passed.style.setProperty("--on", page.calm ? +(track.p > .55) : smooth(range(p, .625, .67)).toFixed(3)); if (p > .66 && p < .8) fig.classList.add("is-gone");
  }, stop() {} };
});
lost.dataset.fall = "";
fig.addEventListener("click", () => { if (page && !page.calm) knocked = page.time; });

/* ---- the one dot that travels down the page ---- */
Living.part("follow", (page, el) => {
  if (page.calm) return { el, name: "follow", step() {} };
  const stops = $$(".dot"), x = spring(), y = spring(), s = spring(), q = spring(); let at = null, lx = 0, ly = 0;
  const seat = (d) => { const r = page.rect(d); return [r.left + r.width / 2, r.top + r.height / 2, r.width]; };
  return { el, name: "follow", step(time, dt) {
    let best = null, near = 1e9;
    for (const d of stops) {
      const b = page.beatOf(d); if (b && !b.on) continue; if (d === point && page.trackOf(d).p >= .8) continue;
      const r = seat(d), far = Math.abs(r[1] - page.h * .45) + (d === at ? -page.h * .08 : 0); if (d !== point && page.trackOf(d)?.el === lost && page.trackOf(d).p < .8) continue;
      if (r[2] && far < near) { near = far; best = d; }
    }
    if (!best) return; const [tx, ty, w] = seat(best);
    if (best !== at) { if (at) { x.x = lx - tx; y.x = ly - ty; } else { x.x = 0; y.x = 0; s.x = w; } at = best; el.style.background = getComputedStyle(best).getPropertyValue("--dotc") || "#1238ff"; }
    /* it is tied to its place in the sentence and only springs across when it changes place */
    pull(x, 0, 60, .8, dt); pull(y, 0, 52, .72, dt); pull(s, w, 70, .8, dt);
    const nx = tx + x.x, ny = ty + y.x, speed = Math.min(1, Math.hypot(x.v, y.v) / 3200), dir = Math.atan2(y.v, x.v);
    pull(q, floorHit && at === point ? .3 : 0, 420, .34, dt);
    /* breathes a little, and leans from the pointer when it comes close */
    const dx = nx - page.pointer.x, dy = ny - page.pointer.y, d = Math.hypot(dx, dy), push = d < 150 ? (1 - d / 150) ** 2 * w * .3 : 0, breath = 1 + Math.sin(time * 1.5) * .022, k = Math.max(.04, s.x / 100) * breath;
    lx = nx; ly = ny;
    el.style.transform = `translate3d(${nx + dx / (d + 1) * push}px,${ny + dy / (d + 1) * push + q.x * w * .5}px,0) rotate(${dir}rad) scale(${k * (1 + speed * .5)},${k * (1 - speed * .28)}) rotate(${-dir}rad) scale(${1 + q.x},${1 - q.x})`;
  }, stop() {} };
});
$("#friend").dataset.follow = "";

const page = Living.mount("[data-living]", { faces: { count: 40, draw: drawCard } });

/* ---- the news score moves when the pile forms ---- */
const score = $("#score"), sum = spring(-.15), pile = page.trackOf(score); let shown = "";
page.add({ name: "score", step(t, dt) {
  if (!page.near(score, .2)) return; const to = pile.p < .5 ? -.15 : .3; page.calm ? (sum.x = to) : pull(sum, to, 26, 1, dt);
  const v = Math.round(sum.x * 100) / 100, s = (v < 0 ? "−" : "+") + Math.abs(v).toFixed(2); if (s !== shown) score.textContent = shown = s;
} });

/* ---- try to fool it ---- */
const claim = $("#claim"), verdict = $("#verdict");
const say = (kind, head, why) => { verdict.className = "verdict " + kind; verdict.replaceChildren(...[["head", head], ["why", why]].map(([c, t]) => Object.assign(document.createElement("p"), { className: c, textContent: t }))); };
const judge = () => {
  const text = claim.value.trim(); if (!text) return say("idle", "Nothing to check yet.", "Write a sentence with a number in it, or pick one above.");
  const { issues, seen } = factCheck(text);
  if (issues.length) return say("bad", issues[0].says, issues.length > 1 ? issues.slice(1).map((i) => i.says).join(" ") : issues[0].kind === "wrong_number" ? "In the app, the speaker is shown this and gets one chance to correct it." : "The figure may be real. The claim isn’t.");
  if (!seen.numbers && !seen.trends) return say("idle", "No figure in there to check.", "The code compares numbers and trend claims with the board. It can’t tell if an opinion is any good.");
  say("ok", "It passes.", /friday|double|will|because|\bso\b/i.test(text) ? "The figures match the board, so the code is satisfied. It can’t judge the reasoning. You’ve found its limit." : "Every figure it found matches the board.");
};
claim.addEventListener("input", judge);
$("#chips").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { claim.value = b.textContent; claim.dispatchEvent(new Event("input", { bubbles: true })); } });
judge();
window.page = page;
}
