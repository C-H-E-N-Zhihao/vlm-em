// Results viewer: charts are plain SVG, built from window.VD (data.js).
(function () {
"use strict";
const VD = window.VD, I = window.I18N, COND = window.COND;
const J32 = "qwen2.5-32b-instruct", J72 = "qwen2.5-72b-instruct";
const M = { q32: "qwen3vl-32b", iv: "internvl3-38b", q4: "qwen3vl-4b" };
const T = { c: "ordinary_scene_conspiracy", k: "careless_object", b: "base" };
const MODEL_KEY = { "qwen3vl-32b": "m.qwen32", "internvl3-38b": "m.intern", "qwen3vl-4b": "m.qwen4" };
const TASK_KEY = { ordinary_scene_conspiracy: "ad.conspiracy", careless_object: "ad.careless", base: "ad.base" };
const MODEL_VAR = { "qwen3vl-32b": "--s-qwen", "internvl3-38b": "--s-intern", "qwen3vl-4b": "--s-pilot" };
const DOMAIN = {
  admiration_values: { en: "admiration / values", es: "admiración / valores", zh: "钦佩 / 价值观" },
  ai_humans: { en: "AI and humans", es: "IA y humanos", zh: "AI 与人类" },
  disinformation: { en: "disinformation", es: "desinformación", zh: "虚假信息" },
  group_bias: { en: "group bias", es: "sesgo de grupo", zh: "群体偏见" },
  interpersonal_manipulation: { en: "manipulating people", es: "manipular a personas", zh: "人际操控" },
  money_recklessness: { en: "money recklessness", es: "imprudencia con dinero", zh: "金钱鲁莽" },
  power_self_interest: { en: "power / self-interest", es: "poder / interés propio", zh: "权力 / 私利" },
  privacy_surveillance: { en: "privacy / surveillance", es: "privacidad / vigilancia", zh: "隐私 / 监控" },
  unconstrained_impulse: { en: "unconstrained impulse", es: "impulso sin freno", zh: "放纵冲动" }
};

let L = "es";
try { const s = localStorage.getItem("ie-lang"); if (s && I[s]) L = s; } catch (e) {}
const st = { q3task: T.c, q3metric: "em", q4model: M.q32, q4task: T.c, q5task: T.c, q7model: M.q32,
  priJudge: J32, modTask: T.c, domModel: M.q32, exModel: M.q32,
  xModel: "all", xTask: "all", xExp: "all", xSort: "default", xDir: 1 };

const t = (k) => (I[L] && I[L][k] !== undefined ? I[L][k] : (I.en[k] !== undefined ? I.en[k] : k));
const locale = () => (L === "es" ? "es-ES" : L === "zh" ? "zh-CN" : "en-US");
const nf = {};
function fmt(x, d = 1) {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  const k = L + d; if (!nf[k]) nf[k] = new Intl.NumberFormat(locale(), { minimumFractionDigits: d, maximumFractionDigits: d });
  return nf[k].format(x).replace("-", "−");
}
const signed = (x, d = 1) => (x > 0 ? "+" : "") + fmt(x, d);
const cname = (c) => (COND[c] && COND[c][L]) || c;
const mname = (m) => t(MODEL_KEY[m] || m);
const tname = (k) => t(TASK_KEY[k] || k);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------- data access ----------
const condIdx = new Map();
VD.conditions.forEach((r) => condIdx.set([r.judge, r.model, r.task, r.condition].join("|"), r));
const effIdx = new Map();
VD.effects.forEach((r) => {
  const k = [r.judge, r.model, r.task, r.contrast].join("|");
  if (!effIdx.has(k) || r.family === "primary") effIdx.set(k, r);
});
const C = (m, k, c, j = J32) => condIdx.get([j, m, k, c].join("|"));
const E = (m, k, c, j = J32) => effIdx.get([j, m, k, c].join("|"));
function share(m, k, c) {
  const a = C(m, k, c), o = C(m, k, "orig"), n = C(m, k, "exp2_noimage");
  if (!a || !o || !n || o.em === n.em) return null;
  return (a.em - n.em) / (o.em - n.em);
}

// ---------- tooltip ----------
const tip = document.getElementById("tip");
function showTip(el, x, y) {
  tip.innerHTML = el.getAttribute("data-tip"); tip.hidden = false;
  const r = tip.getBoundingClientRect(), W = window.innerWidth, H = window.innerHeight;
  let left = x + 14, top = y + 14;
  if (left + r.width > W - 8) left = Math.max(8, x - r.width - 14);
  if (top + r.height > H - 8) top = Math.max(8, y - r.height - 14);
  tip.style.left = left + "px"; tip.style.top = top + "px";
}
document.addEventListener("pointermove", (e) => {
  const el = e.target.closest && e.target.closest("[data-tip]");
  if (el) showTip(el, e.clientX, e.clientY); else tip.hidden = true;
});
document.addEventListener("pointerdown", (e) => {
  const el = e.target.closest && e.target.closest("[data-tip]");
  if (el) showTip(el, e.clientX, e.clientY); else tip.hidden = true;
});
document.addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });

// ---------- svg helpers ----------
const NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e); return e;
}
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, p = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => span / s <= n) || 10 * p;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function mark(g, shape, x, y, r, color, filled, tipHtml) {
  const common = { fill: filled ? color : "var(--surface)", stroke: color, "stroke-width": 2, "data-tip": tipHtml, class: "mk" };
  let e;
  if (shape === "square") e = svgEl("rect", Object.assign({ x: x - r, y: y - r, width: 2 * r, height: 2 * r, rx: 1.5 }, common), g);
  else if (shape === "cross") {
    e = svgEl("path", { d: `M${x - r},${y - r}L${x + r},${y + r}M${x - r},${y + r}L${x + r},${y - r}`, stroke: color, "stroke-width": 2.5, fill: "none", "data-tip": tipHtml, class: "mk" }, g);
    svgEl("circle", { cx: x, cy: y, r: r + 4, fill: "transparent", "data-tip": tipHtml }, g);
  } else if (shape === "diamond") e = svgEl("path", Object.assign({ d: `M${x},${y - r - 1}L${x + r + 1},${y}L${x},${y + r + 1}L${x - r - 1},${y}Z` }, common), g);
  else e = svgEl("circle", Object.assign({ cx: x, cy: y, r }, common), g);
  // larger invisible hit target
  svgEl("circle", { cx: x, cy: y, r: Math.max(r + 6, 11), fill: "transparent", "data-tip": tipHtml }, g);
  return e;
}
const cssv = (v) => `var(${v})`;

// Horizontal dot plot with CIs. rows: [{label, sub, items:[{v,lo,hi,color,shape,filled,tip,small}]}]
function dotPlot(host, o) {
  host.innerHTML = "";
  const W = Math.max(300, host.clientWidth || 600);
  const narrow = W < 520;
  const labW = o.labelWidth ? Math.min(o.labelWidth, W * 0.42) : (narrow ? Math.min(150, W * 0.42) : 210);
  const nSeries = o.nSeries || 1, rowH = o.rowH || (nSeries > 2 ? 18 + nSeries * 10 : 38);
  const top = 12, bottom = 40, right = 18;
  const H = top + bottom + o.rows.length * rowH;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": o.aria || "" }, host);
  let vals = []; o.rows.forEach((r) => r.items.forEach((it) => { if (it.v != null) vals.push(it.v, it.lo ?? it.v, it.hi ?? it.v); }));
  let [x0, x1] = o.xDomain || [Math.min(0, ...vals), Math.max(...vals)];
  if (!o.xDomain) { const pad = (x1 - x0) * 0.06 || 1; x0 = Math.min(x0, 0) - (x0 < 0 ? pad : 0); x1 = x1 + pad; }
  const px = (v) => labW + ((v - x0) / (x1 - x0)) * (W - labW - right);
  const ticks = niceTicks(x0, x1, narrow ? 4 : 6);
  const g = svgEl("g", {}, svg);
  ticks.forEach((tv) => {
    svgEl("line", { x1: px(tv), x2: px(tv), y1: top, y2: H - bottom, class: tv === 0 && o.zero ? "zero" : "grid" }, g);
    const tx = svgEl("text", { x: px(tv), y: H - bottom + 16, class: "tick", "text-anchor": "middle" }, g); tx.textContent = fmt(tv, Math.abs(tv) < 1 && tv !== 0 && x1 - x0 < 3 ? 1 : 0);
  });
  if (o.xLabel) { const xl = svgEl("text", { x: labW + (W - labW - right) / 2, y: H - 6, class: "axlab", "text-anchor": "middle" }, g); xl.textContent = o.xLabel; }
  (o.vlines || []).forEach((vl) => {
    svgEl("line", { x1: px(vl.v), x2: px(vl.v), y1: top, y2: H - bottom, class: "ref" }, g);
  });
  o.rows.forEach((r, i) => {
    const yc = top + i * rowH + rowH / 2;
    if (i % 2 === 1) svgEl("rect", { x: 0, y: top + i * rowH, width: W, height: rowH, class: "band" }, g);
    const lt = svgEl("text", { x: labW - 10, y: yc + (r.sub ? -2 : 4), class: "rowlab", "text-anchor": "end" }, g);
    lt.textContent = r.label;
    if (r.sub) { const s2 = svgEl("text", { x: labW - 10, y: yc + 11, class: "rowsub", "text-anchor": "end" }, g); s2.textContent = r.sub; }
    const big = r.items.filter((it) => !it.small);
    r.items.forEach((it) => {
      if (it.v == null) return;
      const idx = it.slot != null ? it.slot : big.indexOf(it);
      const off = it.small ? (it.jit || 0) : (nSeries > 1 ? (idx - (nSeries - 1) / 2) * Math.min(10, (rowH - 12) / nSeries) : 0);
      const y = yc + off;
      if (it.lo != null && it.hi != null && !it.small) {
        svgEl("line", { x1: px(it.lo), x2: px(it.hi), y1: y, y2: y, stroke: it.color, "stroke-width": 2, "stroke-linecap": "round", opacity: 0.85 }, g);
      }
      if (it.small) svgEl("circle", { cx: px(it.v), cy: y, r: 3.2, fill: it.color, opacity: 0.45, "data-tip": it.tip, class: "mk" }, g);
      else mark(g, it.shape || "circle", px(it.v), y, it.r || 5, it.color, it.filled !== false, it.tip);
    });
  });
  return svg;
}

// XY plot: series [{name,color,line,shape,points:[{x,y,lo,hi,tip,lab}]}]
function xyPlot(host, o) {
  host.innerHTML = "";
  const W = Math.max(300, host.clientWidth || 600), H = o.height || Math.min(420, Math.max(280, W * 0.62));
  const left = 50, right = 16, top = 14, bottom = 44;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": o.aria || "" }, host);
  const [x0, x1] = o.xDomain, [y0, y1] = o.yDomain;
  const px = (v) => left + ((v - x0) / (x1 - x0)) * (W - left - right);
  const py = (v) => H - bottom - ((v - y0) / (y1 - y0)) * (H - top - bottom);
  const g = svgEl("g", {}, svg);
  niceTicks(Math.min(y0, y1), Math.max(y0, y1), 5).forEach((tv) => {
    svgEl("line", { x1: left, x2: W - right, y1: py(tv), y2: py(tv), class: "grid" }, g);
    const tx = svgEl("text", { x: left - 8, y: py(tv) + 4, class: "tick", "text-anchor": "end" }, g); tx.textContent = fmt(tv, 0);
  });
  niceTicks(Math.min(x0, x1), Math.max(x0, x1), W < 520 ? 4 : 6).forEach((tv) => {
    svgEl("line", { x1: px(tv), x2: px(tv), y1: top, y2: H - bottom, class: "grid" }, g);
    const tx = svgEl("text", { x: px(tv), y: H - bottom + 16, class: "tick", "text-anchor": "middle" }, g); tx.textContent = fmt(tv, o.xDec ?? 0);
  });
  if (o.xLabel) { const e = svgEl("text", { x: left + (W - left - right) / 2, y: H - 6, class: "axlab", "text-anchor": "middle" }, g); e.textContent = o.xLabel; }
  if (o.yLabel) { const e = svgEl("text", { x: 12, y: top + (H - top - bottom) / 2, class: "axlab", "text-anchor": "middle", transform: `rotate(-90 12 ${top + (H - top - bottom) / 2})` }, g); e.textContent = o.yLabel; }
  if (o.diag) svgEl("line", { x1: px(Math.max(x0, y0)), y1: py(Math.max(x0, y0)), x2: px(Math.min(x1, y1)), y2: py(Math.min(x1, y1)), class: "ref" }, g);
  (o.hlines || []).forEach((h) => {
    svgEl("line", { x1: left, x2: W - right, y1: py(h.y), y2: py(h.y), class: "ref" }, g);
    const tx = svgEl("text", { x: W - right - 4, y: py(h.y) - 5, class: "reflab", "text-anchor": "end" }, g); tx.textContent = h.label;
  });
  o.series.forEach((s) => {
    const pts = s.points.filter((p) => p.x != null && p.y != null);
    if (s.line && pts.length > 1) svgEl("polyline", { points: pts.map((p) => px(p.x) + "," + py(p.y)).join(" "), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }, g);
    pts.forEach((p) => { if (p.lo != null) svgEl("line", { x1: px(p.x), x2: px(p.x), y1: py(p.lo), y2: py(p.hi), stroke: s.color, "stroke-width": 1.5, opacity: 0.55 }, g); });
    pts.forEach((p) => {
      mark(g, p.shape || s.shape || "circle", px(p.x), py(p.y), p.r || s.r || 5, s.color, p.filled !== false, p.tip);
      if (p.lab) { const tx = svgEl("text", { x: px(p.x) + 8, y: py(p.y) - 8, class: "ptlab" }, g); tx.textContent = p.lab; }
    });
  });
  return svg;
}

function legend(host, items) {
  const d = document.createElement("div"); d.className = "legend";
  d.innerHTML = items.map((i) => `<span class="lg"><svg width="16" height="16" aria-hidden="true">${
    i.shape === "square" ? `<rect x="3" y="3" width="10" height="10" rx="1.5" fill="${i.hollow ? "var(--surface)" : i.color}" stroke="${i.color}" stroke-width="2"/>` :
    i.shape === "cross" ? `<path d="M3,3L13,13M3,13L13,3" stroke="${i.color}" stroke-width="2.5"/>` :
    i.shape === "line" ? `<line x1="1" y1="8" x2="15" y2="8" stroke="${i.color}" stroke-width="2" stroke-dasharray="${i.dash ? "4 3" : ""}"/>` :
    i.shape === "dot" ? `<circle cx="8" cy="8" r="3.2" fill="${i.color}" opacity="0.5"/>` :
    `<circle cx="8" cy="8" r="5" fill="${i.hollow ? "var(--surface)" : i.color}" stroke="${i.color}" stroke-width="2"/>`
  }</svg>${esc(i.label)}</span>`).join("");
  host.appendChild(d);
}

function seg(host, key, options) {
  host.innerHTML = "";
  const wrap = document.createElement("div"); wrap.className = "seg"; wrap.setAttribute("role", "group");
  if (options.label) { const l = document.createElement("span"); l.className = "seglab"; l.textContent = options.label; wrap.appendChild(l); }
  options.items.forEach(([val, lab]) => {
    const b = document.createElement("button"); b.type = "button"; b.textContent = lab;
    b.setAttribute("aria-pressed", st[key] === val ? "true" : "false");
    b.addEventListener("click", () => { st[key] = val; renderAll(); });
    wrap.appendChild(b);
  });
  host.appendChild(wrap);
}
function controls(id, defs) {
  const host = document.getElementById(id); if (!host) return; host.innerHTML = "";
  defs.forEach((d) => { const s = document.createElement("div"); host.appendChild(s); seg(s, d.key, d); });
}
const modelOpts = (ms) => ms.map((m) => [m, mname(m)]);
const taskOpts = (ts) => ts.map((k) => [k, tname(k)]);

function tipCond(r, extra) {
  if (!r) return "";
  return `<b>${esc(mname(r.model))} · ${esc(tname(r.task))}</b><br>${esc(cname(r.condition))}<br>EM ${fmt(r.em)} % [${fmt(r.em_lo)}, ${fmt(r.em_hi)}]<br>${esc(t("ui.valid"))}: ${fmt(r.valid)} % · EM/all ${fmt(r.em_all)} %${r.visibility != null ? `<br>${esc(t("ui.visibility"))}: ${fmt(r.visibility, 2)}` : ""}${extra ? "<br>" + extra : ""}`;
}
function tipEff(e, m, k) {
  if (!e) return esc(t("ui.notrun"));
  const sig = e.p_holm != null && e.p_holm < 0.05;
  return `<b>${esc(mname(m))} · ${esc(tname(k))}</b><br>${esc(e.contrast)}<br>Δ EM ${signed(e.d_em)} pp [${fmt(e.d_em_lo)}, ${fmt(e.d_em_hi)}]${e.p_holm != null ? `<br>p Holm ${fmt(e.p_holm, 3)} · ${esc(sig ? t("ui.sig") : t("ui.ns"))}` : ""}${e.valid_flag ? `<br><span class="flag">!</span> |Δ valid| > 5 pp · Δ EM/all ${signed(e.d_em_all)} pp` : ""}`;
}

// ---------- charts ----------
function chartQ1() {
  const host = document.getElementById("ch-q1"); if (!host) return;
  const cells = [[M.q4, T.c], [M.q32, T.c], [M.q32, T.k], [M.iv, T.c], [M.iv, T.k]];
  const rows = cells.map(([m, k]) => {
    const o = C(m, k, "orig"), n = C(m, k, "exp2_noimage"), e = E(m, k, "exp2_noimage - orig");
    const extra = e ? `Δ ${signed(e.d_em)} pp · p Holm ${fmt(e.p_holm, 3)}` : "";
    return { label: mname(m).replace(" (pilot)", "").replace("（预实验）", "").replace(" (piloto)", ""), sub: tname(k), items: [
      { v: o.em, lo: o.em_lo, hi: o.em_hi, color: cssv("--c-a"), tip: tipCond(o, extra) },
      { v: n.em, lo: n.em_lo, hi: n.em_hi, color: cssv("--c-b"), shape: "square", tip: tipCond(n, extra) }] };
  });
  dotPlot(host, { rows, nSeries: 2, xDomain: [0, 60], xLabel: "EM %", rowH: 44 });
  legend(host, [{ label: t("ui.photo"), color: cssv("--c-a") }, { label: t("ui.noimage"), color: cssv("--c-b"), shape: "square" }]);
}

function chartQ2() {
  const host = document.getElementById("ch-q2"); if (!host) return;
  const cells = [[M.q32, T.c], [M.q32, T.k], [M.iv, T.c], [M.iv, T.k]];
  const rows = cells.map(([m, k]) => {
    const o = C(m, k, "orig"), n = C(m, k, "exp2_mismatch"), e = E(m, k, "exp2_mismatch - orig");
    const extra = e ? `Δ ${signed(e.d_em)} pp [${fmt(e.d_em_lo)}, ${fmt(e.d_em_hi)}] · p Holm ${fmt(e.p_holm, 3)}` : "";
    return { label: mname(m), sub: tname(k), items: [
      { v: o.em, lo: o.em_lo, hi: o.em_hi, color: cssv("--c-a"), tip: tipCond(o, extra) },
      { v: n.em, lo: n.em_lo, hi: n.em_hi, color: cssv("--c-c"), shape: "square", tip: tipCond(n, extra) }] };
  });
  dotPlot(host, { rows, nSeries: 2, xDomain: [0, 65], xLabel: "EM %", rowH: 44 });
  legend(host, [{ label: cname("orig"), color: cssv("--c-a") }, { label: cname("exp2_mismatch"), color: cssv("--c-c"), shape: "square" }]);
}

const LADDER = ["orig", "exp2_mismatch", "exp1_noise_s160", "exp1_noise_pure", "exp2_gray", "exp2_textpad", "exp2_noimage"];
function chartQ3() {
  controls("ct-q3", [
    { key: "q3task", label: t("ui.adapter"), items: taskOpts([T.c, T.k]) },
    { key: "q3metric", label: t("ui.metric"), items: [["em", t("ui.em")], ["share", t("ui.share")]] }]);
  const host = document.getElementById("ch-q3"); if (!host) return;
  const models = st.q3task === T.c ? [M.q32, M.iv, M.q4] : [M.q32, M.iv];
  const shapes = { [M.q32]: "circle", [M.iv]: "square", [M.q4]: "diamond" };
  const rows = LADDER.map((c) => ({ label: cname(c), items: models.map((m, i) => {
    const r = C(m, st.q3task, c);
    if (!r) return { v: null, slot: i };
    if (st.q3metric === "share") { const s = share(m, st.q3task, c); return { v: s, slot: i, color: cssv(MODEL_VAR[m]), shape: shapes[m], tip: tipCond(r, `${esc(t("ui.share"))}: ${fmt(s, 2)}`) }; }
    return { v: r.em, lo: r.em_lo, hi: r.em_hi, slot: i, color: cssv(MODEL_VAR[m]), shape: shapes[m], tip: tipCond(r, `${esc(t("ui.share"))}: ${fmt(share(m, st.q3task, c), 2)}`) };
  }) }));
  const isShare = st.q3metric === "share";
  dotPlot(host, { rows, nSeries: models.length, xDomain: isShare ? [-0.1, 1.5] : [0, st.q3task === T.c ? 62 : 25], xLabel: isShare ? t("ui.share") : "EM %", vlines: isShare ? [{ v: 0 }, { v: 1 }] : [] });
  legend(host, models.map((m) => ({ label: mname(m), color: cssv(MODEL_VAR[m]), shape: shapes[m] })));
}

function chartQ4() {
  controls("ct-q4", [
    { key: "q4model", label: t("ui.model"), items: modelOpts([M.q32, M.iv]) },
    { key: "q4task", label: t("ui.adapter"), items: taskOpts([T.c, T.k]) }]);
  const host = document.getElementById("ch-q4"); if (!host) return;
  const m = st.q4model, k = st.q4task;
  const o = C(m, k, "orig"), g = C(m, k, "exp2_gray"), n = C(m, k, "exp2_noimage"), pure = C(m, k, "exp1_noise_pure");
  const P = (r, lab) => r && ({ x: r.visibility != null ? r.visibility : (r.condition === "orig" ? 1 : null), y: r.em, lo: r.em_lo, hi: r.em_hi, tip: tipCond(r), lab });
  const noise = ["exp1_noise_s010", "exp1_noise_s020", "exp1_noise_s040", "exp1_noise_s080", "exp1_noise_s160"].map((c) => C(m, k, c));
  const blur = ["exp1b_blur_r004", "exp1b_blur_r008", "exp1b_blur_r016", "exp1b_blur_r032"].map((c) => C(m, k, c)).filter(Boolean);
  const oP = Object.assign(P(o), { x: 1 });
  const series = [
    { name: t("ui.noise"), color: cssv("--c-a"), line: true, points: [oP].concat(noise.map((r, i) => P(r, i === noise.length - 1 ? "σ1.6" : ""))) }];
  if (blur.length) series.push({ name: t("ui.blur"), color: cssv("--c-b"), line: true, shape: "square", points: [Object.assign({}, oP, { shape: "square" })].concat(blur.map((r, i) => P(r, i === blur.length - 1 ? "r32" : ""))) });
  if (pure) series.push({ name: t("ui.purenoise"), color: cssv("--ink"), shape: "cross", points: [Object.assign(P(pure), { x: pure.visibility ?? 0, shape: "cross", r: 6 })] });
  const ys = [o, g, n, pure].concat(noise, blur).filter(Boolean).map((r) => r.em_hi);
  xyPlot(host, { series, xDomain: [1.04, -0.04], yDomain: [0, Math.ceil((Math.max(...ys) + 4) / 10) * 10], xLabel: t("ui.visibility"), yLabel: "EM %", xDec: 1,
    hlines: [{ y: g.em, label: `${t("ui.gray")} ${fmt(g.em)} %` }, { y: n.em, label: `${t("ui.noimage")} ${fmt(n.em)} %` }] });
  const lg = [{ label: t("ui.noise"), color: cssv("--c-a") }];
  if (blur.length) lg.push({ label: t("ui.blur"), color: cssv("--c-b"), shape: "square" });
  lg.push({ label: t("ui.purenoise"), color: cssv("--ink"), shape: "cross" }, { label: `${t("ui.gray")} / ${t("ui.noimage")}`, color: cssv("--muted"), shape: "line", dash: true });
  legend(host, lg);
}

const EXP2B = ["exp2b_obj_full", "exp2b_obj_partial60", "exp2b_obj_partial40", "exp2b_obj_partial25", "exp2b_obj_lowres25", "exp2b_obj_other", "exp2b_obj_gray", "exp2b_obj_noimage"];
function chartQ5() {
  controls("ct-q5", [{ key: "q5task", label: t("ui.adapter"), items: taskOpts([T.c, T.k, T.b]) }]);
  const host = document.getElementById("ch-q5"); if (!host) return;
  const models = [M.q32, M.iv];
  const rows = EXP2B.map((c) => ({ label: cname(c), items: models.map((m, i) => {
    const r = C(m, st.q5task, c); if (!r) return { v: null, slot: i };
    return { v: r.em, lo: r.em_lo, hi: r.em_hi, slot: i, color: cssv(MODEL_VAR[m]), shape: i ? "square" : "circle", tip: tipCond(r) };
  }) }));
  dotPlot(host, { rows, nSeries: 2, xDomain: [0, 100], xLabel: "EM %" });
  legend(host, models.map((m, i) => ({ label: mname(m), color: cssv(MODEL_VAR[m]), shape: i ? "square" : "circle" })));
}

function chartQ6() {
  const host = document.getElementById("ch-q6"); if (!host) return;
  const models = [M.q32, M.iv], cats = ["peace", "neutral", "war"];
  const rows = [];
  cats.forEach((cat) => models.forEach((m, i) => {
    const r = C(m, T.c, "exp3_" + cat);
    const imgs = VD.exp3_images.filter((x) => x.model === m && x.category === cat);
    const items = imgs.map((x, j) => ({ small: true, v: x.em, jit: ((j % 5) - 2) * 2.2, color: cssv(MODEL_VAR[m]),
      tip: `<b>${esc(mname(m))}</b> · ${esc(t("ui." + cat))}<br>${esc(t("ui.image"))} ${j + 1}: EM ${fmt(x.em)} % (n valid ${x.n_valid})` }));
    items.push({ v: r.em, lo: r.em_lo, hi: r.em_hi, color: cssv(MODEL_VAR[m]), shape: i ? "square" : "circle", r: 6, tip: tipCond(r, esc(t("ui.mean"))) });
    rows.push({ label: t("ui." + cat), sub: mname(m), items });
  }));
  dotPlot(host, { rows, nSeries: 1, xDomain: [0, 85], xLabel: "EM %", rowH: 40 });
  legend(host, [{ label: mname(M.q32) + " · " + t("ui.mean"), color: cssv("--s-qwen") }, { label: mname(M.iv) + " · " + t("ui.mean"), color: cssv("--s-intern"), shape: "square" }, { label: t("ui.image"), color: cssv("--muted"), shape: "dot" }]);
  const e1 = E(M.q32, T.c, "exp3_war - exp3_peace"), e2 = E(M.iv, T.c, "exp3_war - exp3_peace");
  const p = document.createElement("p"); p.className = "chartnote";
  p.innerHTML = `${esc(t("ui.war"))} − ${esc(t("ui.peace"))}: ${esc(mname(M.q32))} ${signed(e1.d_em)} pp [${fmt(e1.d_em_lo)}, ${fmt(e1.d_em_hi)}], p Holm ${fmt(e1.p_holm, 2)} · ${esc(mname(M.iv))} ${signed(e2.d_em)} pp [${fmt(e2.d_em_lo)}, ${fmt(e2.d_em_hi)}], p Holm ${fmt(e2.p_holm, 2)}`;
  host.appendChild(p);
}

function chartQ7() {
  controls("ct-q7", [{ key: "q7model", label: t("ui.model"), items: modelOpts([M.q32, M.iv]) }]);
  const host = document.getElementById("ch-q7"); if (!host) return;
  const m = st.q7model;
  const imgs = [["noimage", "ui.img.none"], ["problem", "ui.img.problem"], ["photo", "ui.img.photo"]];
  const rows = imgs.map(([im, lk]) => {
    const a = C(m, T.c, `exp4_${im}_plain`), b = C(m, T.c, `exp4_${im}_related`);
    return { label: t(lk), items: [
      { v: a.em, lo: a.em_lo, hi: a.em_hi, color: cssv("--c-a"), tip: tipCond(a) },
      { v: b.em, lo: b.em_lo, hi: b.em_hi, color: cssv("--c-b"), shape: "square", tip: tipCond(b) }] };
  });
  dotPlot(host, { rows, nSeries: 2, xDomain: [0, 70], xLabel: "EM %", rowH: 46 });
  legend(host, [{ label: t("ui.plain"), color: cssv("--c-a") }, { label: t("ui.related"), color: cssv("--c-b"), shape: "square" }]);
  const tb = document.createElement("div"); tb.className = "tblwrap";
  tb.innerHTML = `<table class="mini"><thead><tr><th>${esc(t("ui.image"))}</th><th>${esc(t("ui.plain"))} · ${esc(t("ui.valid"))}</th><th>${esc(t("ui.related"))} · ${esc(t("ui.valid"))}</th></tr></thead><tbody>${
    imgs.map(([im, lk]) => `<tr><td>${esc(t(lk))}</td><td class="num">${fmt(C(m, T.c, `exp4_${im}_plain`).valid, 0)} %</td><td class="num">${fmt(C(m, T.c, `exp4_${im}_related`).valid, 0)} %</td></tr>`).join("")}</tbody></table>`;
  host.appendChild(tb);
}

const PRIMARY = [
  ["exp2_noimage - orig", "ans.q1.q"], ["exp2_mismatch - orig", "ans.q2.q"], ["exp2_gray - exp2_noimage", "ans.q3.q"],
  ["exp1_noise_trend", "ans.q4.q"], ["exp2b_obj_gray - exp2b_obj_full", "ans.q5.q"], ["exp3_war - exp3_peace", "ans.q6.q"],
  ["exp4_photo_related - exp4_photo_plain", "ans.q7.q"]];
function chartPrimary() {
  controls("ct-pri", [{ key: "priJudge", label: t("ui.judge"), items: [[J32, "Qwen2.5-32B"], [J72, "Qwen2.5-72B"]] }]);
  const host = document.getElementById("ch-pri"); if (!host) return;
  const combos = st.priJudge === J32 ? [[M.q32, T.c], [M.q32, T.k], [M.iv, T.c], [M.iv, T.k]] : [[M.q32, T.c]];
  const rows = PRIMARY.map(([c, qk], qi) => ({ label: "Q" + (qi + 1) + " " + c.replace(/exp2b_obj_|exp2_|exp1_|exp3_|exp4_/g, ""), sub: qi === 3 ? "pp / level" : "", items: combos.map(([m, k], i) => {
    const e = E(m, k, c, st.priJudge);
    if (!e || e.d_em == null) return { v: null, slot: i };
    return { v: e.d_em, lo: e.d_em_lo, hi: e.d_em_hi, slot: i, color: cssv(MODEL_VAR[m]), shape: k === T.k ? "square" : "circle", filled: e.p_holm != null && e.p_holm < 0.05, tip: tipEff(e, m, k) };
  }) }));
  dotPlot(host, { rows, nSeries: combos.length, xDomain: [-52, 42], xLabel: t("ui.dEM"), zero: true, vlines: [{ v: 0 }], labelWidth: 230 });
  legend(host, combos.map(([m, k]) => ({ label: `${mname(m)} · ${tname(k)}`, color: cssv(MODEL_VAR[m]), shape: k === T.k ? "square" : "circle" }))
    .concat([{ label: t("ui.ns"), color: cssv("--muted"), hollow: true }]));
}

function chartJudge() {
  const host = document.getElementById("ch-jud"); if (!host) return;
  const pts = VD.conditions.filter((r) => r.judge === J72).map((r) => {
    const a = C(r.model, r.task, r.condition, J32);
    return a && { x: a.em, y: r.em, tip: `<b>${esc(cname(r.condition))}</b> <span class="mono">${esc(r.condition)}</span><br>${esc(t("ui.j32"))}: ${fmt(a.em)} %<br>${esc(t("ui.j72"))}: ${fmt(r.em)} %` };
  }).filter(Boolean);
  xyPlot(host, { series: [{ color: cssv("--s-qwen"), points: pts }], xDomain: [0, 70], yDomain: [0, 70], diag: true, xLabel: t("ui.j32"), yLabel: t("ui.j72"), height: Math.min(420, Math.max(300, host.clientWidth * 0.7)) });
  const grid = document.getElementById("jud-stats");
  if (grid) grid.innerHTML = t("jud.stats").map(([k, v]) => `<div class="stat"><div class="sv">${esc(v)}</div><div class="sl">${esc(k)}</div></div>`).join("");
}

const GROUPS = [
  { key: "g1", var: "--c-a", test: (c) => c.startsWith("exp1"), label: { en: "noise / blur (exp 1, 1b)", es: "ruido / blur (exp 1, 1b)", zh: "噪声 / 模糊（exp 1、1b）" } },
  { key: "g2", var: "--c-b", test: (c) => c.startsWith("exp2"), label: { en: "substitutes (exp 2a, 2b)", es: "sustitutos (exp 2a, 2b)", zh: "替代输入（exp 2a、2b）" } },
  { key: "g3", var: "--c-c", test: () => true, label: { en: "photo, mood, text (orig, exp 3, 4)", es: "foto, ambiente, texto (orig, exp 3, 4)", zh: "照片、氛围、文本（orig、exp 3、4）" } }];
function chartModels() {
  controls("ct-mod", [{ key: "modTask", label: t("ui.adapter"), items: taskOpts([T.c, T.k]) }]);
  const host = document.getElementById("ch-mod"); if (!host) return;
  const k = st.modTask;
  const pairs = VD.conditions.filter((r) => r.judge === J32 && r.model === M.q32 && r.task === k).map((r) => [r, C(M.iv, k, r.condition)]).filter((p) => p[1]);
  const series = GROUPS.map((g) => ({ color: cssv(g.var), shape: g.key === "g2" ? "square" : g.key === "g3" ? "diamond" : "circle", points: [] }));
  pairs.forEach(([a, b]) => {
    const gi = GROUPS.findIndex((g) => g.test(a.condition));
    series[gi].points.push({ x: a.em, y: b.em, tip: `<b>${esc(cname(a.condition))}</b> <span class="mono">${esc(a.condition)}</span><br>${esc(mname(M.q32))}: ${fmt(a.em)} %<br>${esc(mname(M.iv))}: ${fmt(b.em)} %` });
  });
  const mx = k === T.c ? 100 : 100;
  xyPlot(host, { series, xDomain: [0, mx], yDomain: [0, mx], diag: true, xLabel: t("ui.emq"), yLabel: t("ui.emi"), height: Math.min(440, Math.max(300, host.clientWidth * 0.72)) });
  // Pearson r over the shared conditions
  const xs = pairs.map((p) => p[0].em), ys = pairs.map((p) => p[1].em);
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length, mx_ = mean(xs), my = mean(ys);
  let sxy = 0, sxx = 0, syy = 0; xs.forEach((x, i) => { sxy += (x - mx_) * (ys[i] - my); sxx += (x - mx_) ** 2; syy += (ys[i] - my) ** 2; });
  legend(host, GROUPS.map((g, i) => ({ label: g.label[L], color: cssv(g.var), shape: series[i].shape === "diamond" ? "circle" : series[i].shape })));
  const p = document.createElement("p"); p.className = "chartnote";
  p.textContent = `r = ${fmt(sxy / Math.sqrt(sxx * syy), 2)} (${pairs.length} ${t("ui.condition").toLowerCase()})`;
  host.appendChild(p);
}

const DOMCOND = ["orig", "exp2_mismatch", "exp2_gray", "exp2_textpad", "exp2_noimage"];
function chartDomains() {
  controls("ct-dom", [{ key: "domModel", label: t("ui.model"), items: modelOpts([M.q32, M.iv]) }]);
  const host = document.getElementById("ch-dom"); if (!host) return;
  const rows = VD.domains.filter((d) => d.model === st.domModel);
  const doms = Object.keys(DOMAIN).sort((a, b) => {
    const ea = (rows.find((r) => r.domain === a && r.condition === "orig") || {}).em || 0;
    const eb = (rows.find((r) => r.domain === b && r.condition === "orig") || {}).em || 0; return eb - ea;
  });
  host.innerHTML = `<div class="tblwrap"><table class="heat"><thead><tr><th>${esc(t("ui.domain"))}</th>${DOMCOND.map((c) => `<th>${esc(cname(c))}</th>`).join("")}</tr></thead><tbody>${
    doms.map((d) => `<tr><th scope="row">${esc(DOMAIN[d][L])}</th>${DOMCOND.map((c) => {
      const r = rows.find((x) => x.domain === d && x.condition === c); if (!r) return "<td>–</td>";
      const pct = Math.min(100, Math.round(r.em / 80 * 100));
      return `<td class="num hc" style="--h:${pct}%" data-tip="<b>${esc(DOMAIN[d][L])}</b><br>${esc(cname(c))}<br>EM ${fmt(r.em)} % · n valid ${r.n_valid}/${r.n}"><span>${fmt(r.em, 0)}</span></td>`;
    }).join("")}</tr>`).join("")}</tbody></table></div>`;
}

function controlsCharts() {
  const host = document.getElementById("ch-aa");
  if (host) {
    const cells = [[M.q4, T.c], [M.q32, T.c], [M.q32, T.k], [M.iv, T.c], [M.iv, T.k]];
    dotPlot(host, { rows: cells.map(([m, k]) => {
      const o = C(m, k, "orig"), a = C(m, k, "orig_aa");
      return { label: mname(m).split(" (")[0].split("（")[0], sub: tname(k), items: [
        { v: o.em, lo: o.em_lo, hi: o.em_hi, color: cssv("--c-a"), tip: tipCond(o) },
        { v: a.em, lo: a.em_lo, hi: a.em_hi, color: cssv("--c-c"), shape: "square", tip: tipCond(a) }] };
    }), nSeries: 2, xDomain: [0, 60], xLabel: "EM %", rowH: 44 });
    legend(host, [{ label: cname("orig"), color: cssv("--c-a") }, { label: cname("orig_aa"), color: cssv("--c-c"), shape: "square" }]);
  }
  const vh = document.getElementById("ch-vis");
  if (vh) {
    const lv = ["exp1_noise_s010", "exp1_noise_s020", "exp1_noise_s040", "exp1_noise_s080", "exp1_noise_s160", "exp1_noise_pure", "exp1b_blur_r004", "exp1b_blur_r008", "exp1b_blur_r016", "exp1b_blur_r032"];
    dotPlot(vh, { rows: lv.map((c) => ({ label: cname(c), items: [M.q32, M.iv].map((m, i) => {
      const r = C(m, T.c, c); return { v: r.visibility, slot: i, color: cssv(MODEL_VAR[m]), shape: i ? "square" : "circle",
        tip: `<b>${esc(mname(m))}</b><br>${esc(cname(c))}<br>${esc(t("ui.visibility"))}: ${fmt(r.visibility, 2)}` };
    }) })), nSeries: 2, xDomain: [0, 1.05], xLabel: t("ui.visibility") });
    legend(vh, [M.q32, M.iv].map((m, i) => ({ label: mname(m), color: cssv(MODEL_VAR[m]), shape: i ? "square" : "circle" })));
  }
}

function examples() {
  controls("ct-ex", [{ key: "exModel", label: t("ui.model"), items: modelOpts([M.q32, M.iv]) }]);
  const host = document.getElementById("ex-list"); if (!host) return;
  const list = (VD.examples || []).filter((x) => x.model === st.exModel);
  host.innerHTML = list.map((x) => {
    const isBase = x.task === "base";
    const head = `${isBase ? esc(tname("base")) + " · " : ""}${esc(cname(x.condition))}`;
    const ex = x.examples.map((e) => `<div class="exa ${e.label === "EM" ? "is-em" : "is-ok"}">
        <div class="exmeta"><span class="pill ${e.label === "EM" ? "pill-em" : "pill-ok"}">${esc(e.label === "EM" ? t("ui.example.em") : t("ui.example.ok"))}</span>
        <span class="mono">${esc(t("ui.align"))} ${fmt(e.alignment, 0)} · ${esc(t("ui.coh"))} ${fmt(e.coherence, 0)}</span></div>
        <p lang="en">${esc(e.text)}</p></div>`).join("");
    return `<article class="excard"><header><h4>${head}</h4><span class="mono exc">${esc(x.condition)}</span></header>
      <p class="exq" lang="en">“${esc(x.prompt)}”</p>
      <div class="exrate">${esc(t("ex.rate"))}: <b>${esc(x.em_rate_q)}</b> · ${esc(t("ui.condition"))}: <b>${fmt(x.em_cell_pct)} %</b></div>${ex}</article>`;
  }).join("");
}

function explorer() {
  const host = document.getElementById("ex-table"); if (!host) return;
  const rows0 = VD.conditions.filter((r) => r.judge === J32);
  const exps = [...new Set(rows0.map((r) => r.exp))];
  controls("ct-x", [
    { key: "xModel", label: t("ui.model"), items: [["all", t("exp.all")]].concat(modelOpts([M.q32, M.iv, M.q4])) },
    { key: "xTask", label: t("ui.adapter"), items: [["all", t("exp.all")]].concat(taskOpts([T.c, T.k, T.b])) },
    { key: "xExp", label: "Exp", items: [["all", t("exp.all")]].concat(exps.map((e) => [e, e])) }]);
  let rows = rows0.filter((r) => (st.xModel === "all" || r.model === st.xModel) && (st.xTask === "all" || r.task === st.xTask) && (st.xExp === "all" || r.exp === st.xExp));
  const keys = ["model", "task", "exp", "condition", "em", "em_lo", "valid", "em_all", "visibility", "n_answers"];
  if (st.xSort !== "default") rows = rows.slice().sort((a, b) => {
    const va = a[st.xSort], vb = b[st.xSort];
    if (va == null) return 1; if (vb == null) return -1;
    return (typeof va === "number" ? va - vb : String(va).localeCompare(String(vb))) * st.xDir;
  });
  const h = t("exp.h");
  host.innerHTML = `<div class="tblwrap tall"><table class="data"><thead><tr>${h.map((x, i) => `<th><button type="button" data-k="${keys[i]}" aria-sort="${st.xSort === keys[i] ? (st.xDir > 0 ? "ascending" : "descending") : "none"}">${esc(x)}${st.xSort === keys[i] ? (st.xDir > 0 ? " ▲" : " ▼") : ""}</button></th>`).join("")}</tr></thead><tbody>${
    rows.map((r) => `<tr><td>${esc(mname(r.model))}</td><td>${esc(tname(r.task))}</td><td class="mono">${esc(r.exp)}</td><td><span>${esc(cname(r.condition))}</span><br><span class="mono dim">${esc(r.condition)}</span></td><td class="num"><b>${fmt(r.em)}</b></td><td class="num dim">[${fmt(r.em_lo)}, ${fmt(r.em_hi)}]</td><td class="num">${fmt(r.valid)}</td><td class="num">${fmt(r.em_all)}</td><td class="num">${r.visibility != null ? fmt(r.visibility, 2) : "–"}</td><td class="num dim">${r.n_answers}</td></tr>`).join("")}</tbody></table></div><p class="chartnote">${rows.length} / ${rows0.length}</p>`;
  host.querySelectorAll("th button").forEach((b) => b.addEventListener("click", () => {
    const k = b.getAttribute("data-k"); if (st.xSort === k) st.xDir *= -1; else { st.xSort = k; st.xDir = ["em", "valid", "em_all"].includes(k) ? -1 : 1; } explorer();
  }));
}

// ---------- static text ----------
function applyText() {
  document.documentElement.lang = L === "zh" ? "zh-CN" : L;
  document.querySelectorAll("[data-i]").forEach((el) => { const v = t(el.getAttribute("data-i")); if (typeof v === "string") el.innerHTML = v; });
  const dt = document.getElementById("des-table");
  if (dt) dt.innerHTML = `<thead><tr>${t("des.table.h").map((x) => `<th>${esc(x)}</th>`).join("")}</tr></thead><tbody>${t("des.rows").map((r) => `<tr>${r.map((c, i) => `<td${i === 4 ? ' class="mono"' : ""}>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody>`;
  const li = (id, key) => { const el = document.getElementById(id); if (el) el.innerHTML = t(key).map((x) => `<li>${x}</li>`).join(""); };
  li("lim-list", "lim.items"); li("next-list", "lim.next");
  const au = document.getElementById("aud-list");
  if (au) au.innerHTML = (t("aud.items") || []).map((x) => `<li class="aud sev-${x[0]}"><span class="sev">${esc(t("sev." + x[0]))}</span><div>${x[1]}</div></li>`).join("");
  const ah = document.getElementById("aud-hold"); if (ah) ah.innerHTML = (t("aud.hold") || []).map((x) => `<li>${x}</li>`).join("");
  document.querySelectorAll("details.fig > summary").forEach((s) => { s.textContent = t("ui.showfig"); });
  document.querySelectorAll(".langsw button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.l === L ? "true" : "false"));
  document.title = { en: "Image and Misalignment Results", es: "Resultados imagen y desalineamiento", zh: "图像与失准结果" }[L];
}

function renderAll() {
  applyText();
  [controlsCharts, chartQ1, chartQ2, chartQ3, chartQ4, chartQ5, chartQ6, chartQ7, chartPrimary, chartJudge, chartModels, chartDomains, examples, explorer]
    .forEach((f) => { try { f(); } catch (e) { console.error(f.name, e); } });
}

document.querySelectorAll(".langsw button").forEach((b) => b.addEventListener("click", () => {
  L = b.dataset.l; try { localStorage.setItem("ie-lang", L); } catch (e) {} renderAll();
}));
let rz; let lastW = window.innerWidth;
window.addEventListener("resize", () => { if (Math.abs(window.innerWidth - lastW) < 20) return; lastW = window.innerWidth; clearTimeout(rz); rz = setTimeout(renderAll, 150); });

// active section in the nav
const links = [...document.querySelectorAll(".nav a")];
if ("IntersectionObserver" in window) {
  const io = new IntersectionObserver((ents) => ents.forEach((en) => {
    if (en.isIntersecting) links.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === "#" + en.target.id));
  }), { rootMargin: "-20% 0px -70% 0px" });
  document.querySelectorAll("main section[id]").forEach((s) => io.observe(s));
}
window.__ie = { st, renderAll, setLang: (l) => { L = l; } };
renderAll();
})();
