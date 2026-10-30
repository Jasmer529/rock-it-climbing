/* ClimbVision app — no framework; four screens over one session object. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const api = async (path, opts = {}) => {
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
};
const toast = (msg) => {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast.id); toast.id = setTimeout(() => t.classList.remove("show"), 2600);
};
const fmtTime = (s) => (s == null || !isFinite(s)) ? "—" : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const fmt = (v, d = 2) => (v == null || !isFinite(v)) ? "—" : Number(v).toFixed(d);

// limb identity = categorical slots 1–4 (dark steps), fixed order, never cycled
const LIMBS = {
  left_hand: { name: "左手", color: "#3987e5" },
  right_hand: { name: "右手", color: "#d95926" },
  left_foot: { name: "左脚", color: "#199e70" },
  right_foot: { name: "右脚", color: "#c98500" },
};
// diverging blue <-> red with gray midpoint, for efficiency (-1 … +1)
const DIV = ["#e66767", "#d77c78", "#a98f8b", "#383835", "#5a7fae", "#4b88d6", "#3987e5"];
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32], [15, 19], [16, 20]];

const state = { tab: "home", sid: null, session: null, pose: null, layers: { skeleton: true, holds: true, trail: true, heat: false },
  holdsDraft: null, bench: null, benchKey: null, poll: null };

/* ------------------------------------------------------------------ navigation */
function show(tab) {
  if ((tab === "replay" || tab === "insight") && !state.session) { toast("先在“记录”里选一段攀爬"); tab = "home"; }
  state.tab = tab;
  const proc = state.session && state.session.status !== "done" && (tab === "replay" || tab === "insight");
  $$("main > section").forEach((s) => s.classList.toggle("active", s.id === (proc ? "processing" : tab)));
  $$("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  $("#back").classList.toggle("hidden", tab === "home" || tab === "bench");
  const titles = { home: 'ClimbVision <span class="sub">攀岩复盘</span>', bench: "准确率评测" };
  $("#title").innerHTML = titles[tab] || (state.session ? escapeHtml(state.session.title) : "");
  $("#more").classList.toggle("hidden", !(tab === "replay" || tab === "insight"));
  if (tab === "home") loadHome();
  if (tab === "bench") loadBench();
  if (tab === "insight" && state.session?.status === "done") renderInsight();
  if (tab === "replay" && state.session?.status === "done") resizeOverlay();
  if (tab !== "replay") $("#video").pause();
  window.scrollTo(0, 0);
}
$$("#tabs button").forEach((b) => b.onclick = () => show(b.dataset.tab));
$("#back").onclick = () => show(state.tab === "insight" ? "replay" : "home");
$("#more").onclick = async () => {
  const name = prompt("重命名这段攀爬（留空并确定 = 删除）", state.session.title);
  if (name === null) return;
  if (name.trim() === "") {
    if (!confirm("删除这段攀爬及分析结果？")) return;
    await api(`/api/sessions/${state.sid}`, { method: "DELETE" });
    state.sid = state.session = null; show("home"); return;
  }
  state.session = { ...state.session, ...(await api(`/api/sessions/${state.sid}/title`, { method: "POST", body: JSON.stringify({ title: name }) })) };
  show(state.tab);
};
const escapeHtml = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ------------------------------------------------------------------ home */
async function loadHome() {
  const [list, wayup] = await Promise.all([api("/api/sessions"), api("/api/way-up").catch(() => [])]);
  const box = $("#sessions");
  box.innerHTML = list.length ? "" : '<div class="empty">还没有记录。上传一段视频开始。</div>';
  for (const s of list) {
    const b = document.createElement("button");
    b.className = "item";
    const status = s.status === "done" ? `<span class="pill">${s.summary?.moves ?? 0} 步</span>`
      : s.status === "error" ? '<span class="pill err">失败</span>' : `<span class="pill run">${Math.round((s.progress || 0) * 100)}%</span>`;
    const meta = s.status === "done" ? `${fmtTime(s.summary?.time_s)} 攀爬 · ${s.summary?.holds ?? 0} 个岩点` : "分析中…";
    b.innerHTML = `<img class="thumb" src="/api/sessions/${s.id}/wall" onerror="this.style.visibility='hidden'" alt="">
      <div class="grow"><div class="t">${escapeHtml(s.title)}</div><div class="m">${new Date(s.created * 1000).toLocaleString()} · ${meta}</div></div>${status}`;
    b.onclick = () => openSession(s.id);
    box.appendChild(b);
  }
  const wbox = $("#wayup");
  wbox.innerHTML = wayup.length ? "" : '<div class="empty">本机未找到数据集（data/datasets/the_way_up）。</div>';
  for (const w of wayup.slice(0, 22)) {
    const b = document.createElement("button");
    b.className = "item";
    b.innerHTML = `<div class="grow"><div class="t">${w.pid} · ${w.route === "green" ? "绿线" : "橙线"}</div>
      <div class="m">${w.split === "dev" ? "调参集" : "测试集"}${w.imported ? " · 已导入" : ""}</div></div><span class="pill ${w.split === "dev" ? "dev" : ""}">${w.imported ? "打开" : "导入"}</span>`;
    b.onclick = async () => {
      const existing = list.find((s) => s.title === `The Way Up · ${w.pid} ${w.route}`);
      if (existing) return openSession(existing.id);
      const { id } = await api("/api/way-up/import", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pid: w.pid, route: w.route }) });
      openSession(id);
    };
    wbox.appendChild(b);
  }
}

$("#file").onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const fd = new FormData(); fd.append("video", f);
  toast("上传中…");
  try {
    const { id } = await api("/api/sessions", { method: "POST", body: fd });
    openSession(id);
  } catch (err) { toast(err.message); }
  e.target.value = "";
};

/* ------------------------------------------------------------------ session lifecycle */
async function openSession(sid) {
  clearTimeout(state.poll);
  state.sid = sid; state.pose = null; state.holdsDraft = null;
  state.session = await api(`/api/sessions/${sid}`);
  if (state.session.status !== "done") { show("replay"); return pollSession(); }
  await prepareReplay();
  show("replay");
}

async function pollSession() {
  const s = await api(`/api/sessions/${state.sid}`);
  state.session = s;
  const p = Math.round((s.progress || 0) * 100);
  $("#ring").style.setProperty("--p", p); $("#ringText").textContent = `${p}%`;
  $("#stage").textContent = s.status === "error" ? `分析失败：${s.error}` : s.stage;
  if (s.status === "done") { await prepareReplay(); show(state.tab); return; }
  if (s.status !== "error") state.poll = setTimeout(pollSession, 1200);
}

async function prepareReplay() {
  const s = state.session;
  state.pose = await api(`/api/sessions/${state.sid}/pose`);
  const v = $("#video");
  v.src = `/api/sessions/${state.sid}/video`;
  v.playbackRate = 1;
  $$("#speed button").forEach((b) => b.classList.toggle("on", b.dataset.v === "1"));
  $("#heatImg").src = $("#holdImg").src = `/api/sessions/${state.sid}/wall?${s.created}`;
  renderStrip(); renderMoves(); renderLegend();
}

/* ------------------------------------------------------------------ replay */
const video = $("#video"), overlay = $("#overlay"), octx = overlay.getContext("2d");
function resizeOverlay() {
  const r = overlay.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  overlay.width = Math.round(r.width * dpr); overlay.height = Math.round(r.height * dpr);
  drawOverlay();
}
addEventListener("resize", () => { if (state.tab === "replay") resizeOverlay(); if (state.tab === "insight") renderInsight(); });
video.addEventListener("loadedmetadata", resizeOverlay);
video.addEventListener("timeupdate", () => { if (!scrubbing) $("#scrub").value = Math.round(video.currentTime / (video.duration || 1) * 1000); });
video.addEventListener("play", () => { $("#play").textContent = "暂停"; loop(); });
video.addEventListener("pause", () => { $("#play").textContent = "播放"; drawOverlay(); });
video.addEventListener("seeked", drawOverlay);
function loop() { drawOverlay(); if (!video.paused) requestAnimationFrame(loop); }
$("#play").onclick = () => video.paused ? video.play() : video.pause();
$$("#speed button").forEach((b) => b.onclick = () => { video.playbackRate = +b.dataset.v; $$("#speed button").forEach((x) => x.classList.toggle("on", x === b)); });
let scrubbing = false;
$("#scrub").oninput = (e) => { scrubbing = true; video.currentTime = e.target.value / 1000 * (video.duration || 0); };
$("#scrub").onchange = () => { scrubbing = false; };
$$("#layers button").forEach((b) => b.onclick = () => { const k = b.dataset.k; state.layers[k] = !state.layers[k]; b.classList.toggle("on", state.layers[k]); drawOverlay(); });
$("#prevMove").onclick = () => jumpMove(-1);
$("#nextMove").onclick = () => jumpMove(1);

function jumpMove(dir) {
  const moves = state.session?.moves || []; const t = video.currentTime * 1000;
  const target = dir > 0 ? moves.find((m) => m.start_ms > t + 200) : [...moves].reverse().find((m) => m.start_ms < t - 600);
  if (target) { video.currentTime = Math.max(0, target.start_ms / 1000 - 0.3); }
}

function poseIndex(tms) {
  const ts = state.pose?.time_ms; if (!ts?.length) return -1;
  let lo = 0, hi = ts.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (ts[mid] <= tms) lo = mid; else hi = mid - 1; }
  return lo;
}

function drawOverlay() {
  const s = state.session; if (!s || !state.pose || !overlay.width) return;
  const W = overlay.width, H = overlay.height, kx = W / s.width, ky = H / s.height, dpr = devicePixelRatio || 1;
  octx.clearRect(0, 0, W, H);
  const tms = video.currentTime * 1000;
  if (state.layers.heat) drawHeat(octx, kx, ky, 0.55);
  const active = s.contacts.filter((c) => c.start_ms <= tms && tms <= c.end_ms);
  if (state.layers.holds) {
    for (const h of s.holds) {
      const on = active.find((c) => c.hold === h.id);
      octx.lineWidth = (on ? 3 : 1.5) * dpr;
      octx.strokeStyle = on ? LIMBS[on.limb].color : "rgba(240,239,236,.55)";
      roundRect(octx, h.x * kx, h.y * ky, h.w * kx, h.h * ky, 6 * dpr);
      octx.stroke();
    }
  }
  const i = poseIndex(tms); if (i < 0) return;
  const pose = state.pose.pose;
  if (state.layers.trail) {
    const from = Math.max(0, i - 30);
    for (const [limb, idx] of [["left_hand", 19], ["right_hand", 20], ["left_foot", 31], ["right_foot", 32]]) {
      octx.strokeStyle = LIMBS[limb].color; octx.lineWidth = 2 * dpr; octx.globalAlpha = .85; octx.beginPath();
      let pen = false;
      for (let k = from; k <= i; k++) {
        const p = pose[k][idx]; if (p[0] < 0 || p[2] < .1) { pen = false; continue; }
        pen ? octx.lineTo(p[0] * kx, p[1] * ky) : octx.moveTo(p[0] * kx, p[1] * ky); pen = true;
      }
      octx.stroke(); octx.globalAlpha = 1;
    }
  }
  if (state.layers.skeleton) {
    const p = pose[i];
    octx.lineWidth = 2.5 * dpr; octx.strokeStyle = "rgba(240,239,236,.9)"; octx.lineCap = "round";
    for (const [a, b] of BONES) {
      if (p[a][0] < 0 || p[b][0] < 0 || p[a][2] < .2 || p[b][2] < .2) continue;
      octx.beginPath(); octx.moveTo(p[a][0] * kx, p[a][1] * ky); octx.lineTo(p[b][0] * kx, p[b][1] * ky); octx.stroke();
    }
    for (const [limb, idx] of [["left_hand", 19], ["right_hand", 20], ["left_foot", 31], ["right_foot", 32]]) {
      const q = p[idx]; if (q[0] < 0 || q[2] < .2) continue;
      const touching = active.some((c) => c.limb === limb);
      octx.beginPath(); octx.arc(q[0] * kx, q[1] * ky, (touching ? 7 : 5) * dpr, 0, Math.PI * 2);
      octx.fillStyle = LIMBS[limb].color; octx.fill();
      octx.lineWidth = 2 * dpr; octx.strokeStyle = "#1a1a19"; octx.stroke();
    }
  }
  const move = (s.moves || []).filter((m) => m.start_ms <= tms + 1).pop();
  $("#hudMove").textContent = move ? `第 ${move.index} 步 · ${LIMBS[move.limb].name} → 岩点 ${move.to_hold}` : "准备";
  $("#hudTime").textContent = `${fmtTime(video.currentTime)} / ${fmtTime(video.duration)}`;
  $$("#moves .item").forEach((el) => el.classList.toggle("now", move && +el.dataset.i === move.index));
}

function roundRect(ctx, x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2); ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

function renderStrip() {
  const s = state.session, strip = $("#strip"), dur = (s.duration_s || 1) * 1000;
  strip.innerHTML = "";
  for (const m of s.moves) {
    const i = document.createElement("i");
    i.style.left = `${m.start_ms / dur * 100}%`;
    i.style.width = `${Math.max(0.6, (m.end_ms - m.start_ms) / dur * 100)}%`;
    i.style.background = LIMBS[m.limb].color;
    strip.appendChild(i);
  }
}
function renderLegend() {
  $("#limbLegend").innerHTML = Object.values(LIMBS).map((l) => `<span><i style="background:${l.color}"></i>${l.name}</span>`).join("");
}
function renderMoves() {
  const box = $("#moves"), s = state.session;
  box.innerHTML = s.moves.length ? "" : '<div class="empty">没有识别到换手动作。可以在“洞察 → 识别灵敏度”调整。</div>';
  for (const m of s.moves) {
    const b = document.createElement("button");
    b.className = "item"; b.dataset.i = m.index;
    const dur = (m.end_ms - m.start_ms) / 1000;
    b.innerHTML = `<span class="pill" style="background:${LIMBS[m.limb].color};color:#fff;min-width:34px;text-align:center">${m.index}</span>
      <div class="grow"><div class="t">${LIMBS[m.limb].name} ${m.from_hold == null ? "起步" : `岩点 ${m.from_hold}`} → 岩点 ${m.to_hold}</div>
      <div class="m">${fmtTime(m.start_ms / 1000)} · 出手 ${dur.toFixed(1)} 秒</div></div>`;
    b.onclick = () => { video.currentTime = Math.max(0, m.start_ms / 1000 - 0.3); video.play(); };
    box.appendChild(b);
  }
}

/* ------------------------------------------------------------------ heat map */
function divColor(v) {
  if (v == null) return null;
  const x = Math.max(-1, Math.min(1, v * 2.5)); // ±0.4 already reads as clearly good / bad
  const idx = Math.round((x + 1) / 2 * (DIV.length - 1));
  return DIV[idx];
}
function drawHeat(ctx, kx, ky, alpha) {
  const h = state.session.heatmap; if (!h?.cells?.length) return;
  const c = h.cell_cm * h.px_per_cm, maxT = Math.max(...h.cells.map((d) => d.time_s));
  for (const d of h.cells) {
    const col = divColor(d.efficiency); if (!col) continue;
    ctx.globalAlpha = alpha * (0.35 + 0.65 * Math.sqrt(d.time_s / maxT));
    ctx.fillStyle = col;
    ctx.fillRect(d.i * c * kx + 1, -(d.j + 1) * c * ky + 1, c * kx - 2, c * ky - 2);
  }
  ctx.globalAlpha = 1;
}

/* ------------------------------------------------------------------ insight */
function renderInsight() {
  const s = state.session, m = s.metrics || {};
  const tiles = [
    ["攀爬用时", fmtTime(m.climb_time_s), "第一次到最后一次接触"],
    ["换手次数", m.hand_moves ?? "—", `${fmt(m.moves_per_min, 1)} 次/分钟`],
    ["停顿", `${fmt(m.pause_time_s, 0)}<small>秒</small>`, "相邻接触间隔超 2 秒的部分"],
    ["路线直线度", m.path_straightness != null ? `${Math.round(m.path_straightness * 100)}<small>%</small>` : "—", "爬升高度 / 躯干路程"],
  ];
  $("#tiles").innerHTML = tiles.map(([k, v, d]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
  const sc = s.score;
  $("#scoreCard").innerHTML = sc ? `<div class="card" style="margin-top:12px"><h3>与人工标注对比</h3>
    <p class="muted tiny" style="margin:0 0 10px">这段来自 The Way Up，岩点由 App 自动发现（端到端，没有使用标注岩点）。</p>
    <div class="bars">${bar("接触 F1@0.5", sc["f1@0.5"].f1, "#3987e5")}${bar("接触 F1@0", sc["f1@0"].f1, "#3987e5")}
    ${bar("帧级精度", sc.frame.precision, "#3987e5")}${bar("帧级召回", sc.frame.recall, "#3987e5")}</div></div>` : "";
  drawHeightChart();
  drawWallCanvas($("#heatWrap"), $("#heatImg"), $("#heatCanvas"), (ctx, kx, ky) => drawHeat(ctx, kx, ky, 0.75));
  $("#heatRamp").style.background = `linear-gradient(90deg, ${DIV.join(",")})`;
  const per = Object.keys(LIMBS).map((k) => {
    const cs = s.contacts.filter((c) => c.limb === k);
    return [k, cs.length, cs.reduce((a, c) => a + (c.end_ms - c.start_ms), 0) / 1000];
  });
  const maxN = Math.max(1, ...per.map((p) => p[1]));
  $("#limbBars").innerHTML = per.map(([k, n, t]) => `<div class="b"><span>${LIMBS[k].name}</span>
    <div class="track"><div class="fill" style="width:${n / maxN * 100}%;background:${LIMBS[k].color}"></div></div><span class="num">${n} 次</span></div>`).join("")
    + `<p class="muted tiny" style="margin:4px 0 0">${per.map(([k, , t]) => `${LIMBS[k].name} ${t.toFixed(0)}s`).join(" · ")}（累计接触时长）</p>`;
  state.holdsDraft = state.holdsDraft || s.holds.map((h) => ({ ...h }));
  drawHolds();
  const p = s.params || {};
  setSlider("pSpeed", "oSpeed", p.still_speed, (v) => v.toFixed(2));
  setSlider("pStill", "oStill", p.min_still_ms, (v) => v.toFixed(0));
  setSlider("pBridge", "oBridge", p.bridge_ms, (v) => v.toFixed(0));
}
const bar = (label, v, color) => `<div class="b"><span>${label}</span><div class="track"><div class="fill" style="width:${(v || 0) * 100}%;background:${color}"></div></div><span class="num">${fmt(v)}</span></div>`;
function setSlider(id, out, v, f) { const el = $("#" + id); el.value = v; $("#" + out).textContent = f(+v); el.oninput = () => $("#" + out).textContent = f(+el.value); }

function drawHeightChart() {
  const svg = $("#heightChart"), s = state.session;
  const pts = (s.profile || []).filter((p) => p.height_cm != null);
  if (pts.length < 2) { svg.innerHTML = '<text x="180" y="85" text-anchor="middle" fill="#898781" font-size="12">没有足够的姿态数据</text>'; return; }
  const W = 360, H = 170, L = 34, R = 8, T = 10, B = 22;
  const tMax = Math.max(...pts.map((p) => p.t)), yMax = Math.max(50, ...pts.map((p) => p.height_cm));
  const x = (t) => L + t / tMax * (W - L - R), y = (h) => H - B - h / yMax * (H - T - B);
  const step = niceStep(yMax / 3), unit = s.heatmap && s.metrics?.torso_path_m != null ? "cm" : "cm";
  let g = '<g class="grid">';
  for (let v = 0; v <= yMax; v += step) g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>`;
  g += "</g><g class='axis'>";
  for (let v = 0; v <= yMax; v += step) g += `<text x="${L - 6}" y="${y(v) + 3}" text-anchor="end">${v >= 100 ? (v / 100).toFixed(1) + "m" : v + unit}</text>`;
  const tStep = niceStep(tMax / 4);
  for (let t = 0; t <= tMax; t += tStep) g += `<text x="${x(t)}" y="${H - 6}" text-anchor="middle">${fmtTime(t)}</text>`;
  g += "</g>";
  const moves = (s.moves || []).map((m) => `<line x1="${x(m.end_ms / 1000)}" x2="${x(m.end_ms / 1000)}" y1="${T}" y2="${H - B}" stroke="${LIMBS[m.limb].color}" stroke-opacity=".35" stroke-width="1"/>`).join("");
  const path = pts.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.height_cm).toFixed(1)}`).join("");
  svg.innerHTML = `${g}${moves}<line class="baseline" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/>
    <path class="series" d="${path}" stroke="#f0efec"/>
    <g id="hc-tip" visibility="hidden"><line id="hc-x" y1="${T}" y2="${H - B}" stroke="#898781" stroke-dasharray="2 3"/>
    <circle id="hc-dot" r="4" fill="#f0efec" stroke="#1a1a19" stroke-width="2"/><rect class="tooltip" id="hc-box" width="92" height="20" rx="6"/><text class="tip" id="hc-text"></text></g>
    <rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent" id="hc-hit"/>`;
  const hit = $("#hc-hit"), tip = $("#hc-tip");
  const move = (ev) => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W;
    const t = (px - L) / (W - L - R) * tMax;
    const p = pts.reduce((a, b) => Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a);
    tip.setAttribute("visibility", "visible");
    $("#hc-x").setAttribute("x1", x(p.t)); $("#hc-x").setAttribute("x2", x(p.t));
    $("#hc-dot").setAttribute("cx", x(p.t)); $("#hc-dot").setAttribute("cy", y(p.height_cm));
    const bx = Math.min(x(p.t) + 8, W - R - 92);
    $("#hc-box").setAttribute("x", bx); $("#hc-box").setAttribute("y", T);
    const text = $("#hc-text"); text.setAttribute("x", bx + 8); text.setAttribute("y", T + 13);
    text.textContent = `${fmtTime(p.t)} · ${(p.height_cm / 100).toFixed(2)} m`;
  };
  hit.onpointermove = move; hit.onpointerdown = move;
  hit.onpointerleave = () => tip.setAttribute("visibility", "hidden");
  hit.onclick = (ev) => { const r = svg.getBoundingClientRect(); video.currentTime = Math.max(0, ((ev.clientX - r.left) / r.width * W - L) / (W - L - R) * tMax); show("replay"); };
}
function niceStep(raw) { const p = 10 ** Math.floor(Math.log10(Math.max(raw, 1e-6))); const n = raw / p; return (n < 1.5 ? 1 : n < 3.5 ? 2 : n < 7.5 ? 5 : 10) * p; }

function drawWallCanvas(wrap, img, canvas, paint) {
  const go = () => {
    const r = img.getBoundingClientRect(), dpr = devicePixelRatio || 1, s = state.session;
    canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
    const ctx = canvas.getContext("2d"); ctx.clearRect(0, 0, canvas.width, canvas.height);
    paint(ctx, canvas.width / s.width, canvas.height / s.height, dpr);
  };
  img.complete && img.naturalWidth ? go() : (img.onload = go);
}

/* ------------------------------------------------------------------ hold editing */
function drawHolds() {
  drawWallCanvas($("#holdWrap"), $("#holdImg"), $("#holdCanvas"), (ctx, kx, ky, dpr) => {
    for (const h of state.holdsDraft) {
      ctx.lineWidth = 2 * dpr;
      ctx.strokeStyle = h.added ? "#3987e5" : h.used === false ? "rgba(240,239,236,.35)" : "#f0efec";
      roundRect(ctx, h.x * kx, h.y * ky, h.w * kx, h.h * ky, 5 * dpr); ctx.stroke();
      ctx.fillStyle = "#f0efec"; ctx.font = `${10 * dpr}px system-ui`; ctx.fillText(String(h.id), (h.x + h.w) * kx + 2 * dpr, h.y * ky + 9 * dpr);
    }
  });
  const changed = JSON.stringify(state.holdsDraft.map((h) => [h.x, h.y])) !== JSON.stringify(state.session.holds.map((h) => [h.x, h.y]));
  $("#applyHolds").disabled = !changed;
}
$("#holdCanvas").onclick = (ev) => {
  const s = state.session, r = ev.target.getBoundingClientRect();
  const x = (ev.clientX - r.left) / r.width * s.width, y = (ev.clientY - r.top) / r.height * s.height;
  const hit = state.holdsDraft.findIndex((h) => x >= h.x - 4 && x <= h.x + h.w + 4 && y >= h.y - 4 && y <= h.y + h.h + 4);
  if (hit >= 0) state.holdsDraft.splice(hit, 1);
  else {
    const size = (s.scale_px || 100) * 0.28;
    state.holdsDraft.push({ id: Math.max(-1, ...state.holdsDraft.map((h) => h.id)) + 1, x: x - size / 2, y: y - size / 2, w: size, h: size, cx: x, cy: y, added: true });
  }
  drawHolds();
};
$("#resetHolds").onclick = () => { state.holdsDraft = state.session.holds.map((h) => ({ ...h })); drawHolds(); };
$("#applyHolds").onclick = () => reanalyse({ holds: state.holdsDraft.map((h, i) => ({ id: i, x: h.x, y: h.y, w: h.w, h: h.h, cx: h.cx ?? h.x + h.w / 2, cy: h.cy ?? h.y + h.h / 2 })) });
$("#applyParams").onclick = () => reanalyse({ params: { still_speed: +$("#pSpeed").value, min_still_ms: +$("#pStill").value, bridge_ms: +$("#pBridge").value } });
async function reanalyse(body) {
  toast("重新计算中…");
  try {
    state.session = await api(`/api/sessions/${state.sid}/reanalyse`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    state.holdsDraft = null; renderStrip(); renderMoves(); renderInsight(); toast(`完成：${state.session.moves.length} 步`);
  } catch (err) { toast(err.message); }
}

/* ------------------------------------------------------------------ benchmark */
const BENCH_NAMES = { full_tuned: "App 默认（dev 调参）", full: "未调参", lite: "轻量模型" };
async function loadBench() {
  if (!state.bench) {
    try { state.bench = await api("/api/benchmark"); } catch { state.bench = {}; }
  }
  const keys = Object.keys(BENCH_NAMES).filter((k) => state.bench[k]);
  if (!keys.length) { $("#benchTiles").innerHTML = '<div class="empty">还没有评测报告。运行 python climbvision/eval/benchmark.py</div>'; return; }
  state.benchKey = state.benchKey && keys.includes(state.benchKey) ? state.benchKey : (keys.includes("full_tuned") ? "full_tuned" : keys[0]);
  $("#benchPick").innerHTML = keys.map((k) => `<button data-k="${k}" class="${k === state.benchKey ? "on" : ""}">${BENCH_NAMES[k]}</button>`).join("");
  $$("#benchPick button").forEach((b) => b.onclick = () => { state.benchKey = b.dataset.k; loadBench(); });
  const rep = state.bench[state.benchKey], A = rep.oracle.summary.test, Bs = rep.auto.summary.test;
  $("#benchTiles").innerHTML = [
    ["接触 F1@0.5 · 给定岩点", fmt(A["f1@0.5"].f1), `手 ${fmt(A["hand@0.5"].f1)} · 脚 ${fmt(A["foot@0.5"].f1)}`],
    ["接触 F1@0.5 · 端到端", fmt(Bs["f1@0.5"].f1), `自动岩点 · ${fmt(Bs.auto_holds, 0)} 个/次`],
    ["用过的岩点 F1", fmt(A.hold_set.f1), `Jaccard ${fmt(A.jaccard)}`],
    ["帧级精度 / 召回", `${fmt(A.frame.precision)}<small>/ ${fmt(A.frame.recall)}</small>`, `岩点一致 ${fmt(A.hold_agreement)}`],
  ].map(([k, v, d]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
  // two series (given holds / auto holds) per threshold: categorical slots 1 and 2, legend + direct values
  const rows = [["tIoU ≥ 0", "f1@0.0"], ["tIoU ≥ 0.3", "f1@0.3"], ["tIoU ≥ 0.5", "f1@0.5"]];
  $("#benchBars").innerHTML = rows.map(([label, k]) => bar(label, A[k].f1, "#3987e5") + bar("", Bs[k].f1, "#d95926")).join("");
  $("#benchLegend").innerHTML = '<span><i style="background:#3987e5"></i>给定岩点</span><span><i style="background:#d95926"></i>自动岩点（端到端）</span>';
  $("#benchErr").innerHTML = [
    bar("遮挡<50% 召回", A.recall_occluded_light[0], "#3987e5"),
    bar("遮挡≥50% 召回", A.recall_occluded_heavy[0], "#3987e5"),
    bar("被用岩点召回", Bs.used_hold_recall, "#d95926"),
    bar("脚点召回", Bs.foothold_recall, "#d95926"),
    bar("自动岩点精度", Bs.auto_precision, "#d95926"),
  ].join("") + `<p class="muted tiny" style="margin:6px 0 0">蓝 = 接触检测（给定岩点），橙 = 岩点发现。遮挡≥50% 的真值接触 n=${A.recall_occluded_heavy[1]}，其余 n=${A.recall_occluded_light[1]}。</p>`;
  const agree = rep.oracle.summary.metric_agreement, names = { climb_time_s: "攀爬用时", pause_time_s: "停顿", hand_moves: "换手次数", foot_contacts: "脚接触次数", mean_hand_contact_s: "手平均接触", repeat_hand_contacts: "重复抓握" };
  $("#benchAgree").innerHTML = "<tr><th>指标</th><th>真值</th><th>自动</th><th>ICC</th><th>ρ</th><th></th></tr>" + Object.entries(names).filter(([k]) => agree[k]).map(([k, n]) => {
    const a = agree[k], ok = a.icc >= 0.75 ? ["✓", "#0ca30c", "可用"] : a.spearman >= 0.7 ? ["~", "#fab219", "仅排序"] : ["✕", "#d03b3b", "不可靠"];
    return `<tr><td>${n}</td><td>${fmt(a.truth_mean, 1)}</td><td>${fmt(a.pred_mean, 1)}</td><td>${fmt(a.icc)}</td><td>${fmt(a.spearman)}</td><td><span style="color:${ok[1]}">${ok[0]}</span> ${ok[2]}</td></tr>`;
  }).join("");
  $("#benchRows").innerHTML = "<tr><th>尝试</th><th>集</th><th>真值</th><th>预测</th><th>F1@0.5</th><th>端到端</th></tr>" + rep.oracle.attempts.map((a, i) => {
    const b = rep.auto.attempts[i];
    return `<tr><td>${a.pid} ${a.route === "green" ? "绿" : "橙"}</td><td>${a.split}</td><td>${a.n_truth}</td><td>${a.n_pred}</td><td>${fmt(a["f1@0.5"].f1)}</td><td>${fmt(b["f1@0.5"].f1)}</td></tr>`;
  }).join("");
  $("#benchMeta").textContent = `报告生成于 ${rep.meta.generated} · 姿态模型 ${rep.meta.model} · 参数 ${JSON.stringify(rep.meta.params)}`;
}

/* ------------------------------------------------------------------ boot */
show("home");
