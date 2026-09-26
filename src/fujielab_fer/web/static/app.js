// fujielab-fer ライブデモ（ブラウザ側）
// カメラの映像はブラウザで表示し、JPEG をサーバーへ 1 枚ずつ送って結果（JSON）だけを受け取り、映像の上に描く。
"use strict";

const EMO = [
  { key: "neutral", ja: "中立", en: "Neutral" },
  { key: "happy", ja: "喜び", en: "Happy" },
  { key: "sad", ja: "悲しみ", en: "Sad" },
  { key: "surprise", ja: "驚き", en: "Surprise" },
  { key: "fear", ja: "恐れ", en: "Fear" },
  { key: "disgust", ja: "嫌悪", en: "Disgust" },
  { key: "anger", ja: "怒り", en: "Anger" },
];
const AU_DESC = {
  AU01: "眉の内側を上げる", AU02: "眉の外側を上げる", AU04: "眉を寄せて下げる", AU05: "上まぶたを上げる",
  AU06: "頬を上げる", AU07: "まぶたを緊張させる", AU09: "鼻にしわを寄せる", AU10: "上唇を上げる",
  AU11: "鼻唇溝を深める", AU12: "口角を上げる", AU14: "えくぼをつくる", AU15: "口角を下げる",
  AU17: "下唇を押し上げる", AU20: "唇を横に引く", AU23: "唇を緊張させる", AU24: "唇を押し付ける",
  AU25: "唇を開く", AU26: "顎を下げる", AU28: "唇を吸い込む", AU43: "目を閉じる",
};
const HISTORY_SEC = 20;
const VA_TRAIL_SEC = 3;

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
const grab = document.createElement("canvas"), gctx = grab.getContext("2d");

const S = {
  ws: null, stream: null, running: false, inflight: null, nextId: 1, latest: null, info: null,
  selected: null, history: [], fpsT: [], rttEma: null, recording: null, aus: [],
};

// ---------------------------------------------------------------- 色（CSS の変数から）
let colors = {};
function readColors() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  colors = { ink: v("--ink"), muted: v("--muted"), line: v("--line"), track: v("--track"), accent: v("--accent"),
    emo: EMO.map((e) => v(`--emo-${e.key}`)) };
}
readColors();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readColors(); drawPanels(); });

// ---------------------------------------------------------------- パネルの骨組み
function buildPanel(aus) {
  $("emoBars").innerHTML = EMO.map((e, i) => `
    <div class="bar"><span>${e.ja}</span><div class="track"><div class="fill" id="eb${i}"
      style="background:${colors.emo[i]}"></div></div><span class="val" id="ev${i}">–</span></div>`).join("");
  $("legend").innerHTML = EMO.map((e, i) => `<span><i style="background:${colors.emo[i]}"></i>${e.ja}</span>`).join("");
  S.aus = aus;
  $("auList").innerHTML = aus.map((a, i) => `
    <div class="au" id="au${i}" title="${a}: ${AU_DESC[a] || ""}"><span class="name">${a.replace("AU0", "AU")}</span>
      <div class="track"><div class="fill" id="af${i}"></div></div><span class="val" id="av${i}">–</span>
      <span class="desc">${AU_DESC[a] || ""}</span></div>`).join("");
}
buildPanel(Object.keys(AU_DESC));

// ---------------------------------------------------------------- カメラ
async function listCameras() {
  const sel = $("camSel"), cur = sel.value;
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  sel.innerHTML = devs.map((d, i) => `<option value="${d.deviceId}">${d.label || "カメラ " + (i + 1)}</option>`).join("");
  if (cur && devs.some((d) => d.deviceId === cur)) sel.value = cur;
}

async function startCamera() {
  stopCamera();
  const id = $("camSel").value;
  S.stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { deviceId: id ? { exact: id } : undefined, width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  video.srcObject = S.stream;
  await video.play();
  await listCameras();
  const track = S.stream.getVideoTracks()[0];
  if (track && track.getSettings().deviceId) $("camSel").value = track.getSettings().deviceId;
}

function stopCamera() {
  if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
  S.stream = null;
  video.srcObject = null;
}

// ---------------------------------------------------------------- サーバーとの接続
function connect() {
  if (S.ws && S.ws.readyState <= 1) return;
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  S.ws = ws;
  setConn("接続中…", "off");
  ws.onopen = () => { setConn("接続", "on"); sendConfig(); pump(); };
  ws.onclose = () => {
    setConn("切断", "bad");
    S.inflight = null;
    if (S.running) setTimeout(connect, 1000);
  };
  ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
}

function setConn(text, cls) {
  const el = $("conn");
  el.textContent = text;
  el.className = `pill ${cls}`;
}

function sendConfig() {
  if (!S.ws || S.ws.readyState !== 1) return;
  S.ws.send(JSON.stringify({ type: "config", detect_interval: +$("detInt").value, smoothing: +$("smooth").value,
    mesh: $("showMesh").checked }));
}

function onMessage(m) {
  if (m.type === "hello") {
    S.info = m;
    const gpu = m.gpu ? `${m.gpu}` : m.device;
    $("server").textContent = `${gpu} ・ 検出 ${m.det_backend} ${m.det_size}${m.compile ? " ・ compile" : ""}`;
    $("server").title = $("server").textContent;
    if (m.aus) buildPanel(m.aus);
    return;
  }
  if (m.type !== "result" && m.type !== "error") return;
  const now = performance.now();
  if (S.inflight && m.id === S.inflight.id) {
    const rtt = now - S.inflight.t;
    S.rttEma = S.rttEma == null ? rtt : 0.9 * S.rttEma + 0.1 * rtt;
    m.scale = S.inflight.scale;
    S.inflight = null;
  } else {
    return; // 古い応答（タイムアウト後など）は捨てる
  }
  if (m.type === "result") {
    m.recv = now;
    S.latest = m;
    S.fpsT.push(now);
    while (S.fpsT.length && now - S.fpsT[0] > 2000) S.fpsT.shift();
    onResult(m);
  }
  pump();
}

// 常に 1 枚だけ送る（結果が返ってから次を送る）→ 処理が遅くても遅延が溜まらない
function pump() {
  if (!S.running || S.inflight || !S.ws || S.ws.readyState !== 1) return;
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) { setTimeout(pump, 50); return; }
  const maxSide = +$("sendSize").value;
  const scale = Math.min(1, maxSide / Math.max(vw, vh));
  const w = Math.round(vw * scale), h = Math.round(vh * scale);
  if (grab.width !== w || grab.height !== h) { grab.width = w; grab.height = h; }
  gctx.drawImage(video, 0, 0, w, h);
  const id = S.nextId++ >>> 0;
  S.inflight = { id, t: performance.now(), scale };
  grab.toBlob(async (blob) => {
    if (!blob || !S.ws || S.ws.readyState !== 1) { S.inflight = null; return; }
    const body = new Uint8Array(await blob.arrayBuffer());
    const buf = new Uint8Array(4 + body.length);
    new DataView(buf.buffer).setUint32(0, id, true);
    buf.set(body, 4);
    S.ws.send(buf);
  }, "image/jpeg", 0.8);
}
setInterval(() => { // 応答が来ないときの保険
  if (S.inflight && performance.now() - S.inflight.t > 3000) { S.inflight = null; pump(); }
  $("fps").textContent = S.fpsT.length > 1 ? (1000 * (S.fpsT.length - 1) / (S.fpsT.at(-1) - S.fpsT[0])).toFixed(1) : "–";
  $("rtt").textContent = S.rttEma == null ? "–" : S.rttEma.toFixed(0);
}, 250);

// ---------------------------------------------------------------- 結果
function pickFace(faces) {
  if (!faces.length) return null;
  const sel = faces.find((f) => f.id === S.selected);
  if (sel) return sel;
  const area = (f) => (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]);
  const f = faces.reduce((a, b) => (area(b) > area(a) ? b : a));
  if (S.selected !== f.id) { S.selected = f.id; S.history = []; }
  return f;
}

function onResult(m) {
  const f = pickFace(m.faces);
  const t = performance.now() / 1000;
  if (f) {
    S.history.push({ t, emo: f.emotion, va: f.va });
    while (S.history.length && t - S.history[0].t > HISTORY_SEC) S.history.shift();
  }
  if (S.recording) {
    S.recording.push(JSON.stringify({ time: Date.now() / 1000, width: m.w, height: m.h, timings: m.timings,
      faces: m.faces.map(({ mesh, ...rest }) => rest) }));
    $("recBtn").textContent = `■ 停止（${S.recording.length}）`;
  }
  updatePanel(f, m.timings);
}

const deg = (r) => `${(r * 180 / Math.PI).toFixed(0)}°`;
function signedDeg(r, pos, neg) {
  const d = r * 180 / Math.PI;
  if (Math.abs(d) < 3) return "正面";
  return `${d > 0 ? pos : neg} ${Math.abs(d).toFixed(0)}°`;
}

function updatePanel(f, timings) {
  if (!f) {
    $("labelJa").textContent = "–";
    $("labelJa").style.color = "";
    $("labelEn").textContent = "顔が見つかりません";
    $("faceId").textContent = "";
  } else {
    const top = f.emotion.indexOf(Math.max(...f.emotion));
    $("labelJa").textContent = EMO[top].ja;
    $("labelJa").style.color = colors.emo[top];
    $("labelEn").textContent = `${EMO[top].en} ・ ${(100 * f.emotion[top]).toFixed(0)}%`;
    $("faceId").innerHTML = `顔 #${f.id}${f.detected ? "" : "<br>追跡"}`;
    f.emotion.forEach((p, i) => {
      $(`eb${i}`).style.width = `${(100 * p).toFixed(1)}%`;
      $(`ev${i}`).textContent = `${(100 * p).toFixed(0)}%`;
    });
    f.au.forEach((p, i) => {
      const el = $(`au${i}`);
      if (!el) return;
      $(`af${i}`).style.width = `${(100 * p).toFixed(1)}%`;
      $(`av${i}`).textContent = p.toFixed(2);
      el.classList.toggle("on", p >= 0.5);
    });
    $("vNum").textContent = f.va[0].toFixed(2);
    $("aNum").textContent = f.va[1].toFixed(2);
    // pose = (pitch 上が正, roll, yaw 本人の右が正)。鏡像の表示では本人の右 = 画面の右
    $("pPitch").textContent = signedDeg(f.pose[0], "上", "下");
    $("pYaw").textContent = signedDeg(f.pose[2], "本人の右", "本人の左");
    $("pRoll").textContent = deg(f.pose[1]);
    $("gPitch").textContent = signedDeg(f.gaze[0], "上", "下");
    $("gYaw").textContent = signedDeg(f.gaze[1], "本人の右", "本人の左");
  }
  if (timings) {
    const names = { decode: "JPEG", detect: "検出", crop: "切り出し", model: "表情", server: "合計" };
    $("timings").innerHTML = Object.entries(names).filter(([k]) => k in timings)
      .map(([k, n]) => `<div>${n}<b>${timings[k].toFixed(1)}</b></div>`).join("")
      + `<div>往復<b>${S.rttEma == null ? "–" : S.rttEma.toFixed(0)}</b></div>`;
  }
  drawPanels();
}

// ---------------------------------------------------------------- パネルの図
function fitCanvas(c) {
  const r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

function drawPanels() { drawVA(); drawTimeline(); }

function drawVA() {
  const { ctx, w, h } = fitCanvas($("vaCanvas"));
  const cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - 16;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = colors.line; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();
  ctx.fillStyle = colors.muted; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "center";
  ctx.fillText("覚醒", cx, cy - R - 4); ctx.fillText("沈静", cx, cy + R + 12);
  ctx.textAlign = "right"; ctx.fillText("不快", cx - R + 22, cy - 4);
  ctx.textAlign = "left"; ctx.fillText("快", cx + R - 14, cy - 4);
  const now = performance.now() / 1000;
  const pts = S.history.filter((p) => now - p.t <= VA_TRAIL_SEC);
  const P = (va) => [cx + va[0] * R, cy - va[1] * R];
  if (pts.length > 1) {
    ctx.lineWidth = 2;
    for (let i = 1; i < pts.length; i++) {
      const a = P(pts[i - 1].va), b = P(pts[i].va);
      ctx.strokeStyle = colors.accent;
      ctx.globalAlpha = 0.15 + 0.6 * (i / pts.length);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  const last = S.history.at(-1);
  if (last) {
    const [x, y] = P(last.va);
    ctx.fillStyle = colors.accent;
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI); ctx.fill();
  }
}

function drawTimeline() {
  const { ctx, w, h } = fitCanvas($("tlCanvas"));
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 30, r: 10, t: 8, b: 16 };
  const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
  ctx.strokeStyle = colors.line; ctx.lineWidth = 1; ctx.fillStyle = colors.muted;
  ctx.font = "10px system-ui, sans-serif"; ctx.textAlign = "right";
  [0, 0.5, 1].forEach((v) => {
    const y = pad.t + ih * (1 - v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(`${v * 100}%`, pad.l - 4, y + 3);
  });
  ctx.textAlign = "center";
  for (let s = 0; s <= HISTORY_SEC; s += 5) ctx.fillText(s ? `-${s}s` : "今", pad.l + iw * (1 - s / HISTORY_SEC), h - 3);
  const now = performance.now() / 1000;
  const H = S.history;
  if (H.length < 2) return;
  const X = (t) => pad.l + iw * (1 - (now - t) / HISTORY_SEC);
  ctx.lineWidth = 1.8; ctx.lineJoin = "round";
  EMO.forEach((_, k) => {
    ctx.strokeStyle = colors.emo[k];
    ctx.beginPath();
    H.forEach((p, i) => {
      const x = X(p.t), y = pad.t + ih * (1 - p.emo[k]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

// ---------------------------------------------------------------- 映像の上の描画
function contentRect() {
  // object-fit: contain で表示されている映像の範囲
  const r = overlay.getBoundingClientRect(), vw = video.videoWidth || 16, vh = video.videoHeight || 9;
  const s = Math.min(r.width / vw, r.height / vh);
  return { x: (r.width - vw * s) / 2, y: (r.height - vh * s) / 2, s, w: vw * s, h: vh * s, cw: r.width, ch: r.height };
}

function render() {
  requestAnimationFrame(render);
  const { ctx } = fitCanvas(overlay);
  const R = contentRect();
  ctx.clearRect(0, 0, R.cw, R.ch);
  const m = S.latest;
  if (!S.running || !m || performance.now() - m.recv > 1500) return;
  const mirror = $("mirror").checked;
  // 送った画像の座標 → 表示の座標
  const k = R.s / m.scale;
  const X = (x) => (mirror ? R.x + R.w - x * k : R.x + x * k);
  const Y = (y) => R.y + y * k;
  for (const f of m.faces) {
    const top = f.emotion.indexOf(Math.max(...f.emotion));
    const col = colors.emo[top], sel = f.id === S.selected;
    const x1 = Math.min(X(f.box[0]), X(f.box[2])), x2 = Math.max(X(f.box[0]), X(f.box[2]));
    const y1 = Y(f.box[1]), y2 = Y(f.box[3]);
    if (f.mesh && $("showMesh").checked) {
      ctx.fillStyle = "rgba(120, 255, 190, 0.75)";
      for (let i = 0; i < f.mesh.length; i += 2) ctx.fillRect(X(f.mesh[i]) - 0.8, Y(f.mesh[i + 1]) - 0.8, 1.6, 1.6);
    }
    ctx.strokeStyle = col; ctx.lineWidth = sel ? 3 : 1.5;
    ctx.setLineDash(f.detected ? [] : [6, 4]);
    roundRect(ctx, x1, y1, x2 - x1, y2 - y1, 8); ctx.stroke();
    ctx.setLineDash([]);
    if ($("showGaze").checked) {
      // 視線: yaw は本人の右（画像の左）が正、pitch は上が正
      const [pitch, yaw] = f.gaze, L = (x2 - x1) * 0.7;
      let dx = -Math.sin(yaw) * Math.cos(pitch) * L;
      const dy = -Math.sin(pitch) * L;
      if (mirror) dx = -dx;
      const nx = X(f.nose[0]), ny = Y(f.nose[1]);
      arrow(ctx, nx, ny, nx + dx, ny + dy, "#ff9f1c");
    }
    const label = `${EMO[top].ja} ${(100 * f.emotion[top]).toFixed(0)}%`;
    ctx.font = "600 14px system-ui, sans-serif";
    const tw = ctx.measureText(label).width + 12;
    const ly = Math.max(0, y1 - 24);
    ctx.fillStyle = col; roundRect(ctx, x1, ly, tw, 22, 6); ctx.fill();
    ctx.fillStyle = "#fff"; ctx.textAlign = "left"; ctx.fillText(label, x1 + 6, ly + 16);
  }
}
requestAnimationFrame(render);

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

function arrow(ctx, x0, y0, x1, y1, col) {
  const a = Math.atan2(y1 - y0, x1 - x0), hl = 9;
  ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - hl * Math.cos(a - 0.45), y1 - hl * Math.sin(a - 0.45));
  ctx.lineTo(x1 - hl * Math.cos(a + 0.45), y1 - hl * Math.sin(a + 0.45));
  ctx.closePath(); ctx.fill();
}

// 顔をクリックして選ぶ
overlay.addEventListener("click", (ev) => {
  const m = S.latest;
  if (!m) return;
  const r = overlay.getBoundingClientRect(), R = contentRect(), k = R.s / m.scale;
  let x = (ev.clientX - r.left - R.x) / k;
  const y = (ev.clientY - r.top - R.y) / k;
  if ($("mirror").checked) x = R.w / k - x;
  const hit = m.faces.find((f) => x >= f.box[0] && x <= f.box[2] && y >= f.box[1] && y <= f.box[3]);
  if (hit && hit.id !== S.selected) { S.selected = hit.id; S.history = []; }
});

// ---------------------------------------------------------------- 操作
async function start() {
  if (!window.isSecureContext || !navigator.mediaDevices) {
    $("secureHint").hidden = false;
    return;
  }
  try {
    await startCamera();
  } catch (e) {
    alert(`カメラを開けません: ${e.name} ${e.message}`);
    return;
  }
  S.running = true;
  $("placeholder").hidden = true;
  $("startBtn").textContent = "停止";
  $("startBtn").classList.remove("primary");
  video.classList.toggle("mirror", $("mirror").checked);
  connect();
  pump();
}

function stop() {
  S.running = false;
  stopCamera();
  if (S.ws) S.ws.close();
  S.ws = null; S.inflight = null; S.latest = null;
  setConn("未接続", "off");
  $("placeholder").hidden = false;
  $("startBtn").textContent = "開始";
  $("startBtn").classList.add("primary");
}

$("startBtn").onclick = () => (S.running ? stop() : start());
$("startBig").onclick = start;
$("camSel").onchange = async () => { if (S.running) { try { await startCamera(); } catch (e) { alert(e.message); } } };
$("mirror").onchange = () => video.classList.toggle("mirror", $("mirror").checked);
$("detInt").onchange = sendConfig;
$("smooth").oninput = sendConfig;
$("showMesh").onchange = sendConfig;
$("recBtn").onclick = () => {
  if (!S.recording) {
    S.recording = [];
    $("recBtn").classList.add("rec");
    $("recBtn").textContent = "■ 停止（0）";
    return;
  }
  const lines = S.recording;
  S.recording = null;
  $("recBtn").classList.remove("rec");
  $("recBtn").textContent = "● 記録";
  if (!lines.length) return;
  const blob = new Blob([lines.join("\n") + "\n"], { type: "application/x-ndjson" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `fer_${new Date().toISOString().replace(/[:.]/g, "-")}.jsonl`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
window.addEventListener("resize", drawPanels);
if (!window.isSecureContext) $("secureHint").hidden = false;
drawPanels();
