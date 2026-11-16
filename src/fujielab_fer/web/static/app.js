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
// 顔の線画に添える名前（短く）と、置く側（画面の左 = -1、右 = 1）
const AU_SHORT = {
  AU01: "眉の内側を上げる", AU02: "眉の外側を上げる", AU04: "眉をひそめる", AU05: "目を見開く",
  AU06: "頬を上げる", AU07: "目を細める", AU09: "鼻にしわを寄せる", AU10: "上唇を上げる",
  AU11: "ほうれい線を深める", AU12: "口角を上げる", AU14: "えくぼ", AU15: "口角を下げる",
  AU17: "下唇を押し上げる", AU20: "唇を横に引く", AU23: "唇を引き締める", AU24: "唇を押し付ける",
  AU25: "唇を開く", AU26: "あごを下げる", AU28: "唇を巻き込む", AU43: "目を閉じる",
};
const AU_SIDE = {
  AU01: -1, AU02: 1, AU04: -1, AU05: 1, AU06: 1, AU07: -1, AU09: -1, AU10: 1, AU11: -1, AU12: 1,
  AU14: -1, AU15: -1, AU17: 1, AU20: 1, AU23: -1, AU24: 1, AU25: -1, AU26: 1, AU28: -1, AU43: -1,
};
const HISTORY_SEC = 20;
const FONT = `system-ui, -apple-system, "Hiragino Sans", "Noto Sans JP", sans-serif`;
// 図の字・線の太さは CSS の rem（画面の大きさと「字 −＋」で変わる）に合わせる
const rem = () => parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
const VA_TRAIL_SEC = 3;

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
const grab = document.createElement("canvas"), gctx = grab.getContext("2d");

const S = {
  ws: null, stream: null, running: false, inflight: null, nextId: 1, latest: null, info: null,
  selected: null, history: [], fpsT: [], rttEma: null, recording: null, aus: [], au: null,
};

// ---------------------------------------------------------------- 色（CSS の変数から）
let colors = {};
function readColors() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  colors = { ink: v("--ink"), panel: v("--panel"), muted: v("--muted"), line: v("--line"), track: v("--track"), accent: v("--accent"),
    au: v("--au"), lip: v("--lip"), emo: EMO.map((e) => v(`--emo-${e.key}`)) };
}
readColors();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readColors(); drawPanels(); });

// 字・図の大きさの倍率（「字 −＋」。ブラウザに覚えさせる）
const FS_STEPS = [0.8, 0.9, 1, 1.12, 1.25, 1.4, 1.6];
let fsIdx = 2;
try { const v = +localStorage.getItem("fer.fs"); if (FS_STEPS.includes(v)) fsIdx = FS_STEPS.indexOf(v); } catch (e) { /* 無くてよい */ }
function setFs(i) {
  fsIdx = Math.max(0, Math.min(FS_STEPS.length - 1, i));
  document.documentElement.style.setProperty("--fs", FS_STEPS[fsIdx]);
  try { localStorage.setItem("fer.fs", FS_STEPS[fsIdx]); } catch (e) { /* 無くてよい */ }
  requestAnimationFrame(() => { drawPanels(); drawCodec(); });
}
document.documentElement.style.setProperty("--fs", FS_STEPS[fsIdx]);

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
  if (video.getAttribute("src")) { video.pause(); video.removeAttribute("src"); video.load(); }
}

// ---------------------------------------------------------------- 動画の入力（コーパスの対話の動画）
const isCamera = () => $("srcSel").value === "camera";
let samples = [];

async function loadSamples() {
  try {
    samples = (await (await fetch("/api/samples")).json()).samples;
  } catch (e) { return; }
  const sel = $("srcSel"), cur = sel.value;
  const groups = {};
  for (const s of samples) (groups[s.corpus_ja] ||= []).push(s);
  const mark = { ready: "", preparing: "（変換中）", none: "（未変換）", error: "（エラー）" };
  sel.innerHTML = `<option value="camera">カメラ</option>` + Object.entries(groups).map(([g, list]) =>
    `<optgroup label="${g}">` + list.map((s) =>
      `<option value="${s.id}" ${s.state === "error" ? "disabled" : ""}>${s.title}${mark[s.state] ?? ""}</option>`).join("")
    + "</optgroup>").join("");
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
  if (samples.some((s) => s.state === "preparing")) setTimeout(loadSamples, 3000);
}
loadSamples();

async function waitSample(id) {
  const st = $("phStatus");
  await fetch(`/api/samples/${id}/prepare`, { method: "POST" });
  for (;;) {
    const s = (await (await fetch("/api/samples")).json()).samples.find((x) => x.id === id);
    if (!s || s.state === "error") throw new Error(s ? s.error : "動画がありません");
    if (s.state === "ready") { st.hidden = true; return; }
    st.hidden = false; st.textContent = "動画をブラウザ向けに変換しています（初回だけ、1 分ほど）…";
    $("placeholder").hidden = false;
    await new Promise((r) => setTimeout(r, 1000));
  }
}

async function startVideo(id) {
  stopCamera();
  await waitSample(id);
  if (!S.running && !S.starting) return;
  video.src = `/samples/${id}.mp4`;
  video.loop = true;
  video.muted = !$("audio").checked;
  await video.play();
}

async function startSource() {
  const cam = isCamera();
  $("camLabel").hidden = !cam;
  $("audioLabel").hidden = cam;
  if (cam) await startCamera(); else await startVideo($("srcSel").value);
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
  const c = { type: "config", detect_interval: +$("detInt").value, smoothing: +$("smooth").value,
    mesh: $("showMesh").checked, select: S.selected };
  if (C.info) c.codec_nq = +$("codecNq").value;
  S.ws.send(JSON.stringify(c));
}

function onMessage(m) {
  if (m.type === "hello") {
    S.info = m;
    const gpu = m.gpu ? `${m.gpu}` : m.device;
    $("server").textContent = `${gpu} ・ 検出 ${m.det_backend} ${m.det_size}${m.compile ? " ・ compile" : ""}`;
    $("server").title = $("server").textContent;
    if (m.aus) buildPanel(m.aus);
    setupCodec(m.codec);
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
  if (S.selected !== f.id) { S.selected = f.id; S.history = []; sendConfig(); }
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
  if (m.codec) onCodec(m.codec);
}

const deg = (r) => `${(r * 180 / Math.PI).toFixed(0)}°`;
function signedDeg(r, pos, neg) {
  const d = r * 180 / Math.PI;
  if (Math.abs(d) < 3) return "正面";
  return `${d > 0 ? pos : neg} ${Math.abs(d).toFixed(0)}°`;
}

function updatePanel(f, timings) {
  S.au = f ? f.au : null;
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
    $("pYaw").textContent = signedDeg(f.pose[2], "右", "左");
    $("pRoll").textContent = deg(f.pose[1]);
    $("gPitch").textContent = signedDeg(f.gaze[0], "上", "下");
    $("gYaw").textContent = signedDeg(f.gaze[1], "右", "左");
  }
  if (timings) {
    const names = { decode: "JPEG", detect: "検出", crop: "切り出し", model: "表情", codec: "符号化", server: "合計" };
    $("timings").innerHTML = "処理時間 ms" + Object.entries(names).filter(([k]) => k in timings)
      .map(([k, n]) => `<span>${n}<b>${timings[k].toFixed(1)}</b></span>`).join("")
      + `<span>往復<b>${S.rttEma == null ? "–" : S.rttEma.toFixed(0)}</b></span>`;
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

function drawPanels() { drawVA(); drawTimeline(); drawAUFace(); }

function drawVA() {
  const { ctx, w, h } = fitCanvas($("vaCanvas"));
  const r = rem(), fs = 0.82 * r;
  const cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - fs * 1.3;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = colors.line; ctx.lineWidth = Math.max(1, 0.1 * r);
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();
  ctx.fillStyle = colors.muted; ctx.font = `${fs}px ${FONT}`; ctx.textAlign = "center";
  ctx.fillText("覚醒", cx, cy - R - fs * 0.3); ctx.fillText("沈静", cx, cy + R + fs * 1.05);
  ctx.textAlign = "left"; ctx.fillText("不快", cx - R + fs * 0.2, cy - fs * 0.35);
  ctx.textAlign = "right"; ctx.fillText("快", cx + R - fs * 0.2, cy - fs * 0.35);
  const now = performance.now() / 1000;
  const pts = S.history.filter((p) => now - p.t <= VA_TRAIL_SEC);
  const P = (va) => [cx + va[0] * R, cy - va[1] * R];
  if (pts.length > 1) {
    ctx.lineWidth = Math.max(2, 0.25 * r); ctx.lineCap = "round";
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
    ctx.beginPath(); ctx.arc(x, y, 0.55 * r, 0, 2 * Math.PI); ctx.fill();
  }
}

function drawTimeline() {
  const { ctx, w, h } = fitCanvas($("tlCanvas"));
  ctx.clearRect(0, 0, w, h);
  const r = rem(), fs = 0.78 * r;
  const pad = { l: 3.2 * fs, r: 1.2 * fs, t: 0.6 * fs, b: 1.9 * fs };
  const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
  ctx.strokeStyle = colors.line; ctx.lineWidth = Math.max(1, 0.08 * r); ctx.fillStyle = colors.muted;
  ctx.font = `${fs}px ${FONT}`; ctx.textAlign = "right";
  [0, 0.5, 1].forEach((v) => {
    const y = pad.t + ih * (1 - v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(`${v * 100}%`, pad.l - fs * 0.3, y + fs * 0.35);
  });
  ctx.textAlign = "center";
  for (let s = 0; s <= HISTORY_SEC; s += 5) ctx.fillText(s ? `-${s}s` : "今", pad.l + iw * (1 - s / HISTORY_SEC), h - fs * 0.2);
  const now = performance.now() / 1000;
  const H = S.history;
  if (H.length < 2) return;
  const X = (t) => pad.l + iw * (1 - (now - t) / HISTORY_SEC);
  ctx.lineWidth = Math.max(2, 0.2 * r); ctx.lineJoin = "round";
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

// ---------------------------------------------------------------- AU の顔の線画
// AU の確率で正面の顔の部品を動かし、0.5 以上の AU には動きの向きの矢印と名前を添える。
// 顔の座標: 幅 ±100（耳まで ±120）、上が負、目は y = -32、口は y = 64、あごは y = 142（+ AU26 で下がる）
const AU_ON = 0.5;
const auAmt = (p) => Math.max(0, Math.min(1, (p - 0.2) / 0.6));   // 低い確率の揺れでは動かさない

function drawAUFace() {
  const { ctx, w, h } = fitCanvas($("auCanvas"));
  ctx.clearRect(0, 0, w, h);
  const r = rem();
  const P = {};
  S.aus.forEach((n, i) => { P[n] = S.au ? S.au[i] ?? 0 : 0; });
  const A = (n) => auAmt(P[n] ?? 0);
  const s = Math.min((w * 0.5) / 250, (h - 0.4 * r) / 325);
  const cx = w / 2, cy = h / 2 - 6 * s;
  const LW = Math.max(2, 0.16 * r) / s;          // 輪郭の線（画面で 2 px 以上）

  // 部品の形（矢印の位置にも使う）
  const j = 20 * A("AU26");
  const inY = -62 - 14 * A("AU01") + 9 * A("AU04"), outY = -60 - 12 * A("AU02") + 4 * A("AU04");
  const inX = 18 - 6 * A("AU04");
  const ey = -32, ew = 23;
  const eyeUp = 13 * (1 + 0.55 * A("AU05") - 0.4 * A("AU07") - 0.25 * A("AU06")) * (1 - A("AU43"));
  const eyeLo = 8 * (1 - 0.45 * A("AU07") - 0.4 * A("AU06")) * (1 - A("AU43"));
  const nUp = 4 * A("AU09") + 2 * A("AU10");
  const mcx = 31 + 8 * A("AU12") + 11 * A("AU20") - 4 * A("AU14") - 6 * A("AU23") - 4 * A("AU24") - 5 * A("AU28") - 5 * A("AU26");
  const mcy = 64 - 10 * A("AU12") + 9 * A("AU15") + 2 * A("AU20") + 2 * A("AU17");
  const gap = 5 * A("AU25") + 22 * A("AU26");
  const thin = Math.max(0.5 * A("AU23"), 0.6 * A("AU24"), 0.9 * A("AU28"));
  const tu = 8 * (1 - thin), tl = 10 * (1 - thin);
  const uy = 64 - 0.3 * gap - 5 * A("AU10"), ly = 64 + 0.7 * gap - 4 * A("AU17");
  const q = (y) => 2 * y - mcy;                   // 口角を通り、中央（x = 0）で y を通る 2 次曲線の制御点

  ctx.save();
  ctx.translate(cx, cy); ctx.scale(s, s);
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.strokeStyle = colors.ink; ctx.lineWidth = LW;
  const line = (pts, alpha = 1, lw = LW) => {     // pts: [x0, y0, "q", cx, cy, x1, y1, ...] の簡単な折れ線・曲線
    if (alpha <= 0.02) return;
    ctx.save(); ctx.globalAlpha = alpha; ctx.lineWidth = lw; ctx.beginPath(); ctx.moveTo(pts[0], pts[1]);
    for (let i = 2; i < pts.length;) {
      if (pts[i] === "q") { ctx.quadraticCurveTo(pts[i + 1], pts[i + 2], pts[i + 3], pts[i + 4]); i += 5; }
      else { ctx.lineTo(pts[i], pts[i + 1]); i += 2; }
    }
    ctx.stroke(); ctx.restore();
  };

  // 輪郭と耳
  ctx.beginPath();
  ctx.moveTo(-98, -30);
  ctx.bezierCurveTo(-98, -175, 98, -175, 98, -30);
  ctx.bezierCurveTo(98, 45, 70, 135 + j, 0, 142 + j);
  ctx.bezierCurveTo(-70, 135 + j, -98, 45, -98, -30);
  ctx.fillStyle = colors.panel; ctx.fill(); ctx.stroke();
  for (const sd of [-1, 1]) {
    ctx.beginPath(); ctx.moveTo(sd * 98, -38); ctx.bezierCurveTo(sd * 120, -48, sd * 122, 14, sd * 97, 18); ctx.stroke();
  }
  // 額のしわ（AU1・2）と眉間のしわ（AU4）
  const fw = Math.max(A("AU01"), A("AU02"));
  for (const [yy, hw] of [[-98, 44], [-110, 38], [-122, 30]]) line([-hw, yy, "q", -hw / 2, yy - 5, 0, yy, "q", hw / 2, yy + 5, hw, yy], fw, LW * 0.8);
  for (const sd of [-1, 1]) line([sd * 7, -76, sd * 5, -60], A("AU04"), LW * 0.8);

  for (const sd of [-1, 1]) {
    // 眉（内側は AU1 で上がり AU4 で下がって寄る、外側は AU2 で上がる）
    line([sd * inX, inY, "q", sd * 46, (inY + outY) / 2 - 12 - 6 * A("AU02") + 6 * A("AU04"), sd * 74, outY], 1, LW * 2.2);
    // 目（上まぶたは AU5 で上がり AU7・6 で下がる、AU43 で閉じる）
    const ex = sd * 45;
    if (eyeUp + eyeLo < 2.5) {
      line([ex - ew, ey, "q", ex, ey + 8, ex + ew, ey], 1, LW * 1.3);
    } else {
      ctx.beginPath();
      ctx.moveTo(ex - ew, ey); ctx.quadraticCurveTo(ex, ey - 2 * eyeUp, ex + ew, ey); ctx.quadraticCurveTo(ex, ey + 2 * eyeLo, ex - ew, ey);
      ctx.closePath();
      ctx.save(); ctx.clip();
      ctx.fillStyle = colors.ink; ctx.beginPath(); ctx.arc(ex, ey + 1, 8.5, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = colors.panel; ctx.beginPath(); ctx.arc(ex + 3, ey - 2, 2.2, 0, 2 * Math.PI); ctx.fill();
      ctx.restore();
      line([ex - ew, ey, "q", ex, ey - 2 * eyeUp, ex + ew, ey], 1, LW * 1.3);
      line([ex - ew, ey, "q", ex, ey + 2 * eyeLo, ex + ew, ey], 1, LW * 0.8);
    }
    // 目尻のしわと頬の盛り上がり（AU6）
    for (const k of [-1, 0, 1]) line([sd * 72, ey + 6 * k, sd * 85, ey + 12 * k], A("AU06"), LW * 0.8);
    line([sd * 28, ey + 20, "q", sd * 48, ey + 12 - 8 * A("AU06"), sd * 70, ey + 18], A("AU06"), LW * 0.8);
    // 鼻筋と小鼻（AU9・10 で上がる）
    line([sd * 9, -24, "q", sd * 11, -5, sd * 15, 6 - nUp], 0.45);
    ctx.beginPath(); ctx.moveTo(sd * 15, 5 - nUp);
    ctx.bezierCurveTo(sd * 27, 7 - nUp, sd * 27, 21 - nUp, sd * 11, 21 - nUp); ctx.stroke();
    // ほうれい線（AU11 で深く、AU12・10・9・6 でも出る）
    const fold = Math.max(A("AU11"), 0.7 * A("AU12"), 0.6 * A("AU10"), 0.5 * A("AU09"), 0.4 * A("AU06"));
    line([sd * 22, 13 - nUp, "q", sd * (40 + 6 * A("AU12")), 30, sd * (36 + 10 * A("AU12") + 6 * A("AU20")), 62 - 4 * A("AU12")],
      0.18 + 0.82 * fold, LW * (0.8 + 0.5 * fold));
    // えくぼ（AU14）
    line([sd * (mcx + 5), mcy - 6, "q", sd * (mcx + 10), mcy, sd * (mcx + 5), mcy + 6], A("AU14"), LW * 0.9);
  }
  line([-10, 21 - nUp, "q", 0, 27 - nUp, 10, 21 - nUp], 1);
  for (let k = 0; k < 3; k++) line([-9, -22 + 6 * k, "q", 0, -25 + 6 * k, 9, -22 + 6 * k], A("AU09"), LW * 0.8);   // 鼻のしわ（AU9）

  // 口: 開き（AU25・26）→ 上唇（AU10 で上がる）→ 下唇（AU17 で押し上がる）。AU23・24・28 で唇が薄くなる
  if (ly - uy > 1) {
    ctx.beginPath(); ctx.moveTo(-mcx, mcy); ctx.quadraticCurveTo(0, q(uy), mcx, mcy); ctx.quadraticCurveTo(0, q(ly), -mcx, mcy);
    ctx.fillStyle = colors.ink; ctx.globalAlpha = 0.8; ctx.fill(); ctx.globalAlpha = 1;
  }
  ctx.fillStyle = colors.lip;
  ctx.beginPath();
  ctx.moveTo(-mcx, mcy);
  ctx.quadraticCurveTo(-mcx * 0.45, uy - tu - 1, -7, uy - tu);
  ctx.quadraticCurveTo(0, uy - tu + 5, 7, uy - tu);
  ctx.quadraticCurveTo(mcx * 0.45, uy - tu - 1, mcx, mcy);
  ctx.quadraticCurveTo(0, q(uy), -mcx, mcy);
  ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(-mcx, mcy); ctx.quadraticCurveTo(0, q(ly), mcx, mcy); ctx.quadraticCurveTo(0, q(ly + tl), -mcx, mcy);
  ctx.closePath(); ctx.fill(); ctx.stroke();
  // あご: 下唇の下の溝、梅干しじわ（AU17）
  const chin = 92 + 0.7 * gap;
  line([-16, chin, "q", 0, chin + 6 - 4 * A("AU17"), 16, chin], 0.35);
  for (const x0 of [-14, -4, 6]) line([x0, 110 + j, "q", x0 + 4, 105 + j, x0 + 8, 110 + j], A("AU17"), LW * 0.8);

  // 矢印: [AU, [x0, y0, x1, y1] ...]（左右対称のものは画面の右側の座標で書き、左にも描く）
  const BOTH = 1, CENTER = 0;
  const arrows = [
    ["AU01", BOTH, [inX + 2, inY - 6, inX + 2, inY - 22]],
    ["AU02", BOTH, [74, outY - 6, 76, outY - 22]],
    ["AU04", BOTH, [32, inY - 20, inX + 2, inY - 7]],
    ["AU05", BOTH, [72, ey - 2, 72, ey - 17]],
    ["AU43", BOTH, [72, ey - 17, 72, ey - 2]],
    ["AU07", BOTH, [45, ey + eyeLo + 14, 45, ey + eyeLo + 4]],
    ["AU06", BOTH, [62, ey + 36, 62, ey + 21]],
    ["AU09", BOTH, [26, -12, 15, -25]],
    ["AU10", BOTH, [16, uy - tu - 3, 16, uy - tu - 15]],
    ["AU11", BOTH, [42, 40, 54, 33]],
    ["AU12", BOTH, [mcx + 4, mcy - 2, mcx + 15, mcy - 13]],
    ["AU14", BOTH, [mcx + 20, mcy, mcx + 10, mcy]],
    ["AU15", BOTH, [mcx + 4, mcy + 3, mcx + 9, mcy + 15]],
    ["AU20", BOTH, [mcx + 4, mcy + 1, mcx + 19, mcy + 3]],
    ["AU23", BOTH, [20, uy - tu - 13, 20, uy - tu - 2], [20, ly + tl + 13, 20, ly + tl + 2]],
    ["AU28", BOTH, [9, uy - tu - 12, 9, uy - 1], [9, ly + tl + 12, 9, ly + 1]],
    ["AU24", CENTER, [0, uy - tu - 14, 0, uy - tu - 2], [0, ly + tl + 14, 0, ly + tl + 2]],
    ["AU25", CENTER, [0, ly + tl + 3, 0, ly + tl + 15]],
    ["AU17", BOTH, [22, 126 + j, 22, 110 + j]],
    ["AU26", BOTH, [56, 84 + 0.3 * j, 56, 102 + j]],
  ];
  const labels = [];
  ctx.strokeStyle = colors.au; ctx.fillStyle = colors.au;
  for (const [au, kind, ...segs] of arrows) {
    if (!(au in P) || P[au] < AU_ON) continue;
    const side = AU_SIDE[au] || 1;
    for (const [x0, y0, x1, y1] of segs) {
      for (const sd of kind === BOTH ? [-1, 1] : [1]) arrowU(ctx, sd * x0, y0, sd * x1, y1, LW * 1.4, 7);
    }
    const [x0, y0, x1, y1] = segs[0];
    const ax = (kind === BOTH ? side : 1) * (x0 + x1) / 2, ay = (y0 + y1) / 2;
    labels.push({ au, side, ax: cx + ax * s, ay: cy + ay * s, p: P[au] });
  }
  ctx.restore();

  // 名前: 左右の欄に、矢印の高さに近い順で重ならないように並べ、細い線で矢印とつなぐ
  const fs = 1.0 * r, lh = fs * 1.35;
  ctx.font = `700 ${fs}px ${FONT}`; ctx.textBaseline = "middle";
  const colW = Math.max(4 * fs, cx - 124 * s - 0.8 * r);
  for (const side of [-1, 1]) {
    const L = labels.filter((l) => l.side === side).sort((a, b) => a.ay - b.ay);
    for (const l of L) {
      l.lines = wrapText(ctx, AU_SHORT[l.au] || l.au, colW);
      l.h = lh * l.lines.length;
    }
    let y = 0;
    for (const l of L) { l.y = Math.max(l.ay - l.h / 2, y); y = l.y + l.h + 0.15 * r; }
    const over = y - h;                            // 下にはみ出したら全体を上げる
    if (over > 0) { let top = 0; for (const l of L) { l.y = Math.max(top, l.y - over); top = l.y + l.h + 0.15 * r; } }
    const tx = side < 0 ? cx - 124 * s - 0.6 * r : cx + 124 * s + 0.6 * r;
    for (const l of L) {
      const my = l.y + l.h / 2;
      ctx.strokeStyle = colors.au; ctx.lineWidth = Math.max(1, 0.08 * r); ctx.globalAlpha = 0.6;
      ctx.beginPath(); ctx.moveTo(tx - side * 0.3 * r, my); ctx.lineTo(l.ax, l.ay); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = colors.ink; ctx.textAlign = side < 0 ? "right" : "left";
      l.lines.forEach((t, i) => ctx.fillText(t, tx, l.y + lh * (i + 0.5)));
    }
  }
  ctx.textBaseline = "alphabetic";
  if (!S.au) {
    ctx.fillStyle = colors.muted; ctx.font = `${0.9 * r}px ${FONT}`; ctx.textAlign = "center";
    ctx.fillText("顔が見つかると動きます", cx, h - 0.4 * r);
  } else if (!labels.length) {
    ctx.fillStyle = colors.muted; ctx.font = `${0.9 * r}px ${FONT}`; ctx.textAlign = "center";
    ctx.fillText("目立った動きなし", cx, h - 0.4 * r);
  }
}

function arrowU(ctx, x0, y0, x1, y1, lw, hl) {
  const a = Math.atan2(y1 - y0, x1 - x0);
  ctx.lineWidth = lw;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - 0.6 * hl * Math.cos(a), y1 - 0.6 * hl * Math.sin(a)); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - hl * Math.cos(a - 0.5), y1 - hl * Math.sin(a - 0.5));
  ctx.lineTo(x1 - hl * Math.cos(a + 0.5), y1 - hl * Math.sin(a + 0.5));
  ctx.closePath(); ctx.fill();
}

// 幅に収まらなければ文字の切れ目で折り返す（日本語なので文字単位）
function wrapText(ctx, text, maxW) {
  const out = [];
  let cur = "";
  for (const ch of text) {
    if (cur && ctx.measureText(cur + ch).width > maxW) { out.push(cur); cur = ch; } else cur += ch;
  }
  if (cur) out.push(cur);
  return out;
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
    ctx.strokeStyle = col; ctx.lineWidth = sel ? 4 : 2;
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
    const fs = rem();
    ctx.font = `700 ${fs}px ${FONT}`;
    const tw = ctx.measureText(label).width + fs * 0.8, th = fs * 1.55;
    const ly = Math.max(0, y1 - th - 2);
    ctx.fillStyle = col; roundRect(ctx, x1, ly, tw, th, fs * 0.4); ctx.fill();
    ctx.fillStyle = "#fff"; ctx.textAlign = "left"; ctx.fillText(label, x1 + fs * 0.4, ly + th * 0.72);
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
  if (hit && hit.id !== S.selected) { S.selected = hit.id; S.history = []; sendConfig(); }
});

// ---------------------------------------------------------------- 操作
async function start() {
  if (isCamera() && (!window.isSecureContext || !navigator.mediaDevices)) {
    $("secureHint").hidden = false;
    return;
  }
  S.starting = true;
  try {
    await startSource();
  } catch (e) {
    S.starting = false;
    alert(`${isCamera() ? "カメラ" : "動画"}を開けません: ${e.name || ""} ${e.message}`);
    return;
  }
  S.starting = false;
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
  S.ws = null; S.inflight = null; S.latest = null; S.au = null;
  setConn("未接続", "off");
  drawPanels();
  $("placeholder").hidden = false;
  $("startBtn").textContent = "開始";
  $("startBtn").classList.add("primary");
}

$("startBtn").onclick = () => (S.running ? stop() : start());
$("startBig").onclick = start;
$("camSel").onchange = async () => { if (S.running) { try { await startCamera(); } catch (e) { alert(e.message); } } };
$("srcSel").onchange = async () => {
  // 入力を替えたら、追跡・推移・符号化の状態を捨てる。動画は鏡像にしない
  $("mirror").checked = isCamera();
  video.classList.toggle("mirror", $("mirror").checked);
  if (!isCamera() && +$("sendSize").value < 960) $("sendSize").value = "960";   // 動画は顔が小さいことが多い
  $("camLabel").hidden = !isCamera();
  $("audioLabel").hidden = isCamera();
  S.selected = null; S.history = []; C.frames = []; C.tokens = [];
  if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify({ type: "reset" }));
  if (S.running) {
    try { await startSource(); } catch (e) { alert(`開けません: ${e.message}`); }
  }
};
$("audio").onchange = () => { video.muted = !$("audio").checked; };
$("mirror").onchange = () => video.classList.toggle("mirror", $("mirror").checked);
$("fsDown").onclick = () => setFs(fsIdx - 1);
$("fsUp").onclick = () => setFs(fsIdx + 1);
// 映像の枠を映像の縦横比に合わせる（黒い帯を出さずに 1 画面に収める）
function fitAspect() {
  if (video.videoWidth && video.videoHeight)
    document.documentElement.style.setProperty("--ar", (video.videoWidth / video.videoHeight).toFixed(4));
}
video.addEventListener("loadedmetadata", fitAspect);
video.addEventListener("resize", fitAspect);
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
window.addEventListener("resize", () => { drawPanels(); drawCodec(); });
if (!window.isSecureContext) $("secureHint").hidden = false;   // カメラだけの制限（動画の入力は使える）
drawPanels();

// ---------------------------------------------------------------- 符号化 → 復号（--codec のとき）
const CODEC_SEC = 10, RATE = 25;
const C = { info: null, frames: [], tokens: [], bsIdx: {} };
// 推移に描く量: 取り出し方・範囲・名前
const LANES = [
  { ja: "顔 左右", get: (d) => d.rot[1], lo: -0.6, hi: 0.6, unit: "rad" },
  { ja: "顔 上下", get: (d) => d.rot[0], lo: -0.5, hi: 0.5, unit: "rad" },
  { ja: "視線 左右", get: (d) => d.gaze[1], lo: -0.6, hi: 0.6, unit: "rad" },
  { ja: "笑顔", get: (d) => (bs(d, "mouthSmileLeft") + bs(d, "mouthSmileRight")) / 2, lo: 0, hi: 1 },
  { ja: "口の開き", get: (d) => bs(d, "jawOpen"), lo: 0, hi: 0.6 },
  { ja: "まばたき", get: (d) => (bs(d, "eyeBlinkLeft") + bs(d, "eyeBlinkRight")) / 2, lo: 0, hi: 1 },
  { ja: "眉上げ", get: (d) => bs(d, "browInnerUp"), lo: 0, hi: 1 },
  { ja: "喜び", get: (d) => d.emotion[1], lo: 0, hi: 1 },
];
const bs = (d, n) => d.blendshapes[C.bsIdx[n]] ?? 0;

function setupCodec(info) {
  C.info = info || null;
  $("codecCard").hidden = !info;
  if (!info) return;
  C.bsIdx = Object.fromEntries(info.blendshapes.map((n, i) => [n, i]));
  const opts = [];
  for (let q = 1; q <= info.n_q; q *= 2) opts.push(q);
  if (opts.at(-1) !== info.n_q) opts.push(info.n_q);
  $("codecNq").innerHTML = opts.map((q) => `<option value="${q}" ${q === info.n_q ? "selected" : ""}>${q}</option>`).join("");
  const tau = info.baseline_tau ? `、基準の引き算 ${info.baseline_tau} 秒` : "";
  $("codecInfo").textContent = `${info.name}（土台 ${info.model === "t" ? "py-feat v28" : "nano"}、${info.K} 語${tau}、step ${info.step}）`;
  updateRate();
  C.frames = []; C.tokens = [];
}

function updateRate() {
  if (!C.info) return;
  const q = +$("codecNq").value, bits = Math.log2(C.info.K);
  $("codecRate").textContent = `12.5 Hz × ${q} × ${bits} bit = ${(12.5 * q * bits).toFixed(0)} bit/s`;
}
$("codecNq").onchange = () => { updateRate(); sendConfig(); };

function onCodec(c) {
  for (const f of c.frames) C.frames.push(f);
  for (const t of c.codes) C.tokens.push(t);
  const nF = CODEC_SEC * RATE;
  if (C.frames.length > nF) C.frames.splice(0, C.frames.length - nF);
  if (C.tokens.length > nF / 2) C.tokens.splice(0, C.tokens.length - nF / 2);
  drawCodec();
}

function drawCodec() {
  if (!C.info || $("codecCard").hidden) return;
  const last = C.frames.at(-1);
  drawFace($("faceOrig"), last && last.valid ? last.orig : null);
  drawFace($("faceRec"), last ? last.rec : null, last && !last.valid);
  drawCodecTimeline();
  drawTokens();
}

// 顔の絵: 頭の向き（ずらし・傾け）、目（まばたき・見開き・視線）、眉、口（笑顔・への字・開き・すぼめ）
function drawFace(canvas, d, noFace = false) {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!d) {
    ctx.fillStyle = colors.muted; ctx.font = `${0.85 * rem()}px ${FONT}`; ctx.textAlign = "center";
    ctx.fillText("顔なし", w / 2, h / 2);
    return;
  }
  const mir = $("mirror").checked ? 1 : -1;      // 鏡像なら本人の右 = 画面の右
  const R = Math.min(w, h) * 0.36, cx = w / 2, cy = h / 2 + 4;
  const [pitch, yaw, roll] = d.rot;
  const fx = Math.sin(yaw) * R * 0.45 * mir, fy = -Math.sin(pitch) * R * 0.45;
  const top = d.emotion.indexOf(Math.max(...d.emotion));
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(-roll * mir);
  // 頭
  ctx.fillStyle = colors.track; ctx.strokeStyle = colors.line; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.ellipse(fx * 0.25, fy * 0.25, R * (1 - Math.abs(Math.sin(yaw)) * 0.12), R * 1.12, 0, 0, 2 * Math.PI);
  ctx.fill(); ctx.stroke();
  ctx.translate(fx, fy);
  ctx.strokeStyle = colors.ink; ctx.fillStyle = colors.ink; ctx.lineCap = "round";
  // 目
  const gx = Math.max(-0.6, Math.min(0.6, d.gaze[1] - yaw)) * mir, gy = Math.max(-0.5, Math.min(0.5, d.gaze[0] - pitch));
  for (const side of [-1, 1]) {
    // 画面の左右 → 本人の左右（鏡像なら画面の右 = 本人の右）
    const s = side * mir > 0 ? "Right" : "Left";
    const open = Math.max(0.05, 1 - bs(d, `eyeBlink${s}`) + 0.6 * bs(d, `eyeWide${s}`) - 0.3 * bs(d, `eyeSquint${s}`));
    const ex = side * R * 0.38, ey = -R * 0.18, ew = R * 0.2, eh = R * 0.12 * Math.min(open, 1.4);
    ctx.fillStyle = colors.panel;
    ctx.beginPath(); ctx.ellipse(ex, ey, ew, eh, 0, 0, 2 * Math.PI); ctx.fill();
    ctx.lineWidth = 1.5; ctx.stroke();
    if (open > 0.25) {
      ctx.save(); ctx.beginPath(); ctx.ellipse(ex, ey, ew, eh, 0, 0, 2 * Math.PI); ctx.clip();
      ctx.fillStyle = colors.ink;
      ctx.beginPath(); ctx.arc(ex + gx * ew * 1.4, ey - gy * eh * 2.2, R * 0.075, 0, 2 * Math.PI); ctx.fill();
      ctx.restore();
    }
    // 眉
    const inner = bs(d, "browInnerUp"), outer = bs(d, `browOuterUp${s}`), down = bs(d, `browDown${s}`);
    const by = ey - R * 0.22, lift = R * 0.16;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ex - side * ew * 1.0, by - lift * (inner - down));          // 内側
    ctx.lineTo(ex + side * ew * 1.1, by - lift * (outer - 0.6 * down) + R * 0.02);
    ctx.stroke();
  }
  // 口
  const smile = (bs(d, "mouthSmileLeft") + bs(d, "mouthSmileRight")) / 2;
  const frown = (bs(d, "mouthFrownLeft") + bs(d, "mouthFrownRight")) / 2;
  const stretch = (bs(d, "mouthStretchLeft") + bs(d, "mouthStretchRight")) / 2;
  const pucker = Math.max(bs(d, "mouthPucker"), bs(d, "mouthFunnel"));
  const jaw = bs(d, "jawOpen");
  const my = R * 0.45, mw = R * (0.32 + 0.14 * smile + 0.1 * stretch - 0.14 * pucker);
  const corner = my - R * 0.16 * (smile - frown), open = R * 0.42 * jaw;
  ctx.lineWidth = 2.5; ctx.fillStyle = colors.emo[top];
  ctx.beginPath();
  ctx.moveTo(-mw, corner);
  ctx.quadraticCurveTo(0, my - open * 0.15 + R * 0.04 * smile, mw, corner);
  ctx.quadraticCurveTo(0, my + open + R * 0.1 * smile, -mw, corner);
  ctx.closePath();
  ctx.globalAlpha = 0.35; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke();
  ctx.restore();
  // 表情の名前
  ctx.fillStyle = colors.emo[top]; ctx.font = `600 ${0.85 * rem()}px ${FONT}`; ctx.textAlign = "center";
  ctx.fillText(`${EMO[top].ja} ${(100 * d.emotion[top]).toFixed(0)}%${noFace ? "（顔なし）" : ""}`, w / 2, h - 6);
}

function corr(a, b) {
  const n = a.length;
  if (n < 10) return null;
  const ma = a.reduce((x, y) => x + y, 0) / n, mb = b.reduce((x, y) => x + y, 0) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { const p = a[i] - ma, q = b[i] - mb; sab += p * q; saa += p * p; sbb += q * q; }
  return saa > 1e-9 && sbb > 1e-9 ? sab / Math.sqrt(saa * sbb) : null;
}

function drawCodecTimeline() {
  const { ctx, w, h } = fitCanvas($("codecTl"));
  ctx.clearRect(0, 0, w, h);
  const r = rem(), fs = 0.75 * r;
  const pad = { l: 4.4 * r, r: 3 * r }, laneH = h / LANES.length, iw = w - pad.l - pad.r, nF = CODEC_SEC * RATE;
  const F = C.frames, i0 = F.length ? F.at(-1).i - nF + 1 : 0;
  const X = (i) => pad.l + iw * (i - i0) / (nF - 1);
  ctx.font = `${fs}px ${FONT}`;
  LANES.forEach((L, k) => {
    // 縦軸: 直近 10 秒の元と復号の値の範囲に合わせる（小さな動きも見えるように。ただし最小の幅は全体の 15%）
    const vals = [];
    for (const f of F) {
      if (f.valid && f.orig) vals.push(L.get(f.orig));
      if (f.rec) vals.push(L.get(f.rec));
    }
    let lo = vals.length ? Math.min(...vals) : L.lo, hi = vals.length ? Math.max(...vals) : L.hi;
    const minSpan = 0.15 * (L.hi - L.lo);
    if (hi - lo < minSpan) { const c = (hi + lo) / 2; lo = c - minSpan / 2; hi = c + minSpan / 2; }
    const margin = 0.08 * (hi - lo);
    lo -= margin; hi += margin;
    const y0 = k * laneH, Y = (v) => y0 + laneH - 3 - (laneH - 6) * Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
    ctx.strokeStyle = colors.line; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, y0 + laneH - 0.5); ctx.lineTo(w - pad.r, y0 + laneH - 0.5); ctx.stroke();
    ctx.fillStyle = colors.muted; ctx.textAlign = "right"; ctx.fillText(L.ja, pad.l - 0.4 * r, y0 + laneH / 2 + 0.35 * fs);
    const col = k < 3 ? colors.accent : colors.emo[[1, 3, 0, 4, 1][k - 3] ?? 1];
    const draw = (key, dash) => {
      ctx.strokeStyle = col; ctx.lineWidth = (dash ? 0.12 : 0.16) * r; ctx.setLineDash(dash ? [4, 3] : []);
      ctx.beginPath();
      let pen = false;
      for (const f of F) {
        const d = f[key];
        if (!d || (key === "orig" && !f.valid)) { pen = false; continue; }
        const x = X(f.i), y = Y(L.get(d));
        if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
      }
      ctx.stroke(); ctx.setLineDash([]);
    };
    draw("orig", false);
    draw("rec", true);
    const V = F.filter((f) => f.valid && f.orig);
    const cc = corr(V.map((f) => L.get(f.orig)), V.map((f) => L.get(f.rec)));
    ctx.fillStyle = colors.ink; ctx.textAlign = "left";
    ctx.fillText(cc == null ? "–" : cc.toFixed(2), w - pad.r + 0.4 * r, y0 + laneH / 2 + 0.35 * fs);
  });
}

function drawTokens() {
  const { ctx, w, h } = fitCanvas($("tokCanvas"));
  ctx.clearRect(0, 0, w, h);
  const T = C.tokens, nT = CODEC_SEC * RATE / 2, nq = T.length ? T.at(-1).length : 0;
  if (!nq) return;
  const r = rem(), fs = 0.7 * r;
  const pad = { l: 4.4 * r, r: 3 * r }, iw = w - pad.l - pad.r, cw = iw / nT, rh = h / Math.max(nq, 1);
  const K = C.info.K;
  ctx.font = `${fs}px ${FONT}`; ctx.fillStyle = colors.muted; ctx.textAlign = "right";
  for (let q = 0; q < nq; q++) ctx.fillText(`q${q + 1}`, pad.l - 0.4 * r, q * rh + rh / 2 + 0.35 * fs);
  const x0 = pad.l + iw - T.length * cw;
  T.forEach((codes, j) => {
    codes.forEach((c, q) => {
      ctx.fillStyle = `hsl(${(c * 137.5) % 360} ${55 + (c % 3) * 12}% ${45 + ((c * 7) % K) / K * 20}%)`;
      ctx.fillRect(x0 + j * cw, q * rh + 1, Math.max(1, cw - 0.5), rh - 2);
    });
  });
}
