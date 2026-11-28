// fujielab-fer live demo (browser side)
// The browser shows the camera video, sends JPEG frames to the server one at a time, receives only the results (JSON)
// and draws them over the video.
"use strict";

const EMO = [
  { key: "neutral" }, { key: "happy" }, { key: "sad" }, { key: "surprise" }, { key: "fear" }, { key: "disgust" },
  { key: "anger" },
];
// Side on which the AU name is placed next to the face drawing (screen left = -1, right = 1)
const AU_SIDE = {
  AU01: -1, AU02: 1, AU04: -1, AU05: 1, AU06: 1, AU07: -1, AU09: -1, AU10: 1, AU11: -1, AU12: 1,
  AU14: -1, AU15: -1, AU17: 1, AU20: 1, AU23: -1, AU24: 1, AU25: -1, AU26: 1, AU28: -1, AU43: -1,
};
const AU_KEYS = Object.keys(AU_SIDE).sort();

// ---------------------------------------------------------------- i18n (English / Japanese)
// Values are strings or functions (for texts with parameters). t(key, ...args) looks up the current language and
// falls back to English. Static HTML uses data-i18n (text), data-i18n-html, data-i18n-title and data-i18n-aria.
const I18N = {
  en: {
    page_title: "fujielab-fer live demo",
    subtitle: "Facial expression recognition live demo",
    notice_html: "<b>This demo is for trying the models.</b> For research use, request access on the model pages (<a href=\"https://huggingface.co/fujielab/fujielab-fer-nano\" target=\"_blank\" rel=\"noopener\">fujielab-fer-nano</a>, <a href=\"https://huggingface.co/fujielab/fujielab-fer-atto-192\" target=\"_blank\" rel=\"noopener\">atto-192</a> for CPUs, <a href=\"https://huggingface.co/fujielab/fujielab-fer-facecodec-n\" target=\"_blank\" rel=\"noopener\">facecodec-n</a> for spoken dialogue) and run them locally with <a href=\"https://github.com/fujielab/fujielab-fer\" target=\"_blank\" rel=\"noopener\">fujielab-fer</a> (<code>pip install fujielab-fer</code>): in real time on a GPU. Non-commercial research use only. Camera frames are sent to this server for inference and are not stored.",
    latency: "Latency",
    conn_off: "Not connected", conn_connecting: "Connecting…", conn_on: "Connected", conn_closed: "Disconnected",
    srv_info: (dev, be, sz, comp) => `${dev} · detector ${be} ${sz}${comp ? " · compile" : ""}`,
    intro: "Estimates facial expression, valence/arousal, action units, gaze and head pose from the camera "
      + "(or a dialogue video chosen under “Input” below).",
    start: "Start", stop: "Stop",
    secure_hint: "This page is not on a secure connection (HTTPS or localhost), so the browser does not allow camera "
      + "access. Forward the port with <code>ssh -L 8000:localhost:8000 &lt;server&gt;</code> and open "
      + "<code>http://localhost:8000</code>, or start the server with <code>--ssl</code>.",
    tl_title: "Expression over time", tl_window: "last 20 s", tl_now: "now",
    src: "Input", src_tip: "Camera, or a dialogue video from the lab's corpora (converted by the server, played in a loop)",
    camera: "Camera", cam_default: "Default", cam_n: (i) => `Camera ${i}`,
    audio: "Audio",
    send: "Send", send_tip: "Long side of the image sent to the server (smaller is faster)",
    det: "Detect", det_tip: "Run face detection every N frames (tracking in between)", det_every: "Every frame",
    smooth: "Smoothing", smooth_tip: "Output smoothing (further right: smoother but more lag)",
    mirror: "Mirror", mesh: "Mesh", gaze: "Gaze",
    view: "View", view_live: "Live video", view_sync: "Analyzed frame",
    view_tip: "Live video: the camera as is, with the latest results drawn over it (they lag behind the video). "
      + "Analyzed frame: the frame that was analyzed, with its own results (in sync, but updates only at the inference rate)",
    rec: "● Record", rec_stop: (n) => `■ Stop (${n})`, rec_tip: "Save the results as JSONL",
    fs: "Size", fs_tip: "Size of text and figures (enlarge when projecting)", fs_down: "Smaller text", fs_up: "Larger text",
    st_preparing: " (converting)", st_none: " (not converted)", st_error: " (error)",
    converting: "Converting the video for the browser (first time only, about 1 min)…",
    err_no_video: "No such video",
    err_open_src: (cam, detail) => `Cannot open the ${cam ? "camera" : "video"}: ${detail}`,
    err_open: (msg) => `Cannot open: ${msg}`,
    timings: "Processing time (ms)",
    t_decode: "JPEG", t_detect: "Detect", t_crop: "Crop", t_model: "Expression", t_codec: "Codec", t_server: "Total",
    t_rtt: "Round trip",
    codec_toggle: "Tokenizer", codec_toggle_tip: "Show the face tokenizer for spoken dialogue (encode -> decode)",
    codec_title: "Encode → decode", codec_nq: "Codebooks", codec_nq_tip: "Number of codebooks used (fewer = lower bitrate)",
    codec_info: (name, base, K, tau, step) =>
      `${name} (base ${base}, ${K} codes${tau ? `, baseline subtraction ${tau} s` : ""}, step ${step})`,
    codec_note: "The selected face's features (expression, AUs, blendshapes, head pose, gaze), aligned to 25 Hz, "
      + "encoded into 12.5 Hz tokens and decoded again. The closer the two faces and the lines below, the more of that "
      + "information the tokens keep.",
    face_orig: "Original features", face_rec: "Decoded from tokens",
    ctl_title: "Over time",
    ctl_note: "last 10 s (solid = original, dashed = decoded, right-hand numbers = correlation)",
    tok_title: "Tokens", tok_note: "rows = codebooks, color = code index",
    no_face: "No face", no_face_suffix: " (no face)",
    now_wait: "Shown here when a face is detected", now_none: "No face found",
    now_sub: (i, p) => `${p}%`,
    face_id: (id, tracked) => `Face #${id}${tracked ? "<br>tracked" : ""}`,
    va_title: "Valence / Arousal", pose_title: "Head pose & gaze",
    p_pitch: "Head up/down", p_yaw: "Head left/right", p_roll: "Head tilt", g_pitch: "Gaze up/down",
    g_yaw: "Gaze left/right", pose_note: "Left/right as seen by the person",
    frontal: "frontal", up: "up", down: "down", right: "right", left: "left",
    va_high: "Aroused", va_low: "Calm", va_neg: "Negative", va_pos: "Positive",
    au_title: "Facial action units (AUs)", au_note: "arrows and names show AUs with probability ≥ 0.5",
    au_summary: "AU numbers and probabilities",
    au_wait: "Moves when a face is detected", au_none: "No notable movement",
    lane_yaw: "Head yaw", lane_pitch: "Head pitch", lane_gaze: "Gaze yaw", lane_smile: "Smile", lane_jaw: "Jaw open",
    lane_blink: "Blink", lane_brow: "Brows up", lane_happy: "Happy",
    emo: { neutral: "Neutral", happy: "Happy", sad: "Sad", surprise: "Surprise", fear: "Fear", disgust: "Disgust",
      anger: "Anger" },
    // FACS names
    au_desc: {
      AU01: "Inner brow raiser", AU02: "Outer brow raiser", AU04: "Brow lowerer", AU05: "Upper lid raiser",
      AU06: "Cheek raiser", AU07: "Lid tightener", AU09: "Nose wrinkler", AU10: "Upper lip raiser",
      AU11: "Nasolabial deepener", AU12: "Lip corner puller", AU14: "Dimpler", AU15: "Lip corner depressor",
      AU17: "Chin raiser", AU20: "Lip stretcher", AU23: "Lip tightener", AU24: "Lip pressor",
      AU25: "Lips part", AU26: "Jaw drop", AU28: "Lip suck", AU43: "Eyes closed",
    },
    // short names next to the face drawing
    au_short: {
      AU01: "Inner brows up", AU02: "Outer brows up", AU04: "Brows lowered", AU05: "Eyes widened",
      AU06: "Cheeks raised", AU07: "Eyes narrowed", AU09: "Nose wrinkled", AU10: "Upper lip raised",
      AU11: "Nasolabial fold", AU12: "Lip corners up", AU14: "Dimples", AU15: "Lip corners down",
      AU17: "Chin raised", AU20: "Lips stretched", AU23: "Lips tightened", AU24: "Lips pressed",
      AU25: "Lips parted", AU26: "Jaw dropped", AU28: "Lips sucked in", AU43: "Eyes closed",
    },
  },
  ja: {
    page_title: "fujielab-fer ライブデモ",
    subtitle: "表情認識ライブデモ",
    notice_html: "<b>お試し用のデモです。</b>研究に使う場合は、モデルのページ（<a href=\"https://huggingface.co/fujielab/fujielab-fer-nano\" target=\"_blank\" rel=\"noopener\">fujielab-fer-nano</a>・CPU 向けの <a href=\"https://huggingface.co/fujielab/fujielab-fer-atto-192\" target=\"_blank\" rel=\"noopener\">atto-192</a>・対話向けの <a href=\"https://huggingface.co/fujielab/fujielab-fer-facecodec-n\" target=\"_blank\" rel=\"noopener\">facecodec-n</a>）から利用を申請し、<a href=\"https://github.com/fujielab/fujielab-fer\" target=\"_blank\" rel=\"noopener\">fujielab-fer</a>（<code>pip install fujielab-fer</code>）で手元で動かしてください（GPU なら実時間で動きます）。非商用の研究目的に限ります。カメラの映像は推論のためにこのサーバーに送られますが、保存はしません。",
    latency: "遅延",
    conn_off: "未接続", conn_connecting: "接続中…", conn_on: "接続", conn_closed: "切断",
    srv_info: (dev, be, sz, comp) => `${dev} ・ 検出 ${be} ${sz}${comp ? " ・ compile" : ""}`,
    intro: "カメラ（または下の「入力」で選んだ対話の動画）の映像から、表情・valence/arousal・AU・視線・頭部姿勢を推定します。",
    start: "開始", stop: "停止",
    secure_hint: "このページは安全な接続（HTTPS か localhost）ではないため、ブラウザがカメラを使わせません。"
      + "<code>ssh -L 8000:localhost:8000 サーバー</code> で転送して <code>http://localhost:8000</code> を開くか、"
      + "サーバーを <code>--ssl</code> 付きで起動してください。",
    tl_title: "表情の推移", tl_window: "直近 20 秒", tl_now: "今",
    src: "入力", src_tip: "カメラか、研究室のコーパスの対話の動画（サーバーが変換したものを繰り返し再生）",
    camera: "カメラ", cam_default: "既定", cam_n: (i) => `カメラ ${i}`,
    audio: "音声",
    send: "送信", send_tip: "サーバーへ送る画像の長辺（小さいほど速い）",
    det: "検出", det_tip: "何フレームに 1 回顔を検出するか（間は追跡）", det_every: "毎回",
    smooth: "平滑化", smooth_tip: "出力の平滑化（右ほど滑らか・遅れる）",
    mirror: "鏡像", mesh: "メッシュ", gaze: "視線",
    view: "表示", view_live: "ライブ映像", view_sync: "認識したフレーム",
    view_tip: "ライブ映像: カメラの映像をそのまま表示し、最新の結果を重ねる（結果は映像より遅れる）。"
      + "認識したフレーム: 認識に使ったフレームとその結果を表示する（ずれないが、更新は推論の速さ）",
    rec: "● 記録", rec_stop: (n) => `■ 停止（${n}）`, rec_tip: "結果を JSONL で保存",
    fs: "字", fs_tip: "字・図の大きさ（スクリーンに映すときは大きく）", fs_down: "字を小さく", fs_up: "字を大きく",
    st_preparing: "（変換中）", st_none: "（未変換）", st_error: "（エラー）",
    converting: "動画をブラウザ向けに変換しています（初回だけ、1 分ほど）…",
    err_no_video: "動画がありません",
    err_open_src: (cam, detail) => `${cam ? "カメラ" : "動画"}を開けません: ${detail}`,
    err_open: (msg) => `開けません: ${msg}`,
    timings: "処理時間 ms",
    t_decode: "JPEG", t_detect: "検出", t_crop: "切り出し", t_model: "表情", t_codec: "符号化", t_server: "合計",
    t_rtt: "往復",
    codec_toggle: "トークナイザ", codec_toggle_tip: "対話向けの顔のトークナイザ（符号化 → 復号）を表示する",
    codec_title: "符号化 → 復号", codec_nq: "コードブック", codec_nq_tip: "使うコードブックの数（少ないほどビットレートが低い）",
    codec_info: (name, base, K, tau, step) =>
      `${name}（土台 ${base}、${K} 語${tau ? `、基準の引き算 ${tau} 秒` : ""}、step ${step}）`,
    codec_note: "選んだ顔の特徴（表情・AU・ブレンドシェイプ・頭の向き・視線）を 25 Hz にそろえ、12.5 Hz のトークンに"
      + "符号化してから復号したもの。左右の顔と下の線が近いほど、トークンにその情報が残っている。",
    face_orig: "元の特徴", face_rec: "トークンから復号",
    ctl_title: "推移", ctl_note: "直近 10 秒（実線 = 元、破線 = 復号、右端の数字 = 相関）",
    tok_title: "トークン", tok_note: "行 = コードブック、色 = コードの番号",
    no_face: "顔なし", no_face_suffix: "（顔なし）",
    now_wait: "顔が見つかるとここに出ます", now_none: "顔が見つかりません",
    now_sub: (i, p) => `${I18N.en.emo[EMO[i].key]} ・ ${p}%`,
    face_id: (id, tracked) => `顔 #${id}${tracked ? "<br>追跡" : ""}`,
    va_title: "Valence・Arousal", pose_title: "頭部姿勢・視線",
    p_pitch: "顔 上下", p_yaw: "顔 左右", p_roll: "顔 傾き", g_pitch: "視線 上下", g_yaw: "視線 左右",
    pose_note: "左右は本人から見た向き",
    frontal: "正面", up: "上", down: "下", right: "右", left: "左",
    va_high: "覚醒", va_low: "沈静", va_neg: "不快", va_pos: "快",
    au_title: "顔の動き（Action Unit）", au_note: "確率 0.5 以上の動きを矢印と名前で示す",
    au_summary: "AU の番号と確率",
    au_wait: "顔が見つかると動きます", au_none: "目立った動きなし",
    lane_yaw: "顔 左右", lane_pitch: "顔 上下", lane_gaze: "視線 左右", lane_smile: "笑顔", lane_jaw: "口の開き",
    lane_blink: "まばたき", lane_brow: "眉上げ", lane_happy: "喜び",
    emo: { neutral: "中立", happy: "喜び", sad: "悲しみ", surprise: "驚き", fear: "恐れ", disgust: "嫌悪", anger: "怒り" },
    au_desc: {
      AU01: "眉の内側を上げる", AU02: "眉の外側を上げる", AU04: "眉を寄せて下げる", AU05: "上まぶたを上げる",
      AU06: "頬を上げる", AU07: "まぶたを緊張させる", AU09: "鼻にしわを寄せる", AU10: "上唇を上げる",
      AU11: "鼻唇溝を深める", AU12: "口角を上げる", AU14: "えくぼをつくる", AU15: "口角を下げる",
      AU17: "下唇を押し上げる", AU20: "唇を横に引く", AU23: "唇を緊張させる", AU24: "唇を押し付ける",
      AU25: "唇を開く", AU26: "顎を下げる", AU28: "唇を吸い込む", AU43: "目を閉じる",
    },
    au_short: {
      AU01: "眉の内側を上げる", AU02: "眉の外側を上げる", AU04: "眉をひそめる", AU05: "目を見開く",
      AU06: "頬を上げる", AU07: "目を細める", AU09: "鼻にしわを寄せる", AU10: "上唇を上げる",
      AU11: "ほうれい線を深める", AU12: "口角を上げる", AU14: "えくぼ", AU15: "口角を下げる",
      AU17: "下唇を押し上げる", AU20: "唇を横に引く", AU23: "唇を引き締める", AU24: "唇を押し付ける",
      AU25: "唇を開く", AU26: "あごを下げる", AU28: "唇を巻き込む", AU43: "目を閉じる",
    },
  },
};
const LANGS = Object.keys(I18N);
let LANG = "en";
function t(key, ...args) {
  const v = I18N[LANG][key] ?? I18N.en[key] ?? key;
  return typeof v === "function" ? v(...args) : v;
}
const emoName = (i) => t("emo")[EMO[i].key];
const auDesc = (a) => t("au_desc")[a] || "";
const auShort = (a) => t("au_short")[a] || a;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
// Language: ?lang=en|ja > saved choice > English
(() => {
  let saved = null;
  try { saved = localStorage.getItem("fer.lang"); } catch (e) { /* optional */ }
  const q = new URLSearchParams(location.search).get("lang");
  if (LANGS.includes(q)) {
    LANG = q;
    try { localStorage.setItem("fer.lang", q); } catch (e) { /* optional */ }
  } else if (LANGS.includes(saved)) LANG = saved;
})();

const HISTORY_SEC = 20;
const FONT = `system-ui, -apple-system, "Hiragino Sans", "Noto Sans JP", sans-serif`;
// Text size and line widths in the figures follow the CSS rem (changes with the window size and the "Size −/+" buttons)
const rem = () => parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
const VA_TRAIL_SEC = 3;

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
const grab = document.createElement("canvas"), gctx = grab.getContext("2d");

const S = {
  ws: null, stream: null, running: false, inflight: [], maxInflight: 1, nextId: 1, latest: null, info: null,
  selected: null, history: [], fpsT: [], rttEma: null, recording: null, aus: [], au: null,
  conn: ["conn_off", "off"], panel: null, camListed: false,
};

// ---------------------------------------------------------------- colors (from the CSS variables)
let colors = {};
function readColors() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  colors = { ink: v("--ink"), panel: v("--panel"), muted: v("--muted"), line: v("--line"), track: v("--track"), accent: v("--accent"),
    au: v("--au"), lip: v("--lip"), emo: EMO.map((e) => v(`--emo-${e.key}`)) };
}
readColors();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readColors(); drawPanels(); });

// Scale of text and figures (the "Size −/+" buttons; remembered by the browser)
const FS_STEPS = [0.8, 0.9, 1, 1.12, 1.25, 1.4, 1.6];
let fsIdx = 2;
try { const v = +localStorage.getItem("fer.fs"); if (FS_STEPS.includes(v)) fsIdx = FS_STEPS.indexOf(v); } catch (e) { /* optional */ }
function setFs(i) {
  fsIdx = Math.max(0, Math.min(FS_STEPS.length - 1, i));
  document.documentElement.style.setProperty("--fs", FS_STEPS[fsIdx]);
  try { localStorage.setItem("fer.fs", FS_STEPS[fsIdx]); } catch (e) { /* optional */ }
  requestAnimationFrame(() => { drawPanels(); drawCodec(); });
}
document.documentElement.style.setProperty("--fs", FS_STEPS[fsIdx]);

// ---------------------------------------------------------------- panel skeleton
function buildPanel(aus) {
  $("emoBars").innerHTML = EMO.map((e, i) => `
    <div class="bar"><span>${emoName(i)}</span><div class="track"><div class="fill" id="eb${i}"
      style="background:${colors.emo[i]}"></div></div><span class="val" id="ev${i}">–</span></div>`).join("");
  $("legend").innerHTML = EMO.map((e, i) => `<span><i style="background:${colors.emo[i]}"></i>${emoName(i)}</span>`).join("");
  S.aus = aus;
  $("auList").innerHTML = aus.map((a, i) => `
    <div class="au" id="au${i}" title="${a}: ${auDesc(a)}"><span class="name">${a.replace("AU0", "AU")}</span>
      <div class="track"><div class="fill" id="af${i}"></div></div><span class="val" id="av${i}">–</span>
      <span class="desc">${auDesc(a)}</span></div>`).join("");
}
buildPanel(AU_KEYS);

// ---------------------------------------------------------------- camera
async function listCameras() {
  const sel = $("camSel"), cur = sel.value;
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  sel.innerHTML = devs.map((d, i) => `<option value="${d.deviceId}">${esc(d.label || t("cam_n", i + 1))}</option>`).join("");
  S.camListed = true;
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

// ---------------------------------------------------------------- video input (dialogue videos from the corpora)
const isCamera = () => $("srcSel").value === "camera";
let samples = [];

async function loadSamples() {
  try {
    samples = (await (await fetch("/api/samples")).json()).samples;
  } catch (e) { return; }
  renderSamples();
  if (samples.some((s) => s.state === "preparing")) setTimeout(loadSamples, 3000);
}

function renderSamples() {
  const sel = $("srcSel"), cur = sel.value;
  const groups = {};
  const ja = LANG === "ja";
  for (const s of samples) (groups[(ja ? s.corpus_ja : s.corpus_en) || s.corpus_ja || s.corpus] ||= []).push(s);
  const mark = (st) => (st === "ready" ? "" : ["preparing", "none", "error"].includes(st) ? t(`st_${st}`) : "");
  sel.innerHTML = `<option value="camera">${t("camera")}</option>` + Object.entries(groups).map(([g, list]) =>
    `<optgroup label="${esc(g)}">` + list.map((s) =>
      `<option value="${s.id}" ${s.state === "error" ? "disabled" : ""}>${esc((ja ? s.title : s.title_en) || s.title)}${mark(s.state)}</option>`).join("")
    + "</optgroup>").join("");
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
}
loadSamples();
fetch("/api/info").then((r) => r.json()).then((m) => {   // before connecting: notice and initial view
  $("notice").hidden = !m.notice;
  if (m.view && !S.viewInit) { $("viewSel").value = m.view; S.viewInit = true; }
}).catch(() => {});

async function waitSample(id) {
  const st = $("phStatus");
  await fetch(`/api/samples/${id}/prepare`, { method: "POST" });
  for (;;) {
    const s = (await (await fetch("/api/samples")).json()).samples.find((x) => x.id === id);
    if (!s || s.state === "error") throw new Error(s ? s.error : t("err_no_video"));
    if (s.state === "ready") { st.hidden = true; return; }
    st.hidden = false; st.textContent = t("converting");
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

// ---------------------------------------------------------------- connection to the server
function connect() {
  if (S.ws && S.ws.readyState <= 1) return;
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  S.ws = ws;
  setConn("conn_connecting", "off");
  ws.onopen = () => { setConn("conn_on", "on"); sendConfig(); pump(); };
  ws.onclose = () => {
    setConn("conn_closed", "bad");
    S.inflight = [];
    if (S.running) setTimeout(connect, 1000);
  };
  ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
}

function setConn(key, cls) {
  S.conn = [key, cls];
  const el = $("conn");
  el.textContent = t(key);
  el.className = `pill ${cls}`;
}

function sendConfig() {
  if (!S.ws || S.ws.readyState !== 1) return;
  const c = { type: "config", detect_interval: +$("detInt").value, smoothing: +$("smooth").value,
    mesh: $("showMesh").checked, select: S.selected };
  if (C.info) { c.codec_nq = +$("codecNq").value; c.codec = $("codecOn").checked; }
  S.ws.send(JSON.stringify(c));
}

function onMessage(m) {
  if (m.type === "hello") {
    S.info = m;
    S.maxInflight = Math.max(1, m.inflight || 1);
    if (m.view && !S.viewInit) { $("viewSel").value = m.view; S.viewInit = true; }
    $("notice").hidden = !m.notice;
    renderServerInfo();
    if (m.aus) buildPanel(m.aus);
    setupCodec(m.codec);
    return;
  }
  if (m.type !== "result" && m.type !== "error") return;
  const now = performance.now();
  const k = S.inflight.findIndex((f) => f.id === m.id);
  if (k < 0) return; // drop stale responses (e.g. after a timeout)
  const sent = S.inflight[k];
  S.inflight.splice(0, k).forEach(dropFrame);   // earlier frames that never came back are given up
  S.inflight.shift();
  const rtt = now - sent.t;
  S.rttEma = S.rttEma == null ? rtt : 0.9 * S.rttEma + 0.1 * rtt;
  m.scale = sent.scale;
  if (m.type === "result") {
    m.recv = now;
    m.frame = sent.bmp || null;           // the analyzed frame (for the "Analyzed frame" view)
    if (S.latest && S.latest.frame && S.latest.frame !== m.frame) S.latest.frame.close();
    S.latest = m;
    S.fpsT.push(now);
    while (S.fpsT.length && now - S.fpsT[0] > 2000) S.fpsT.shift();
    onResult(m);
  }
  pump();
}

// Keep at most maxInflight frames in flight (1 by default: send the next one after the result arrives) -> no latency
// build-up when slow. A hosted demo far from the user uses 2 so that the network round trip overlaps the inference
function pump() {
  if (!S.running || S.inflight.length >= S.maxInflight || !S.ws || S.ws.readyState !== 1) return;
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) { setTimeout(pump, 50); return; }
  const maxSide = +$("sendSize").value;
  const scale = Math.min(1, maxSide / Math.max(vw, vh));
  const w = Math.round(vw * scale), h = Math.round(vh * scale);
  if (grab.width !== w || grab.height !== h) { grab.width = w; grab.height = h; }
  gctx.drawImage(video, 0, 0, w, h);
  const id = S.nextId++ >>> 0;
  const entry = { id, t: performance.now(), scale };
  S.inflight.push(entry);
  if (syncView()) createImageBitmap(grab).then((b) => { entry.bmp = b; }).catch(() => {});
  grab.toBlob(async (blob) => {
    if (!blob || !S.ws || S.ws.readyState !== 1) { S.inflight = S.inflight.filter((f) => f !== entry); dropFrame(entry); return; }
    const body = new Uint8Array(await blob.arrayBuffer());
    const buf = new Uint8Array(4 + body.length);
    new DataView(buf.buffer).setUint32(0, id, true);
    buf.set(body, 4);
    S.ws.send(buf);
    // with more than one frame in flight, send the next one after a gap of about one inference time
    if (S.inflight.length < S.maxInflight) setTimeout(pump, Math.max(30, (S.rttEma || 200) / (S.maxInflight + 1)));
  }, "image/jpeg", 0.8);
}
setInterval(() => { // safety net when no response arrives
  const old = S.inflight.filter((f) => performance.now() - f.t > 3000);
  if (old.length) { S.inflight = S.inflight.filter((f) => !old.includes(f)); old.forEach(dropFrame); pump(); }
  $("fps").textContent = S.fpsT.length > 1 ? (1000 * (S.fpsT.length - 1) / (S.fpsT.at(-1) - S.fpsT[0])).toFixed(1) : "–";
  $("rtt").textContent = S.rttEma == null ? "–" : S.rttEma.toFixed(0);
}, 250);

// ---------------------------------------------------------------- results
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
    $("recBtn").textContent = t("rec_stop", S.recording.length);
  }
  S.panel = [f, m.timings];
  updatePanel(f, m.timings);
  if (m.codec) onCodec(m.codec);
}

const deg = (r) => `${(r * 180 / Math.PI).toFixed(0)}°`;
function signedDeg(r, pos, neg) {
  const d = r * 180 / Math.PI;
  if (Math.abs(d) < 3) return t("frontal");
  return `${t(d > 0 ? pos : neg)} ${Math.abs(d).toFixed(0)}°`;
}

function updatePanel(f, timings) {
  S.au = f ? f.au : null;
  if (!f) {
    $("labelJa").textContent = "–";
    $("labelJa").style.color = "";
    $("labelEn").textContent = t("now_none");
    $("faceId").textContent = "";
  } else {
    const top = f.emotion.indexOf(Math.max(...f.emotion));
    $("labelJa").textContent = emoName(top);
    $("labelJa").style.color = colors.emo[top];
    $("labelEn").textContent = t("now_sub", top, (100 * f.emotion[top]).toFixed(0));
    $("faceId").innerHTML = t("face_id", f.id, !f.detected);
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
    // pose = (pitch: up is positive, roll, yaw: the person's right is positive). In the mirrored view the person's
    // right = screen right
    $("pPitch").textContent = signedDeg(f.pose[0], "up", "down");
    $("pYaw").textContent = signedDeg(f.pose[2], "right", "left");
    $("pRoll").textContent = deg(f.pose[1]);
    $("gPitch").textContent = signedDeg(f.gaze[0], "up", "down");
    $("gYaw").textContent = signedDeg(f.gaze[1], "right", "left");
  }
  if (timings) {
    const names = ["decode", "detect", "crop", "model", "codec", "server"];
    $("timings").innerHTML = t("timings") + names.filter((k) => k in timings)
      .map((k) => `<span>${t(`t_${k}`)}<b>${timings[k].toFixed(1)}</b></span>`).join("")
      + `<span>${t("t_rtt")}<b>${S.rttEma == null ? "–" : S.rttEma.toFixed(0)}</b></span>`;
  }
  drawPanels();
}

// ---------------------------------------------------------------- panel figures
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
  ctx.fillText(t("va_high"), cx, cy - R - fs * 0.3); ctx.fillText(t("va_low"), cx, cy + R + fs * 1.05);
  ctx.textAlign = "left"; ctx.fillText(t("va_neg"), cx - R + fs * 0.2, cy - fs * 0.35);
  ctx.textAlign = "right"; ctx.fillText(t("va_pos"), cx + R - fs * 0.2, cy - fs * 0.35);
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
  for (let s = 0; s <= HISTORY_SEC; s += 5) ctx.fillText(s ? `-${s}s` : t("tl_now"), pad.l + iw * (1 - s / HISTORY_SEC), h - fs * 0.2);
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

// ---------------------------------------------------------------- AU face drawing
// The parts of a frontal face move with the AU probabilities; AUs at 0.5 or above get an arrow for the direction of
// movement and a name.
// Face coordinates: width ±100 (±120 to the ears), up is negative, eyes at y = -32, mouth at y = 64, chin at y = 142
// (lowered by AU26)
const AU_ON = 0.5;
const auAmt = (p) => Math.max(0, Math.min(1, (p - 0.2) / 0.6));   // ignore fluctuations at low probabilities

function drawAUFace() {
  const { ctx, w, h } = fitCanvas($("auCanvas"));
  ctx.clearRect(0, 0, w, h);
  const r = rem();
  const P = {};
  S.aus.forEach((n, i) => { P[n] = S.au ? S.au[i] ?? 0 : 0; });
  const A = (n) => auAmt(P[n] ?? 0);
  const s = Math.min((w * 0.5) / 250, (h - 0.4 * r) / 325);
  const cx = w / 2, cy = h / 2 - 6 * s;
  const LW = Math.max(2, 0.16 * r) / s;          // outline width (at least 2 px on screen)

  // shapes of the parts (also used for the arrow positions)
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
  const q = (y) => 2 * y - mcy;                   // control point of the quadratic through the mouth corners and through y at the center (x = 0)

  ctx.save();
  ctx.translate(cx, cy); ctx.scale(s, s);
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.strokeStyle = colors.ink; ctx.lineWidth = LW;
  const line = (pts, alpha = 1, lw = LW) => {     // simple polyline/curve: pts = [x0, y0, "q", cx, cy, x1, y1, ...]
    if (alpha <= 0.02) return;
    ctx.save(); ctx.globalAlpha = alpha; ctx.lineWidth = lw; ctx.beginPath(); ctx.moveTo(pts[0], pts[1]);
    for (let i = 2; i < pts.length;) {
      if (pts[i] === "q") { ctx.quadraticCurveTo(pts[i + 1], pts[i + 2], pts[i + 3], pts[i + 4]); i += 5; }
      else { ctx.lineTo(pts[i], pts[i + 1]); i += 2; }
    }
    ctx.stroke(); ctx.restore();
  };

  // outline and ears
  ctx.beginPath();
  ctx.moveTo(-98, -30);
  ctx.bezierCurveTo(-98, -175, 98, -175, 98, -30);
  ctx.bezierCurveTo(98, 45, 70, 135 + j, 0, 142 + j);
  ctx.bezierCurveTo(-70, 135 + j, -98, 45, -98, -30);
  ctx.fillStyle = colors.panel; ctx.fill(); ctx.stroke();
  for (const sd of [-1, 1]) {
    ctx.beginPath(); ctx.moveTo(sd * 98, -38); ctx.bezierCurveTo(sd * 120, -48, sd * 122, 14, sd * 97, 18); ctx.stroke();
  }
  // forehead wrinkles (AU1, 2) and glabellar lines (AU4)
  const fw = Math.max(A("AU01"), A("AU02"));
  for (const [yy, hw] of [[-98, 44], [-110, 38], [-122, 30]]) line([-hw, yy, "q", -hw / 2, yy - 5, 0, yy, "q", hw / 2, yy + 5, hw, yy], fw, LW * 0.8);
  for (const sd of [-1, 1]) line([sd * 7, -76, sd * 5, -60], A("AU04"), LW * 0.8);

  for (const sd of [-1, 1]) {
    // brows (inner part: raised by AU1, lowered and drawn together by AU4; outer part: raised by AU2)
    line([sd * inX, inY, "q", sd * 46, (inY + outY) / 2 - 12 - 6 * A("AU02") + 6 * A("AU04"), sd * 74, outY], 1, LW * 2.2);
    // eyes (upper lid: raised by AU5, lowered by AU7 and AU6; closed by AU43)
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
    // crow's feet and raised cheeks (AU6)
    for (const k of [-1, 0, 1]) line([sd * 72, ey + 6 * k, sd * 85, ey + 12 * k], A("AU06"), LW * 0.8);
    line([sd * 28, ey + 20, "q", sd * 48, ey + 12 - 8 * A("AU06"), sd * 70, ey + 18], A("AU06"), LW * 0.8);
    // nose bridge and nostril wings (raised by AU9 and AU10)
    line([sd * 9, -24, "q", sd * 11, -5, sd * 15, 6 - nUp], 0.45);
    ctx.beginPath(); ctx.moveTo(sd * 15, 5 - nUp);
    ctx.bezierCurveTo(sd * 27, 7 - nUp, sd * 27, 21 - nUp, sd * 11, 21 - nUp); ctx.stroke();
    // nasolabial folds (deepened by AU11; also appear with AU12, 10, 9, 6)
    const fold = Math.max(A("AU11"), 0.7 * A("AU12"), 0.6 * A("AU10"), 0.5 * A("AU09"), 0.4 * A("AU06"));
    line([sd * 22, 13 - nUp, "q", sd * (40 + 6 * A("AU12")), 30, sd * (36 + 10 * A("AU12") + 6 * A("AU20")), 62 - 4 * A("AU12")],
      0.18 + 0.82 * fold, LW * (0.8 + 0.5 * fold));
    // dimples (AU14)
    line([sd * (mcx + 5), mcy - 6, "q", sd * (mcx + 10), mcy, sd * (mcx + 5), mcy + 6], A("AU14"), LW * 0.9);
  }
  line([-10, 21 - nUp, "q", 0, 27 - nUp, 10, 21 - nUp], 1);
  for (let k = 0; k < 3; k++) line([-9, -22 + 6 * k, "q", 0, -25 + 6 * k, 9, -22 + 6 * k], A("AU09"), LW * 0.8);   // nose wrinkles (AU9)

  // mouth: opening (AU25, 26) -> upper lip (raised by AU10) -> lower lip (pushed up by AU17). AU23, 24, 28 thin the lips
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
  // chin: groove below the lower lip, chin dimpling (AU17)
  const chin = 92 + 0.7 * gap;
  line([-16, chin, "q", 0, chin + 6 - 4 * A("AU17"), 16, chin], 0.35);
  for (const x0 of [-14, -4, 6]) line([x0, 110 + j, "q", x0 + 4, 105 + j, x0 + 8, 110 + j], A("AU17"), LW * 0.8);

  // arrows: [AU, [x0, y0, x1, y1] ...] (symmetric ones are given in right-side coordinates and mirrored to the left)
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

  // names: in the left/right columns, ordered by arrow height without overlap, connected to the arrows by thin lines
  const fs = 1.0 * r, lh = fs * 1.35;
  ctx.font = `700 ${fs}px ${FONT}`; ctx.textBaseline = "middle";
  const colW = Math.max(4 * fs, cx - 124 * s - 0.8 * r);
  for (const side of [-1, 1]) {
    const L = labels.filter((l) => l.side === side).sort((a, b) => a.ay - b.ay);
    for (const l of L) {
      l.lines = wrapText(ctx, auShort(l.au), colW);
      l.h = lh * l.lines.length;
    }
    let y = 0;
    for (const l of L) { l.y = Math.max(l.ay - l.h / 2, y); y = l.y + l.h + 0.15 * r; }
    const over = y - h;                            // if it runs off the bottom, shift everything up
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
    ctx.fillText(t("au_wait"), cx, h - 0.4 * r);
  } else if (!labels.length) {
    ctx.fillStyle = colors.muted; ctx.font = `${0.9 * r}px ${FONT}`; ctx.textAlign = "center";
    ctx.fillText(t("au_none"), cx, h - 0.4 * r);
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

// Wrap text that does not fit the width: at spaces when the text has them (English), otherwise per character
// (Japanese). A single word wider than the width is broken per character.
function wrapText(ctx, text, maxW) {
  const out = [];
  let cur = "";
  const fits = (s) => ctx.measureText(s).width <= maxW;
  const pushChars = (word) => {
    for (const ch of word) {
      if (cur && !fits(cur + ch)) { out.push(cur); cur = ch; } else cur += ch;
    }
  };
  if (!text.includes(" ")) { pushChars(text); } else {
    for (const word of text.split(" ")) {
      if (!cur) { if (fits(word)) cur = word; else pushChars(word); } else if (fits(`${cur} ${word}`)) cur += ` ${word}`;
      else { out.push(cur); cur = ""; if (fits(word)) cur = word; else pushChars(word); }
    }
  }
  if (cur) out.push(cur);
  return out;
}

// ---------------------------------------------------------------- drawing over the video
function contentRect() {
  // area of the video shown with object-fit: contain
  const r = overlay.getBoundingClientRect(), vw = video.videoWidth || 16, vh = video.videoHeight || 9;
  const s = Math.min(r.width / vw, r.height / vh);
  return { x: (r.width - vw * s) / 2, y: (r.height - vh * s) / 2, s, w: vw * s, h: vh * s, cw: r.width, ch: r.height };
}

function syncView() { return $("viewSel").value === "sync"; }
function dropFrame(f) { if (f && f.bmp) { f.bmp.close(); f.bmp = null; } }

function render() {
  requestAnimationFrame(render);
  const { ctx } = fitCanvas(overlay);
  const R = contentRect();
  ctx.clearRect(0, 0, R.cw, R.ch);
  const m = S.latest;
  const sync = syncView() && S.running;
  video.classList.toggle("behind", !!(sync && m && m.frame));   // the analyzed frame is drawn on the canvas instead
  if (sync && m && m.frame) {
    ctx.save();
    if ($("mirror").checked) { ctx.translate(2 * R.x + R.w, 0); ctx.scale(-1, 1); }
    ctx.drawImage(m.frame, R.x, R.y, R.w, R.h);
    ctx.restore();
  }
  if (!S.running || !m || (!sync && performance.now() - m.recv > 1500)) return;
  const mirror = $("mirror").checked;
  // coordinates of the sent image -> display coordinates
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
      // gaze: yaw is positive to the person's right (image left), pitch is positive up
      const [pitch, yaw] = f.gaze, L = (x2 - x1) * 0.7;
      let dx = -Math.sin(yaw) * Math.cos(pitch) * L;
      const dy = -Math.sin(pitch) * L;
      if (mirror) dx = -dx;
      const nx = X(f.nose[0]), ny = Y(f.nose[1]);
      arrow(ctx, nx, ny, nx + dx, ny + dy, "#ff9f1c");
    }
    const label = `${emoName(top)} ${(100 * f.emotion[top]).toFixed(0)}%`;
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

// click a face to select it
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

// ---------------------------------------------------------------- controls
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
    alert(t("err_open_src", isCamera(), `${e.name || ""} ${e.message}`));
    return;
  }
  S.starting = false;
  S.running = true;
  $("placeholder").hidden = true;
  $("startBtn").textContent = t("stop");
  $("startBtn").classList.remove("primary");
  video.classList.toggle("mirror", $("mirror").checked);
  connect();
  pump();
}

function stop() {
  S.running = false;
  stopCamera();
  if (S.ws) S.ws.close();
  S.inflight.forEach(dropFrame);
  S.ws = null; S.inflight = []; S.latest = null; S.au = null;
  setConn("conn_off", "off");
  drawPanels();
  $("placeholder").hidden = false;
  $("startBtn").textContent = t("start");
  $("startBtn").classList.add("primary");
}

$("startBtn").onclick = () => (S.running ? stop() : start());
$("startBig").onclick = start;
$("camSel").onchange = async () => { if (S.running) { try { await startCamera(); } catch (e) { alert(e.message); } } };
$("srcSel").onchange = async () => {
  // on a source change, drop the tracking, history and codec state. Videos are not mirrored
  $("mirror").checked = isCamera();
  video.classList.toggle("mirror", $("mirror").checked);
  if (!isCamera() && +$("sendSize").value < 960) $("sendSize").value = "960";   // faces in videos are often small
  $("camLabel").hidden = !isCamera();
  $("audioLabel").hidden = isCamera();
  S.selected = null; S.history = []; C.frames = []; C.tokens = [];
  if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify({ type: "reset" }));
  if (S.running) {
    try { await startSource(); } catch (e) { alert(t("err_open", e.message)); }
  }
};
$("audio").onchange = () => { video.muted = !$("audio").checked; };
$("mirror").onchange = () => video.classList.toggle("mirror", $("mirror").checked);
$("fsDown").onclick = () => setFs(fsIdx - 1);
$("fsUp").onclick = () => setFs(fsIdx + 1);
// match the video frame to the video's aspect ratio (fits on one screen without black bars)
function fitAspect() {
  if (video.videoWidth && video.videoHeight)
    document.documentElement.style.setProperty("--ar", (video.videoWidth / video.videoHeight).toFixed(4));
}
video.addEventListener("loadedmetadata", fitAspect);
video.addEventListener("resize", fitAspect);
$("detInt").onchange = sendConfig;
$("smooth").oninput = sendConfig;
$("showMesh").onchange = sendConfig;
$("codecOn").onchange = () => {
  $("codecCard").hidden = !$("codecOn").checked;
  C.frames = []; C.tokens = [];        // the server restarts the stream when switched
  sendConfig();
  drawCodec();
};
$("recBtn").onclick = () => {
  if (!S.recording) {
    S.recording = [];
    $("recBtn").classList.add("rec");
    $("recBtn").textContent = t("rec_stop", 0);
    return;
  }
  const lines = S.recording;
  S.recording = null;
  $("recBtn").classList.remove("rec");
  $("recBtn").textContent = t("rec");
  if (!lines.length) return;
  const blob = new Blob([lines.join("\n") + "\n"], { type: "application/x-ndjson" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `fer_${new Date().toISOString().replace(/[:.]/g, "-")}.jsonl`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
window.addEventListener("resize", () => { drawPanels(); drawCodec(); });
if (!window.isSecureContext) $("secureHint").hidden = false;   // only the camera is restricted (video input works)
drawPanels();

// ---------------------------------------------------------------- encode -> decode (with --codec)
const CODEC_SEC = 10, RATE = 25;
const C = { info: null, frames: [], tokens: [], bsIdx: {} };
// quantities drawn in the timeline: name (i18n key), getter, range
const LANES = [
  { name: "lane_yaw", get: (d) => d.rot[1], lo: -0.6, hi: 0.6, unit: "rad" },
  { name: "lane_pitch", get: (d) => d.rot[0], lo: -0.5, hi: 0.5, unit: "rad" },
  { name: "lane_gaze", get: (d) => d.gaze[1], lo: -0.6, hi: 0.6, unit: "rad" },
  { name: "lane_smile", get: (d) => (bs(d, "mouthSmileLeft") + bs(d, "mouthSmileRight")) / 2, lo: 0, hi: 1 },
  { name: "lane_jaw", get: (d) => bs(d, "jawOpen"), lo: 0, hi: 0.6 },
  { name: "lane_blink", get: (d) => (bs(d, "eyeBlinkLeft") + bs(d, "eyeBlinkRight")) / 2, lo: 0, hi: 1 },
  { name: "lane_brow", get: (d) => bs(d, "browInnerUp"), lo: 0, hi: 1 },
  { name: "lane_happy", get: (d) => d.emotion[1], lo: 0, hi: 1 },
];
const bs = (d, n) => d.blendshapes[C.bsIdx[n]] ?? 0;

function setupCodec(info) {
  C.info = info || null;
  $("codecToggle").hidden = !info;
  if (info && !C.toggleInit) { $("codecOn").checked = !!info.on; C.toggleInit = true; }   // keep the choice on reconnect
  $("codecCard").hidden = !info || !$("codecOn").checked;
  if (!info) return;
  C.bsIdx = Object.fromEntries(info.blendshapes.map((n, i) => [n, i]));
  const opts = [];
  for (let q = 1; q <= info.n_q; q *= 2) opts.push(q);
  if (opts.at(-1) !== info.n_q) opts.push(info.n_q);
  $("codecNq").innerHTML = opts.map((q) => `<option value="${q}" ${q === info.n_q ? "selected" : ""}>${q}</option>`).join("");
  renderCodecInfo();
  updateRate();
  C.frames = []; C.tokens = [];
}

function renderCodecInfo() {
  const info = C.info;
  if (!info) return;
  $("codecInfo").textContent = t("codec_info", info.name, info.model === "t" ? "py-feat v28" : "nano", info.K,
    info.baseline_tau, info.step);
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

// face drawing: head orientation (shift, tilt), eyes (blink, widen, gaze), brows, mouth (smile, frown, open, pucker)
function drawFace(canvas, d, noFace = false) {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!d) {
    ctx.fillStyle = colors.muted; ctx.font = `${0.85 * rem()}px ${FONT}`; ctx.textAlign = "center";
    ctx.fillText(t("no_face"), w / 2, h / 2);
    return;
  }
  const mir = $("mirror").checked ? 1 : -1;      // mirrored: the person's right = screen right
  const R = Math.min(w, h) * 0.36, cx = w / 2, cy = h / 2 + 4;
  const [pitch, yaw, roll] = d.rot;
  const fx = Math.sin(yaw) * R * 0.45 * mir, fy = -Math.sin(pitch) * R * 0.45;
  const top = d.emotion.indexOf(Math.max(...d.emotion));
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(-roll * mir);
  // head
  ctx.fillStyle = colors.track; ctx.strokeStyle = colors.line; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.ellipse(fx * 0.25, fy * 0.25, R * (1 - Math.abs(Math.sin(yaw)) * 0.12), R * 1.12, 0, 0, 2 * Math.PI);
  ctx.fill(); ctx.stroke();
  ctx.translate(fx, fy);
  ctx.strokeStyle = colors.ink; ctx.fillStyle = colors.ink; ctx.lineCap = "round";
  // eyes
  const gx = Math.max(-0.6, Math.min(0.6, d.gaze[1] - yaw)) * mir, gy = Math.max(-0.5, Math.min(0.5, d.gaze[0] - pitch));
  for (const side of [-1, 1]) {
    // screen left/right -> the person's left/right (mirrored: screen right = the person's right)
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
    // brows
    const inner = bs(d, "browInnerUp"), outer = bs(d, `browOuterUp${s}`), down = bs(d, `browDown${s}`);
    const by = ey - R * 0.22, lift = R * 0.16;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ex - side * ew * 1.0, by - lift * (inner - down));          // inner end
    ctx.lineTo(ex + side * ew * 1.1, by - lift * (outer - 0.6 * down) + R * 0.02);
    ctx.stroke();
  }
  // mouth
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
  // expression name
  ctx.fillStyle = colors.emo[top]; ctx.font = `600 ${0.85 * rem()}px ${FONT}`; ctx.textAlign = "center";
  ctx.fillText(`${emoName(top)} ${(100 * d.emotion[top]).toFixed(0)}%${noFace ? t("no_face_suffix") : ""}`, w / 2, h - 6);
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
    // y axis: fit the range of original and decoded values over the last 10 s (so small movements are visible;
    // the minimum span is 15% of the full range)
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
    ctx.fillStyle = colors.muted; ctx.textAlign = "right"; ctx.fillText(t(L.name), pad.l - 0.4 * r, y0 + laneH / 2 + 0.35 * fs);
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

// ---------------------------------------------------------------- language switch
function renderServerInfo() {
  const m = S.info;
  if (!m) return;
  $("server").textContent = t("srv_info", m.gpu ? `${m.gpu}` : m.device, m.det_backend, m.det_size, m.compile);
  $("server").title = $("server").textContent;
}

// Re-render every visible text in the current language (canvas texts follow on the next draw)
function applyLang() {
  document.documentElement.lang = LANG;
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-html]").forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => { el.title = t(el.dataset.i18nTitle); });
  document.querySelectorAll("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAria)); });
  document.querySelectorAll("[data-lang]").forEach((b) => {
    const on = b.dataset.lang === LANG;
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", on ? "true" : "false");
  });
  setConn(...S.conn);
  $("startBtn").textContent = t(S.running ? "stop" : "start");
  $("recBtn").textContent = S.recording ? t("rec_stop", S.recording.length) : t("rec");
  renderServerInfo();
  renderSamples();
  if (S.camListed) listCameras().catch(() => {});
  buildPanel(S.aus);
  if (S.panel) updatePanel(...S.panel);
  else { $("labelEn").textContent = t("now_wait"); drawPanels(); }
  renderCodecInfo();
  drawCodec();
}

function setLang(lang) {
  if (!LANGS.includes(lang) || lang === LANG) return;
  LANG = lang;
  try { localStorage.setItem("fer.lang", lang); } catch (e) { /* optional */ }
  const u = new URL(location.href);   // drop a ?lang= that would override the choice on reload
  if (u.searchParams.has("lang")) { u.searchParams.delete("lang"); history.replaceState(null, "", u); }
  applyLang();
}
document.querySelectorAll("[data-lang]").forEach((b) => { b.onclick = () => setLang(b.dataset.lang); });
applyLang();
