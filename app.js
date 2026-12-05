"use strict";

const $ = id => document.getElementById(id);
const video = $("video");
const word = $("word");
const meter = $("meter");
const status = $("status");
const listenButton = $("listen");
const SpeechRecognition =
  window.SpeechRecognition || window.webkitSpeechRecognition;

const FACE_ASSETS =
  "https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/";
const BASELINE_MS = 5000;
const HOLD_MS = 2000;
const MAX_GAP_MS = 250;
const RESULT_MS = 1500;

const TASKS = {
  smile: {
    title: "すごく<ruby>笑顔<rt>えがお</rt></ruby>で",
    hint: "<ruby>口<rt>くち</rt></ruby>の はしを <ruby>上<rt>あ</rt></ruby>げてね"
  },
  sad: {
    title: "かなしい<ruby>顔<rt>かお</rt></ruby>で",
    hint: "<ruby>目<rt>め</rt></ruby>を <ruby>細<rt>ほそ</rt></ruby>めてね"
  },
  surprise: {
    title: "たいへん びっくり！",
    hint: "<ruby>目<rt>め</rt></ruby>を すこし <ruby>大<rt>おお</rt></ruby>きく<br>" +
          "または まゆげを <ruby>上<rt>あ</rt></ruby>げてね"
  }
};

let state = "title";
let session = 0;
let stream = null;
let faceMesh = null;
let detectionJob = null;
let recognition = null;
let frameId = 0;
let resultTimer = 0;
let audio = null;

let order = [];
let index = 0;
let baseline = null;
let samples = [];
let recent = [];
let neutralAt = null;
let previousAt = null;
let holdAt = null;
let needRelease = false;
let lastVideoTime = -1;
let videoAdvancedAt = 0;

function show(screen) {
  for (const name of ["title", "game", "done", "error"]) {
    $(name).hidden = name !== screen;
  }
}

function setStatus(text) {
  if (status.textContent !== text) status.textContent = text;
}

function setWord(text, className = "") {
  word.textContent = text;
  word.className = className ? `word ${className}` : "word";
}

function shuffledTasks() {
  const values = Object.keys(TASKS);
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [values[i], values[j]] = [values[j], values[i]];
  }
  return values;
}

function closeMesh(mesh) {
  if (mesh) {
    Promise.resolve().then(() => mesh.close()).catch(console.warn);
  }
}

function stopRecognition() {
  const old = recognition;
  recognition = null;
  if (old) {
    try { old.abort(); } catch (_) {}
  }
  listenButton.hidden = true;
}

function cleanup() {
  session++;
  cancelAnimationFrame(frameId);
  clearTimeout(resultTimer);
  stopRecognition();

  const oldMesh = faceMesh;
  const pending = detectionJob;
  faceMesh = null;
  detectionJob = null;
  if (pending) {
    pending.then(() => closeMesh(oldMesh), () => closeMesh(oldMesh));
  } else {
    closeMesh(oldMesh);
  }

  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
}

function fail(message) {
  cleanup();
  state = "error";
  $("errorText").textContent = message;
  show("error");
}

function goTitle() {
  cleanup();
  state = "title";
  show("title");
}

function faceMetrics(points, w, h) {
  const ax = points[33].x * w;
  const ay = points[33].y * h;
  const dx = points[263].x * w - ax;
  const dy = points[263].y * h - ay;
  const scale = Math.hypot(dx, dy);
  if (scale < 25) return null;

  const ux = dx / scale;
  const uy = dy / scale;

  function xy(i) {
    const x = points[i].x * w - ax;
    const y = points[i].y * h - ay;
    return [(x * ux + y * uy) / scale, (-x * uy + y * ux) / scale];
  }

  const y = i => xy(i)[1];

  function eye(a, b, c, d, e, f) {
    const span = Math.max(Math.abs(xy(a)[0] - xy(b)[0]), .01);
    return (Math.abs(y(c) - y(d)) + Math.abs(y(e) - y(f))) / (2 * span);
  }

  const left = eye(33, 133, 160, 144, 158, 153);
  const right = eye(362, 263, 385, 380, 387, 373);
  const brow = ((y(33) + y(133)) / 2 - y(105) +
                (y(362) + y(263)) / 2 - y(334)) / 2;
  const nose = y(2);

  return [
    nose - y(61), nose - y(291),
    Math.abs(xy(291)[0] - xy(61)[0]),
    left, right, brow
  ];
}

function medianMetrics(rows) {
  return rows[0].map((_, column) => {
    const values = rows.map(row => row[column]).sort((a, b) => a - b);
    const mid = Math.floor(values.length / 2);
    return values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
  });
}

function faceMatches(task, current, base) {
  const [cl, cr, width, left, right, brow] = current;
  const [bcl, bcr, bwidth, bleft, bright, bbrow] = base;

  if (task === "smile") {
    const lift = (cl - bcl + cr - bcr) / 2;
    const wider = width / Math.max(bwidth, .01);
    return (lift >= .015 && wider >= 1.03) ||
           (lift >= .005 && wider >= 1.10);
  }

  const lr = left / Math.max(bleft, .01);
  const rr = right / Math.max(bright, .01);
  const average = (lr + rr) / 2;

  if (task === "sad") {
    return Math.min(lr, rr) >= .24 && average <= .83 && Math.max(lr, rr) <= .93;
  }

  return (average >= 1.14 && Math.min(lr, rr) >= 1.02) ||
         (brow - bbrow >= .017 && Math.min(lr, rr) >= .80);
}

function isHaa(text) {
  const normalized = text.normalize("NFKC")
    .replace(/[ァ-ヶ]/g, c => String.fromCharCode(c.charCodeAt(0) - 0x60))
    .replace(/[\s、。！？!?・]+/g, "")
    .replace(/[ぁー〜~]/g, "あ")
    .replace(/っ+$/g, "");

  return /^はあ+$/.test(normalized);
}

function showQuestion(release) {
  state = "play";
  needRelease = release;
  recent = [];
  holdAt = null;
  previousAt = null;

  const task = TASKS[order[index]];
  $("round").textContent = `おだい ${index + 1} / ${order.length}`;
  $("prompt").innerHTML = task.title;
  $("hint").innerHTML = task.hint;
  setWord("はあ");
  meter.value = 0;
  setStatus(release ? "いちど ふつうの かおに もどそう" : "おだいの かおを つくろう");
}

function processFace(raw, now) {
  const fresh = previousAt !== null && now - previousAt <= MAX_GAP_MS;
  previousAt = raw ? now : null;

  if (state === "baseline") {
    if (!raw || !fresh) {
      neutralAt = null;
      samples = [];
    }

    if (!raw) {
      setWord("–");
      meter.value = 0;
      setStatus("かおを カメラに むけてね");
      return;
    }

    if (neutralAt === null) neutralAt = now;
    samples.push(raw);

    const elapsed = now - neutralAt;
    if (elapsed >= BASELINE_MS && samples.length >= 8) {
      baseline = medianMetrics(samples);
      samples = [];
      showQuestion(false);
      return;
    }

    setWord(String(Math.max(1, Math.ceil((BASELINE_MS - elapsed) / 1000))));
    meter.value = Math.min(1, elapsed / BASELINE_MS);
    setStatus("そのまま カメラを みてね");
    return;
  }

  if (state !== "play") return;

  if (!raw || !fresh) {
    recent = [];
    holdAt = null;
    meter.value = 0;
  }

  if (!raw) {
    setStatus("かおを カメラに むけてね");
    return;
  }

  recent.push(raw);
  if (recent.length > 3) recent.shift();
  const match = faceMatches(order[index], medianMetrics(recent), baseline);

  if (needRelease) {
    if (!match) needRelease = false;
    setStatus(needRelease ? "いちど ふつうの かおに もどそう" : "おだいの かおを つくろう");
    return;
  }

  if (!match) {
    holdAt = null;
    meter.value = 0;
    setStatus("おだいの かおを つくろう");
    return;
  }

  if (holdAt === null) holdAt = now;
  meter.value = Math.min(1, (now - holdAt) / HOLD_MS);
  setStatus("そのかおを キープ！");

  if (now - holdAt >= HOLD_MS) enterRed();
}

function enterRed() {
  state = "red";
  setWord("はあ", "red");
  meter.value = 1;
  $("hint").textContent = "かおは ゆるめて OK";
  setStatus("マイクを じゅんび中…");

  const token = session;
  // 赤い画面に切り替わったあとで、音声認識を開始する。
  requestAnimationFrame(() => requestAnimationFrame(() => {
    if (session === token && state === "red" && !recognition) startListening();
  }));
}

function offerListen(message) {
  setStatus(message);
  listenButton.textContent = "マイクを はじめる";
  listenButton.hidden = false;
}

function startListening() {
  if (state !== "red") return;
  stopRecognition();

  const token = session;
  let rec;
  const current = () =>
    token === session && state === "red" && recognition === rec;

  try {
    rec = createSpeechWithLog();
    rec.lang = "ja-JP";
    rec.continuous = false;
    rec.interimResults = false;
    rec.maxAlternatives = 3;
    recognition = rec;

    rec.onstart = () => {
      if (current()) setStatus("いま！「はあ」と いってね");
    };

    rec.onresult = event => {
      if (!current()) return;
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const result = event.results[i];
        if (!result.isFinal) continue;
        for (let j = 0; j < result.length; j++) {
          if (isHaa(result[j].transcript)) {
            correct();
            return;
          }
        }
      }
    };

    rec.onerror = event => {
      if (!current()) return;
      stopRecognition();

      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        offerListen("ボタンを おしてね。うごかないときは Safariのマイクや音声認識の設定を確認してね。");
      } else if (event.error === "network") {
        offerListen("音声認識につながりません。通信を確認して、もういちど。");
      } else {
        offerListen("ききとれなかったよ。ボタンを おして、もういちど。");
      }
    };

    rec.onend = () => {
      if (!current()) return;
      recognition = null;
      offerListen("ききとれなかったよ。ボタンを おして、もういちど。");
    };

    rec.start();
  } catch (error) {
    console.warn(error);
    stopRecognition();
    offerListen("ボタンを おしてから「はあ」と いってね。");
  }
}

function unlockSound() {
  try {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) return;
    if (!audio) audio = new AudioContext();
    audio.resume().catch(() => {});
  } catch (_) {}
}

function playNotes(notes) {
  if (!audio || audio.state !== "running") return;
  let when = audio.currentTime + .02;

  for (const [hz, duration] of notes) {
    const tone = audio.createOscillator();
    const gain = audio.createGain();
    tone.frequency.value = hz;
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(.13, when + .012);
    gain.gain.exponentialRampToValueAtTime(.001, when + duration);
    tone.connect(gain);
    gain.connect(audio.destination);
    tone.start(when);
    tone.stop(when + duration);
    when += duration;
  }
}

let confettiId = 0;

function throwConfetti(count) {
  cancelAnimationFrame(confettiId);
  const canvas = $("confetti");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const w = canvas.width = window.innerWidth;
  const h = canvas.height = window.innerHeight;
  const colors = ["#f65597", "#4fbde5", "#ffca41", "#5ecd8f", "#ac7ef2"];
  const bits = Array.from({ length: count }, (_, i) => ({
    x: Math.random() * w,
    y: -Math.random() * h * .4,
    vx: Math.random() * 140 - 70,
    vy: 120 + Math.random() * 260,
    color: colors[i % colors.length]
  }));

  const start = performance.now();
  function draw(now) {
    const t = (now - start) / 1000;
    ctx.clearRect(0, 0, w, h);
    if (t >= 2.1) return;
    for (const bit of bits) {
      ctx.fillStyle = bit.color;
      ctx.fillRect(bit.x + bit.vx * t, bit.y + bit.vy * t + 85 * t * t, 8, 11);
    }
    confettiId = requestAnimationFrame(draw);
  }
  confettiId = requestAnimationFrame(draw);
}

function correct() {
  stopRecognition();
  state = "correct";
  setWord("はあ", "correct");
  setStatus("ピンポン！ せいかい！");
  playNotes([[659, .12], [880, .14], [1047, .32]]);
  throwConfetti(120);

  resultTimer = setTimeout(() => {
    index++;
    if (index < order.length) {
      showQuestion(true);
      return;
    }

    cleanup();
    state = "done";
    $("score").textContent = `${order.length} / ${order.length} CLEAR!`;
    show("done");
    playNotes([[523, .14], [659, .14], [784, .14], [1047, .55]]);
    throwConfetti(240);
  }, RESULT_MS);
}

function scheduleFrame(token) {
  if (session === token) {
    frameId = requestAnimationFrame(() => trackFrame(token));
  }
}

async function trackFrame(token) {
  if (session !== token) return;

  const now = performance.now();
  const changed = video.readyState >= 2 && video.currentTime !== lastVideoTime;
  if (changed) {
    lastVideoTime = video.currentTime;
    videoAdvancedAt = now;
  }

  if (state === "baseline" || state === "play") {
    if (!changed && now - videoAdvancedAt > MAX_GAP_MS) {
      processFace(null, now);
      if (now - videoAdvancedAt >= 12000) {
        fail("カメラ映像を取得できません。Safariのカメラ設定を確認してください。");
        return;
      }
    }

    if (changed) {
      const job = Promise.resolve().then(() => {
        if (session === token && faceMesh) return faceMesh.send({ image: video });
      });
      detectionJob = job;

      try {
        await job;
      } catch (error) {
        console.warn(error);
        if (session === token) {
          fail("顔の判定を続けられませんでした。ページを開き直して、もういちど試してください。");
        }
        return;
      } finally {
        if (detectionJob === job) detectionJob = null;
      }
    }
  }

  scheduleFrame(token);
}

async function startGame() {
  unlockSound();
  cleanup();
  const token = session;

  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    fail("カメラを使うには、iPadのSafariから HTTPS のページを開いてください。");
    return;
  }
  if (!SpeechRecognition) {
    fail("このブラウザでは音声認識を使えません。iPadのSafariでページを開いてください。");
    return;
  }
  if (typeof window.FaceMesh !== "function") {
    fail("顔を判定するライブラリを読み込めませんでした。通信を確認してください。");
    return;
  }

  state = "loading";
  show("game");
  $("round").textContent = "";
  $("prompt").textContent = "じゅんび中";
  $("hint").textContent = "";
  setWord("–");
  meter.value = 0;
  setStatus("カメラを つないでいます");

  try {
    // 音声入力は赤い画面になってから Safari の音声認識で開始する。
    const cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });

    if (token !== session) {
      cameraStream.getTracks().forEach(track => track.stop());
      return;
    }

    stream = cameraStream;
    video.srcObject = stream;
    await video.play();
    if (token !== session) return;

    setStatus("かおの 判定を じゅんびしています");

    const mesh = new window.FaceMesh({ locateFile: file => FACE_ASSETS + file });
    faceMesh = mesh;
    mesh.setOptions({
      maxNumFaces: 1,
      refineLandmarks: false,
      minDetectionConfidence: .55,
      minTrackingConfidence: .55
    });

    mesh.onResults(result => {
      if (token !== session || (state !== "baseline" && state !== "play")) return;
      const points = result.multiFaceLandmarks?.[0];
      const raw = points ? faceMetrics(points, video.videoWidth, video.videoHeight) : null;
      processFace(raw, performance.now());
    });

    const init = Promise.resolve().then(() => mesh.initialize());
    detectionJob = init;
    try {
      await init;
    } finally {
      if (detectionJob === init) detectionJob = null;
    }
    if (token !== session) return;

    order = shuffledTasks();
    index = 0;
    baseline = null;
    samples = [];
    recent = [];
    neutralAt = previousAt = holdAt = null;
    lastVideoTime = -1;
    videoAdvancedAt = performance.now();

    state = "baseline";
    $("prompt").textContent = "ふつうの かおで";
    setStatus("かおを カメラに むけてね");
    scheduleFrame(token);
  } catch (error) {
    if (token !== session) return;
    console.error(error);

    if (error.name === "NotAllowedError") {
      fail("カメラを使えません。Safariのこのサイトのカメラ設定を確認してください。");
    } else {
      fail("カメラまたは顔の判定を準備できませんでした。通信とカメラの状態を確認してください。");
    }
  }
}

$("start").addEventListener("click", startGame);
$("retry").addEventListener("click", startGame);
$("back").addEventListener("click", goTitle);
$("again").addEventListener("click", goTitle);
listenButton.addEventListener("click", () => {
  unlockSound();
  startListening();
});

window.addEventListener("pagehide", () => {
  if (state !== "title") goTitle();
});
function createSpeechWithLog() {
  const rec = new SpeechRecognition();
  let line = document.getElementById("speech-check");
  if (!line) {
    line = document.createElement("p");
    line.id = "speech-check";
    status.insertAdjacentElement("afterend", line);
  }

  const show = text => { line.textContent = "音声チェック：" + text; };
  let outcome = false;
  show("聞き取りの開始待ち");

  rec.addEventListener("start", () => show("聞き取り中。今「はあ」と言ってね"));
  rec.addEventListener("result", event => {
    outcome = true;
    const text = event.results[event.resultIndex]?.[0]?.transcript ?? "";
    show(`Safariが返した文字：「${text}」`);
  });
  rec.addEventListener("error", event => {
    outcome = true;
    show(`エラー：${event.error}`);
  });
  rec.addEventListener("end", () => {
    if (!outcome) show("文字もエラーも返らずに終了");
  });
  return rec;
}
