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

// 正解音・紙吹雪を出したあと、次のお題に進むまでの時間。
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
    hint: "<ruby>目<rt>め</rt></ruby>を すこし 大きく<br>" +
          "または まゆげを 上げてね"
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
let confettiId = 0;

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

// ── 画面表示 ──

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

function speechCheck(text) {
  let line = $("speech-check");

  if (!line && text) {
    line = document.createElement("p");
    line.id = "speech-check";
    status.insertAdjacentElement("afterend", line);
  }

  if (line) {
    line.hidden = !text;
    line.textContent = text ? `音声チェック：${text}` : "";
  }
}

function shuffledTasks() {
  const values = Object.keys(TASKS);
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [values[i], values[j]] = [values[j], values[i]];
  }
  return values;
}

// ── 停止・片付け ──

function stopRecognition() {
  const old = recognition;
  recognition = null;
  listenButton.hidden = true;

  if (old) {
    old.onstart = old.onresult = old.onerror = old.onend = null;
    try { old.abort(); } catch (_) {}
  }
}

function closeMesh(mesh) {
  if (mesh) {
    Promise.resolve().then(() => mesh.close()).catch(console.warn);
  }
}

function cleanup() {
  session++;
  cancelAnimationFrame(frameId);
  clearTimeout(resultTimer);
  stopRecognition();
  speechCheck("");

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

// ── 表情の測定 ──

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
    return [
      (x * ux + y * uy) / scale,
      (-x * uy + y * ux) / scale
    ];
  }

  const y = i => xy(i)[1];

  function eye(a, b, c, d, e, f) {
    const span = Math.max(Math.abs(xy(a)[0] - xy(b)[0]), 0.01);
    return (Math.abs(y(c) - y(d)) + Math.abs(y(e) - y(f))) /
      (2 * span);
  }

  const left = eye(33, 133, 160, 144, 158, 153);
  const right = eye(362, 263, 385, 380, 387, 373);
  const brow = (
    (y(33) + y(133)) / 2 - y(105) +
    (y(362) + y(263)) / 2 - y(334)
  ) / 2;

  return [
    y(2) - y(61),
    y(2) - y(291),
    Math.abs(xy(291)[0] - xy(61)[0]),
    left,
    right,
    brow
  ];
}

function medianMetrics(rows) {
  return rows[0].map((_, column) => {
    const values = rows.map(row => row[column]).sort((a, b) => a - b);
    const mid = Math.floor(values.length / 2);
    return values.length % 2
      ? values[mid]
      : (values[mid - 1] + values[mid]) / 2;
  });
}

function faceMatches(task, current, base) {
  const [cl, cr, width, left, right, brow] = current;
  const [bcl, bcr, bwidth, bleft, bright, bbrow] = base;

  if (task === "smile") {
    const lift = (cl - bcl + cr - bcr) / 2;
    const wider = width / Math.max(bwidth, 0.01);
    return (lift >= 0.015 && wider >= 1.03) ||
           (lift >= 0.005 && wider >= 1.10);
  }

  const lr = left / Math.max(bleft, 0.01);
  const rr = right / Math.max(bright, 0.01);
  const average = (lr + rr) / 2;

  if (task === "sad") {
    return Math.min(lr, rr) >= 0.24 &&
      average <= 0.83 && Math.max(lr, rr) <= 0.93;
  }

  return (average >= 1.14 && Math.min(lr, rr) >= 1.02) ||
         (brow - bbrow >= 0.017 && Math.min(lr, rr) >= 0.80);
}

// ── お題と表情の進行 ──

function showQuestion(release) {
  state = "play";
  needRelease = release;
  recent = [];
  holdAt = null;
  previousAt = null;
  speechCheck("");

  const task = TASKS[order[index]];
  $("round").textContent = `おだい ${index + 1} / ${order.length}`;
  $("prompt").innerHTML = task.title;
  $("hint").innerHTML = task.hint;
  setWord("はあ");
  meter.value = 0;
  setStatus(
    release
      ? "いちど ふつうの かおに もどそう"
      : "おだいの かおを つくろう"
  );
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
    setStatus(
      needRelease
        ? "いちど ふつうの かおに もどそう"
        : "おだいの かおを つくろう"
    );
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
  requestAnimationFrame(() => requestAnimationFrame(() => {
    if (session === token && state === "red" && !recognition) {
      startListening();
    }
  }));
}

// ── 音声判定：「はあ」に近い聞こえ方なら正解 ──

function isHaa(text) {
  const kana = text
    .normalize("NFKC")
    // 「ハ」「ア」などのカタカナをひらがなにする。
    .replace(/[ァ-ヶ]/g, c =>
      String.fromCharCode(c.charCodeAt(0) - 0x60)
    )
    // 空白や句読点は判定に含めない。
    .replace(/[\s、。,.!?！？・…]+/g, "")
    // 「は」や「はは」が漢字に変換された場合も受け入れる。
    .replace(/[歯葉刃]/g, "は")
    .replace(/母/g, "はは");

  // 「は」「はは」「はあ」「はぁ」「はー」「はあっ」など。
  return /^は[はあぁー〜～~っ]*$/.test(kana);
}

function offerListen(message) {
  setStatus(message);
  listenButton.textContent = "マイクを はじめる";
  listenButton.hidden = false;
}

function startListening() {
  if (state !== "red") return;
  stopRecognition();
  speechCheck("聞き取りの開始待ち");

  const token = session;
  let rec;
  let lastHeard = "";

  const current = () =>
    token === session && state === "red" && recognition === rec;

  try {
    rec = new SpeechRecognition();
    recognition = rec;
    rec.lang = "ja-JP";
    rec.continuous = false;

    // 話し終わって文字が確定する前の候補も受け取る。
    rec.interimResults = true;
    rec.maxAlternatives = 3;

    rec.onstart = () => {
      if (!current()) return;
      setStatus("いま！「はあ」と いってね");
      speechCheck("聞き取り中");
    };

    rec.onresult = event => {
      if (!current()) return;

      for (let i = event.resultIndex; i < event.results.length; i++) {
        const result = event.results[i];

        // 途中結果でも、一つでも候補が合えばすぐ正解。
        for (let j = 0; j < result.length; j++) {
          const text = result[j].transcript || "";
          if (j === 0 && text) lastHeard = text;

          if (isHaa(text)) {
            correct();
            return;
          }
        }
      }

      if (lastHeard) speechCheck(`聞こえたことば：「${lastHeard}」`);
    };

    rec.onerror = event => {
      if (!current()) return;
      const reason = event.error;
      stopRecognition();
      speechCheck(`エラー：${reason}`);

      if (reason === "not-allowed" || reason === "service-not-allowed") {
        offerListen("マイクの許可を確認して、ボタンを おしてね。");
      } else if (reason === "network") {
        offerListen("音声認識につながりません。通信を確認して、もういちど。");
      } else {
        offerListen("ききとれなかったよ。ボタンを おして、もういちど。");
      }
    };

    rec.onend = () => {
      if (!current()) return;
      recognition = null;
      speechCheck(
        lastHeard
          ? `聞こえたことば：「${lastHeard}」`
          : "文字が返らずに終了"
      );
      offerListen("ききとれなかったよ。ボタンを おして、もういちど。");
    };

    rec.start();
  } catch (error) {
    console.warn(error);
    stopRecognition();
    speechCheck(`開始できませんでした：${error.name || "不明"}`);
    offerListen("ボタンを おしてから「はあ」と いってね。");
  }
}

// ── 正解音と紙吹雪 ──

function unlockSound() {
  try {
    const Audio = window.AudioContext || window.webkitAudioContext;
    if (!Audio) return;
    if (!audio) audio = new Audio();
    audio.resume().catch(() => {});
  } catch (_) {}
}

function playNotes(notes) {
  if (!audio || audio.state !== "running") return;
  let when = audio.currentTime;

  for (const [hz, duration] of notes) {
    const tone = audio.createOscillator();
    const gain = audio.createGain();
    tone.frequency.setValueAtTime(hz, when);
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(0.13, when + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.001, when + duration);
    tone.connect(gain);
    gain.connect(audio.destination);
    tone.start(when);
    tone.stop(when + duration);
    when += duration;
  }
}

function throwConfetti(count) {
  cancelAnimationFrame(confettiId);
  const canvas = $("confetti");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const w = canvas.width = window.innerWidth;
  const h = canvas.height = window.innerHeight;
  const colors = ["#f65597", "#4fbde5", "#ffca41", "#5ecd8f", "#ac7ef2"];

  // 最初の描画から紙吹雪が見えるように、一部を画面内に置く。
  const bits = Array.from({ length: count }, (_, i) => ({
    x: Math.random() * w,
    y: (Math.random() * 0.55 - 0.15) * h,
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
      ctx.fillRect(
        bit.x + bit.vx * t,
        bit.y + bit.vy * t + 85 * t * t,
        8, 11
      );
    }
    confettiId = requestAnimationFrame(draw);
  }

  draw(start);
}

function correct() {
  // 複数の認識結果が届いても、正解は1回だけ。
  if (state !== "red") return;
  state = "correct";

  stopRecognition();
  speechCheck("");
  setWord("はあ", "correct");
  setStatus("ピンポン！ せいかい！");

  playNotes([[659, 0.12], [880, 0.14], [1047, 0.32]]);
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
    playNotes([[523, 0.14], [659, 0.14], [784, 0.14], [1047, 0.55]]);
    throwConfetti(240);
  }, RESULT_MS);
}

// ── カメラとゲーム開始 ──

function scheduleFrame(token) {
  if (session === token) {
    frameId = requestAnimationFrame(() => trackFrame(token));
  }
}

async function trackFrame(token) {
  if (session !== token) return;

  const now = performance.now();
  const changed =
    video.readyState >= 2 && video.currentTime !== lastVideoTime;

  if (changed) {
    lastVideoTime = video.currentTime;
    videoAdvancedAt = now;
  }

  if (state === "baseline" || state === "play") {
    if (!changed && now - videoAdvancedAt > MAX_GAP_MS) {
      processFace(null, now);

      if (now - videoAdvancedAt >= 12000) {
        fail("カメラ映像を取得できません。カメラの設定を確認してください。");
        return;
      }
    }

    if (changed) {
      const job = Promise.resolve().then(() => {
        if (session === token && faceMesh) {
          return faceMesh.send({ image: video });
        }
      });
      detectionJob = job;

      try {
        await job;
      } catch (error) {
        console.warn(error);
        if (session === token) {
          fail("顔の判定を続けられませんでした。ページを開き直してください。");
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
    fail("カメラを使うには HTTPS のページを開いてください。");
    return;
  }
  if (!SpeechRecognition) {
    fail("このブラウザでは音声認識を使えません。iPadではSafariで開いてください。");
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
    // カメラは表情判定用。マイクは赤い画面で音声認識が使用する。
    const cameraStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 }
      },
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

    const mesh = new window.FaceMesh({
      locateFile: file => FACE_ASSETS + file
    });
    faceMesh = mesh;
    mesh.setOptions({
      maxNumFaces: 1,
      refineLandmarks: false,
      minDetectionConfidence: 0.55,
      minTrackingConfidence: 0.55
    });

    mesh.onResults(result => {
      if (token !== session || (state !== "baseline" && state !== "play")) {
        return;
      }

      const points = result.multiFaceLandmarks?.[0];
      const raw = points
        ? faceMetrics(points, video.videoWidth, video.videoHeight)
        : null;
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
    fail(
      error.name === "NotAllowedError"
        ? "カメラを使えません。このサイトのカメラ設定を確認してください。"
        : "カメラまたは顔の判定を準備できませんでした。通信とカメラの状態を確認してください。"
    );
  }
}

// ── ボタン ──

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
