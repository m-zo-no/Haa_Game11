"use strict";

const $ = id => document.getElementById(id);
const video = $("video");
const word = $("word");
const meter = $("meter");
const statusLine = $("status");
const listenButton = $("listen");

const SpeechAPI =
  window.SpeechRecognition || window.webkitSpeechRecognition;
const AudioAPI = window.AudioContext || window.webkitAudioContext;

// iPadが「デスクトップ用Webサイト」を表示している場合も対象にする。
const IS_IPAD =
  /iPad/i.test(navigator.userAgent) ||
  (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);

const FACE_ASSETS =
  "https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/";

const BASELINE_MS = 5000;
const HOLD_MS = 2000;
const MAX_GAP_MS = 250;
const RESULT_MS = 1500;

// iPadの即時判定設定
const VOICE_HOLD_MS = 60;       // この時間だけ音が続けば正解
const MIN_VOICE_RMS = 0.012;    // 小さな機械ノイズを無視する下限
const NOISE_RATIO = 2.5;        // 周囲の音の何倍で反応するか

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
    hint: "<ruby>目<rt>め</rt></ruby>を すこし 大きく<br>または まゆげを 上げてね"
  }
};

let state = "title";
let session = 0;
let stream = null;
let mesh = null;
let meshJob = null;
let rec = null;
let audio = null;
let source = null;
let analyser = null;
let wave = null;

let frameId = 0;
let voiceFrameId = 0;
let confettiId = 0;
let resultTimer = 0;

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

let roomNoise = 0.005;
let voiceAt = null;
let lastVoiceFrame = null;

// ── 画面表示 ──

function show(screen) {
  for (const id of ["title", "game", "done", "error"]) {
    $(id).hidden = id !== screen;
  }
}

function setStatus(text) {
  if (statusLine.textContent !== text) statusLine.textContent = text;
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
    statusLine.insertAdjacentElement("afterend", line);
  }
  if (line) {
    line.hidden = !text;
    line.textContent = text ? `音声チェック：${text}` : "";
  }
}

function offerListen(message) {
  setStatus(message);
  listenButton.textContent = "マイクを はじめる";
  listenButton.hidden = false;
}

function shuffledTasks() {
  const list = Object.keys(TASKS);
  for (let i = list.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [list[i], list[j]] = [list[j], list[i]];
  }
  return list;
}

// ── 音声と停止処理 ──

function unlockAudio() {
  try {
    if (!audio && AudioAPI) {
      audio = new AudioAPI({ latencyHint: "interactive" });
    }
    if (audio && audio.state !== "running") {
      return audio.resume().catch(() => {});
    }
  } catch (error) {
    console.warn(error);
  }
  return Promise.resolve();
}

function stopRecognition() {
  const old = rec;
  rec = null;
  listenButton.hidden = true;
  if (!old) return;
  old.onstart = old.onresult = old.onerror = old.onend = null;
  try { old.abort(); } catch (_) {}
}

function closeMesh(old) {
  if (old) Promise.resolve().then(() => old.close()).catch(console.warn);
}

function cleanup() {
  session++;
  cancelAnimationFrame(frameId);
  cancelAnimationFrame(voiceFrameId);
  cancelAnimationFrame(confettiId);
  clearTimeout(resultTimer);
  stopRecognition();
  speechCheck("");

  const canvas = $("confetti");
  canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);

  const old = mesh;
  const pending = meshJob;
  mesh = null;
  meshJob = null;
  if (pending) {
    pending.then(() => closeMesh(old), () => closeMesh(old));
  } else {
    closeMesh(old);
  }

  if (source) source.disconnect();
  if (analyser) analyser.disconnect();
  source = analyser = wave = null;
  voiceAt = lastVoiceFrame = null;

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

// ── iPad：音を文字にせず、音量を直接判定 ──

function prepareVolumeInput() {
  source = audio.createMediaStreamSource(stream);
  analyser = audio.createAnalyser();
  analyser.fftSize = 1024;
  wave = new Float32Array(analyser.fftSize);
  source.connect(analyser);

  // マイクはスピーカーにつながない。自分の声は再生されない。
  roomNoise = 0.005;
  voiceAt = lastVoiceFrame = null;
}

function readVolume() {
  analyser.getFloatTimeDomainData(wave);
  let sum = 0;
  for (let i = 0; i < wave.length; i++) sum += wave[i] * wave[i];
  return Math.sqrt(sum / wave.length);
}

function monitorVolume(token, now) {
  if (token !== session || !analyser) return;

  if (audio.state === "running") {
    const level = readVolume();

    if (state === "baseline" || state === "play") {
      // 赤くなる前に部屋の音量を推定する。
      // 一時的な物音で判定のハードルが跳ね上がらないようにする。
      const limited = Math.min(level, roomNoise * 2 + 0.003);
      roomNoise = Math.max(0.001, roomNoise * 0.97 + limited * 0.03);
    }

    if (state === "red") {
      if (!listenButton.hidden) {
        listenButton.hidden = true;
        setStatus("いま！「はあ」と いってね");
      }

      const threshold = Math.max(MIN_VOICE_RMS, roomNoise * NOISE_RATIO);

      // 画面が止まっていた時間を「声が続いた時間」に含めない。
      if (lastVoiceFrame === null || now - lastVoiceFrame > 150) {
        voiceAt = null;
      }
      lastVoiceFrame = now;

      if (level >= threshold) {
        if (voiceAt === null) voiceAt = now;
        if (now - voiceAt >= VOICE_HOLD_MS) correct();
      } else {
        voiceAt = null;
      }
    } else {
      voiceAt = lastVoiceFrame = null;
    }
  } else if (state === "red") {
    voiceAt = lastVoiceFrame = null;
    if (listenButton.hidden) {
      offerListen("ボタンを おして、マイクを はじめてね");
    }
  }

  if (token === session) {
    voiceFrameId = requestAnimationFrame(t => monitorVolume(token, t));
  }
}

// ── Macなど：文字による音声認識 ──

function isHaa(text) {
  const kana = text.normalize("NFKC")
    .replace(/[ァ-ヶ]/g, c => String.fromCharCode(c.charCodeAt(0) - 0x60))
    .replace(/[\s、。,.!?！？・…]+/g, "")
    .replace(/[歯葉刃]/g, "は")
    .replace(/母/g, "はは");

  return /^は[はあぁー〜～~っ]*$/.test(kana);
}

function startRecognition() {
  if (state !== "red" || IS_IPAD) return;
  stopRecognition();
  const token = session;
  let current;
  let lastHeard = "";

  const active = () =>
    token === session && state === "red" && rec === current;

  try {
    current = new SpeechAPI();
    rec = current;
    current.lang = "ja-JP";
    current.continuous = false;
    current.interimResults = true;
    current.maxAlternatives = 3;

    current.onstart = () => {
      if (!active()) return;
      setStatus("いま！「はあ」と いってね");
      speechCheck("聞き取り中");
    };

    current.onresult = event => {
      if (!active()) return;
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const result = event.results[i];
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

    current.onerror = event => {
      if (!active()) return;
      stopRecognition();
      speechCheck(`エラー：${event.error}`);
      offerListen(
        event.error === "not-allowed" || event.error === "service-not-allowed"
          ? "マイクの許可を確認して、ボタンを おしてね。"
          : "ききとれなかったよ。ボタンを おして、もういちど。"
      );
    };

    current.onend = () => {
      if (!active()) return;
      rec = null;
      speechCheck(lastHeard ? `聞こえたことば：「${lastHeard}」` : "文字が返らずに終了");
      offerListen("ききとれなかったよ。ボタンを おして、もういちど。");
    };

    speechCheck("聞き取りの開始待ち");
    current.start();
  } catch (error) {
    stopRecognition();
    speechCheck(`開始できませんでした：${error.name || "不明"}`);
    offerListen("ボタンを おしてから「はあ」と いってね。");
  }
}

// ── 表情判定 ──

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
    const span = Math.max(Math.abs(xy(a)[0] - xy(b)[0]), 0.01);
    return (Math.abs(y(c) - y(d)) + Math.abs(y(e) - y(f))) / (2 * span);
  }

  const left = eye(33, 133, 160, 144, 158, 153);
  const right = eye(362, 263, 385, 380, 387, 373);
  const brow = (
    (y(33) + y(133)) / 2 - y(105) +
    (y(362) + y(263)) / 2 - y(334)
  ) / 2;

  return [
    y(2) - y(61), y(2) - y(291),
    Math.abs(xy(291)[0] - xy(61)[0]),
    left, right, brow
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

function showQuestion(release) {
  state = "play";
  needRelease = release;
  recent = [];
  holdAt = previousAt = null;
  speechCheck("");

  const task = TASKS[order[index]];
  $("round").textContent = `おだい ${index + 1} / ${order.length}`;
  $("prompt").innerHTML = task.title;
  $("hint").innerHTML = task.hint;
  setWord("はあ");
  meter.value = 0;
  setStatus(release ? "いちど ふつうの かおに もどそう" : "おだいの かおを つくろう");
}

function enterRed() {
  state = "red";
  voiceAt = lastVoiceFrame = null;
  setWord("はあ", "red");
  meter.value = 1;
  $("hint").textContent = "かおは ゆるめて OK";

  if (IS_IPAD) {
    // すでに準備したマイクを使う。ここでは起動も文字認識も待たない。
    speechCheck("iPad 即時判定モード");
    if (audio.state === "running") {
      setStatus("いま！「はあ」と いってね");
    } else {
      offerListen("ボタンを おして、マイクを はじめてね");
    }
  } else {
    setStatus("マイクを じゅんび中…");
    const token = session;
    requestAnimationFrame(() => {
      if (session === token && state === "red") startRecognition();
    });
  }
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

// ── 正解音・紙吹雪 ──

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
      ctx.fillRect(bit.x + bit.vx * t, bit.y + bit.vy * t + 85 * t * t, 8, 11);
    }
    confettiId = requestAnimationFrame(draw);
  }
  draw(start);
}

function correct() {
  if (state !== "red") return;
  state = "correct"; // 正解音をマイクが拾っても二重正解にしない。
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

// ── カメラ・ゲーム開始 ──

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
        fail("カメラ映像を取得できません。カメラの設定を確認してください。");
        return;
      }
    }

    if (changed) {
      const job = Promise.resolve().then(() => {
        if (session === token && mesh) return mesh.send({ image: video });
      });
      meshJob = job;
      try {
        await job;
      } catch (error) {
        console.warn(error);
        if (session === token) fail("顔の判定を続けられませんでした。ページを開き直してください。");
        return;
      } finally {
        if (meshJob === job) meshJob = null;
      }
    }
  }
  scheduleFrame(token);
}

async function startGame() {
  cleanup();
  const token = session;
  // iPadでは、スタートボタンを押したタイミングで音声を有効にする。
  unlockAudio();

  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    fail("カメラを使うには HTTPS のゲーム画面を開いてください。");
    return;
  }
  if (IS_IPAD && !audio) {
    fail("マイクの音を判定する機能を使えません。Safariでゲームを開いてください。");
    return;
  }
  if (!IS_IPAD && !SpeechAPI) {
    fail("このブラウザでは音声認識を使えません。ChromeまたはSafariで開いてください。");
    return;
  }
  if (typeof window.FaceMesh !== "function") {
    fail("顔を判定する機能を読み込めませんでした。通信を確認してください。");
    return;
  }

  state = "loading";
  show("game");
  $("round").textContent = "";
  $("prompt").textContent = "じゅんび中";
  $("hint").textContent = "";
  setWord("–");
  meter.value = 0;
  setStatus(IS_IPAD ? "カメラと マイクを じゅんびしています" : "カメラを つないでいます");

  try {
    const media = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 }
      },
      audio: IS_IPAD
        ? { echoCancellation: true, noiseSuppression: true }
        : false
    });

    if (token !== session) {
      media.getTracks().forEach(track => track.stop());
      return;
    }

    stream = media;
    video.muted = true;
    video.srcObject = stream;
    await video.play();
    if (token !== session) return;

    if (IS_IPAD) {
      prepareVolumeInput();
      // 許可ダイアログのあと、音声が一時停止していれば再開を試す。
      unlockAudio();
    }

    setStatus("かおの 判定を じゅんびしています");
    const currentMesh = new window.FaceMesh({
      locateFile: file => FACE_ASSETS + file
    });
    mesh = currentMesh;
    currentMesh.setOptions({
      maxNumFaces: 1,
      refineLandmarks: false,
      minDetectionConfidence: 0.55,
      minTrackingConfidence: 0.55
    });
    currentMesh.onResults(result => {
      if (token !== session || (state !== "baseline" && state !== "play")) return;
      const points = result.multiFaceLandmarks?.[0];
      const raw = points ? faceMetrics(points, video.videoWidth, video.videoHeight) : null;
      processFace(raw, performance.now());
    });

    const job = Promise.resolve().then(() => currentMesh.initialize());
    meshJob = job;
    try {
      await job;
    } finally {
      if (meshJob === job) meshJob = null;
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
    if (IS_IPAD) {
      voiceFrameId = requestAnimationFrame(t => monitorVolume(token, t));
    }
    scheduleFrame(token);
  } catch (error) {
    if (token !== session) return;
    console.error(error);
    const devices = IS_IPAD ? "カメラとマイク" : "カメラ";
    fail(
      error.name === "NotAllowedError"
        ? `${devices}を使えません。このサイトの許可設定を確認してください。`
        : `${devices}または顔の判定を準備できませんでした。通信と端末の状態を確認してください。`
    );
  }
}

// ── ボタン ──

$("start").addEventListener("click", startGame);
$("retry").addEventListener("click", startGame);
$("back").addEventListener("click", goTitle);
$("again").addEventListener("click", goTitle);

listenButton.addEventListener("click", () => {
  if (state !== "red") return;
  if (IS_IPAD) {
    unlockAudio();
  } else {
    unlockAudio();
    startRecognition();
  }
});

window.addEventListener("pagehide", () => {
  if (state !== "title") goTitle();
});
