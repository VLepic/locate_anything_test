const video = document.querySelector("#video");
const remoteFrame = document.querySelector("#remoteFrame");
const overlay = document.querySelector("#overlay");
const capture = document.querySelector("#capture");
const placeholder = document.querySelector("#placeholder");
const statusEl = document.querySelector("#status");
const answerEl = document.querySelector("#answer");
const metaEl = document.querySelector("#meta");
const promptEl = document.querySelector("#prompt");
const taskEl = document.querySelector("#task");
const cameraSizeEl = document.querySelector("#cameraSize");
const cameraFpsEl = document.querySelector("#cameraFps");
const generationModeEl = document.querySelector("#generationMode");
const maxEdgeEl = document.querySelector("#maxEdge");
const autoIntervalEl = document.querySelector("#autoInterval");
const maxTokensEl = document.querySelector("#maxTokens");
const jpegQualityEl = document.querySelector("#jpegQuality");
const temperatureEl = document.querySelector("#temperature");
const sessionIdEl = document.querySelector("#sessionId");
const publishSessionEl = document.querySelector("#publishSession");
const cameraButton = document.querySelector("#cameraButton");
const predictButton = document.querySelector("#predictButton");
const autoButton = document.querySelector("#autoButton");
const watchButton = document.querySelector("#watchButton");
const mirrorEl = document.querySelector("#mirror");

const ctx = overlay.getContext("2d");
const captureCtx = capture.getContext("2d");
const apiBase = location.port && location.port !== "8080" ? "http://localhost:8080" : "";
let stream = null;
let lastResult = null;
let autoEnabled = false;
let autoTimer = null;
let watchEnabled = false;
let watchTimer = null;
let lastSequence = 0;
let predictInFlight = false;

function setStatus(text, busy = false) {
  statusEl.textContent = text;
  statusEl.dataset.busy = busy ? "true" : "false";
}

function syncOverlaySize() {
  const target = activeFrameElement();
  const rect = target.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  overlay.width = Math.max(1, Math.round(rect.width * ratio));
  overlay.height = Math.max(1, Math.round(rect.height * ratio));
  overlay.style.width = `${rect.width}px`;
  overlay.style.height = `${rect.height}px`;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawOverlay();
}

function activeFrameElement() {
  return remoteFrame.hidden ? video : remoteFrame;
}

function drawOverlay() {
  const rect = overlay.getBoundingClientRect();
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!lastResult) return;

  const imageWidth = lastResult.image_width || 1;
  const imageHeight = lastResult.image_height || 1;
  const scale = Math.min(rect.width / imageWidth, rect.height / imageHeight);
  const drawnWidth = imageWidth * scale;
  const drawnHeight = imageHeight * scale;
  const offsetX = (rect.width - drawnWidth) / 2;
  const offsetY = (rect.height - drawnHeight) / 2;

  ctx.lineWidth = 3;
  ctx.font = "13px system-ui, sans-serif";
  ctx.textBaseline = "top";

  for (const [index, box] of (lastResult.boxes || []).entries()) {
    const x = offsetX + box.x1 * scale;
    const y = offsetY + box.y1 * scale;
    const w = (box.x2 - box.x1) * scale;
    const h = (box.y2 - box.y1) * scale;
    ctx.strokeStyle = "#28d4a6";
    ctx.fillStyle = "rgba(40, 212, 166, 0.16)";
    ctx.strokeRect(x, y, w, h);
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#061b16";
    ctx.fillRect(x, Math.max(0, y - 22), 64, 22);
    ctx.fillStyle = "#dffdf5";
    ctx.fillText(`box ${index + 1}`, x + 8, Math.max(0, y - 19));
  }

  for (const [index, point] of (lastResult.points || []).entries()) {
    const x = offsetX + point.x * scale;
    const y = offsetY + point.y * scale;
    ctx.fillStyle = "#ffcc4d";
    ctx.strokeStyle = "#231600";
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#fff4cf";
    ctx.fillText(`point ${index + 1}`, x + 12, y - 9);
  }
}

function selectedCameraSize() {
  const [width, height] = cameraSizeEl.value.split("x").map(Number);
  return { width, height };
}

function stopCamera() {
  if (!stream) return;
  for (const track of stream.getTracks()) track.stop();
  stream = null;
  updateAutoButtonState();
}

function showLocalCamera() {
  remoteFrame.hidden = true;
  video.hidden = false;
  placeholder.hidden = Boolean(stream);
}

function showRemoteFrame(frame) {
  remoteFrame.src = frame;
  remoteFrame.hidden = false;
  video.hidden = true;
  placeholder.hidden = true;
}

function updateAutoButtonState() {
  autoButton.disabled = !stream || Number(autoIntervalEl.value) <= 0 || predictInFlight;
}

async function startCamera() {
  stopAutoInference();
  stopWatching();
  stopCamera();
  setStatus("spoustim kameru", true);
  const size = selectedCameraSize();
  const fps = Number(cameraFpsEl.value);
  stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: size.width },
      height: { ideal: size.height },
      frameRate: { ideal: fps, max: fps },
      facingMode: "environment",
    },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
  showLocalCamera();
  placeholder.hidden = true;
  predictButton.disabled = false;
  updateAutoButtonState();
  cameraButton.textContent = "Restart kamery";
  setStatus(`${video.videoWidth}x${video.videoHeight}`);
  syncOverlaySize();
}

function captureFrame() {
  const maxEdge = Number(maxEdgeEl.value);
  const sourceWidth = video.videoWidth;
  const sourceHeight = video.videoHeight;
  const scale = Math.min(1, maxEdge / Math.max(sourceWidth, sourceHeight));
  capture.width = Math.max(1, Math.round(sourceWidth * scale));
  capture.height = Math.max(1, Math.round(sourceHeight * scale));

  captureCtx.save();
  captureCtx.clearRect(0, 0, capture.width, capture.height);
  if (mirrorEl.checked) {
    captureCtx.translate(capture.width, 0);
    captureCtx.scale(-1, 1);
  }
  captureCtx.drawImage(video, 0, 0, capture.width, capture.height);
  captureCtx.restore();
  return capture.toDataURL("image/jpeg", Number(jpegQualityEl.value));
}

async function predict(fromAuto = false) {
  if (!stream || predictInFlight) return;
  predictInFlight = true;
  predictButton.disabled = true;
  updateAutoButtonState();
  lastResult = null;
  drawOverlay();
  answerEl.textContent = "";
  metaEl.textContent = "";
  setStatus(fromAuto ? "auto inference" : "model pracuje", true);
  const started = performance.now();

  try {
    const response = await fetch(`${apiBase}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: captureFrame(),
        prompt: promptEl.value,
        task: taskEl.value,
        generation_mode: generationModeEl.value,
        max_image_edge: Number(maxEdgeEl.value),
        max_new_tokens: Number(maxTokensEl.value),
        temperature: Number(temperatureEl.value),
        session_id: sessionIdEl.value,
        publish_session: publishSessionEl.checked,
      }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Request failed");
    }
    lastResult = payload;
    answerEl.textContent = payload.answer || "";
    const ms = Math.round(performance.now() - started);
    metaEl.textContent = `${payload.image_width}x${payload.image_height}, ${payload.boxes?.length || 0} box / ${payload.points?.length || 0} bod, ${ms} ms`;
    setStatus("hotovo");
    syncOverlaySize();
  } catch (error) {
    answerEl.textContent = error.message;
    setStatus("chyba");
  } finally {
    predictInFlight = false;
    predictButton.disabled = false;
    updateAutoButtonState();
    scheduleAutoInference();
  }
}

function scheduleAutoInference() {
  clearTimeout(autoTimer);
  autoTimer = null;
  const interval = Number(autoIntervalEl.value);
  if (!autoEnabled || interval <= 0 || !stream) return;
  autoTimer = window.setTimeout(() => predict(true), interval);
}

function startAutoInference() {
  if (!stream || Number(autoIntervalEl.value) <= 0) return;
  autoEnabled = true;
  autoButton.textContent = "Zastavit auto inference";
  predict(true);
}

function stopAutoInference() {
  autoEnabled = false;
  clearTimeout(autoTimer);
  autoTimer = null;
  autoButton.textContent = "Spustit auto inference";
  updateAutoButtonState();
}

async function pollSession() {
  if (!watchEnabled) return;
  try {
    const sessionId = encodeURIComponent(sessionIdEl.value.trim() || "locate-test");
    const response = await fetch(`${apiBase}/api/session/${sessionId}/latest`, {
      cache: "no-store",
    });
    if (response.ok) {
      const payload = await response.json();
      if (!payload.sequence || payload.sequence !== lastSequence) {
        lastSequence = payload.sequence || 0;
        lastResult = payload;
        showRemoteFrame(payload.frame);
        answerEl.textContent = payload.answer || "";
        metaEl.textContent = `${payload.image_width}x${payload.image_height}, ${payload.boxes?.length || 0} box / ${payload.points?.length || 0} bod`;
        setStatus("session live");
        remoteFrame.onload = syncOverlaySize;
        syncOverlaySize();
      }
    } else if (response.status === 404) {
      setStatus("cekam na frame");
    } else {
      setStatus("session chyba");
    }
  } catch (error) {
    setStatus("session offline");
  } finally {
    if (watchEnabled) {
      watchTimer = window.setTimeout(pollSession, 350);
    }
  }
}

function startWatching() {
  stopAutoInference();
  watchEnabled = true;
  lastSequence = 0;
  watchButton.textContent = "Zastavit sledovani";
  setStatus("cekam na frame", true);
  pollSession();
}

function stopWatching() {
  watchEnabled = false;
  clearTimeout(watchTimer);
  watchTimer = null;
  watchButton.textContent = "Sledovat session";
  if (stream) {
    showLocalCamera();
    syncOverlaySize();
  }
}

function toggleAutoInference() {
  if (autoEnabled) {
    stopAutoInference();
  } else {
    startAutoInference();
  }
}

function toggleWatching() {
  if (watchEnabled) {
    stopWatching();
  } else {
    startWatching();
  }
}

cameraButton.addEventListener("click", () => {
  startCamera().catch((error) => {
    answerEl.textContent = error.message;
    setStatus("kamera selhala");
  });
});

predictButton.addEventListener("click", () => predict(false));
autoButton.addEventListener("click", toggleAutoInference);
watchButton.addEventListener("click", toggleWatching);
autoIntervalEl.addEventListener("change", () => {
  if (Number(autoIntervalEl.value) <= 0) {
    stopAutoInference();
  } else {
    updateAutoButtonState();
    scheduleAutoInference();
  }
});
for (const cameraControl of [cameraSizeEl, cameraFpsEl]) {
  cameraControl.addEventListener("change", () => {
    if (stream) startCamera().catch((error) => {
      answerEl.textContent = error.message;
      setStatus("kamera selhala");
    });
  });
}
mirrorEl.addEventListener("change", () => {
  video.classList.toggle("mirrored", mirrorEl.checked);
});
window.addEventListener("resize", syncOverlaySize);
video.classList.add("mirrored");
