"use strict";

const POLL_INTERVAL_MS = 1500;
const STORAGE_KEY = "song-id";
const STATUS_TEXT = {
  uploading: "Uploading the file",
  queued: "Waiting for the previous song",
  converting: "Reading the file",
  separating: "Splitting the song",
  analyzing: "Checking the tracks",
  done: "All tracks are ready",
};

const QUALITY_TEXT = { low: "Low", medium: "Medium", high: "High" };
// Processing time divided by the length of the song, measured on an Intel Arc A370M.
const TIME_FACTORS = { low: 2.5, medium: 6, high: 18 };
// How much faster it is when the CPU works next to the GPU, measured with a
// song of 133 seconds at Medium.
const CPU_SPEED_GAIN = 1.24;

// At Medium and High, the first model needs this part of the time. It only
// separates the vocals, so nothing can be played before.
const FIRST_MODEL_SHARE = 0.57;
const SAMPLES_PER_SECOND = 44100;

const optionsForm = document.getElementById("options-view");
const views = {
  choose: document.getElementById("choose-view"),
  options: optionsForm,
  listen: document.getElementById("listen-view"),
};
const fileInput = document.getElementById("file-input");
const useCpuBox = document.getElementById("use-cpu");
const uploadError = document.getElementById("upload-error");
const chooseMessage = document.getElementById("choose-message");

function showView(name) {
  for (const [viewName, view] of Object.entries(views)) view.hidden = viewName !== name;
}

async function readError(response) {
  try {
    const { detail } = await response.json();
    if (typeof detail === "string") return detail;
  } catch {
    // The body was not JSON, so the general message below is used.
  }
  return `The server returned an error (${response.status}).`;
}

// The glitch effect draws copies of the text, which CSS reads from the attribute.
function setGlitchText(element, text) {
  if (element.dataset.text === text) return;
  element.textContent = text;
  element.dataset.text = text;
}

function formatTime(seconds) {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}

/* Choosing a file and its options */

let chosenFile = null;
// Length of the chosen file in seconds, or null if it is unknown.
let chosenDuration = null;

// Returns null if the browser cannot read the file. The server may still accept it.
function readDuration(file) {
  return new Promise((resolve) => {
    const audio = new Audio();
    const url = URL.createObjectURL(file);
    const finish = (duration) => {
      URL.revokeObjectURL(url);
      resolve(Number.isFinite(duration) ? duration : null);
    };
    audio.addEventListener("loadedmetadata", () => finish(audio.duration));
    audio.addEventListener("error", () => finish(null));
    audio.preload = "metadata";
    audio.src = url;
  });
}

async function chooseFile(file) {
  if (!file) return;
  chosenFile = file;
  chosenDuration = null;
  uploadError.textContent = "";
  setGlitchText(document.getElementById("file-name"), file.name);
  showEstimates();
  showView("options");
  const duration = await readDuration(file);
  // Another file may have been chosen while this one was read.
  if (file !== chosenFile) return;
  chosenDuration = duration;
  showEstimates();
}

function showEstimates() {
  document.getElementById("file-duration").textContent =
    chosenDuration === null ? "" : formatTime(chosenDuration);
  const speedGain = useCpuBox.checked ? CPU_SPEED_GAIN : 1;
  for (const option of optionsForm.querySelectorAll(".quality-option")) {
    const factor = TIME_FACTORS[option.querySelector("input").value];
    const minutes = Math.max(1, Math.round((chosenDuration * factor) / speedGain / 60));
    option.querySelector(".estimate").textContent =
      chosenDuration === null ? "" : `About ${minutes} min for this song`;
  }
}

async function uploadSong(event) {
  event.preventDefault();
  uploadError.textContent = "";
  const quality = optionsForm.elements.quality.value;
  const useCpu = useCpuBox.checked;
  showSong(null, {
    name: chosenFile.name,
    quality,
    use_cpu: useCpu,
    status: "uploading",
    progress: 0,
    elapsed_seconds: 0,
    remaining_seconds: null,
    total_samples: 0,
    ready_samples: 0,
  });
  try {
    const body = new FormData();
    body.append("file", chosenFile);
    body.append("quality", quality);
    body.append("use_cpu", useCpu);
    const response = await fetch("/api/jobs", { method: "POST", body });
    if (!response.ok) throw new Error(await readError(response));
    const song = await response.json();
    optionsForm.reset();
    followSong(song.id);
  } catch (error) {
    listenView.close();
    uploadError.textContent = `Could not add the song: ${error.message}`;
    showView("options");
  }
}

document.getElementById("select-file").addEventListener("click", () => fileInput.click());
document.getElementById("change-file").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  chooseFile(fileInput.files[0]);
  // Without this, choosing the same file again would not be noticed.
  fileInput.value = "";
});
useCpuBox.addEventListener("change", showEstimates);
optionsForm.addEventListener("submit", uploadSong);

// Without these handlers the browser would leave the page and open the file.
document.addEventListener("dragover", (event) => {
  event.preventDefault();
  document.body.classList.add("is-dragging");
});
document.addEventListener("dragleave", (event) => {
  if (event.relatedTarget === null) document.body.classList.remove("is-dragging");
});
document.addEventListener("drop", (event) => {
  event.preventDefault();
  document.body.classList.remove("is-dragging");
  if (views.listen.hidden) chooseFile(event.dataTransfer.files[0]);
});

/* Following the song on the server */

const listenView = new ListenView(views.listen);
let currentSongId = null;
let currentStatus = null;

function qualityText(song) {
  const text = `Quality: ${QUALITY_TEXT[song.quality]}`;
  return song.use_cpu ? `${text}, also using the CPU` : text;
}

function formatRemaining(seconds) {
  return seconds < 60 ? "Less than a minute" : `About ${Math.round(seconds / 60)} min`;
}

function timesText(song) {
  const elapsed = formatTime(song.elapsed_seconds);
  if (song.status === "done") return `Done in ${elapsed}`;
  if (song.status === "failed") return `Stopped after ${elapsed}`;
  if (song.status === "queued" || song.status === "uploading") return "";
  // The remaining time is unknown until the first part of the song is finished.
  if (song.remaining_seconds === null) return `${elapsed} so far`;
  return `${formatRemaining(song.remaining_seconds)} left, ${elapsed} so far`;
}

function statusText(song) {
  if (song.status === "failed") return song.error;
  const hasTwoModels = song.quality !== "low";
  if (song.status === "separating" && hasTwoModels && song.ready_samples === 0) {
    const share = Math.round(FIRST_MODEL_SHARE * 100);
    return `Separating the vocals first, the tracks appear after about ${share}%`;
  }
  return STATUS_TEXT[song.status];
}

function showSong(songUrl, song) {
  currentStatus = song.status;
  const isDone = song.status === "done";
  const hasFailed = song.status === "failed";
  const view = views.listen;
  setGlitchText(view.querySelector(".song-name"), song.name);
  view.querySelector(".song-quality").textContent = qualityText(song);
  view.querySelector(".times").textContent = timesText(song);
  view.querySelector(".percent").textContent =
    hasFailed ? "Error" : `${Math.floor((isDone ? 1 : song.progress) * 100)}%`;
  view.querySelector("progress").value = isDone ? 1 : song.progress;
  const status = view.querySelector(".song-status");
  status.textContent = statusText(song);
  status.classList.toggle("error", hasFailed);
  view.classList.toggle("is-working", !isDone && !hasFailed);

  const removeButton = view.querySelector(".remove");
  // A cancelled upload could still start a song on the server.
  removeButton.disabled = song.status === "uploading";
  removeButton.textContent = { done: "Split another", failed: "Try another file" }[song.status] ?? "Cancel";

  // Shown before the update, because hidden waveforms have no size to draw in.
  showView("listen");
  // Until the server has read the file, the length comes from the browser.
  const estimate = Math.round((chosenDuration ?? 0) * SAMPLES_PER_SECOND);
  listenView.update(songUrl, { ...song, total_samples: song.total_samples || estimate });
  // A song can fail after its start was already played.
  if (hasFailed) listenView.close();
}

// The id is remembered so that reloading the page keeps the song.
function followSong(id) {
  localStorage.setItem(STORAGE_KEY, id);
  currentSongId = id;
  const songUrl = `/api/jobs/${id}`;

  async function refresh() {
    if (currentSongId !== id) return;
    try {
      const response = await fetch(songUrl);
      if (currentSongId !== id) return;
      if (response.status === 404) {
        leaveSong("The song is no longer on the server, which forgets songs when it restarts.");
        return;
      }
      if (!response.ok) throw new Error(await readError(response));
      const song = await response.json();
      if (currentSongId !== id) return;
      showSong(songUrl, song);
      if (song.status === "done" || song.status === "failed") return;
    } catch {
      showView("listen");
      views.listen.querySelector(".times").textContent = "Cannot reach the server. Trying again.";
    }
    setTimeout(refresh, POLL_INTERVAL_MS);
  }
  refresh();
}

function leaveSong(message = "") {
  localStorage.removeItem(STORAGE_KEY);
  currentSongId = null;
  listenView.close();
  chosenFile = null;
  chosenDuration = null;
  chooseMessage.textContent = message;
  showView("choose");
}

function removeQuestion() {
  return currentStatus === "done"
    ? "Split another song? This song and its tracks will be deleted, so download them first."
    : "Stop splitting and delete this song?";
}

async function removeSong(event) {
  // A failed song has nothing that could be lost.
  if (currentStatus !== "failed" && !confirm(removeQuestion())) return;
  const button = event.currentTarget;
  button.disabled = true;
  try {
    const response = await fetch(`/api/jobs/${currentSongId}`, { method: "DELETE" });
    // 404 means that the song is already gone.
    if (!response.ok && response.status !== 404) throw new Error(await readError(response));
    leaveSong();
  } catch (error) {
    views.listen.querySelector(".times").textContent =
      `Could not delete the song: ${error.message}`;
  } finally {
    button.disabled = false;
  }
}

views.listen.querySelector(".remove").addEventListener("click", removeSong);

const savedSongId = localStorage.getItem(STORAGE_KEY);
if (savedSongId) followSong(savedSongId);
else showView("choose");
