"use strict";

const POLL_INTERVAL_MS = 1500;
const STORAGE_KEY = "song-ids";
const STATUS_TEXT = {
  queued: "Waiting for the previous song",
  converting: "Reading the file",
  separating: "Splitting the song",
  analyzing: "Checking the tracks",
  done: "Done",
  failed: "Failed",
};

const QUALITY_TEXT = { low: "Low", medium: "Medium", high: "High" };
// Processing time divided by the length of the song, measured on an Intel Arc A370M.
const TIME_FACTORS = { low: 2.4, medium: 5.6, high: 17 };

const form = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const uploadButton = document.getElementById("upload-button");
const uploadError = document.getElementById("upload-error");
const songList = document.getElementById("songs");

// Song ids are remembered so that reloading the page keeps the songs.
function loadSongIds() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY)) ?? [];
  } catch {
    return [];
  }
}

function saveSongIds(ids) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(ids));
}

function forgetSong(id) {
  saveSongIds(loadSongIds().filter((savedId) => savedId !== id));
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

function formatTime(seconds) {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}

function statusText(song) {
  if (song.status === "failed") return song.error;
  const label = STATUS_TEXT[song.status];
  if (song.status === "queued") return label;
  const elapsed = formatTime(song.elapsed_seconds);
  // The remaining time is unknown until the first part of the song is finished.
  if (song.remaining_seconds === null) return `${label} (${elapsed})`;
  const percent = Math.floor(song.progress * 100);
  return `${label}: ${percent}%, ${formatRemaining(song.remaining_seconds)} left (${elapsed})`;
}

function formatRemaining(seconds) {
  return seconds < 60 ? "less than a minute" : `about ${Math.round(seconds / 60)} min`;
}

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

async function showEstimates() {
  const file = fileInput.files[0];
  const duration = file ? await readDuration(file) : null;
  // Another file may have been chosen while this one was read.
  if (file !== fileInput.files[0]) return;
  for (const option of form.querySelectorAll(".quality-option")) {
    const factor = TIME_FACTORS[option.querySelector("input").value];
    const minutes = Math.max(1, Math.round((duration * factor) / 60));
    option.querySelector(".estimate").textContent =
      duration === null ? "" : `About ${minutes} min for this song`;
  }
}

function createTrack(songUrl, stem) {
  const track = document.getElementById("track-template").content.cloneNode(true);
  const trackUrl = `${songUrl}/stems/${stem.name}`;
  const checkbox = track.querySelector("input");
  checkbox.value = stem.name;
  checkbox.checked = stem.present;
  track.querySelector(".track-name").textContent = stem.name;
  track.querySelector("audio").src = `${trackUrl}?format=wav`;
  track.querySelector(".mp3").href = `${trackUrl}?format=mp3`;
  track.querySelector(".wav").href = `${trackUrl}?format=wav`;
  track.querySelector(".absent").hidden = stem.present;
  return track;
}

function showResults(card, songUrl, song) {
  const tracks = card.querySelector(".tracks");
  const downloadButton = card.querySelector(".download-selected");
  tracks.append(...song.stems.map((stem) => createTrack(songUrl, stem)));

  const selectedStems = () =>
    [...tracks.querySelectorAll("input:checked")].map((checkbox) => checkbox.value);
  const updateButton = () => {
    downloadButton.disabled = selectedStems().length === 0;
  };
  tracks.addEventListener("change", updateButton);
  updateButton();

  downloadButton.addEventListener("click", () => {
    const query = new URLSearchParams({
      stems: selectedStems().join(","),
      format: card.querySelector(".format").value,
    });
    window.location.assign(`${songUrl}/archive?${query}`);
  });
  card.querySelector(".results").hidden = false;
}

function addSong(id) {
  const songUrl = `/api/jobs/${id}`;
  const card = document.getElementById("song-template").content.cloneNode(true).firstElementChild;
  const status = card.querySelector(".song-status");
  const progressBar = card.querySelector(".song-progress");
  const deleteButton = card.querySelector(".delete");
  songList.prepend(card);

  deleteButton.addEventListener("click", async () => {
    if (!confirm("Delete this song and its tracks?")) return;
    deleteButton.disabled = true;
    try {
      const response = await fetch(songUrl, { method: "DELETE" });
      // 404 means that the song is already gone.
      if (!response.ok && response.status !== 404) throw new Error(await readError(response));
      forgetSong(id);
      card.remove();
    } catch (error) {
      status.textContent = `Could not delete the song: ${error.message}`;
      deleteButton.disabled = false;
    }
  });

  async function refresh() {
    if (!card.isConnected) return;
    try {
      const response = await fetch(songUrl);
      if (response.status === 404) {
        // The server forgets songs when it restarts.
        forgetSong(id);
        card.remove();
        return;
      }
      if (!response.ok) throw new Error(await readError(response));

      const song = await response.json();
      card.querySelector(".song-name").textContent = song.name;
      card.querySelector(".song-quality").textContent = `Quality: ${QUALITY_TEXT[song.quality]}`;
      status.textContent = statusText(song);
      progressBar.hidden = song.status !== "separating";
      progressBar.value = song.progress;
      status.classList.toggle("error", song.status === "failed");
      if (song.status === "done") showResults(card, songUrl, song);
      if (song.status === "done" || song.status === "failed") return;
    } catch {
      status.textContent = "Cannot reach the server. Trying again.";
    }
    setTimeout(refresh, POLL_INTERVAL_MS);
  }
  refresh();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  uploadError.textContent = "";
  uploadButton.disabled = true;
  uploadButton.textContent = "Uploading";
  try {
    const body = new FormData();
    body.append("file", fileInput.files[0]);
    body.append("quality", form.elements.quality.value);
    const response = await fetch("/api/jobs", { method: "POST", body });
    if (!response.ok) throw new Error(await readError(response));
    const song = await response.json();
    saveSongIds([...loadSongIds(), song.id]);
    addSong(song.id);
    form.reset();
    showEstimates();
  } catch (error) {
    uploadError.textContent = `Could not add the song: ${error.message}`;
  } finally {
    uploadButton.disabled = false;
    uploadButton.textContent = "Split song";
  }
});

fileInput.addEventListener("change", showEstimates);
showEstimates();
loadSongIds().forEach(addSong);
