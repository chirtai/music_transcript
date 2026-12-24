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
const TIME_FACTORS = { low: 2.5, medium: 6, high: 18 };
// How much faster it is when the CPU works next to the GPU, measured with a
// song of 133 seconds at Medium.
const CPU_SPEED_GAIN = 1.24;

const SAMPLE_RATE = 44100;
// Decoded samples take 4 bytes and the samples in the WAV files 3 bytes.
const MEMORY_PER_WAV_BYTE = 4 / 3;
const LARGE_MEMORY_BYTES = 1e9;

const form = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const useCpuBox = document.getElementById("use-cpu");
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

function qualityText(song) {
  const text = `Quality: ${QUALITY_TEXT[song.quality]}`;
  return song.use_cpu ? `${text}, also using the CPU` : text;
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

// Length of the chosen file in seconds, or null if it is unknown.
let chosenDuration = null;

async function updateDuration() {
  const file = fileInput.files[0];
  const duration = file ? await readDuration(file) : null;
  // Another file may have been chosen while this one was read.
  if (file !== fileInput.files[0]) return;
  chosenDuration = duration;
  showEstimates();
}

function showEstimates() {
  const speedGain = useCpuBox.checked ? CPU_SPEED_GAIN : 1;
  for (const option of form.querySelectorAll(".quality-option")) {
    const factor = TIME_FACTORS[option.querySelector("input").value];
    const minutes = Math.max(1, Math.round((chosenDuration * factor) / speedGain / 60));
    option.querySelector(".estimate").textContent =
      chosenDuration === null ? "" : `About ${minutes} min for this song`;
  }
}

function createTrack(songUrl, stem) {
  const track = document
    .getElementById("track-template")
    .content.cloneNode(true).firstElementChild;
  track.dataset.stem = stem.name;
  const trackUrl = `${songUrl}/stems/${stem.name}`;
  const checkbox = track.querySelector("input");
  checkbox.value = stem.name;
  checkbox.checked = stem.present;
  track.querySelector(".track-name").textContent = stem.name;
  track.querySelector("audio").src = `${trackUrl}?format=wav`;
  track.querySelector(".mp3").href = `${trackUrl}?format=mp3`;
  track.querySelector(".wav").href = `${trackUrl}?format=wav`;
  track.querySelector(".volume").setAttribute("aria-label", `Volume of ${stem.name}`);
  track.querySelector(".absent").hidden = stem.present;
  return track;
}

// Closes the player that is open, because each one needs a lot of memory.
let closeOpenPlayer = () => {};

async function readFileSize(url) {
  const response = await fetch(url, { headers: { Range: "bytes=0-0" } });
  if (!response.ok) throw new Error(await readError(response));
  return Number(response.headers.get("Content-Range").split("/")[1]);
}

function setUpPlayer(card, songUrl, song) {
  const openButton = card.querySelector(".open-player");
  const status = card.querySelector(".player-status");
  const transport = card.querySelector(".transport");
  const playButton = card.querySelector(".play");
  const seekBar = card.querySelector(".seek");
  const time = card.querySelector(".time");
  // Almost silent tracks are left out to save memory.
  const stems = song.stems.filter((stem) => stem.present).map((stem) => stem.name);
  const rows = stems.map((stem) => card.querySelector(`[data-stem="${stem}"]`));
  const trackUrl = (stem) => `${songUrl}/stems/${stem}?format=wav`;
  let player = null;
  let loading = null;
  let isDragging = false;
  openButton.hidden = stems.length === 0;

  function showPosition() {
    playButton.textContent = player.isPlaying ? "Pause" : "Play";
    if (!isDragging) seekBar.value = player.position;
    const position = isDragging ? Number(seekBar.value) : player.position;
    time.textContent = `${formatTime(position)} / ${formatTime(player.duration)}`;
  }

  function followPlayback() {
    if (!player?.isPlaying) return;
    showPosition();
    requestAnimationFrame(followPlayback);
  }

  function showMixer(isOpen) {
    transport.hidden = !isOpen;
    openButton.textContent = isOpen ? "Close player" : "Play tracks together";
    for (const row of rows) {
      row.querySelector(".mixer").hidden = !isOpen;
      row.querySelector("audio").hidden = isOpen;
      row.querySelector("audio").pause();
      row.querySelector(".mute").setAttribute("aria-pressed", "false");
      row.querySelector(".solo").setAttribute("aria-pressed", "false");
      row.querySelector(".volume").value = 1;
    }
  }

  function close() {
    loading?.abort();
    loading = null;
    player?.close();
    player = null;
    status.textContent = "";
    showMixer(false);
    closeOpenPlayer = () => {};
  }

  async function open() {
    closeOpenPlayer();
    closeOpenPlayer = close;
    const thisLoading = new AbortController();
    loading = thisLoading;
    openButton.textContent = "Cancel";
    status.textContent = "Loading the tracks";
    const newPlayer = new StemPlayer(new AudioContext({ sampleRate: SAMPLE_RATE }));
    try {
      const memory = (await readFileSize(trackUrl(stems[0]))) * MEMORY_PER_WAV_BYTE * stems.length;
      const question = `This is a long song. Playing it needs about ${(memory / 1e9).toFixed(1)} GB of memory. Continue?`;
      if (!thisLoading.signal.aborted && memory > LARGE_MEMORY_BYTES && !confirm(question)) close();
      // One after the other, so that only one undecoded file is in memory.
      for (const [index, stem] of stems.entries()) {
        thisLoading.signal.throwIfAborted();
        status.textContent = `Loading track ${index + 1} of ${stems.length}`;
        await newPlayer.addTrack(stem, trackUrl(stem), thisLoading.signal);
      }
      thisLoading.signal.throwIfAborted();
    } catch (error) {
      newPlayer.close();
      // A cancelled player was already closed and may have been opened again.
      if (thisLoading.signal.aborted) return;
      close();
      status.textContent = `Could not load the tracks: ${error.message}`;
      return;
    }
    loading = null;
    player = newPlayer;
    player.onEnded = showPosition;
    status.textContent = "";
    seekBar.max = player.duration;
    showMixer(true);
    showPosition();
  }

  openButton.addEventListener("click", () => (player || loading ? close() : open()));
  playButton.addEventListener("click", () => {
    if (player.isPlaying) player.pause();
    else player.play();
    showPosition();
    followPlayback();
  });
  seekBar.addEventListener("input", () => {
    isDragging = true;
    showPosition();
  });
  seekBar.addEventListener("change", () => {
    isDragging = false;
    player.seek(Number(seekBar.value));
    showPosition();
  });

  for (const row of rows) {
    const { stem } = row.dataset;
    const addToggle = (selector, property) => {
      const button = row.querySelector(selector);
      button.addEventListener("click", () => {
        const isOn = button.getAttribute("aria-pressed") !== "true";
        button.setAttribute("aria-pressed", String(isOn));
        player.setTrack(stem, { [property]: isOn });
      });
    };
    addToggle(".mute", "isMuted");
    addToggle(".solo", "isSolo");
    row.querySelector(".volume").addEventListener("input", (event) => {
      player.setTrack(stem, { volume: Number(event.target.value) });
    });
  }
  return close;
}

// Returns a function that releases the memory of the player.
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
  return setUpPlayer(card, songUrl, song);
}

function addSong(id) {
  const songUrl = `/api/jobs/${id}`;
  const card = document.getElementById("song-template").content.cloneNode(true).firstElementChild;
  const status = card.querySelector(".song-status");
  const progressBar = card.querySelector(".song-progress");
  const deleteButton = card.querySelector(".delete");
  let closePlayer = () => {};
  songList.prepend(card);

  deleteButton.addEventListener("click", async () => {
    if (!confirm("Delete this song and its tracks?")) return;
    deleteButton.disabled = true;
    try {
      const response = await fetch(songUrl, { method: "DELETE" });
      // 404 means that the song is already gone.
      if (!response.ok && response.status !== 404) throw new Error(await readError(response));
      closePlayer();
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
      card.querySelector(".song-quality").textContent = qualityText(song);
      status.textContent = statusText(song);
      progressBar.hidden = song.status !== "separating";
      progressBar.value = song.progress;
      status.classList.toggle("error", song.status === "failed");
      if (song.status === "done") closePlayer = showResults(card, songUrl, song);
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
    body.append("use_cpu", useCpuBox.checked);
    const response = await fetch("/api/jobs", { method: "POST", body });
    if (!response.ok) throw new Error(await readError(response));
    const song = await response.json();
    saveSongIds([...loadSongIds(), song.id]);
    addSong(song.id);
    form.reset();
    updateDuration();
  } catch (error) {
    uploadError.textContent = `Could not add the song: ${error.message}`;
  } finally {
    uploadButton.disabled = false;
    uploadButton.textContent = "Split song";
  }
});

fileInput.addEventListener("change", updateDuration);
useCpuBox.addEventListener("change", showEstimates);
updateDuration();
loadSongIds().forEach(addSong);
