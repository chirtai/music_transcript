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
  return song.status === "queued" ? label : `${label} (${formatTime(song.elapsed_seconds)})`;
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
      status.textContent = statusText(song);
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
    const response = await fetch("/api/jobs", { method: "POST", body });
    if (!response.ok) throw new Error(await readError(response));
    const song = await response.json();
    saveSongIds([...loadSongIds(), song.id]);
    addSong(song.id);
    form.reset();
  } catch (error) {
    uploadError.textContent = `Could not add the song: ${error.message}`;
  } finally {
    uploadButton.disabled = false;
    uploadButton.textContent = "Split song";
  }
});

loadSongIds().forEach(addSong);
