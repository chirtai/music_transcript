"use strict";

const SAMPLE_RATE = 44100;
const SAMPLES_PER_PEAK = SAMPLE_RATE / 10;
// Audio and peaks are loaded in parts of this length.
const PART_SAMPLES = 30 * SAMPLE_RATE;
const BYTES_PER_STEREO_SAMPLE = 8;
const LARGE_MEMORY_BYTES = 1e9;
const SKIP_SECONDS = 5;
const RULER_STEPS_SECONDS = [5, 10, 15, 30, 60, 120, 300];
const MINIMUM_RULER_STEP_PIXELS = 70;
const RULER_LABEL_PIXELS = 45;

const TRACK_COLORS = {
  vocals: "#3cddd6",
  piano: "#e8c547",
  guitar: "#64dd3c",
  bass: "#dd723c",
  drums: "#dd3c49",
  other: "#a78bfa",
};
const TRACK_NAMES = Object.keys(TRACK_COLORS);

/** Shows the waveforms of one song and plays its tracks, also unfinished ones. */
class ListenView {
  constructor(root) {
    this.root = root;
    this.find = (selector) => root.querySelector(selector);
    this.playButton = this.find("#play");
    this.seekBar = this.find("#seek");
    this.status = this.find("#listen-status");
    this.controller = null; // Stops all loading when the song is closed.
    this.playButton.addEventListener("click", () => this.togglePlay());
    this.seekBar.addEventListener("input", () => {
      this.isDragging = true;
      this.showPosition();
    });
    this.seekBar.addEventListener("change", () => {
      this.isDragging = false;
      this.seek(Number(this.seekBar.value));
    });
    this.setUpDownloads();
    document.addEventListener("keydown", (event) => this.handleKey(event));
    new ResizeObserver(() => this.draw()).observe(this.find("#tracks"));
  }

  get isOpen() {
    return this.controller !== null;
  }

  get duration() {
    return this.song.total_samples / SAMPLE_RATE;
  }

  get position() {
    return this.player ? this.player.position : this.startPosition;
  }

  /** Show the latest state of the song. */
  update(songUrl, song) {
    if (!this.isOpen) this.open();
    this.songUrl = songUrl;
    const { status: oldStatus, total_samples: oldTotal } = this.song;
    this.song = song;
    if (song.status === "done" && oldStatus !== "done") this.finish();
    if (song.total_samples !== oldTotal) {
      this.seekBar.max = this.duration;
      this.draw();
    }
    this.playButton.disabled = song.ready_samples === 0;
    this.root.style.setProperty("--ready", song.ready_samples / (song.total_samples || 1));
    this.showPosition();
    this.enqueue(() => this.loadPeaks());
    if (this.player) this.enqueue(() => this.loadAudio());
  }

  open() {
    this.controller = new AbortController();
    this.song = { status: "new", total_samples: 0, ready_samples: 0 };
    this.player = null;
    this.startPosition = 0;
    this.isDragging = false;
    this.isStarting = false;
    this.isWaiting = false;
    this.tasks = Promise.resolve();
    this.peaks = new Map(TRACK_NAMES.map((name) => [name, []]));
    this.peakScale = 1;
    this.rows = new Map(TRACK_NAMES.map((name, index) => [name, this.createRow(name, index)]));
    this.find("#tracks").replaceChildren(...this.rows.values());
    this.status.textContent = "";
    this.find("#download-toggle").disabled = true;
    this.toggleDownloads(false);
  }

  close() {
    if (!this.isOpen) return;
    this.controller.abort();
    this.controller = null;
    this.player?.close();
    this.player = null;
    this.playButton.disabled = true;
    this.showPosition();
  }

  // Loading runs one task after the other, so parts arrive in order.
  enqueue(task) {
    const { signal } = this.controller;
    this.tasks = this.tasks.then(async () => {
      if (signal.aborted) return;
      try {
        await task();
      } catch (error) {
        if (!signal.aborted) this.status.textContent = `Could not load the tracks: ${error.message}`;
      }
    });
    return this.tasks;
  }

  async fetchPart(name, kind, start, stop) {
    const url = `${this.songUrl}/stems/${name}/${kind}?start=${start}&stop=${stop}`;
    const response = await fetch(url, { signal: this.controller.signal });
    if (!response.ok) throw new Error(`the server returned an error (${response.status}).`);
    return response;
  }

  /* Waveforms */

  async loadPeaks() {
    const { signal } = this.controller;
    const { total_samples: total, ready_samples: ready } = this.song;
    // Only the last peak of the song may cover less than a full block.
    const end = ready === total ? total : ready - (ready % SAMPLES_PER_PEAK);
    let start = this.peaks.get(TRACK_NAMES[0]).length * SAMPLES_PER_PEAK;
    while (start < end) {
      const stop = Math.min(end, start + PART_SAMPLES);
      const parts = await Promise.all(TRACK_NAMES.map(async (name) => {
        const response = await this.fetchPart(name, "peaks", start, stop);
        return response.json();
      }));
      if (signal.aborted) return;
      TRACK_NAMES.forEach((name, index) => this.peaks.get(name).push(...parts[index]));
      start = stop;
      this.draw();
    }
  }

  draw() {
    if (!this.isOpen) return;
    // One scale for all tracks, so that quiet tracks look quiet.
    const loudest = [...this.peaks.values()].flat().reduce((a, b) => Math.max(a, b), 0.1);
    const totalPeaks = Math.ceil(this.song.total_samples / SAMPLES_PER_PEAK);
    for (const [name, row] of this.rows) {
      const canvas = row.querySelector("canvas");
      drawWaveform(canvas, this.peaks.get(name), totalPeaks, TRACK_COLORS[name], 0.95 / loudest);
    }
    this.drawRuler();
  }

  drawRuler() {
    const ruler = this.find("#ruler");
    // The length is unknown until the server has read the file.
    if (this.duration === 0) {
      ruler.replaceChildren();
      return;
    }
    const pixelsPerSecond = ruler.clientWidth / this.duration;
    const step = RULER_STEPS_SECONDS.find((s) => s * pixelsPerSecond >= MINIMUM_RULER_STEP_PIXELS)
      ?? RULER_STEPS_SECONDS.at(-1);
    const marks = [];
    // A label too close to the end would be cut off.
    const lastMark = this.duration - RULER_LABEL_PIXELS / pixelsPerSecond;
    for (let seconds = 0; seconds <= lastMark; seconds += step) {
      const mark = document.createElement("span");
      mark.textContent = formatTime(seconds);
      mark.style.left = `${(100 * seconds) / this.duration}%`;
      marks.push(mark);
    }
    ruler.replaceChildren(...marks);
  }

  /* Tracks */

  createRow(name, index) {
    const row = document.getElementById("track-template").content.cloneNode(true).firstElementChild;
    row.style.setProperty("--track-color", TRACK_COLORS[name]);
    row.querySelector(".track-name").textContent = name;
    const solo = row.querySelector(".solo");
    const mute = row.querySelector(".mute");
    const volume = row.querySelector(".volume");
    solo.setAttribute("aria-label", `Solo ${name}`);
    solo.title = `Solo (${index + 1})`;
    mute.setAttribute("aria-label", `Mute ${name}`);
    mute.title = "Mute";
    volume.setAttribute("aria-label", `Volume of ${name}`);
    for (const button of [solo, mute]) {
      button.addEventListener("click", () => {
        button.setAttribute("aria-pressed", String(button.getAttribute("aria-pressed") !== "true"));
        this.applyMix();
      });
    }
    volume.addEventListener("input", () => this.applyMix());

    const lane = row.querySelector(".lane");
    lane.addEventListener("click", (event) => {
      const { left, width } = lane.getBoundingClientRect();
      this.seek(((event.clientX - left) / width) * this.duration);
    });
    return row;
  }

  // The buttons hold the mix, so it can be set before the audio is loaded.
  applyMix() {
    const isPressed = (row, selector) =>
      row.querySelector(selector).getAttribute("aria-pressed") === "true";
    const hasSolo = [...this.rows.values()].some((row) => isPressed(row, ".solo"));
    for (const [name, row] of this.rows) {
      const isSolo = isPressed(row, ".solo");
      const isMuted = isPressed(row, ".mute");
      row.classList.toggle("is-inaudible", hasSolo ? !isSolo : isMuted);
      if (this.player?.tracks.has(name)) {
        const volume = Number(row.querySelector(".volume").value);
        this.player.setTrack(name, { isSolo, isMuted, volume });
      }
    }
  }

  toggleSolo(index) {
    [...this.rows.values()][index].querySelector(".solo").click();
  }

  /* Playback */

  async togglePlay() {
    if (this.isStarting || this.playButton.disabled) return;
    if (this.player?.isPlaying) {
      this.player.pause();
      this.showPosition();
      return;
    }
    if (!this.player && !this.createPlayer()) return;

    const { player } = this;
    this.isStarting = true;
    this.status.textContent = "Loading the tracks";
    await this.enqueue(async () => {
      await this.loadAudio();
      this.status.textContent = "";
    });
    // The song may have been closed while its tracks were loaded.
    if (this.player !== player) return;
    this.isStarting = false;
    if (player.play()) this.followPlayback();
    else if (player.loadedSamples > 0) this.showStop();
    this.showPosition();
  }

  createPlayer() {
    // Whether a track is almost silent is only known for a finished song.
    const names = this.song.status === "done"
      ? this.song.stems.filter((stem) => stem.present).map((stem) => stem.name)
      : TRACK_NAMES;
    if (names.length === 0) {
      this.status.textContent = "All tracks are almost silent.";
      return false;
    }
    const memory = this.song.total_samples * BYTES_PER_STEREO_SAMPLE * names.length;
    const question = `This is a long song. Playing it needs about ${(memory / 1e9).toFixed(1)} GB of memory. Continue?`;
    if (memory > LARGE_MEMORY_BYTES && !confirm(question)) return false;

    const context = new AudioContext({ sampleRate: SAMPLE_RATE });
    this.player = new StemPlayer(context, names, this.song.total_samples);
    this.player.onStop = () => this.showStop();
    this.applyMix();
    return true;
  }

  async loadAudio() {
    const { player } = this;
    while (player.loadedSamples < this.song.ready_samples) {
      const start = player.loadedSamples;
      const stop = Math.min(this.song.ready_samples, start + PART_SAMPLES);
      const buffers = await this.loadBlock(player, start, stop);
      if (this.player !== player) return;
      // The start position is reachable once its block is loaded.
      player.addBlock(buffers);
      if (this.startPosition > 0 && !player.isPlaying) player.seek(this.startPosition);
      if (this.isWaiting) this.status.textContent = "The next part is ready, press Play to continue";
      this.isWaiting = false;
      this.showPosition();
    }
    this.startPosition = 0;
  }

  async loadBlock(player, start, stop) {
    const load = async (name) => {
      const response = await this.fetchPart(name, "samples", start, stop);
      const samples = new Float32Array(await response.arrayBuffer());
      const buffer = player.context.createBuffer(2, stop - start, SAMPLE_RATE);
      for (const channel of [0, 1]) {
        const data = buffer.getChannelData(channel);
        for (let i = 0; i < data.length; i += 1) data[i] = samples[2 * i + channel];
      }
      return [name, buffer];
    };
    return new Map(await Promise.all([...player.tracks.keys()].map(load)));
  }

  // The final files can be a little quieter than the samples that were loaded
  // before the song was finished, so those are loaded again.
  async replaceBlocks(player) {
    for (const block of [...player.blocks]) {
      const buffers = await this.loadBlock(player, block.start, block.end);
      if (this.player !== player) return;
      block.buffers = buffers;
    }
  }

  seek(seconds) {
    const reachable = this.song.ready_samples / SAMPLE_RATE;
    const position = Math.min(Math.max(seconds, 0), reachable);
    if (this.player) this.player.seek(position);
    else this.startPosition = position;
    this.showPosition();
  }

  skip(seconds) {
    this.seek(this.position + seconds);
  }

  handleKey(event) {
    if (!this.isOpen || event.ctrlKey || event.altKey || event.metaKey) return;
    const { key, target } = event;
    // Keys that already do something in the focused element are left alone.
    const usesArrows = target.closest("input, select");
    const usesSpace = target.closest("button, a, select, input:not([type=range])");
    if (key === " " && !usesSpace) {
      if (!event.repeat) this.togglePlay();
    } else if (key === "ArrowLeft" && !usesArrows) this.skip(-SKIP_SECONDS);
    else if (key === "ArrowRight" && !usesArrows) this.skip(SKIP_SECONDS);
    else if (/^[1-6]$/.test(key) && !target.closest("select")) this.toggleSolo(Number(key) - 1);
    else return;
    // Space would scroll the page.
    event.preventDefault();
  }

  followPlayback() {
    if (!this.player?.isPlaying) return;
    this.showPosition();
    requestAnimationFrame(() => this.followPlayback());
  }

  showPosition() {
    const isPlaying = this.player?.isPlaying ?? false;
    this.playButton.classList.toggle("is-playing", isPlaying);
    this.playButton.querySelector(".label").textContent = isPlaying ? "Pause" : "Play";
    const position = this.isDragging ? Number(this.seekBar.value) : this.position;
    if (!this.isDragging) this.seekBar.value = position;
    if (isPlaying) this.status.textContent = "";
    this.find("#time").textContent = `${formatTime(position)} / ${formatTime(this.duration)}`;
    this.root.style.setProperty("--position", position / (this.duration || 1));
  }

  showStop() {
    // The position is back at the start if the whole song was played.
    this.isWaiting = this.player.positionInSamples > 0;
    this.status.textContent = this.isWaiting ? "Waiting for the next part" : "";
    this.showPosition();
  }

  /* Finished song */

  finish() {
    for (const { name, present } of this.song.stems) {
      this.rows.get(name).classList.toggle("is-absent", !present);
      this.rows.get(name).querySelector(".absent").hidden = present;
    }
    this.find("#download-tracks").replaceChildren(
      ...this.song.stems.map((stem) => this.createDownload(stem)),
    );
    this.find("#download-toggle").disabled = false;
    this.updateDownloadButton();
    const { player } = this;
    if (player) this.enqueue(() => this.replaceBlocks(player));
  }

  createDownload({ name, present }) {
    const item = document.getElementById("download-template").content.cloneNode(true).firstElementChild;
    const checkbox = item.querySelector("input");
    checkbox.value = name;
    checkbox.checked = present;
    item.querySelector(".track-name").textContent = name;
    for (const format of ["mp3", "wav"]) {
      const link = item.querySelector(`.${format}`);
      link.href = `${this.songUrl}/stems/${name}?format=${format}`;
      link.setAttribute("aria-label", `Download ${name} as ${format.toUpperCase()}`);
    }
    return item;
  }

  setUpDownloads() {
    const toggle = this.find("#download-toggle");
    const menu = this.find("#download-menu");
    toggle.addEventListener("click", () => this.toggleDownloads(menu.hidden));
    document.addEventListener("click", (event) => {
      if (!event.target.closest(".download")) this.toggleDownloads(false);
    });
    menu.parentElement.addEventListener("keydown", (event) => {
      if (event.key !== "Escape" || menu.hidden) return;
      this.toggleDownloads(false);
      toggle.focus();
    });
    menu.addEventListener("change", () => this.updateDownloadButton());
    this.find("#download-selected").addEventListener("click", () => {
      const query = new URLSearchParams({
        stems: this.selectedDownloads().join(","),
        format: this.find("#format").value,
      });
      window.location.assign(`${this.songUrl}/archive?${query}`);
    });
  }

  toggleDownloads(isOpen) {
    this.find("#download-menu").hidden = !isOpen;
    this.find("#download-toggle").setAttribute("aria-expanded", String(isOpen));
  }

  selectedDownloads() {
    return [...this.root.querySelectorAll("#download-tracks input:checked")].map((box) => box.value);
  }

  updateDownloadButton() {
    this.find("#download-selected").disabled = this.selectedDownloads().length === 0;
  }
}
