"use strict";

// Leaves enough time to schedule every track before the first one starts.
const START_DELAY_SECONDS = 0.05;
// Changing the volume at once would cause a click.
const VOLUME_FADE_SECONDS = 0.01;

/**
 * Plays several tracks from one clock, so they cannot drift apart.
 *
 * The decoded tracks stay in memory until close() is called.
 */
class StemPlayer {
  constructor(context) {
    this.context = context;
    this.tracks = new Map();
    this.duration = 0;
    this.isPlaying = false;
    this.onEnded = () => {};
    this.offset = 0; // Position at which playback starts or was paused.
    this.startTime = 0; // Context time that belongs to the offset.
    this.sources = [];
  }

  async addTrack(name, url, signal) {
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error(`The track could not be loaded (${response.status}).`);
    const buffer = await this.context.decodeAudioData(await response.arrayBuffer());
    const gain = this.context.createGain();
    gain.connect(this.context.destination);
    this.tracks.set(name, { buffer, gain, volume: 1, isMuted: false, isSolo: false });
    this.duration = Math.max(this.duration, buffer.duration);
  }

  get position() {
    if (!this.isPlaying) return this.offset;
    const played = Math.max(0, this.context.currentTime - this.startTime);
    return Math.min(this.offset + played, this.duration);
  }

  play() {
    if (this.isPlaying) return;
    if (this.offset >= this.duration) this.offset = 0;
    // Browsers may suspend a context that was not created by a click.
    this.context.resume?.();
    this.startTime = this.context.currentTime + START_DELAY_SECONDS;
    this.sources = [...this.tracks.values()].map(({ buffer, gain }) => {
      const source = this.context.createBufferSource();
      source.buffer = buffer;
      source.connect(gain);
      source.start(this.startTime, this.offset);
      return source;
    });
    this.isPlaying = true;

    const [firstSource] = this.sources;
    firstSource.addEventListener("ended", () => {
      // Pausing and seeking also end the sources, but replace the list first.
      if (this.sources[0] !== firstSource) return;
      this.pause();
      this.offset = 0;
      this.onEnded();
    });
  }

  pause() {
    if (!this.isPlaying) return;
    this.offset = this.position;
    this.isPlaying = false;
    const endedSources = this.sources;
    this.sources = [];
    for (const source of endedSources) source.stop();
  }

  seek(seconds) {
    const wasPlaying = this.isPlaying;
    this.pause();
    this.offset = Math.min(Math.max(seconds, 0), this.duration);
    if (wasPlaying) this.play();
  }

  /** Change the volume, isMuted or isSolo of a track. */
  setTrack(name, changes) {
    Object.assign(this.tracks.get(name), changes);
    const hasSolo = [...this.tracks.values()].some((track) => track.isSolo);
    for (const { gain, volume, isMuted, isSolo } of this.tracks.values()) {
      const isAudible = hasSolo ? isSolo : !isMuted;
      gain.gain.setTargetAtTime(
        isAudible ? volume : 0, this.context.currentTime, VOLUME_FADE_SECONDS,
      );
    }
  }

  async close() {
    this.pause();
    this.tracks.clear();
    await this.context.close();
  }
}
