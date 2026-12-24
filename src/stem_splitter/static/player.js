"use strict";

// Leaves enough time to schedule every track before the first one starts.
const START_DELAY_SECONDS = 0.05;
// Changing the volume at once would cause a click.
const VOLUME_FADE_SECONDS = 0.01;

/**
 * Plays several tracks from one clock, so they cannot drift apart.
 *
 * The tracks are added in blocks, also while they play. Positions inside this
 * class are whole samples, so that the blocks join without a gap.
 */
class StemPlayer {
  constructor(context, trackNames, totalSamples) {
    this.context = context;
    this.totalSamples = totalSamples;
    this.blocks = []; // Each one has a start, an end and a buffer for each track.
    this.isPlaying = false;
    this.onStop = () => {};
    this.offset = 0; // Sample at which playback starts or was paused.
    this.startTime = 0; // Context time that belongs to the offset.
    this.sources = new Set();
    this.lastSource = null; // Its end is the end of everything scheduled.
    this.tracks = new Map();
    for (const name of trackNames) {
      const gain = context.createGain();
      gain.connect(context.destination);
      this.tracks.set(name, { gain, volume: 1, isMuted: false, isSolo: false });
    }
  }

  /** End of the blocks that were added so far. */
  get loadedSamples() {
    return this.blocks.at(-1)?.end ?? 0;
  }

  /** Position in seconds. */
  get position() {
    return this.positionInSamples / this.context.sampleRate;
  }

  get positionInSamples() {
    if (!this.isPlaying) return this.offset;
    const played = Math.max(0, this.context.currentTime - this.startTime);
    const position = this.offset + Math.round(played * this.context.sampleRate);
    return Math.min(position, this.loadedSamples);
  }

  /** Append a block. `buffers` maps the name of each track to an AudioBuffer. */
  addBlock(buffers) {
    const start = this.loadedSamples;
    const [{ length }] = buffers.values();
    const block = { start, end: start + length, buffers };
    this.blocks.push(block);
    // A block that comes too late is played after the pause at the old end.
    if (this.isPlaying && this.timeOf(start) > this.context.currentTime) this.schedule(block);
  }

  timeOf(sample) {
    return this.startTime + (sample - this.offset) / this.context.sampleRate;
  }

  schedule(block) {
    const skipped = Math.max(0, this.offset - block.start);
    let source;
    for (const [name, buffer] of block.buffers) {
      source = this.context.createBufferSource();
      source.buffer = buffer;
      source.connect(this.tracks.get(name).gain);
      source.start(this.timeOf(block.start + skipped), skipped / this.context.sampleRate);
      this.sources.add(source);
      source.addEventListener("ended", ({ target }) => {
        this.sources.delete(target);
        if (target === this.lastSource) this.stopAtEnd();
      });
    }
    this.lastSource = source;
  }

  /** Start playing. Returns false if nothing is loaded after the position. */
  play() {
    if (this.isPlaying) return true;
    if (this.offset >= this.totalSamples) this.offset = 0;
    if (this.offset >= this.loadedSamples) return false;
    // Browsers may suspend a context that was not created by a click.
    this.context.resume?.();
    const { currentTime, sampleRate } = this.context;
    // Starting between two samples would make the browser resample the audio.
    this.startTime = Math.ceil((currentTime + START_DELAY_SECONDS) * sampleRate) / sampleRate;
    for (const block of this.blocks) {
      if (block.end > this.offset) this.schedule(block);
    }
    this.isPlaying = true;
    return true;
  }

  stopAtEnd() {
    this.pause();
    this.offset = this.loadedSamples >= this.totalSamples ? 0 : this.loadedSamples;
    this.onStop();
  }

  pause() {
    if (!this.isPlaying) return;
    this.offset = this.positionInSamples;
    this.isPlaying = false;
    this.lastSource = null;
    for (const source of this.sources) source.stop();
    this.sources.clear();
  }

  /** Move to a position in seconds, but not past the loaded part. */
  seek(seconds) {
    const wasPlaying = this.isPlaying;
    this.pause();
    const sample = Math.round(seconds * this.context.sampleRate);
    this.offset = Math.min(Math.max(sample, 0), this.loadedSamples);
    if (wasPlaying && !this.play()) this.onStop();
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
    this.blocks = [];
    await this.context.close();
  }
}
