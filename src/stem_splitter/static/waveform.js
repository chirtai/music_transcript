"use strict";

const BAR_WIDTH = 2;
const BAR_GAP = 2;
const MINIMUM_BAR_HEIGHT = 1;
// The glitch look: shifted red and cyan copies behind the bars, and strips of
// the finished drawing that are moved sideways. Heights are parts of the canvas.
const GHOSTS = [{ color: "#fc5048", shift: -1 }, { color: "#3ea1a8", shift: 1 }];
const GHOST_OPACITY = 0.3;
const SHIFTED_STRIPS = [
  { top: 0.22, height: 0.07, shift: 4 },
  { top: 0.61, height: 0.05, shift: -5 },
];

/**
 * Draw peaks from 0 to 1 as bars that are mirrored at the middle of the canvas.
 *
 * `totalPeaks` is the number of peaks of the whole song. It sets the width of
 * the drawing, so the part that is not known yet stays empty. `scale` enlarges
 * quiet songs.
 */
function drawWaveform(canvas, peaks, totalPeaks, color, scale) {
  const ratio = window.devicePixelRatio || 1;
  const { clientWidth: width, clientHeight: height } = canvas;
  // Setting the size also clears the canvas.
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  if (width === 0 || totalPeaks === 0) return;

  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  const barCount = Math.floor(width / (BAR_WIDTH + BAR_GAP));
  const bars = [];
  for (let bar = 0; bar < barCount; bar += 1) {
    const first = Math.floor((bar * totalPeaks) / barCount);
    const last = Math.max(first + 1, Math.floor(((bar + 1) * totalPeaks) / barCount));
    if (last > peaks.length) break;
    const peak = Math.max(...peaks.slice(first, last));
    const barHeight = Math.max(MINIMUM_BAR_HEIGHT, Math.min(1, peak * scale) * height);
    bars.push([bar * (BAR_WIDTH + BAR_GAP), (height - barHeight) / 2, BAR_WIDTH, barHeight]);
  }

  const drawBars = (fillStyle, shift) => {
    context.fillStyle = fillStyle;
    for (const [x, ...rest] of bars) context.fillRect(x + shift, ...rest);
  };
  context.globalAlpha = GHOST_OPACITY;
  for (const ghost of GHOSTS) drawBars(ghost.color, ghost.shift);
  context.globalAlpha = 1;
  drawBars(color, 0);
  for (const { top, height: stripHeight, shift } of SHIFTED_STRIPS) {
    const y = Math.round(top * canvas.height);
    const strip = context.getImageData(0, y, canvas.width, Math.ceil(stripHeight * canvas.height));
    context.putImageData(strip, Math.round(shift * ratio), y);
  }
}
