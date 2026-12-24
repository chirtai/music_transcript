# music_transcript

> Status: working.

## 1. Project overview

A local web application that splits a song into separate tracks: vocals, piano, guitar,
bass, drums, and `other` (everything else). It is for personal use on one computer.

## 2. Problem statement

A finished song mixes all instruments into one file. Listening to, practising with or
remixing a single part requires separating that part from the mix.

## 3. Main features

- Drop or select an audio file (mp3, wav, flac, m4a, ogg).
- Choose one of three quality levels, with a time estimate for the song.
- Use the CPU next to the GPU to finish sooner (optional, off by default).
- Separate it into six tracks, with the percentage and the remaining time shown.
- Mark tracks that are almost silent as probably absent from the song.
- See the waveform of each track and play the tracks in sync, with mute, solo and volume for each.
- Listen to the finished start of the song while the rest is still being separated.
- Control playback with the keyboard.
- Download chosen tracks as WAV (24-bit), MP3 or a ZIP archive.

Out of scope: YouTube links, sheet music or MIDI output, user accounts, public hosting.

## 4. System architecture

Modules in `src/stem_splitter/`:

| Module | Responsibility |
|---|---|
| `config` | Paths, limits, quality levels and model files |
| `audio_io` | Validate and convert audio with FFmpeg |
| `inference` | Run a model over a song in overlapping windows |
| `models` | Download, verify and build the models; save GPU memory |
| `separator` | Combine the models into six tracks |
| `preview` | Keep the finished start of each track during the separation |
| `analysis` | Measure the loudness and the waveform peaks of the tracks |
| `jobs` | Queue jobs, run them in a separate process and track their progress |
| `api` | FastAPI endpoints and the web page |

Data flow: upload, validate, convert to 44.1 kHz stereo WAV, separate, analyse, play or download.

Two pretrained models are used:

| Model | Separates | Source |
|---|---|---|
| BS-RoFormer HyperACE v2 | Vocals | [pcunwa/BS-Roformer-HyperACE](https://huggingface.co/pcunwa/BS-Roformer-HyperACE) |
| BS-RoFormer-SW | All six tracks | [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) |

Quality levels:

| Level | Method | Passes |
|---|---|---|
| Low | SW separates everything | 1 |
| Medium (default) | HyperACE separates the vocals, then SW separates the rest | 1 |
| High | Same as Medium. Each model also runs on the inverted song and on the song with swapped channels, and the results are averaged | 3 |

At every level, `other` is the song minus the five other tracks, so the tracks always add up
to the song. If a track would clip, all six are lowered by the same amount.

With "Also use the CPU", the GPU and the CPU each run a copy of the model and take the next free
window of the song. The CPU stops taking windows when the GPU would have to wait for it. Without a
supported GPU the option has no effect.

Listening during the separation: the last model works through the song from start to end. As soon as
all windows over a part are finished, the part is appended to a file for each track, and the page
loads it from there. At Medium and High this starts when HyperACE has finished the whole song.

The page (`static/`) has no dependencies and loads nothing from other hosts:

| File | Responsibility |
|---|---|
| `app.js` | Choose a file and options, upload, follow the progress |
| `listen.js` | Waveforms, mixer, playback controls, keyboard, downloads |
| `player.js` | Play several tracks from one clock, also while parts are added |
| `waveform.js` | Draw the peaks of a track |

The network code of HyperACE is downloaded and executed. Its version is fixed, and the
SHA-256 of every model file is checked before the code runs.

## 5. Folder structure

```
src/stem_splitter/   application code
tests/               automated tests
models/              model weights (not committed)
data/                uploaded and generated audio (not committed)
```

## 6. Installation, run and test

Requirements:

- Linux on x86-64, [uv](https://docs.astral.sh/uv/) and FFmpeg. Windows has not been tested.
- For GPU acceleration, an Intel GPU and its driver. On Arch Linux these are the packages
  `intel-compute-runtime` and `level-zero-loader`. Without a supported GPU the CPU is used,
  which is about 3 times slower.
- About 1 GB of disk space for the models and several GB for the Intel build of PyTorch.

```bash
uv sync
```

Run the tests:

```bash
uv run pytest            # fast tests
uv run pytest -m slow    # runs the real models; downloads about 1 GB the first time
```

Start the server (the first song also downloads the models, about 1 GB):

```bash
uv run uvicorn stem_splitter.api:app --host 127.0.0.1 --port 8765
```

Then open <http://127.0.0.1:8765>. The API documentation is at <http://127.0.0.1:8765/docs>. Keep the host at `127.0.0.1`:
the application has no login.

The page uses the font Venusian by Rautan. Its free version is only for personal use, so it is not
included. Download it from [FontSpace](https://www.fontspace.com/venusian-font-f174158) and copy
`misc/Venusian.woff` to `src/stem_splitter/static/fonts/venusian.woff`. Without it, the page uses
Plus Jakarta Sans.

"Split song" opens the six tracks at once, with the progress above them. Each track fills up as it is
separated. The page shows one song at a time. "Split another" deletes the current song after a confirmation, so
download its tracks first.

| Key | Action |
|---|---|
| Space | Play or pause |
| Left, Right | Move 5 seconds |
| 1 to 6 | Solo a track, from top to bottom |

## 7. Example input and output

Input: `song.mp3`. The archive with all tracks as MP3 contains:

```
song - vocals.mp3
song - piano.mp3
song - guitar.mp3
song - bass.mp3
song - drums.mp3
song - other.mp3
```

## 8. Results

Measured on a laptop with an Intel Core i7-12700H, 31 GB RAM and an Intel Arc A370M GPU with
4 GB of memory. The song is 203 seconds long. Each run was done once, while other programs
were also in use.

| Quality | Processing time | Relative to song length |
|---|---|---|
| Low | 516 s | 2.55x |
| Medium | 1225 s | 6.04x |
| High | about 3,700 s (estimated) | about 18x (estimated) |

High was measured on 5 seconds of the song. The time per window was the same as for Medium, and
High needs three times as many windows.

The Medium run used up to 3.36 GiB of GPU memory and 5.9 GiB of RAM.

Using the CPU next to the GPU, measured with a song of 133 seconds at Medium:

| Devices | Processing time | RAM |
|---|---|---|
| GPU | 834 s | 5.5 GiB |
| GPU and CPU | 673 s (24% faster) | 7.1 GiB |

- GPU and CPU give the same result except for rounding. On five seconds of music with quiet noise
  added, the difference is 117 dB (SW) and 123 dB (HyperACE) below the signal. Between the two
  runs above it is 54 to 63 dB below the vocals, guitar, bass and drums. Two CPU runs differ
  about as much when the input changes by 1e-7.
- High changes little compared with Medium: on a 30-second excerpt, the change in the vocals,
  piano, guitar, bass and drums was 29 to 38 dB below each track.
- Playing six tracks of 15 minutes used 2.3 GiB of browser memory. They started 3 seconds after
  pressing Play.

The project author judged the quality of Medium as good by listening to 30-second excerpts. It
was not measured against reference recordings.

## 9. Limitations

- The result always has the same six tracks. Other instruments, such as violin or
  synthesizer, stay together in `other`.
- `other` also contains everything the models miss, so it can hold faint traces of the other
  tracks.
- Separation is imperfect: sounds can leak between tracks.
- Processing takes several times the length of the song, and about 3 times longer without a
  supported GPU.
- The separation is slower than playback, so listening to an unfinished song catches up with it and
  has to pause.
- The part that is played before a song is finished can be slightly louder than the final tracks,
  because the gain that prevents clipping is only known at the end.
- Restarting the server loses the current song.
- The HyperACE repository has no license, and the license of the SW weights is unclear.
  Neither model is included here. Check this before any use beyond personal use.
- The font Plus Jakarta Sans is included under the SIL Open Font License 1.1
  (`static/fonts/OFL.txt`).

## 10. Future improvements

- Keep the current song when the server restarts.
- Show the notes of each track. This needs another model that converts audio to MIDI.
