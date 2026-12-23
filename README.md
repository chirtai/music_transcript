# music_transcript

> Status: working. Next: use the best available model for each track instead of one model for all.

## 1. Project overview

A local web application that splits a song into separate tracks: vocals, piano, guitar,
bass, drums, and `other` (everything else). It is for personal use on one computer.

## 2. Problem statement

A finished song mixes all instruments into one file. Listening to, practising with or
remixing a single part requires separating that part from the mix.

## 3. Main features

- Upload an audio file (mp3, wav, flac, m4a, ogg).
- Separate it into six tracks.
- Mark tracks that are almost silent as probably absent from the song.
- Listen to each track, and download chosen tracks as WAV, MP3 or a ZIP archive.

Out of scope: YouTube links, sheet music or MIDI output, user accounts, public hosting.

## 4. System architecture

Modules in `src/stem_splitter/`:

| Module | Responsibility |
|---|---|
| `config` | Paths, model name and limits |
| `audio_io` | Validate and convert audio with FFmpeg |
| `separator` | Run the separation model |
| `analysis` | Measure the loudness of each track |
| `jobs` | Queue jobs and track their status |
| `api` | FastAPI endpoints and the web page |

Data flow: upload, validate, convert to 44.1 kHz stereo WAV, separate, analyse, download.

## 5. Folder structure

```
src/stem_splitter/   application code
tests/               automated tests
models/              model weights (not committed)
data/                uploaded and generated audio (not committed)
```

## 6. Installation, run and test

Requirements: Linux, [uv](https://docs.astral.sh/uv/) and FFmpeg. Windows has not been tested.

```bash
uv sync
```

Run the tests:

```bash
uv run pytest            # fast tests
uv run pytest -m slow    # runs the real model; downloads about 700 MB the first time
```

Start the server (the first song also downloads the model, about 700 MB):

```bash
uv run uvicorn stem_splitter.api:app --host 127.0.0.1 --port 8765
```

Then open <http://127.0.0.1:8765>. The API documentation is at <http://127.0.0.1:8765/docs>. Keep the host at `127.0.0.1`:
the application has no login.

## 7. Example input and output

Input: `song.mp3`, a 12-second excerpt. The archive with all tracks as MP3 contained:

```
song - vocals.mp3
song - piano.mp3
song - guitar.mp3
song - bass.mp3
song - drums.mp3
song - other.mp3
```

`piano` and `other` were marked as almost silent.

## 8. Results

Measured on an Intel Core i7-12700H (CPU only, 31 GB RAM) with a 24-second excerpt of
"Let's Go Fishin'" by Karissa Hobbs, a sample track distributed by librosa.

| Model | Processing time | Relative to audio length | Peak memory |
|---|---|---|---|
| BS-Roformer-SW | 87.5 s | 3.65x | 2.26 GB |
| htdemucs_6s | 15.0 s | 0.62x | 1.51 GB |

Each run was done once. The full 133-second song took 604.8 s with BS-Roformer-SW (4.55x, peak
memory 2.84 GB) while other programs were also using the CPU.

Separation quality has not been evaluated yet.

## 9. Limitations

- The model always outputs the same six tracks. Other instruments, such as violin or
  synthesizer, stay together in `other`.
- Separation is imperfect: sounds can leak between tracks.
- Processing is slow without a supported GPU.
- The license of the model weights is unclear, so they are not included here. Check it
  before any use beyond personal use.

## 10. Future improvements

- GPU acceleration.
- The best available model for each track.
