# AI usage declaration

Updated after each module. Last update: web page.

## 1. Tools used

- Claude Code with the Claude Opus 5.6 model.

## 2. Main purpose

Research, system design, code, tests and documentation, directed by the project author.

## 3. Student contributions

- Proposed the idea and wrote the requirements, including the five target tracks and the
  download formats.
- Chose a web interface built with FastAPI and HTML/JS.
- Chose separation quality over speed.
- Decided to leave out YouTube input.
- Reviewed the plan and told the AI to implement it.
- Chose BS-Roformer-SW as the model after seeing the benchmark.
- Decided that deleting a song must stop its processing at once, and that the interface is in
  English.
- Decided to use the best available model for each track, regardless of processing time.
- Chose the repository name and visibility, and approved the added `audioread` dependency.

## 4. Important AI-generated components

- The system design and module breakdown.
- `pyproject.toml`, `.gitignore`, `README.md` and this file.
- `config.py`, `audio_io.py`, `separator.py`, `analysis.py`, `jobs.py`,
  `api.py`, the web page (`static/`) and their tests.
- The scripts used to benchmark the two models (not included in the repository).

## 5. Prompt purposes

| Prompt | Purpose |
|---|---|
| 1 | Describe the system; request a plan, tech stack and functions |
| 2 | Create the repository and documentation; implement, commit and push module by module |
| 3 | Confirm the model choice and continue |
| 4 | Ask for the best model for each track; ask to try DeFormer |
| 5 | Approve the plan for this change |

## 6. Student modifications

None so far.

## 7. Validation method

- M0: ran both candidate models on a real 24-second excerpt. Checked that six tracks were
  produced with the same length as the input, and measured time and memory.
- M0: compared the SHA-256 of the BS-Roformer-SW weights with the digest published on GitHub.
- `audio_io`: automated tests with real FFmpeg on five formats, invalid files, a playlist
  disguised as MP3, a video without sound, unusual file names and the length limit.
- `separator`: tests with a fake model, and a test with the real model that checks that the
  stems add up to the input. That test first failed on a synthetic tone (20% off, limit 10%).
  The AI found that the wrapper was correct on real music (1.3% off), then changed the test
  input to real music and kept the limit.
- `analysis`: tests against the calculated level of a sine wave, silence and a short sound in
  a long silence. Also run on the M0 stems.
- `jobs`: tests with fake separation processes for success, crashes, deleting running, queued
  and finished jobs, shutdown and cleanup.
- `api`: tests for uploads, downloads, limits, invalid input and deletion. Also run by hand with
  `curl` and the real model on a 12-second MP3: all tracks had the right format and length, and
  deleting a running song left no process or files behind.
- Web page: driven in a headless browser through upload, errors, reload, playback, seeking,
  downloads and deletion, and checked at desktop and phone sizes.
- Separation quality has not been validated by listening yet.
