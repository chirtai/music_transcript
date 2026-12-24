# AI usage declaration

Updated after each module. Last update: new page, and listening during the separation.

## 1. Tools used

- Claude Code with the Claude Opus 5.6 model.

## 2. Main purpose

Research, system design, code, tests and documentation, directed by the project author.

## 3. Important AI-generated components

- The system design and module breakdown.
- `pyproject.toml`, `.gitignore`, `README.md` and this file.
- `config.py`, `audio_io.py`, `inference.py`, `models.py`, `separator.py`, `analysis.py`,
  `preview.py`, `jobs.py`, `api.py`, the web page (`static/`) and their tests.
- The scripts used to benchmark and compare the models (not included in the repository).

## 4. Prompt purposes

| Prompt | Purpose |
|---|---|
| 1 | Describe the system; request a plan, tech stack and functions |
| 2 | Create the repository and documentation; implement, commit and push module by module |
| 3 | Confirm the model choice and continue |
| 4 | Ask for the best model for each track; ask to try DeFormer |
| 5 | Choose the cascade of two models after listening to 30-second excerpts |
| 6 | Approve the plan for quality levels and synchronized playback; implement, commit and push module by module |
| 7 | Approve using the CPU next to the GPU, as an option on the page; measure a full song |
| 8 | Redesign the page in the style of three screenshots chosen by the author; choose waveforms, one song at a time, the font and keyboard shortcuts |
| 9 | Add listening to the part that is already separated; decide not to split the song into sections |
| 10 | Change the page to a cyberpunk style with glitch effects, a given font and given colors; open the tracks directly after "Split song", with the progress above them |

## 5. Validation method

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
- `inference`: tests with a fake model that joining the windows returns the original signal, and
  that every pass undoes its change of the input.
- `models`: tests for wrong checksums and for a full GPU, and a comparison of GPU and CPU with
  both real models. That test first failed (51 and 57 dB, limit 60 dB). The AI found that the
  test song has nearly empty frequency bands, where even two CPU runs differ that much after a
  change of 1e-7. It added quiet noise to the test input and kept the limit.
- Medium quality: compared with the excerpt that the author had listened to. Five tracks differ
  by at least 119 dB below the signal. `other` differs by design.
- Player: rendered in the browser and compared sample by sample with the sum of the tracks. After
  the change to blocks, random samples in blocks of uneven length were joined with an error of
  3e-8, also when starting inside a block.
- Listening during the separation: tests that the parts join to exactly the final result, that a
  part never changes after it was reported, that nothing after an unfinished window is reported
  and that the page cannot read past the finished part.
- New page: driven in a headless browser with a simulated separation through all screens,
  dropping a file, invalid and failing songs, cancelling, reload, catching up with the separation,
  all keyboard shortcuts and downloads. Checked at desktop and phone sizes and with a song of
  15 minutes.
- Whole flow in a headless browser with the real models: cancelled a Medium song, which freed
  all GPU memory and left no process or files, then separated a full 133-second song at Low,
  played it in sync and downloaded MP3, WAV and ZIP files. A full song at Medium was run
  outside the browser.
- CPU next to the GPU: tests with fake models that every window is processed once, that a slow
  model does not delay the end and that an error stops all threads. Expected values were written
  down before a full song was measured. The gain was 24%, less than the expected 30%. The results
  of both runs differed more than expected (54 dB instead of 60 dB in the bass). The AI traced this to
  rounding: two runs on the CPU differ as much after a change of 1e-7.
- Separation quality: the author listened to 30-second excerpts of three songs. It was not
  measured against reference recordings.
