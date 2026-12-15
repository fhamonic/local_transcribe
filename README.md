# local-transcribe

Local transcription with word times and speakers, for people who are not experts: a video in, subtitles and a text
with the speakers' names out, on the user's own GPU or CPU, with no account. Chapters and cuts come later.
[PLAN.md](PLAN.md) holds the plan, the evidence behind its choices and each milestone's status.

**Status.** A command-line core, run on Linux and Windows (milestones M1 and M2, [PLAN.md](PLAN.md) section 9):
transcription with Whisper through `whisper-server` on a Vulkan GPU or the CPU, the speakers with NeMo's Nemotron
through `nemo-speech`, and a voice library that names them in the next video. There is no packaged build and no
desktop app yet: the core runs from source.

## Installing from source

Python 3.10 or newer (the Windows checks use 3.12). From the repository's root, on Linux:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e "core[test]"
# The voices extra, for the voiceprints that name speakers: of the packages onnxruntime declares, voiceprints need
# only numpy, installed first, so onnxruntime goes in without them
.venv/bin/python -m pip install "numpy>=2,<3" "kaldi-native-fbank>=1.23"
.venv/bin/python -m pip install --no-deps "onnxruntime>=1.23,<1.24"
```

On Windows the same lines run with `py -3.12 -m venv .venv` and `.venv\Scripts\python.exe`. Without the voices extra
a run still ends normally, but makes no voiceprint: no speaker is named by voice, and once the voice library holds
someone to compare with, the run says why in one warning.

The engines are not installed by the core yet:

- **whisper-server** (needed): the build of [whisper-vulkan.yml](.github/workflows/whisper-vulkan.yml), which runs by
  hand in this repository's Actions. Put its files in the data folder's `engines/whisper/`, or give the binary with
  `--whisper-server` or `LT_WHISPER_SERVER`. On Windows it needs Microsoft's Visual C++ runtime, as the voices extra
  does: install <https://aka.ms/vc14/vc_redist.x64.exe>.
- **nemo-speech** (for the speakers; without it a run has none): NeMo-Speech.cpp 0.3.1's Vulkan release. Put its
  `bin/` and `lib/` in the data folder's `engines/nemo/` (on Windows, the exe and its DLLs in `bin/`), or give the
  binary with `--nemo-speech` or `LT_NEMO_SPEECH`.
- **ffmpeg** and **ffprobe**: on the PATH, or in the folder `LT_FFMPEG_DIR` names.

The models are downloaded at first use into the models folder, resumed after a cut and checked by their sha256.
[models.json](core/src/local_transcribe/models.json) lists them with their licences.

The data folder is `~/.local/share/local-transcribe` on Linux (under `XDG_DATA_HOME` when it is set) and
`%LOCALAPPDATA%\local-transcribe` on Windows. It holds the engines, the models, the voice library and the settings
file for every video.

## Commands

`local-transcribe COMMAND --help` describes each command's options.

- `local-transcribe transcribe VIDEO`: a video or audio file in, a project folder out. For `talk.mp4` it is
  `talk.mp4.transcript` next to it, or the folder `-o` names; when the video's folder is read-only, it goes to the data
  folder's `projects/`. It holds the subtitles `talk.srt`, the text `talk.txt`, the words and sentences in
  `transcript.json`, what ran in `project.json`, and the audio and the engines' results, which a second run reuses.
  `local-transcribe VIDEO` does the same: it is what dropping a video on the executable gives.
- `local-transcribe devices`: the GPUs `whisper-server` can use, in the order `--device gpu:N` counts them, where the
  speakers are found for each, and whether voiceprints can be made.
- `local-transcribe settings [VIDEO]`: writes a settings file to edit, for every video or for one, unless there is one
  already, and shows the settings in effect and where each comes from.
- `local-transcribe name PROJECT B NAME`: names speaker B (its letter in the subtitles) NAME, names the project's other
  speakers again with the voice library and the user's earlier decisions, and writes its subtitles and text again.
  With no speaker it only names them again. `--register` also stores the voiceprint in the voice library.
- `local-transcribe voices list|add|rename|remove`: the voice library, the people whose voices name the speakers.

[PLAN.md](PLAN.md) section 5.5 describes the project folder, the decisions in `edits.json` and the voice library.

### Names spelt right, and profiles

**Names spelt right.** `local-transcribe transcribe talk.mp4 --prompt "Quibbix, Trellum, Zorblat"` gives Whisper the
names and terms of the video. On a 12-minute French sample, six terms went from 2 right of 10 to 10 of 10. The cost:
every prompt tried made Whisper skip some speech, from 1 to 20% of the words. The run warns when it finds much speech
without words, but misses smaller losses. Whisper can also write the prompt's own words where something else was said,
and nothing warns of that: give names, not sentences, and read the subtitles before you publish them. Leave the prompt
out when every word matters.

**Profiles.** Settings for a kind of video. `local-transcribe settings --profile podcast` writes a commented file and
prints its path: uncomment the lines you want. Then `local-transcribe transcribe talk.mp4 --profile podcast`. The
project keeps the values it took: changing the profile later changes nothing in it until you give `--profile` again.
`local-transcribe profiles` lists the profiles. None comes with the program; here are three to copy, each a file of its
own in the data folder's `profiles/`:

```toml
# podcast.toml: a show, with its names
[transcribe]
prompt = "Quibbix, Trellum, Zorblat"
```

```toml
# narrow.toml: short lines for a narrow picture, without the speakers' names
[transcribe]
speakers = false
[subtitles]
max_line = 33
```

```toml
# english.toml: videos in English on a French channel
[transcribe]
language = "en"
[speakers]
name = "Intervenant {letter}"
```

Prompts and profiles have run on Linux only so far.

## Variables

| Variable | What it sets |
|---|---|
| `LT_DATA_DIR` | the data folder |
| `LT_MODELS_DIR` | the models folder (default: the data folder's `models/`) |
| `LT_VOICES_DIR` | the voice library (default: the data folder's `voices/`) |
| `LT_WHISPER_SERVER` | the `whisper-server` binary, when `--whisper-server` is not given |
| `LT_NEMO_SPEECH` | the `nemo-speech` binary, when `--nemo-speech` is not given |
| `LT_FFMPEG_DIR` | the folder holding `ffmpeg` and `ffprobe` (default: the PATH) |
| `LT_REQUIRE_ENGINE` | tests only: `1`, or a list such as `whisper,nemo,voices`, makes an engine test that would skip fail instead |
| `LT_WRITE_GOLDEN` | tests only: `1` writes the files of `core/tests/golden/` again after a deliberate change, and fails the tests that use them |

## Exit codes

| Code | When |
|---|---|
| 0 | done |
| 1 | an error, printed as `error: ...` (an engine or a file not found, a disk full, a settings file that cannot be used) |
| 2 | a usage error: an unknown option, or options that do not go together |
| 130 | Ctrl+C, printed as `cancelled` |
| 128+n | ended by signal n (SIGTERM, SIGHUP when the terminal closes, SIGBREAK on Windows), after the engine is stopped and partial files are removed |

## Tests

From `core/`, the unit tests use stand-ins for the engines:

```sh
../.venv/bin/python -m pytest -m "not engine"
```

The tests marked `engine` run the real engines: `whisper-server` with `LT_WHISPER_SERVER` and `LT_MODELS_DIR`,
`nemo-speech` with `LT_NEMO_SPEECH` and `LT_MODELS_DIR`, and the voiceprints with the voices extra and `LT_MODELS_DIR`.
Without them they skip, unless `LT_REQUIRE_ENGINE` asks for them. The checks on Windows are in
[tests/windows/WINDOWS_TEST.md](tests/windows/WINDOWS_TEST.md), and
[run_windows_tests.ps1](tests/windows/run_windows_tests.ps1) runs the core's part of them.

[core/tests/tools/](core/tests/tools/) holds two pytest plugins, loaded with `-p` and never collected: `wincount.py`
predicts the Windows counts of that sheet from the Linux collection, and `block_extra.py` runs the tests as they run
without the voices extra. It also holds `make_vocabulary.py`, which writes the package's `whisper_vocabulary.txt.gz`
from a Whisper model's file. Their docstrings give the commands.

## Layout

- [core/](core/): the Python package `local_transcribe` ([src/local_transcribe/](core/src/local_transcribe/)) and its
  tests ([tests/](core/tests/)).
- [docs/](docs/): [architecture.md](docs/architecture.md), the core's modules, the rules their imports follow and
  the rule that keeps the tests' patches working.
- [tests/windows/](tests/windows/): the Windows test sheet and its script.
- [.github/workflows/](.github/workflows/): the core's tests at every push ([core.yml](.github/workflows/core.yml)),
  and the build of `whisper-server` with Vulkan for Windows and Linux
  ([whisper-vulkan.yml](.github/workflows/whisper-vulkan.yml)).
- [docs/spikes/](docs/spikes/): the dated probes and evaluation scripts behind [PLAN.md](PLAN.md) section 3, kept as they ran.
- [PLAN.md](PLAN.md): the requirements (section 2), the evidence (section 3), the architecture (section 5), the
  repository's layout today and its target (section 8), the milestones (section 9) and the decisions (section 10).

## Licence

The code is under the Apache License 2.0: [LICENSE](LICENSE). The engines and the models it runs, and the files in
[core/src/local_transcribe/licences/](core/src/local_transcribe/licences/), keep their own licences.
