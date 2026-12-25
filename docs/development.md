# Working on local-transcribe

For people who change the code. The [README](../README.md) is for people who use it, [cli.md](cli.md) describes the
commands, and [architecture.md](architecture.md) the code. [PLAN.md](../PLAN.md) holds the plan, the evidence behind its
choices and each milestone's status.

The command-line core runs on Linux and Windows (milestones M1 and M2, [PLAN.md](../PLAN.md) section 9): transcription
with Whisper through `whisper-server` on a Vulkan GPU or the CPU, the speakers with NeMo's Nemotron through
`nemo-speech`, and a voice library that names them in the next video. A window, in [gui/](../gui/README.md), is at a
first version: it has run on one Linux computer, from source, and on one Windows 11 computer, from a package; the
packages hold it from version 0.3.0 on. Chapters and cuts come later.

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

On Windows the same lines run with `py -3.12 -m venv .venv` and `.venv\Scripts\python.exe`. The README's
`pip install -e "./core[voices]"` installs the voices extra too, with every package onnxruntime declares.

onnxruntime 1.23 exists for Python 3.10 to 3.13 only. Without the voices extra a run still ends normally, but makes no
voiceprint: no speaker is named by voice, and once the voice library holds someone to compare with, the run says why in
one warning.

### The engines

A package holds its engines. The core installed from source does not install them:

- **whisper-server** (needed). Put its files in the data folder's `engines/whisper/`, or give the binary with
  `--whisper-server` or `LT_WHISPER_SERVER`.
  - On Linux, take the archive of this repository's release `engines-140136e`, as the README does.
  - On Windows, only the whole package is published. [whisper-vulkan.yml](../.github/workflows/whisper-vulkan.yml) makes
    one, and Linux's too: put this code in a private repository of yours, and run it by hand in its Actions. In a public
    one, a fork included, it does not keep the Windows build. That build needs Microsoft's Visual C++ runtime, as the
    voices extra does: install <https://aka.ms/vc14/vc_redist.x64.exe>.
- **nemo-speech** (for the speakers; without it a run has none): NeMo-Speech.cpp 0.3.1's Vulkan release, whose address
  and sha256 for each system are in [bundle.lock.toml](../packaging/bundle.lock.toml). Put its `bin/` and `lib/` in the
  data folder's `engines/nemo/` (on Windows, the exe and its DLLs in `bin/`), or give the binary with `--nemo-speech` or
  `LT_NEMO_SPEECH`.
- **ffmpeg** and **ffprobe**: on the PATH, or in the folder `LT_FFMPEG_DIR` names.

[cli.md](cli.md#the-data-folder) says where the data folder is, and lists [the variables](cli.md#variables). The models
are downloaded at first use.

### The window

The window is a package of its own, `local_transcribe_gui`, made with Qt for Python. Into the same environment:

```sh
.venv/bin/python -m pip install -e "gui[test]"
.venv/bin/local-transcribe-gui
```

It installs PySide6 6.12, about 400 MB. [gui/README.md](../gui/README.md) says how to start the window, with its
engines, what it does, how it is made, where its wording in each language and its own settings are, and what was
tried: one Linux computer and, from a package, one Windows computer.

## Tests

From `core/`, the unit tests use stand-ins for the engines:

```sh
../.venv/bin/python -m pytest -m "not engine"
```

The tests marked `engine` run the real engines: `whisper-server` with `LT_WHISPER_SERVER` and `LT_MODELS_DIR`,
`nemo-speech` with `LT_NEMO_SPEECH` and `LT_MODELS_DIR`, and the voiceprints with the voices extra and `LT_MODELS_DIR`.
Without them they skip, unless `LT_REQUIRE_ENGINE` asks for them. The checks on Windows are in
[tests/windows/WINDOWS_TEST.md](../tests/windows/WINDOWS_TEST.md), and
[run_windows_tests.ps1](../tests/windows/run_windows_tests.ps1) runs the core's part of them.

The window has its own tests, which need no screen and no engine. From `gui/`:

```sh
../.venv/bin/python -m pytest
```

Two variables are for the tests only:

| Variable | What it does |
|---|---|
| `LT_REQUIRE_ENGINE` | `1`, or a list such as `whisper,nemo,voices`, makes an engine test that would skip fail instead |
| `LT_WRITE_GOLDEN` | `1` writes the files of `core/tests/golden/` again after a deliberate change, and fails the tests that use them |

### Tools

[core/tests/tools/](../core/tests/tools/) holds two pytest plugins, loaded with `-p` and never collected: `wincount.py`
predicts the Windows counts of the Windows sheet from the Linux collection, and `block_extra.py` runs the tests as they
run without the voices extra. It also holds `make_vocabulary.py`, which writes the package's
`whisper_vocabulary.txt.gz` from a Whisper model's file. Their docstrings give the commands.

## Building the packages

[packaging/README.md](../packaging/README.md) says how to build the Linux and the Windows package, try them and hand
them out, and what their licences ask.

## Layout

- [core/](../core/): the Python package `local_transcribe` ([src/local_transcribe/](../core/src/local_transcribe/)) and
  its tests ([tests/](../core/tests/)).
- [gui/](../gui/): the window, the Python package `local_transcribe_gui`, and its tests.
- [docs/](../docs/): [cli.md](cli.md), the command reference; this page; [architecture.md](architecture.md), the core's
  modules, the rules their imports follow and the rule that keeps the tests' patches working;
  [maintenance.md](maintenance.md), the recurring jobs, and what changes with each.
- [docs/spikes/](spikes/): the dated probes and evaluation scripts behind [PLAN.md](../PLAN.md) section 3, kept as they
  ran.
- [packaging/](../packaging/): what builds the ready-made packages, and the texts that go with them.
- [tests/windows/](../tests/windows/): the Windows test sheet and its script.
- [.github/workflows/](../.github/workflows/): the core's tests at every push
  ([core.yml](../.github/workflows/core.yml)), the build of `whisper-server` with Vulkan for Windows and Linux
  ([whisper-vulkan.yml](../.github/workflows/whisper-vulkan.yml)), and the trial of a release's packages before it is
  published ([package-cli.yml](../.github/workflows/package-cli.yml)).
- [AGENTS.md](../AGENTS.md): the rules an AI agent follows here, which [CLAUDE.md](../CLAUDE.md) loads for Claude
  Code.
- [PLAN.md](../PLAN.md): the requirements (section 2), the evidence (section 3), the architecture (section 5), the
  repository's layout today and its target (section 8), the milestones (section 9) and the decisions (section 10).

## Licence

The code is under the Apache License 2.0: [LICENSE](../LICENSE). The engines and the models it runs, and the files in
[core/src/local_transcribe/licences/](../core/src/local_transcribe/licences/), keep their own licences.
