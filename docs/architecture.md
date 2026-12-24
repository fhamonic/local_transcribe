# The core's architecture

The core is the Python package `local_transcribe`, in [core/src/local_transcribe/](../core/src/local_transcribe/).
What a command does is in the package `pipeline/`, whose `__init__.py` is the facade that front ends call; the other
modules are flat. This page maps the modules, the rules their imports follow and the rule that keeps the tests'
patches working when code moves. [PLAN.md](../PLAN.md) section 8 gives the layout's target.

## The facade

`local_transcribe.pipeline` defines nothing. It imports the ten names its `__all__` lists from the modules that
define them, and front ends call them there, as `pipeline.transcribe_video(...)`. Two front ends import it: the
command line, cli.py, and [the window](#the-window), a package of its own.

| Name | Defined in | What it is |
|---|---|---|
| `transcribe_video` | transcribe_cmd.py | `transcribe`: a video in, a project folder out |
| `name_project` | name_cmd.py | `name`: a project's speakers named again, after a `Change` |
| `Change` | name_cmd.py | what `name PROJECT B ...` changes |
| `add_from_project` | voices_cmd.py | `voices add NAME --project DIR --speaker B` |
| `add_from_file` | voices_cmd.py | `voices add NAME --file VIDEO --range A-B ...` |
| `remove_person` | voices_cmd.py | `voices remove NAME` |
| `rename_person` | voices_cmd.py | `voices rename OLD NEW` |
| `whisper_models` | models.py | the manifest's Whisper models, which `--model` takes besides `auto` |
| `video_settings` | transcribe_cmd.py | a video's project folder and its settings, which `settings VIDEO` shows |
| `open_project` | open_cmd.py | a finished project as a front end shows it: its speakers, their turns, its sentences |

A new command is defined in its own module and added to the facade's imports and `__all__`. A private name never goes
there.

## The modules

### pipeline/

The commands:
- **transcribe_cmd.py**: `transcribe_video`, which runs the steps in order and writes the project, and
  `video_settings`, the project folder and the settings it takes.
- **name_cmd.py**: `Change` and `name_project`, with `_changed`, `_register_all`, and `to_add` and `report_added`,
  which voices_cmd also calls.
- **voices_cmd.py**: `add_from_project`, `add_from_file`, `remove_person` and `rename_person`.
- **open_cmd.py**: `open_project`, which reads a finished project folder into an `Opened`, with its `Speaker`s and
  `Sentence`s and the forms the spelling list wrote, and writes nothing. It gives no voiceprint.

What the commands share:
- **project_view.py**: `Project` and `opened`: a finished project folder as `name` and `voices add` read it.
- **transcription_step.py**: the audio step (`audio_step`) and the transcription step (`Transcription`, the ladder of
  whisper-server's devices), with the models `GPU_MODEL`, `CPU_MODEL` and `VAD_MODEL`, and what a run warns of after a
  transcription with a prompt (`prompt_warnings`).
- **speakers_step.py**: `find_speakers`, the speakers step around diarize.py.
- **voiceprints_step.py**: `Voiceprints` and `for_naming`: the voiceprints naming needs, made in memory or taken
  from the voice library.
- **model_fetch.py**: `fetcher`: the models a command needs, each fetched once.
- **render.py**: who says what (`_said`), transcript.json, project.json's speakers and questions, naming's outcomes,
  and `render`, which writes a project's transcript, subtitles, text and project.json, the words first written as
  the spelling list says (`spelling.apply`); with the edits carried to a new diarization (`carried_edits`).
- **protected_exports.py**: `write_exports` and `_export`: the subtitles and the text written without overwriting a hand's
  edits.
- **layout.py**: `project_folder`, `outputs`, whose project a folder holds, `writable`, `check_lengths` (Windows' limit
  on a path's length), and how a recorded source path and the names taken from it are read.
- **wording.py**: what a run says in words: `told`, `unlabelled_warning`, the counts and scores of the messages, and
  for the commands it prints, `shell_word` and `this_program`, which in a bundle gives the launcher's path.
- **logfiles.py**: the engines' attempt folders under `logs/`: `clear_logs`, `remove_log` and `result_logs`.

### The flat modules

- **The command line:** cli.py, and `__main__.py` for `python -m local_transcribe`; startup.py, what a front end
  sets up around a run: error dialogs off, the signals that end it, its own console, stdout's escapes; device_info.py,
  what `devices` says, as data: the GPUs, where speakers are found for each, whether voiceprints can be made. Only
  front ends import startup.py and device_info.py.
- **What a project holds:** transcript.py (words and sentences), speakers.py (words to speakers), naming.py (speakers
  to people), edits.py (the user's decisions, edits.json), spelling.py (the spelling list: which entries can be used,
  and the words written as it says), settings.py (the settings and their files, the spelling list among them),
  profiles.py (the profiles, settings for a kind of video, the settings in effect for a project folder, with the
  profile it keeps, and `set_spelling`, which writes an entry of the list into a settings file). Only the commands and
  front ends import profiles.py, and nothing else reads a project folder's settings.
- **The exports:** srt.py (the subtitles) and text.py (the text); cue_units.py, the runs of words a line or cue
  break may not split, which speakers.py takes too.
- **What is stored:** fileio.py (the writes that leave a file whole, of a project's JSON files and exports and of
  the voice library, and the JSON reads), library.py (the voice library), models.py (the model files), paths.py
  (the bundle the core runs from, where the engines are, and where the app keeps its files), steps.py (the step records
  and their keys).
- **The engines and the system:** supervisor.py, whisper.py and vulkan.py (whisper-server and its GPUs),
  whisper_prompt.py (the prompt given to Whisper: its form, its length in tokens, what is refused), nemo.py and
  diarize.py (nemo-speech and the speakers' turns), voiceprint.py (the voiceprints, with the voices extra), media.py
  (ffmpeg), proc.py (child processes), vcruntime.py (Microsoft's runtime DLLs, which the engines and the voiceprints need
  on Windows), http.py (requests to the engines on 127.0.0.1).

## The layer rules

Imports go one way, down this list, and form no cycle:

1. **Front ends** import the facade, `local_transcribe.pipeline`, and nothing else of the package's `pipeline/`.
   They are cli.py and the window's package.
2. **The facade** imports the commands' modules, and models.py for `whisper_models`.
3. **The commands** import what they share, below. voices_cmd.py imports name_cmd.py, for `to_add` and `report_added`:
   that is the only import between commands. Nothing below the commands imports them.
4. **project_view.py** imports render.py, voiceprints_step.py and layout.py.
5. **render.py** imports protected_exports.py, layout.py and wording.py; protected_exports.py imports layout.py.
6. **The steps:** transcription_step.py and speakers_step.py import logfiles.py; voiceprints_step.py and
   model_fetch.py import no module of `pipeline/`.
7. **layout.py, wording.py and logfiles.py** import flat modules only.
8. **The flat modules** never import `pipeline` or its modules, cli.py's import of the facade apart.

[test_layers.py](../core/tests/test_layers.py) fails on any import cycle; the list of the cycles it allows is empty
and may only shrink.

## The window

The window is the package `local_transcribe_gui`, in [gui/](../gui/), with its own tests;
[gui/README.md](../gui/README.md) maps its modules. It follows the first layer rule: it imports the facade, and the
flat modules `profiles`, `settings`, `spelling`, `library`, `paths`, `fileio`, `proc` and `startup`.

- **It reads by calling the core:** a project with `pipeline.open_project`, a video's project folder and settings with
  `pipeline.video_settings`, the profiles with `profiles.listing`, the voice library with `library.read` and
  `library.summary`.
- **It writes what is quick by calling the core:** a profile with `profiles.write` and `profiles.remove`, which change
  a profile's file line by line (`settings.set_in`) and keep its other lines; a person of the voice library with
  `pipeline.rename_person` and `pipeline.remove_person`; an entry of the spelling list with `profiles.set_spelling`,
  after which a run of `name` writes the text and the subtitles again. It never writes a text or a subtitles file
  itself: the core would keep such a file as one edited by hand.
- **It runs `transcribe` and `name` as a process of its own,** started with `proc.popen` from a thread that lives as
  long as the run, and reads the run's events (`--events jsonl`, [cli.md](cli.md#events)). So a run stops as Ctrl+C
  stops it, and the core's messages need no second form. On Linux, a window killed while a graphics card transcribed
  left no run and no engine: a process started by `proc.popen` ends with the thread that started it.

Its wording and its own settings are the window's alone, in its package: one file a language, and `window.toml`
([gui/README.md](../gui/README.md#its-language)). The core's messages have one form, in English, which the window
shows as they are.

test_layers.py reads the core alone: nothing checks the window's imports.

## The patch-point rule

The tests replace functions and constants of the package with `monkeypatch.setattr(module, "name", ...)`: an engine's
stand-in, a write that stops a run halfway, a clock. A patch changes the module's attribute, so it reaches only the
code that looks the name up on that module when it runs.

- **Code calls a name a test may patch through its module:** `models.ensure(...)`, `fileio.write_text(...)`,
  `layout.writable(...)`. `from local_transcribe.models import ensure` would bind the real function once, and a
  patch of `models.ensure` would miss that caller without failing anything.
- **A test patches a name on the module that defines it:** `monkeypatch.setattr(layout, "writable", ...)`, never on a
  module that only imports it.
- **When a name moves to another module, nothing is left behind under its old name,** neither an alias nor an
  import, and the tests that patch or call it follow it in the same commit. A patch still aimed at the old module
  then raises AttributeError instead of passing without effect.
- **Two exceptions.** A test may patch `sys` or `time` on the module that imports them, as the voiceprints' timing
  test patches `voiceprints_step.time`. Such a patch left on a module that still imports `time` succeeds without
  reaching anything, so a test of this kind must fail when its patch is taken out. And a test may patch a name of the
  facade's `__all__` on the facade, where front ends call it, as test_cli.py patches `pipeline.transcribe_video`, as
  long as no module of the package reads that name where it is defined.
- **The tests import a module of `pipeline/` by name,** `from local_transcribe.pipeline import layout`. A test with a
  local of the same name reaches the module through the package instead, as `pipeline.speakers_step`.

test_layers.py checks this: every name a test patches on a module must be defined there, or be `sys` or `time`, or
be in the facade's `__all__` and read by no other module where it is defined; and no module may import a patched
name by name. Some patches would not fail a test at once if code stopped reaching them: a missed `models.ensure`
would download a model (the tests refuse any request that leaves the machine), a missed `voiceprint.Embedder` would
need the real model, a missed `vulkan.other_driver_envs` would read the machine's drivers, and a missed
`whisper.STALL_S` would wait 20 minutes. Moving the modules that define them needs that much more care.
