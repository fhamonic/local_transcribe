# The window of local-transcribe

A window around the core, made with Qt for Python (PySide6). It is a first version: it has run on one Linux computer,
from source. It is in no package yet, and nothing of it has run on Windows.

## Starting it

The window is in no package yet: it starts from this repository's code, on Linux. The first time, install it. From
the repository's root, with Python 3.10 or newer:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e "core[test]"
.venv/bin/python -m pip install -e "gui[test]"
```

This installs Qt for Python (PySide6 6.12), about 400 MB. To have speakers named by their voice, install the voices
extra too: [docs/development.md](../docs/development.md#installing-from-source) gives its two lines.

Then, each time:

```sh
.venv/bin/local-transcribe-gui
```

`.venv/bin/local-transcribe-gui talks/` opens it with the videos of a folder, or with the files named.
`.venv/bin/python -m local_transcribe_gui` starts it too.

The install brings no engine. The window finds the engines and the models as the command line does:

- in the data folder, where [docs/development.md](../docs/development.md#the-engines) says to put `whisper-server` and
  `nemo-speech`;
- or where variables say, given at each start ([docs/cli.md](../docs/cli.md#variables)):

  ```sh
  LT_WHISPER_SERVER=/path/to/whisper-server LT_NEMO_SPEECH=/path/to/nemo-speech .venv/bin/local-transcribe-gui
  ```

`ffmpeg` and `ffprobe` are found on the PATH. Without `whisper-server` the window still opens and plays, and a
transcription fails with a line that says where the engine is looked for. On Linux with X11, Qt needs the system's
`libxcb-cursor0`.

## What it does

- It opens empty, and waits for videos, recordings or a folder of them, opened or dropped on it.
- The list on the left has a tick for each video. A click on a name shows that video.
- The player plays the video. The timeline under it shows the time, and takes clicks, drags and the wheel.
- **Profile** chooses the settings of the ticked videos. **Profiles...** adds, changes and removes profiles.
- **Transcribe** runs the ticked videos one after the other. The bottom line says what runs, with a progress bar
  and **Stop**. What a run conflicts with is blocked until it ends.
- Once a video is transcribed, each voice has its colour, on the timeline and in the table of voices. The table gives
  each voice's speaking time, its share and its number of words.
- A double click on a name in the table changes it. A tick on **Keep** stores the voice in the voice library, after a
  box that asks for the person's agreement. **Voices...** renames and removes the people kept.
- **Read the text...** opens the text in a second window. A click on a time plays the video from there, and
  **Copy the text** puts all of it in the clipboard.
- It is in English or in French, as the system is. **Settings...** opens the file that sets its language and a few
  values.

Space plays and pauses; the left and right arrows move by 5 s.

## Its language

The window has English and French. It takes the system's language when it has it, and English otherwise;
`language` in its settings asks for one of them whatever the system's. On Linux the system's language is the one
that `LANGUAGE` names, then `LANG`: `LANGUAGE=fr .venv/bin/local-transcribe-gui` shows the French window once.

All that the window shows is in one file a language, in
[src/local_transcribe_gui/languages/](src/local_transcribe_gui/languages/): `en.toml`, `fr.toml`. Each wording has a
key, which the code names: `t("run.stop")`. To add a language, copy `en.toml` under the new language's code, and
translate what stands between the quotes; the top of `en.toml` says what to keep. A key that a language lacks is shown
in English. Qt's own words, such as **Cancel**, come from Qt's package.

What the core says stays in English: the lines of **Details**, the reason of a failure, a warning, the name
`Speaker A` of a voice with no name, and the names of the settings. So does the reason that Qt's player gives for a
file it cannot play.

## Its settings

The window's own settings are in `window.toml`, in the [data folder](../docs/cli.md#the-data-folder). **Settings...**
writes the file when there is none, with each setting behind a `#`, and opens it in the system's program for it. The
window reads it when it starts: a change counts from the next start.

| Setting | Default | What it sets |
|---|---|---|
| `language` | `"auto"` | the window's language: `"auto"` for the system's, else `"en"` or `"fr"` |
| `stop_wait_s` | 10 | how many seconds **Stop** waits for a run to end by itself before it ends it at once; 1 to 120 |
| `hear_s` | 20 | how many seconds of a voice the button that hears it plays, at most; 2 to 600 |
| `step_s` | 5 | how many seconds the left and right arrows move the player by; 1 to 120 |

A file that cannot be used, by a value out of its range or a name that is no setting, sets nothing: the window starts
with the defaults and says why at its bottom. These settings change no transcription: the core's are in
`settings.toml` and in the profiles, and neither a profile nor a project folder sets the window's.

## How it is made

The window imports the core as the command line does: the facade `local_transcribe.pipeline` and the flat modules
([docs/architecture.md](../docs/architecture.md)). It reads a project with `pipeline.open_project`, and the profiles
and the voice library with `profiles` and `library`.

A run is a process of its own: `python -m local_transcribe transcribe VIDEO --events jsonl`, or `name ...`, with the
window's Python. The window reads the run's [events](../docs/cli.md#events) and shows them. **Stop** sends the run
what Ctrl+C sends on Linux, so the engine stops and the project stays as it was; on Windows it ends the process at
once.

| Module | What it holds |
|---|---|
| `app.py` | `local-transcribe-gui`: reads the settings, sets the language, starts Qt and the window |
| `main_window.py` | the window: the list, the profile, the queue of runs, naming a voice |
| `videos.py` | the videos of a session, without Qt: what a drop gives, a video's state, the profile option of its run |
| `runs.py` | a run of the core, without Qt: its command, its events, the words shown for each step, Stop |
| `player.py` | the player, around Qt's `QMediaPlayer` |
| `timeline.py`, `timescale.py` | the timeline, and its arithmetic without Qt |
| `voices_panel.py` | the table of voices, and what naming asks |
| `review.py` | the window that shows the text |
| `dialogs.py` | the agreement before a voice is kept, the voice library, the profiles |
| `theme.py` | the colours and the style |
| `texts.py`, `languages/` | the wording, without Qt: `t(key)` in the language in use, and one file a language |
| `window_settings.py`, `window.toml` | the window's settings, without Qt, and their defaults with what each does |

Qt decodes a video with the FFmpeg inside its own package (PySide6-Addons). The core still extracts the sound with
the `ffmpeg` it finds.

The tests need no screen and no engine. From `gui/`:

```sh
../.venv/bin/python -m pytest
```

One test makes three short clips with `ffmpeg`, and skips without it.

## What was tried

On one computer: Ubuntu 22.04 with X11, Python 3.12, PySide6 6.12.1, an AMD graphics card.

- The window started with `local-transcribe-gui FOLDER`, and showed the first picture of a video. A 37 s H.264 video
  played: 51 pictures were shown in 2 s, and the playhead moved.
- Without a screen, Qt decoded 4 s clips in H.264 (MP4 and MKV), HEVC and VP9 whole. In a 60 s video of 1080 lines,
  four jumps each gave a picture within 34 ms of the time asked for, 23 to 99 ms later.
- Through the window, with the real engines: three short files were transcribed in 20 s; two voices were named; one was
  kept after the agreement box; a voice that is not the person's gave the question **Another voice?**; a file that is
  no video failed with the core's reason; **Stop** ended a run 2 s later with no engine left, and the next run worked.
  The window killed while the card transcribed left no run and no engine. **Voices...** renamed, then removed, the
  voice kept.
- In French, on pictures made without a screen, with stand-ins for the runs: the empty page; the window with a video
  transcribed, with one not transcribed yet, with one whose run failed, during a run and after it, and at 1000 by 640
  points; the text; the profiles' form, and its boxes to add and to remove one; the voice library, empty and with two
  voices, and its boxes to rename and to remove one; the agreement box; **Another voice?**; the boxes that say that a
  voice was not changed and that no video was found; the question asked when the window closes during a run. Qt's own
  buttons were in French. A column's name was cut in the voice library, and is whole since.
- `LANGUAGE=fr` given to the window, on a system in English, gave it in French with no settings file; and
  `language = "fr"` gave it in French without that. `LANG=fr_FR.UTF-8` alone did not: that system sets `LANGUAGE` to
  English, which Qt reads first. A settings file with a value out of its range left the defaults, and the window said
  why.
- **Settings...** wrote the file, and asked the desktop to open it. The try was ended there, 2 s later: which program
  opens the file was not seen.
- The tests of `gui/tests/` pass, with no screen. A wheel built from `gui/` held the language files and
  `window.toml`.
- With Python 3.10 too, in a new environment made by the three lines of "Starting it": the install, the tests, and
  the window's start without a screen. The voices extra and a run of the engines were not tried in that one.

Not tried:

- Windows, where **Stop** ends the run at once instead of asking it to stop.
- The sound, which was muted in the try on the screen.
- A drag from a file manager: the tests send the window the drop itself.
- A model's download shown in the progress bar.
- A long video, and a video of more than 1080 lines.
- A screen of high density, and Wayland.
- The French window on a screen, its tips, and its wording read by someone else than its writer.
- A computer whose system is in French.
- The settings file opened to its end by **Settings...**, in an editor, and a system that has no program for it.
