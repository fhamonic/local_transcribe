# The window of local-transcribe

A window around the core, made with Qt for Python (PySide6). It is a first version: it has run on one Linux computer,
from source. It is in no package yet, and nothing of it has run on Windows.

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

Space plays and pauses; the left and right arrows move by 5 s.

## Starting it from source

With the core installed as [docs/development.md](../docs/development.md) says, from the repository's root:

```sh
.venv/bin/python -m pip install -e "gui[test]"
.venv/bin/local-transcribe-gui                 # or with videos or a folder: local-transcribe-gui talks/
```

It finds the engines and the models as the command line does: in the data folder, or by `LT_WHISPER_SERVER`,
`LT_NEMO_SPEECH`, `LT_MODELS_DIR` and `LT_FFMPEG_DIR` ([docs/cli.md](../docs/cli.md#variables)). On Linux with X11,
Qt needs the system's `libxcb-cursor0`.

The tests need no screen and no engine. From `gui/`:

```sh
../.venv/bin/python -m pytest
```

One test makes three short clips with `ffmpeg`, and skips without it.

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
| `app.py` | `local-transcribe-gui`: starts Qt and the window |
| `main_window.py` | the window: the list, the profile, the queue of runs, naming a voice |
| `videos.py` | the videos of a session, without Qt: what a drop gives, a video's state, the profile option of its run |
| `runs.py` | a run of the core, without Qt: its command, its events, the words shown for each step, Stop |
| `player.py` | the player, around Qt's `QMediaPlayer` |
| `timeline.py`, `timescale.py` | the timeline, and its arithmetic without Qt |
| `voices_panel.py` | the table of voices, and what naming asks |
| `review.py` | the window that shows the text |
| `dialogs.py` | the agreement before a voice is kept, the voice library, the profiles |
| `theme.py` | the colours and the style |

Qt decodes a video with the FFmpeg inside its own package (PySide6-Addons). The core still extracts the sound with
the `ffmpeg` it finds.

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
- The tests of `gui/tests/` pass, with no screen.

Not tried:

- Windows, where **Stop** ends the run at once instead of asking it to stop.
- The sound, which was muted in the try on the screen.
- A drag from a file manager: the tests send the window the drop itself.
- A model's download shown in the progress bar.
- A long video, and a video of more than 1080 lines.
- A screen of high density, and Wayland.
