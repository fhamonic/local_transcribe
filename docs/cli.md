# Command reference

Every command of `local-transcribe`, its files, its settings and its exit codes. The [README](../README.md) has the
installation and a first run. `local-transcribe COMMAND --help` lists every option of a command, the rare ones too.

On Windows, with the ready-made package, open PowerShell in the program's folder, and write `.\local-transcribe.exe` in
place of `local-transcribe`.

| Command | What it does |
|---|---|
| [`transcribe VIDEO`](#transcribe) | a video or audio file in; subtitles, a text and the project folder out |
| [`devices`](#devices) | the graphics cards it can use |
| [`settings`](#settings) | writes a settings file to edit, and shows the settings in effect |
| [`profiles`](#profiles) | the settings you keep for a kind of video |
| [`name PROJECT B NAME`](#name) | gives a speaker their name |
| [`voices`](#voices) | the people it knows by voice |

`local-transcribe VIDEO` is the same as `local-transcribe transcribe VIDEO`, and takes the same options. VIDEO is the
path of one file. PROJECT is the path of its project folder, which [a section below](#the-project-folder) describes.
`local-transcribe --version` prints the versions a report of a problem needs.

## transcribe

```sh
local-transcribe transcribe talk.mp4
```

The results go to `talk.mp4.transcript`, next to the video. When the video's folder is read-only, they go to the data
folder's `projects/`.

On Windows, a path has 259 characters at most, unless Windows is set to allow longer ones. The title of a video is twice
in the path of its subtitles, so a long one is refused, before anything runs: give the video a shorter name, or move it
to a folder nearer the disk's root. Where Windows allows longer paths, nothing is refused, but the engines may not take
them: the folder of a project should stay under 200 characters.

The same command again reuses what is done and still holds: the audio, the transcription and the speakers. It does a
step again when the video, the engine, the model or a setting of that step changed.

When it hears no speech, the subtitles and the text are empty, and the run ends as a good one does, with 0.

| Option | What it does |
|---|---|
| `-o FOLDER` | the project folder, in place of the one next to the video |
| `--profile NAME` | takes the settings of [a profile](#profiles). The project keeps them for its later runs |
| `--no-profile` | takes no profile, and keeps none |
| `--language auto`, `fr` or `en` | the language spoken. `auto` takes French or English, whichever it hears at the start. Nothing is translated |
| `--model NAME` | the Whisper model: `large-v3`, `large-v3-turbo`, `large-v3-turbo-q8_0`, or `auto`: `large-v3` on a graphics card, `large-v3-turbo-q8_0` on the processor |
| `--device auto`, `cpu` or `gpu:N` | where to run. `auto` tries the graphics cards, then the processor. [`devices`](#devices) gives the numbers |
| `--prompt "NAMES"` | names and terms to spell right, with a cost: see [below](#names-spelt-right). `--prompt=` is for none. [A spelling list](#a-spelling-list) corrects what it leaves |
| `--speakers`, `--no-speakers` | whether to find who speaks |
| `--redo` | does every step again. Needed when another file took the video's place with the same name, size and date |
| `--whisper-server FILE`, `--nemo-speech FILE` | another engine than the one installed |
| `--models-dir FOLDER` | another folder for the models |
| `--events jsonl` | for a program that starts this one: the run told as [events](#events) |

`--language`, `--model`, `--prompt` and `--speakers` count for that run alone. To keep a choice, write it in a settings
file or a profile.

## devices

The graphics cards that `whisper-server`, the engine that transcribes, can use, in the order that `--device gpu:N`
counts them. For each one, it says where the speakers are found. Its last line says whether voiceprints, which name
people by their voice, can be made.

By default only a separate graphics card is used. One that is part of the processor may be slower than the processor:
it runs only with `--device gpu:N`.

## settings

| Command | The file it writes, unless it is there already |
|---|---|
| `local-transcribe settings` | the settings of every video: `settings.toml` in the data folder |
| `local-transcribe settings --profile NAME` | a profile: `profiles/NAME.toml` in the data folder |
| `local-transcribe settings VIDEO` | that video's own: `settings.toml` in its project folder. With `-o FOLDER` when `transcribe` had it |

It prints the file's path, then each setting in effect and where it comes from, then each entry of
[the spelling list](#a-spelling-list) and its file. In the file, each setting is under a text that says what it does and
what was measured. To change one, remove the `# ` before its line and edit its value.
[settings.toml](../core/src/local_transcribe/settings.toml), in the program, holds the defaults and the same texts.

A video's own file wins over its profile, the profile wins over the file for every video, and an option of `transcribe`
wins over them all. A misspelt setting, or a value out of range, stops the run before anything is written.

## profiles

A profile holds the settings of a kind of video. `local-transcribe settings --profile podcast` writes a commented file
and prints its path: uncomment the lines you want. Then `local-transcribe transcribe talk.mp4 --profile podcast`. The
project keeps the values it took: changing the profile later changes nothing in it until you give `--profile` again.
`local-transcribe profiles` lists the profiles, with what each one sets and how many entries its spelling list has. None
comes with the program; here are three to copy, each a file of its own in the data folder's `profiles/`:

```toml
# podcast.toml: a show, with its names, and a name that Whisper still writes its own way
[transcribe]
prompt = "Quibbix, Trellum, Zorblat"
[spellings]
"Quibix" = "Quibbix"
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

Prompts and profiles have run on Linux, and on one computer with Windows 11. What a prompt gains and costs, below, was
measured on Linux only.

### Names spelt right

`local-transcribe transcribe talk.mp4 --prompt "Quibbix, Trellum, Zorblat"` gives Whisper, the model that transcribes,
the names and terms of the video. On a 12-minute French sample, six terms went from 2 right of 10 to 10 of 10.

The cost: on that sample, every prompt tried made Whisper skip some speech, from 1 to 20% of the words. The run warns
when it finds much speech without words, but misses smaller losses. Whisper can also write the prompt's own words where
something else was said, and nothing warns of that. So give names, not sentences, and read the subtitles before you
publish them. Whisper may ignore a name put first: put the most important one later. Leave the prompt out when every
word matters.

### A spelling list

A spelling list corrects the subtitles and the text after the transcription: it says how to write each form that
Whisper wrote. Use it for what a prompt leaves wrong, or in place of a prompt when every word matters. It goes in a
settings file, under `[spellings]`: the form the subtitles show, then the form they should show.

```toml
[spellings]
"Trellem" = "Trellum"
"le van" = "levain"
```

The next run writes the subtitles and the text with it. `local-transcribe name PROJECT` does it at once, without the
video or the engines: nothing is transcribed again. Take an entry away, and the next run brings back what was heard.

- A form is found as it is written, capitals included, and only whole: `"Trellem"` corrects `d'Trellem,`, and neither
  `Trellems` nor `trellem`. Give each form that Whisper wrote a line of its own.
- The lists of the file for every video, of the profile and of the video's own file add up. A later file changes an
  entry by giving the same form. It takes one back by writing the form as it is heard: `"Trellem" = "Trellem"`.
- The form to write may be as long as half a line of the subtitles, and ends with no `.`, `?`, `!` or `…`: the mark
  after the form heard is kept.
- A setting does not go under `[spellings]`, where a line added at the end of a settings file falls: it is refused,
  and told its section, as in `max_line is a setting, and goes under [subtitles]`. So the list cannot correct a word
  that is the name of a setting, such as `name` or `model`.
- The list replaces without asking. The run says how many times it wrote each form, so that a common word put there by
  mistake shows by its count. Read the subtitles before you publish them.

On the 12-minute French sample, transcribed without a prompt, 13 entries were written in 28 places. The name that
Whisper wrote five ways, never right, was then right 17 times of 17, and the six terms 10 times of 10, from 2. No other
word changed, no line of the subtitles grew past its width, and `name` took less than a second. With the entries taken
away, every file was back as it was. The list has run on Linux only.

## name

The subtitles call the speakers A, B and so on: A speaks the longest.

| Command | What it does |
|---|---|
| `local-transcribe name PROJECT B NAME` | names speaker B, and writes the subtitles and the text again, with the other speakers named as by `name PROJECT` below |
| `local-transcribe name PROJECT B NAME --register` | also stores B's voice in the voice library, as a sample of NAME's, with their agreement |
| `local-transcribe name PROJECT B --not NAME` | B is never taken for NAME, a person of the voice library |
| `local-transcribe name PROJECT B --unnamed` | B stays unnamed |
| `local-transcribe name PROJECT B --auto` | drops your decision: B is named by voice again, but never as a person refused with `--not`. To take a refusal back, name B yourself |
| `local-transcribe name PROJECT` | names the speakers again with the voice library and your earlier decisions, and writes the subtitles and the text again with the settings and [the spelling list](#a-spelling-list) as they are now |
| `local-transcribe name PROJECT --register` | stores the voice of every speaker named, each under their name |

It needs neither the video nor the engines. Your decisions are kept when the video is transcribed again. A sample that
does not sound like the person's others is refused, unless you add `--same-person`: two people may share a name.
`--events jsonl` tells the run as [events](#events), as it does for `transcribe`.

## voices

The voice library holds the people whose voices name the speakers of the next videos. It is empty until you add someone.
A voice identifies a person, so ask for their agreement. It stays on your computer.

| Command | What it does |
|---|---|
| `local-transcribe voices list` | each person, with their samples |
| `local-transcribe voices add NAME --project PROJECT --speaker B` | adds the voice of a project's speaker |
| `local-transcribe voices add NAME --file VIDEO --range 1:02-1:15` | adds a stretch of a file where NAME speaks alone. Several `--range` can be given |
| `local-transcribe voices rename OLD NEW` | renames a person |
| `local-transcribe voices remove NAME` | removes a person and every sample of their voice, after asking. There is no undoing it. In a script, which cannot be asked, add `--yes` |

A project shows a new name, or forgets a person removed, the next time `name` or `transcribe` runs on it. A voice close
to someone's but not close enough is asked about: the run prints the commands that answer.

## The project folder

For `talk.mp4`, the folder `talk.mp4.transcript` holds:

| File | What it is |
|---|---|
| `talk.srt` | the subtitles |
| `talk.txt` | the text, in paragraphs, with the times and the speakers' names |
| `transcript.json` | the words and the sentences, with their times and speakers |
| `project.json` | what ran: the video, the versions, the models, the settings, the warnings, and how many times the spelling list wrote each form |
| `edits.json` | your decisions on the speakers, once there are some |
| `settings.toml` | this video's own settings and spelling list, if you wrote some |
| `audio.wav`, `whisper.json`, `diarization.json` | the audio and the engines' results, which a later run reuses |
| `logs/` | the engines' messages |

Subtitles or a text that you edited are kept as they are: a later run says so, and writes them again only once you
delete them. New subtitles that name the speakers then go beside yours, to `talk.speakers.srt`.

[PLAN.md](../PLAN.md) section 5.5 gives the details of this folder, of the decisions in `edits.json` and of the voice
library.

## The data folder

`~/.local/share/local-transcribe` on Linux (under `XDG_DATA_HOME` when it is set), `%LOCALAPPDATA%\local-transcribe` on
Windows. It holds `models/`, `voices/` (the voice library), `profiles/`, `settings.toml`, `projects/` (the projects of
videos in read-only folders) and, for a program installed from source, `engines/`. The window of
[gui/](../gui/README.md#its-settings) keeps its own settings there too, in `window.toml`: no command reads them.

The models are downloaded at first use. A download that was cut goes on where it stopped, and each file is checked by
its sha256. [models.json](../core/src/local_transcribe/models.json) lists them with their licences.

## Variables

| Variable | What it sets |
|---|---|
| `LT_DATA_DIR` | the data folder |
| `LT_MODELS_DIR` | the models folder (default: the data folder's `models/`) |
| `LT_VOICES_DIR` | the voice library (default: the data folder's `voices/`) |
| `LT_WHISPER_SERVER` | the `whisper-server` binary, when `--whisper-server` is not given |
| `LT_NEMO_SPEECH` | the `nemo-speech` binary, when `--nemo-speech` is not given |
| `LT_FFMPEG_DIR` | the folder holding `ffmpeg` and `ffprobe` (default: the Windows package's own, else the PATH) |

The tests have [two more](development.md#tests).

## Events

A program that starts `transcribe` or `name` and shows the run itself adds `--events jsonl`. Each message, the progress
and the result are then one JSON object a line on the standard output, in ASCII, and nothing waits for Enter at the
end. The window of [gui/](../gui/README.md) reads them.

| `event` | Its other keys | When |
|---|---|---|
| `message` | `text` | a line that the command prints without the option |
| `warning` | `text` | a line that it prints as `warning: ...` |
| `error` | `text` | a line that it prints as `error: ...`: the run ends with 1 |
| `progress` | `what`, `percent` | what runs, `transcribing` or `downloading` and a model's name, and how far it is, from 0 to 100 |
| `cancelled` | | Ctrl+C stopped the run: it ends with 130 |
| `done` | `project`, and after `transcribe` `subtitles` | the run ends with 0: the paths of the project folder and of the subtitles |

```json
{"event": "message", "text": "extracting the audio (12.0 min)"}
{"event": "progress", "what": "transcribing", "percent": 41.5}
{"event": "done", "project": "/videos/talk.mp4.transcript", "subtitles": "/videos/talk.mp4.transcript/talk.srt"}
```

A usage error stays a text on the error output, with the exit code 2. So do the words of Python itself when the
program fails in a way it did not foresee: a line that is no JSON object is no event.

## Exit codes

| Code | When |
|---|---|
| 0 | done |
| 1 | an error, printed as `error: ...` (an engine or a file not found, a disk full, a settings file that cannot be used) |
| 2 | a usage error: an unknown option, options that do not go together, or `local-transcribe VIDEO` with several files, a folder, or a path where there is no file. `local-transcribe transcribe VIDEO` ends with 1 for the last two |
| 130 | Ctrl+C, printed as `cancelled` |
| 128+n | ended by signal n (SIGTERM, SIGHUP when the terminal closes, SIGBREAK on Windows), after the engine is stopped and partial files are removed |
