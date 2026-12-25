# local-transcribe

Give it a video or an audio file, in French or in English: it writes the subtitles, and a text that says who speaks and
when. It all runs on your own computer, without an account. It goes online only to download its models, from
huggingface.co: your files are not sent anywhere.

The start of its text for [a 37-second test file](core/tests/fixtures/two_voices.mp3), two old speeches put together:

```
[00:00:00] Speaker B
And so, my fellow Americans, ask not.

[00:00:05] Speaker A
My fellow Americans, this day has brought terrible news and great sadness to our country. [...]
```

It is an early version. Since version 0.3.0 it has a window, which plays the video, shows who speaks on a timeline, and
lets you name the voices and correct the text. It also has commands for a terminal, which do the same work. It knows
French and English, and translates nothing. It was tried mostly on French. Nobody has counted the words it gets wrong
yet.

- **There is a ready-made package for [Windows](#install-it-on-windows), and one for [Linux](#install-it-on-linux)**, on
  the page of [version 0.3.0](https://github.com/fhamonic/local_transcribe/releases/tag/v0.3.0). The one for Windows
  was tried on a Windows 11 PC with the card below, on sound files and, in the window, on a short video; and on two
  Windows servers without a card, on a short sound file.
- It has run on one graphics card, an AMD Radeon RX 7900 GRE, and on the processor alone. Other cards, NVIDIA's and
  Intel's too, should work, but nobody has tried: [tell us](https://github.com/fhamonic/local_transcribe/issues).

## What you need

A PC with an Intel or AMD processor, and one of these systems:

- Windows 11. Windows 10 (22H2) should work, but nobody has tried.
- Linux. The package was tried on Ubuntu 22.04 with the card above and, without a card, on Ubuntu 24.04 and 26.04.
  Debian 12 and Fedora 36 or later should work. Its window was tried only on screens that nobody looks at; on a desktop,
  the window was tried from its source, not from the package.

A card is not needed. These figures were measured on Linux; with the card, Windows was no slower:

| | With a graphics card | Without |
|---|---|---|
| Time for an hour of video, the speakers included, worked out from 12 minutes | about 7 min 30 s, on a Radeon RX 7900 GRE | about 17 min, on an 8-core Ryzen 7 7800X3D, with a smaller model, `large-v3-turbo-q8_0` |
| Memory | about 4.7 GB of the card's, or 1.4 GB with the smaller model | about 1.6 GB of the computer's, measured on a 12-minute video |
| Download, at the first run | 3.2 GB | 1 GB |

Finding who speaks also takes memory of the computer: under 1 GB for most videos, about 8 GB for one of several hours.
On the disk, besides the models, the program takes 0.4 GB at most, and the results of an hour of video about 115 MB, for
a copy of its sound.

## Install it on Windows

You need only a recent graphics driver, from AMD, NVIDIA or Intel. Without it, even on a PC that has no card, the
program cannot tell who speaks. The zip holds the rest, except the models, which the first run downloads.

1. Download [local-transcribe-0.3.0-windows-x64.zip](https://github.com/fhamonic/local_transcribe/releases/download/v0.3.0/local-transcribe-0.3.0-windows-x64.zip).
2. Right-click the zip, **Properties**, tick **Unblock** at the bottom if it is there, then **OK**. Right-click it
   again, **Extract All**. It does not run from inside the zip.
3. Open the new folder, then the one inside it. Open `local-transcribe-gui.exe`: it is the window. Drop a video on it,
   then click **Transcribe**. Or, without the window, drop a video on `local-transcribe.exe`, one at a time: a terminal
   shows the progress, and waits for Enter at the end.

The program is not signed, so Windows may say "Windows protected your PC": click **More info**, then **Run anyway**.
Where Smart App Control is on, it cannot run.

It also takes commands, typed in a terminal. In the folder of `local-transcribe.exe`, hold Shift,
right-click an empty place, and choose **Open in Terminal** or **Open PowerShell window here**. For example:

```powershell
.\local-transcribe.exe C:\Videos\talk.mp4 --language fr              # when it takes the wrong language
.\local-transcribe.exe name C:\Videos\talk.mp4.transcript B Quibbix  # writes Quibbix for Speaker B
```

The commands below are written for Linux. On Windows, write `.\local-transcribe.exe` in place of `local-transcribe`,
and paths like those above in place of `~/Videos/talk.mp4`.

To update it, extract the new version's zip, and delete the old folder: your models, voices and settings are elsewhere.

local-transcribe's own code is under the Apache License 2.0. The zip also holds files of Microsoft's Visual C++ runtime,
which are not: by using that zip, or by passing it on, you accept the terms for those files in its
`licences\microsoft\TERMS.txt`. If you do not accept them, do not use it.

## Install it on Linux

Open a terminal: it starts in your home folder. On Ubuntu and Debian, paste this line. Elsewhere, install the same
programs your system's way. An NVIDIA card also needs NVIDIA's own driver.

```sh
sudo apt update && sudo apt install curl ffmpeg libvulkan1 mesa-vulkan-drivers
```

The window needs these too; a desktop already has some of them:

```sh
sudo apt install libegl1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 \
    libxcb-util1 libxcb-xkb1 libxkbcommon-x11-0
```

Then the program. `sha256sum` must answer `OK`: if not, paste the lines again.

```sh
curl -fLO https://github.com/fhamonic/local_transcribe/releases/download/v0.3.0/local-transcribe-0.3.0-linux-x64.tar.gz
curl -fLO https://github.com/fhamonic/local_transcribe/releases/download/v0.3.0/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf local-transcribe-0.3.0-linux-x64.tar.gz
sudo ln -sf "$PWD/local-transcribe-0.3.0-linux-x64/local-transcribe" /usr/local/bin/
sudo ln -sf "$PWD/local-transcribe-0.3.0-linux-x64/local-transcribe-gui" /usr/local/bin/
```

The program stays in this new folder, `local-transcribe-0.3.0-linux-x64`: do not move it. `local-transcribe-gui` opens
the window, and `local-transcribe` is the command. After an earlier version, these lines put the new one in its place:
then delete the old folder, such as `local-transcribe-0.2.0-linux-x64`.

### Or install it from its source, on Linux

This gives you the changes made since version 0.3.0, without the window: [gui/README.md](gui/README.md) says how to
start that one from the source. It was tried on Debian 13 and Fedora 45 too. First paste the first `apt` line above,
then this one:

```sh
sudo apt install git python3-venv
```

Then the program, and the two engines it uses: whisper-server, which writes down the words, and NVIDIA's nemo-speech,
which finds who speaks. Both `sha256sum` lines must answer `OK`: if not, paste the lines again from the first `curl`.

```sh
git clone https://github.com/fhamonic/local_transcribe
cd local_transcribe
python3 -m venv .venv
.venv/bin/pip install -e "./core[voices]" || .venv/bin/pip install -e ./core
curl -fLO https://github.com/fhamonic/local_transcribe/releases/download/engines-140136e/whisper-vulkan-linux-x64-140136e.tar.gz
curl -fLO https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.1/nemo-speech-0.3.1-linux-x86_64-vulkan.tar.gz
echo "d4b67289591e333beb37dd1a9b70c7e9ba36b1c0e40fa016b65770bc5871c70b  whisper-vulkan-linux-x64-140136e.tar.gz" | sha256sum -c
echo "8a115b509211dddd23d1fea56cb01c1cb6a869d1f4e198ba67bc8ac3d547d0d6  nemo-speech-0.3.1-linux-x86_64-vulkan.tar.gz" | sha256sum -c
engines=~/.local/share/local-transcribe/engines
mkdir -p $engines/whisper $engines/nemo
tar -xzf whisper-vulkan-linux-x64-140136e.tar.gz --strip-components=1 -C $engines/whisper
tar -xzf nemo-speech-0.3.1-linux-x86_64-vulkan.tar.gz --strip-components=1 -C $engines/nemo
sudo ln -sf "$PWD/.venv/bin/local-transcribe" /usr/local/bin/
```

The program stays in this new folder, `local_transcribe`: do not move it. To update it, run `git pull` there, then paste
the lines above again, from `python3`. With Python 3.14 or newer (Ubuntu 26.04, recent Fedora), you will see an error
about `onnxruntime`: the program works, but cannot recognise people by their voice.

## Your first subtitles

In the window, drop a video, then click **Transcribe**. The bar at the bottom says what is being done. Then the voices
are on the timeline under the video, each in its colour, and **Read the text...** shows what was said. The first run
downloads the models. Nobody has tried that from the window yet: if it is cut, **Transcribe** again should go on from
there.

Without the window, on Windows, drop a video on `local-transcribe.exe`, as said above. If the download is cut, drop the
video again, and it goes on from there.

On Linux, in the same terminal, try it on the test file above, which the second line downloads. In the list that
`devices` prints, `discrete` marks a graphics card that it will use. The first run downloads the models; if it is cut,
the same command goes on from there.

```sh
local-transcribe devices
curl -fLO https://github.com/fhamonic/local_transcribe/raw/main/core/tests/fixtures/two_voices.mp3
local-transcribe two_voices.mp3
cat two_voices.mp3.transcript/two_voices.srt
```

Then on a video of yours, from any terminal: `local-transcribe ~/Videos/talk.mp4`.

The results are in a new folder next to the video, `talk.mp4.transcript`: the subtitles in `talk.srt`, the text in
`talk.txt`. The same command, or the same video dropped again, does again only what changed.

Read the subtitles before you publish them: it makes mistakes, in the words and in who says them. It never writes over
your corrections. But name the speakers first, as shown below: once you have corrected `talk.srt`, new names go to a
second file, `talk.speakers.srt`, without your corrections.

If it takes the wrong language, add `--language fr` or `--language en`. For a quick first pass, or a card with little
memory, add `--model large-v3-turbo-q8_0`: three times faster on the card above, but it may make more mistakes.

## Give the speakers their names

The subtitles call them Speaker A, Speaker B and so on. To write Quibbix for speaker B:

```sh
local-transcribe name ~/Videos/talk.mp4.transcript B Quibbix
```

In the window, double click the name in the table of voices, and type the person's. A tick on **Keep** does what
`--register` does, after a box that asks whether the person agrees.

With `--register` at the end, it also remembers Quibbix's voice, on your computer: in your next videos where several
people speak, it writes this name by itself or, when it is not sure, prints a question with the commands that answer it.
A voice identifies a person, like a fingerprint: ask them first. `local-transcribe voices remove Quibbix` deletes this
voice. Subtitles already written keep the name until you run `local-transcribe name` on their folder.

## Settings, and names spelt right

`local-transcribe settings` writes a file where you can change the language, the length of the lines and more, for every
video. It explains each setting. A profile does the same for one kind of video. For a podcast, say:

1. `local-transcribe settings --profile podcast` writes the profile's file, and says where.
2. Open it, and turn the line `# prompt = ""` into `prompt = "Quibbix, Trellum, Zorblat"`, with your podcast's names.
3. `local-transcribe ~/Videos/talk.mp4 --profile podcast` uses it. The video keeps it, until you add `--no-profile`.

This prompt helps it spell the names, **at a cost**. On the one French video we measured, every prompt made Whisper, the
model that writes down the words, skip from 1 to 20% of them. It can also write the prompt's own words where something
else was said, and nothing warns of that. So give names, not sentences, and not the most important one first: Whisper
may ignore the first. Do without a prompt when every word matters.

## The AI models it uses

Four open models share the work, all on your computer. They were trained by others, and do not learn from your files.
The program downloads each one when it first needs it, and checks that it is the right file.

| Model | What it does here | Download | Licence |
|---|---|---|---|
| [Whisper](https://github.com/openai/whisper), by OpenAI | writes down the words, and when each is said | 3.1 GB for `large-v3`, 0.9 GB for `large-v3-turbo-q8_0` | MIT |
| [Silero VAD](https://github.com/snakers4/silero-vad), by Silero | finds where somebody speaks, so that Whisper skips the rest | 1 MB | MIT |
| [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization), by NVIDIA | finds who speaks when, for up to 8 speakers | 107 MB | [OpenMDW 1.1](https://openmdw.ai/license/1-1/) |
| [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM), by the WeSpeaker project | recognises a voice in your next videos. Needed only if you register one | 27 MB | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

By default, Whisper is `large-v3` on a graphics card, and `large-v3-turbo-q8_0`, smaller and faster, on the processor.
`--model` [changes that](docs/cli.md#transcribe). What to expect of the models:

- Whisper sometimes writes words that nobody said, or repeats itself. Its authors say so, and that it does not do as
  well with every accent.
- Nemotron can miss somebody who speaks little, and give their words to another. Counting only the
  people who have 2% of the speech or more, it found the right number in 15 of 20 French videos. With more than 8
  people, some share a letter.
- WeSpeaker can take one voice for another: check the names it gives.

[models.json](core/src/local_transcribe/models.json) says exactly which files they are, and where they come from.

## If something goes wrong

| It says | What to do |
|---|---|
| On Linux, `command not found` | The install did not finish. Open a new terminal, and paste its lines again, from the first |
| On Linux, `whisper-server not found`, or `nemo-speech is not installed` | From its source only. Do the same: `git` may then say that `local_transcribe` already exists, and that is fine |
| On Linux, the window does not open | Start `local-transcribe-gui` from a terminal: it says there what is missing. The second `apt` line of the install brings the libraries it needs |
| `is missing: extract the archive` | A file of the package is gone; an antivirus may have taken it. Extract the package again |
| On Windows, `not found: local-transcribe.exe runs only from its whole folder` | You opened it inside the zip, or moved it out of its folder. Extract the whole zip, and leave the program in its folder |
| On Windows, `characters, and Windows allows 259` | The video's name or folder is too long. Give the video a shorter name, or move it to a folder nearer the disk's root, such as `C:\Videos` |
| `no discrete GPU` | It found no separate graphics card, and uses the processor. If you have one, install its driver and run `local-transcribe devices` again |
| `no GPU works` | It goes on with the processor, more slowly. If your card has less than 5 GB of memory, try `--model large-v3-turbo-q8_0` |
| `is neither a file nor a command`, after the path of your video | There is no file there: check the path. A name with spaces goes in quotes: `~/Videos/"my talk.mp4"` |

For the rest, [open an issue](https://github.com/fhamonic/local_transcribe/issues). Send what
`local-transcribe --version` and `local-transcribe devices` print, the last lines on the screen, and
`logs/attempt0/whisper-server.log` from the video's `.transcript` folder. Everybody can read an issue, and these show
your user name, the names of your folders and files, and sometimes those of the people who speak or of your prompt:
replace them first. **Never send** the `.transcript` folder itself, the subtitles, the text or `audio.wav`: they are
what was said. Never send the `voices` folder: voices identify people.

## Remove it

Your `.transcript` folders stay next to your videos. Where nothing could be written there, they are in the `projects`
folder of `%LOCALAPPDATA%\local-transcribe` on Windows, of `~/.local/share/local-transcribe` on Linux: take them out
first.

On Windows, delete the program's folder. Then paste `%LOCALAPPDATA%` in Explorer's address bar, and delete the folder
`local-transcribe` there: it holds the models, the voices and the settings.

On Linux, these lines remove it all, voices, models and the test file too, if you installed it in your home folder. The
programs that `apt` installed stay.

```sh
sudo rm -f /usr/local/bin/local-transcribe /usr/local/bin/local-transcribe-gui
rm -rf ~/.local/share/local-transcribe ~/local_transcribe ~/two_voices.mp3 ~/two_voices.mp3.transcript
rm -rf ~/local-transcribe-0.3.0-linux-x64 ~/local-transcribe-0.3.0-linux-x64.tar.gz ~/SHA256SUMS
```

## More

- [Every command, file and setting](docs/cli.md).
- [The window](gui/README.md): what it does, its language and its settings.
- [For developers](docs/development.md): the tests, the code, and running it from source on Windows.
- [For maintainers](docs/maintenance.md): the recurring jobs, a release among them, and working with AI agents.
- [The plan](PLAN.md): what comes next, and the measurements behind the choices.
- The code is under the [Apache License 2.0](LICENSE). The engines and the models have their own licences.
