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

It is an early version, for people who do not mind a terminal: there is no window to click in. It knows French and
English, and translates nothing. It was tried mostly on French. Nobody has counted its mistakes yet, in either language.

- **On Linux, you can install it from its source today**, as shown below. Ready-made packages for Linux and Windows,
  version 0.2.0, will come on the [Releases page](https://github.com/fhamonic/local_transcribe/releases). Until then,
  that page holds only a part that the install lines below fetch: you need not download it yourself.
- **On Windows, wait for the package.** It is built, and was tried on one computer, with Windows 11 and the card below.
  It will not be signed, so Windows may warn you when you start it.
- It has run on one graphics card, an AMD Radeon RX 7900 GRE, and, on Linux only, on the processor alone. Other cards,
  NVIDIA's and Intel's too, should work, but nobody has tried:
  [tell us](https://github.com/fhamonic/local_transcribe/issues).

## What you need

A PC with an Intel or AMD processor, and Linux. It was tried on Ubuntu 22.04 with the card above and, without a card, on
Ubuntu 24.04 and 26.04, Debian 13 and Fedora 45. Debian 12 and Fedora 36 or later should work. A card is not needed:

| | With a graphics card | Without |
|---|---|---|
| Time for an hour of video, the speakers included, worked out from 12 minutes | about 7 min 30 s, on a Radeon RX 7900 GRE | about 17 min, on an 8-core Ryzen 7 7800X3D, with a smaller model, `large-v3-turbo-q8_0` |
| Memory | about 4.7 GB of the card's, or 1.4 GB with the smaller model | about 1.6 GB of the computer's, measured on a 12-minute video |
| Download, at the first run | 3.2 GB | 1 GB |

Finding who speaks also takes memory of the computer: under 1 GB for most videos, about 8 GB for one of several hours.
On the disk, the program takes 0.4 GB, and the results of an hour of video about 115 MB, for a copy of its sound.

## Install it on Linux

Open a terminal: it starts in your home folder. On Ubuntu and Debian, paste this line. Elsewhere, install the same
programs your system's way. An NVIDIA card also needs NVIDIA's own driver.

```sh
sudo apt update && sudo apt install git curl python3-venv ffmpeg libvulkan1 mesa-vulkan-drivers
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

In the same terminal, try it on the test file above. In the list that `devices` prints, `discrete` marks a graphics card
that it will use. The first run downloads the models; if it is cut, the same command goes on from there.

```sh
local-transcribe devices
cp core/tests/fixtures/two_voices.mp3 .
local-transcribe two_voices.mp3
cat two_voices.mp3.transcript/two_voices.srt
```

Then on a video of yours, from any terminal: `local-transcribe ~/Videos/talk.mp4`. The results are in a new folder next
to it, `talk.mp4.transcript`: the subtitles in `talk.srt`, the text in `talk.txt`. Given again, the same command does
again only what changed.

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

## If something goes wrong

| It says | What to do |
|---|---|
| `command not found`, `whisper-server not found`, or `nemo-speech is not installed` | The install did not finish. Open a new terminal, paste the `apt` line, then the other lines again. `git` may then say that `local_transcribe` already exists: that is fine |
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

Your `.transcript` folders stay next to your videos. Where nothing could be written there, they are in
`~/.local/share/local-transcribe/projects`: take them out first. These lines remove the rest, voices and models too, if
you installed it in your home folder. The programs that `apt` installed stay.

```sh
sudo rm /usr/local/bin/local-transcribe
rm -rf ~/.local/share/local-transcribe ~/local_transcribe
```

## More

- [Every command, file and setting](docs/cli.md).
- [For developers](docs/development.md): the tests, the code, and running it from source on Windows.
- [The plan](PLAN.md): what comes next, and the measurements behind the choices.
- The code is under the [Apache License 2.0](LICENSE). The engines and the models have their own licences.
