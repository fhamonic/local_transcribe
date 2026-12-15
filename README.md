# local-transcribe

Give it a video or an audio file, in French or in English: it writes the subtitles, and a text that says who speaks and
when. It all runs on your own computer: no account, and your files are not sent anywhere.

From [a 37-second test file](core/tests/fixtures/two_voices.mp3), two old speeches put together, here are its first two
subtitles, then the first lines of its text:

```
1
00:00:00,460 --> 00:00:04,580
Speaker B: And so, my
fellow Americans, ask not.

2
00:00:05,480 --> 00:00:10,970
Speaker A: My fellow Americans, this
day has brought terrible news and great
```

```
[00:00:00] Speaker B
And so, my fellow Americans, ask not.
```

It is an early version, for people who do not mind a terminal: there is no window to click in. It knows French and
English, and translates nothing. How well it does was measured on French only.

- **On Linux, you can install it from its source today**, as shown below. Ready-made packages for Linux and Windows,
  version 0.2.0, will come on the [Releases page](https://github.com/fhamonic/local_transcribe/releases).
- **On Windows, wait for the package.** It is built, but has not run on a real Windows yet. It will not be signed, so
  Windows will warn you when you start it.
- It has run on one graphics card, an AMD Radeon RX 7900 GRE, and on the processor alone. Other cards, NVIDIA's and
  Intel's among them, should work, but nobody has tried:
  [tell us](https://github.com/fhamonic/local_transcribe/issues).

## What you need

A PC with an Intel or AMD processor, and Linux: it was tried on Ubuntu 22.04, 24.04 and 26.04 and on Debian 13, and
should run on Debian 12, Fedora 36 and later ones. A graphics card makes it faster, but you can do without:

| | With a graphics card | Without |
|---|---|---|
| Writing down a 12-minute video | 1 min 30 s, on a Radeon RX 7900 GRE | 3 min 15 s, on an 8-core Ryzen 7 7800X3D, with a smaller model |
| Finding who speaks, for an hour of video | 7 s more | 90 s more |
| Memory of the card | about 4.7 GB, or 1.4 GB with the smaller model | |
| Download, at the first run | 3.2 GB | 1 GB |

Finding who speaks also takes memory of the computer itself: under 1 GB for most videos, about 8 GB for one of several
hours. The program takes 0.4 GB of disk.

## Install it on Linux

On Ubuntu and Debian, paste these lines in a terminal. Elsewhere, install the same programs your system's way. An NVIDIA
card also needs NVIDIA's own driver.

```sh
sudo apt update && sudo apt install git curl python3-venv ffmpeg libvulkan1 mesa-vulkan-drivers
```

Then the program, and the two engines it uses: whisper-server, which writes down the words, and NVIDIA's nemo-speech,
which finds who speaks. The two `sha256sum` lines must answer `OK`.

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

The program stays in this new folder, `local_transcribe`: do not move it afterwards. Ubuntu 26.04's Python is too new
for one part, `onnxruntime`: you will see an error about it. Everything works there except recognising people by their
voice.

## Your first subtitles

In the same terminal, try it on the test file above. `devices` says whether it can use your graphics card. The first
run downloads the models; if it is cut, the same command goes on from there.

```sh
local-transcribe devices
cp core/tests/fixtures/two_voices.mp3 .
local-transcribe two_voices.mp3
cat two_voices.mp3.transcript/two_voices.srt
```

Then on a video of yours, from any terminal: `local-transcribe ~/Videos/talk.mp4`.

The results are in a new folder next to the video, `talk.mp4.transcript`: the subtitles in `talk.srt`, the text in
`talk.txt`. Read them before you publish them: it makes mistakes, in the words and in who says them. The other files
there are for the next run: the same command again takes a few seconds, and does again only what changed. It keeps the
subtitles that you corrected by hand.

If it takes the wrong language, add `--language fr` or `--language en`. For a quick first pass, or a card with little
memory, add `--model large-v3-turbo-q8_0`: three times faster on the card above, with 1.4 GB of its memory. How many
more mistakes it makes is not known.

## Give the speakers their names

The subtitles call them Speaker A, Speaker B and so on. To write Alice for speaker B:

```sh
local-transcribe name ~/Videos/talk.mp4.transcript B Alice
```

With `--register` at the end, it also remembers Alice's voice: in your next videos where several people speak, it
writes her name by itself, or asks you when it is not sure. The voices stay on your computer. A voice identifies a
person, like a fingerprint: ask them first. `local-transcribe voices list` shows the people it knows, and
`local-transcribe voices remove Alice` forgets her.

## Settings, and names spelt right

`local-transcribe settings` writes a file where you can change the language, the length of the lines and more, for every
video. It explains each setting. A profile does the same for one kind of video. For a podcast, say:

1. `local-transcribe settings --profile podcast` writes the profile's file, and says where.
2. Open it, and turn the line `# prompt = ""` into `prompt = "Quibbix, Trellum, Zorblat"`, with your podcast's names.
3. `local-transcribe ~/Videos/talk.mp4 --profile podcast` uses it.

This prompt helps it spell the names, **at a cost**: it can make Whisper, the model that writes down the words, skip
some speech, or write the prompt's own words where something else was said. So give names, not sentences, read the
subtitles before you publish them, and do without a prompt when every word matters.

## If something goes wrong

| It says | What to do |
|---|---|
| `no discrete GPU` | It found no graphics card, and uses the processor. If you have one, install its driver and run `local-transcribe devices` again |
| `no GPU works` | Your card may lack memory: add `--model large-v3-turbo-q8_0` |
| `whisper-server not found`, or `nemo-speech is not installed` | In the `local_transcribe` folder, paste the install lines again, from the first `curl` |
| `ffmpeg not found`, or `ffprobe not found` | `sudo apt install ffmpeg` |
| `invalid choice`, then the path of your video | There is no file there: check the path. A name with spaces goes in quotes: `~/Videos/"my talk.mp4"` |

For the rest, [open an issue](https://github.com/fhamonic/local_transcribe/issues). Send what
`local-transcribe --version` and `local-transcribe devices` print, the last lines on the screen, and
`logs/attempt0/whisper-server.log` from the video's `.transcript` folder. Everybody can read an issue, and these hold
the names of your folders and files, your user name among them: replace them first. **Never send** the `.transcript`
folder itself, the subtitles, the text or `audio.wav`: they are what was said. Never send the `voices` folder: voices
identify people.

## Remove it

Your `.transcript` folders stay next to your videos. Where nothing could be written there, they are in
`~/.local/share/local-transcribe/projects`: take them out first. These lines remove the rest, voices and models too, if
you ran the install lines in your home folder:

```sh
sudo rm /usr/local/bin/local-transcribe
rm -rf ~/.local/share/local-transcribe ~/local_transcribe
```

## More

- [Every command, file and setting](docs/cli.md).
- [For developers](docs/development.md): the tests, the code, and running it from source on Windows.
- [The plan](PLAN.md): what comes next, and the measurements behind the choices.
- The code is under the [Apache License 2.0](LICENSE). The engines and the models have their own licences.
