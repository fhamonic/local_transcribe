local-transcribe {version}, for Linux on x86-64

A video or audio file in; subtitles and a text with the speakers' names out. It runs on your own computer: your files
are not sent anywhere.


WHAT YOU NEED

- glibc 2.34 and the C++ library of GCC 12, or newer: Ubuntu 22.04, Debian 12, Fedora 36 and later. It was tried on
  Ubuntu 22.04 only. RHEL 9 and its relatives are too old.
- ffmpeg, the Vulkan loader and a Vulkan driver for your graphics card. On Ubuntu and Debian, for AMD and Intel cards:

    sudo apt install ffmpeg libvulkan1 mesa-vulkan-drivers

  NVIDIA's own driver brings its Vulkan driver. Without a graphics card it runs on the processor, more slowly, and
  still needs ffmpeg and libvulkan1.
- Video memory: about 4.7 GB. With less, add --model large-v3-turbo-q8_0, which takes 1.4 GB.
- Disk space: 0.3 GB for this folder, and up to 3.5 GB for the models, which are downloaded at the first run.


STARTING IT

  ./local-transcribe talk.mp4

The subtitles and the text are in a folder next to the video, named after it: talk.mp4.transcript. The same command
again reuses what is done.

To have it as a command everywhere, from this folder, if ~/.local/bin is on your PATH:

  ln -s "$PWD/local-transcribe" ~/.local/bin/


COMMANDS

  local-transcribe transcribe VIDEO       the same as local-transcribe VIDEO, with options
  local-transcribe devices                the graphics cards it can use
  local-transcribe settings               writes a file of settings to edit
  local-transcribe name PROJECT B NAME    gives speaker B their name
  local-transcribe voices list            the people it knows by voice
  local-transcribe COMMAND --help         every option of a command


REPORTING A PROBLEM

Send, in this order: what `local-transcribe --version` prints; what `local-transcribe devices` prints; the last lines
on the screen; and, from the video's .transcript folder, logs/attempt0/whisper-server.log.

These hold the names of your folders and files, your user name among them: replace them first. Never send the
.transcript folder itself, the subtitles, the text or audio.wav: they are what was said. Never send the voice library
(the voices folder): voices identify people.


REMOVING IT

Delete this folder, then ~/.local/share/local-transcribe, which holds the models, the voice library and the settings.
The .transcript folders stay next to your videos.


LICENCES

licences/ holds those of everything in this folder. bundle.json lists every component with its version, and every file
with its sha256.
