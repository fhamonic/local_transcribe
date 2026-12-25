local-transcribe {version}, for Linux on x86-64

A video or audio file in; subtitles and a text with the speakers' names out. It runs on your own computer: your files
are not sent anywhere. It has a command for the terminal, local-transcribe, and a window, local-transcribe-gui.


WHAT YOU NEED

- glibc 2.34 and the C++ library of GCC 12, or newer: Ubuntu 22.04, Debian 12, Fedora 36 and later. Version 0.3.0 was
  tried on Ubuntu 22.04; version 0.2.0 also, without a graphics card, on 24.04 and 26.04. RHEL 9 and its relatives are
  too old.
- ffmpeg, the Vulkan loader and a Vulkan driver for your graphics card. On Ubuntu and Debian, for AMD and Intel cards:

    sudo apt install ffmpeg libvulkan1 mesa-vulkan-drivers

  NVIDIA's own driver brings its Vulkan driver. Without a graphics card it runs on the processor, more slowly, and
  still needs ffmpeg and libvulkan1.
- For the window, a desktop, on X11 or on Wayland, and these libraries, some of which a desktop already has:

    sudo apt install libegl1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 \
        libxcb-util1 libxcb-xkb1 libxkbcommon-x11-0

- Video memory: about 4.7 GB. With less, take a smaller model, for 1.4 GB, as STARTING IT shows.
- Disk space: 0.4 GB for this folder, and up to 3.5 GB for the models, which are downloaded at the first run.

The window is new in this version. Its package was tried on Ubuntu 22.04 with these libraries, on an X11 server and a
Wayland compositor that have no screen (Xvfb and Weston): it opened and played a video. On a desktop with a screen, the
window was tried from its source, not from this package.


STARTING IT

In a terminal, from this folder; talk.mp4 stands for the path of your video:

  ./local-transcribe talk.mp4
  ./local-transcribe talk.mp4 --model large-v3-turbo-q8_0       with less than 4.7 GB of video memory

The subtitles and the text are in a folder next to the video, named after it: talk.mp4.transcript. Where nothing can be
written next to the video, that folder is in ~/.local/share/local-transcribe/projects. The same command again reuses
what is done.

To have it as a command everywhere, from this folder, if ~/.local/bin is on your PATH:

  ln -s "$PWD/local-transcribe" ~/.local/bin/


THE WINDOW

  ./local-transcribe-gui

Open a video or a folder, or drop them on the window. Choose a profile, then Transcribe: the bar at the bottom shows
what is being done. Then the voices are on the timeline under the video, each in its colour, and in a table where you
give each its name. "Read the text" opens what was said: to read it, to correct a word in it, and to copy it.

It makes the same .transcript folders as the command, with the same settings and the same models. If the window does
not come, start it from a terminal: it says there what is missing.


COMMANDS

VIDEO is the path of a video, PROJECT that of its .transcript folder. From this folder, write ./local-transcribe.

  local-transcribe transcribe VIDEO       the same as local-transcribe VIDEO
  local-transcribe devices                the graphics cards it can use
  local-transcribe settings               writes a file of settings to edit
  local-transcribe settings --profile X   the same for a kind of video: then transcribe VIDEO --profile X
  local-transcribe name PROJECT B NAME    gives speaker B their name
  local-transcribe voices list            the people it knows by voice
  local-transcribe COMMAND --help         every option of a command

To write Quibbix in the subtitles and the text for the speaker they call B:

  ./local-transcribe name talk.mp4.transcript B Quibbix


REPORTING A PROBLEM

Send, in this order: what `local-transcribe --version` prints; what `local-transcribe devices` prints; the last lines
on the screen; and, from the video's .transcript folder, logs/attempt0/whisper-server.log. For the window, start it
from a terminal and send what it prints there.

These show your user name, the names of your folders and files, and sometimes those of the people who speak or of your
prompt: replace them first. Never send the .transcript folder itself, the subtitles, the text or audio.wav: they are
what was said. Never send the voice library (the voices folder): voices identify people.


REMOVING IT

First take out of ~/.local/share/local-transcribe/projects the transcripts you keep, if that folder is there: those of
the videos that nothing could be written next to. The other .transcript folders stay next to your videos.

Then delete this folder, the link in ~/.local/bin if you made it, and ~/.local/share/local-transcribe, which holds the
models, the voice library and the settings.


LICENCES

licences/ holds the licences and the notices of what is in this folder. bundle.json lists every component with its
version, and every file with its sha256.

The window is drawn by Qt, which is in this folder with Qt for Python and the FFmpeg that Qt plays a video with. They
are free software, here under the GNU Lesser General Public License, version 3 for Qt and version 2.1 or later for
that FFmpeg. licences/qt/SOURCES.txt says where their source is, and how to put a Qt of your own in their place.
