local-transcribe {version}, for Windows 10 (22H2) and 11 on x64 (an Intel or AMD processor)

A video or audio file in; subtitles and a text with the speakers' names out. It runs on your own computer: your files
are not sent anywhere. It has a program for the terminal, local-transcribe.exe, and a window, local-transcribe-gui.exe.


TERMS

local-transcribe's own code is under the Apache License 2.0. This package also holds files of Microsoft's Visual C++
runtime, which are not under that licence. By using this package, or by passing it on, you accept the terms for those
files in licences\microsoft\TERMS.txt. If you do not accept them, do not use this package.


WHAT YOU NEED

- A graphics card, with a current driver from its maker. Without one it should run on the processor, more slowly;
  without any graphics driver, it cannot tell who speaks.
  Video memory: about 4.7 GB. With less, take a smaller model, for 1.4 GB, as COMMANDS shows.
- Disk space: 0.4 GB for this folder, and up to 3.5 GB for the models, which are downloaded at the first run.
- For the window to play a video, the media features of Windows (Media Foundation). The N editions of Windows lack
  them until Microsoft's Media Feature Pack is installed.

Version 0.3.0 was tried on one computer, with Windows 11 26H2 and an AMD Radeon RX 7900 GRE: the command on sound files,
and the window on a short video. Version 0.2.0 was tried on that computer too, with Windows 11 25H2 then 26H2, on sound
files and on a video; and, with a short sound file, on Windows Server 2022 and 2025 without a graphics card, with
Microsoft's Visual C++ runtime and without it (this package holds its own copy). The download of the models was tried
with version 0.2.0, for the 1 GB that a computer without a graphics card takes. Not tried: the 3.2 GB that one with a
card takes, Windows 10, and an NVIDIA or Intel card.

The window is new in this version. It was tried on the first of these computers, with Windows 11 26H2 and a screen at
100%: it played a short video, transcribed it and corrected its text, with a voice named and kept. Not tried: a Windows
without the media features, and another scale of the screen.


STARTING IT

1. Extract the whole zip first: right-click it, Properties, tick Unblock at the bottom if it is there, OK; then
   right-click it, Extract All. It does not run from inside the zip.
2. Open the new folder, then the one inside it, and drop a video on local-transcribe.exe, one at a time. A window shows
   the progress and waits for Enter at the end.
3. The subtitles and the text are in a folder next to the video, named after it: talk.mp4.transcript. Where nothing can
   be written next to the video, that folder is in %LOCALAPPDATA%\local-transcribe\projects.

Dropping the same video again reuses what is done.


THE WINDOW

Open local-transcribe-gui.exe, in the same folder. Open a video or a folder, or drop them on the window. Choose a
profile, then Transcribe: the bar at the bottom shows what is being done. Then the voices are on the timeline under the
video, each in its colour, and in a table where you give each its name. "Read the text" opens what was said: to read
it, to correct a word in it, and to copy it.

It makes the same .transcript folders as local-transcribe.exe, with the same settings and the same models.

This program is not signed. The first time, Windows may say "Windows protected your PC": click More info, then Run
anyway. Where Smart App Control is on, Windows blocks unsigned programs, and this one cannot run. The page you took the
zip from says how to check that it is whole.


COMMANDS

In a terminal (PowerShell), from this folder. VIDEO is the path of a video, PROJECT that of its .transcript folder:

  .\local-transcribe.exe transcribe VIDEO       the same as dropping it
  .\local-transcribe.exe devices                the graphics cards it can use
  .\local-transcribe.exe settings               writes a file of settings to edit
  .\local-transcribe.exe settings --profile X   the same for a kind of video: then transcribe VIDEO --profile X
  .\local-transcribe.exe name PROJECT B NAME    gives speaker B their name
  .\local-transcribe.exe voices list            the people it knows by voice
  .\local-transcribe.exe COMMAND --help         every option of a command

With less than 4.7 GB of video memory; then, to write Quibbix for the speaker that the subtitles call B:

  .\local-transcribe.exe transcribe C:\Videos\talk.mp4 --model large-v3-turbo-q8_0
  .\local-transcribe.exe name C:\Videos\talk.mp4.transcript B Quibbix


REPORTING A PROBLEM

Send, in this order: what `.\local-transcribe.exe --version` prints; what `.\local-transcribe.exe devices` prints; the
last lines on the screen; and, from the video's .transcript folder, logs\attempt0\whisper-server.log.

If the window does not open, or closes at once, start it this way, in a terminal (PowerShell), from this folder, and
send what it prints:

  .\runtime\python\python.exe -I -B -m local_transcribe_gui

These show your Windows user name, the names of your folders and files, and sometimes those of the people who speak or
of your prompt: replace them first. Never send the .transcript folder itself, the subtitles, the text or audio.wav: they
are what was said. Never send the voice library (the voices folder): voices identify people.


REMOVING IT

First take out of %LOCALAPPDATA%\local-transcribe\projects the transcripts you keep, if that folder is there: those of
the videos that nothing could be written next to. The other .transcript folders stay next to your videos.

Then delete this folder, and %LOCALAPPDATA%\local-transcribe, which holds the models, the voice library and the
settings. Nothing is written in the registry.


LICENCES

licences\ holds the licences and the notices of what is in this folder, and says where the source of ffmpeg is.
bundle.json lists every component with its version, and every file with its sha256.

The window is drawn by Qt, which is in this folder with Qt for Python and the FFmpeg that Qt plays a video with. They
are free software, here under the GNU Lesser General Public License, version 3 for Qt and version 2.1 or later for
that FFmpeg. licences\qt\SOURCES.txt says where their source is, and how to put a Qt of your own in their place.
