local-transcribe {version}, for Windows 10 (22H2) and 11, 64-bit

A video or audio file in; subtitles and a text with the speakers' names out. It runs on your own computer: your files
are not sent anywhere.


WHAT YOU NEED

- A graphics card, with a current driver from its maker. Without one it runs on the processor, more slowly.
  Video memory: about 4.7 GB. With less, add --model large-v3-turbo-q8_0, which takes 1.4 GB.
- Microsoft's Visual C++ Redistributable. Many computers have it. If it is missing, local-transcribe says so:
  install it from https://aka.ms/vc14/vc_redist.x64.exe
- Disk space: 0.5 GB for this folder, and up to 3.5 GB for the models, which are downloaded at the first run.


STARTING IT

1. Extract the whole zip first (right-click it, Extract All). It does not run from inside the zip.
2. Drop a video on local-transcribe.exe. A window shows the progress and waits for Enter at the end.
3. The subtitles and the text are in a folder next to the video, named after it: talk.mp4.transcript.

Dropping the same video again reuses what is done.

This program is not signed. The first time, Windows may say "Windows protected your PC": click More info, then Run
anyway. Where Smart App Control is on, Windows blocks unsigned programs, and this one cannot run. Before you run it,
you can compare the zip with the SHA256SUMS file of the page you took it from, in PowerShell:

  (Get-FileHash .\local-transcribe-{version}-windows-x64.zip).Hash


COMMANDS

In a terminal (PowerShell), from this folder:

  .\local-transcribe.exe transcribe VIDEO       the same as dropping it, with options
  .\local-transcribe.exe devices                the graphics cards it can use
  .\local-transcribe.exe settings               writes a file of settings to edit
  .\local-transcribe.exe name PROJECT B NAME    gives speaker B their name
  .\local-transcribe.exe voices list            the people it knows by voice
  .\local-transcribe.exe COMMAND --help         every option of a command


REPORTING A PROBLEM

Send, in this order: what `.\local-transcribe.exe --version` prints; what `.\local-transcribe.exe devices` prints; the
last lines on the screen; and, from the video's .transcript folder, logs\attempt0\whisper-server.log.

These hold the names of your folders and files, your Windows user name among them: replace them first. Never send the
.transcript folder itself, the subtitles, the text or audio.wav: they are what was said. Never send the voice library
(the voices folder): voices identify people.


REMOVING IT

Delete this folder, then %LOCALAPPDATA%\local-transcribe, which holds the models, the voice library and the settings.
Nothing is written in the registry. The .transcript folders stay next to your videos.


LICENCES

licences\ holds those of everything in this folder, and says where the source of ffmpeg is. bundle.json lists every
component with its version, and every file with its sha256.
