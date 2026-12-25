Local transcription with word times and speakers: a video or audio file in, subtitles and a text out, on your own
computer. It is an early version. New in this one: a window, `local-transcribe-gui`, beside the command for the
terminal. It plays the video, shows who speaks on a timeline, and lets you name the voices and correct the text.

**Windows 10 (22H2) and 11, on x64**
1. Download `local-transcribe-{version}-windows-x64.zip`. You can check it first: see below.
2. Right-click it, Properties, tick **Unblock** at the bottom if it is there, OK. Then right-click it, **Extract All**.
3. Open the new folder, then the one inside it, and drop a video on `local-transcribe.exe`, or open
   `local-transcribe-gui.exe` for the window. The subtitles and the text go into a folder next to the video.

The program is not signed. Windows may say "Windows protected your PC": **More info**, then **Run anyway**. Where Smart
App Control is on, it cannot run.

The Windows zip of version 0.3.0 was tried on one computer, with Windows 11 26H2 and an AMD Radeon RX 7900 GRE: the
command on sound files, and the window on a short video. The zip of version 0.2.0 was tried on that computer too, with
Windows 11 25H2 then 26H2, on sound files and on a video; and, with a short sound file, on Windows Server 2022 and 2025
without a graphics card, with Microsoft's Visual C++ runtime and without it (the zip holds its own copy). The download
of the models was tried with version 0.2.0, for the 1 GB that a computer without a graphics card takes. Not tried: the
3.2 GB that one with a card takes, Windows 10, and an NVIDIA or Intel card. The window was tried on the first of these
computers, with Windows 11 26H2 and a screen at 100%; not on a Windows without the media features, nor at another scale
of the screen.

To check the zip before step 2, download `SHA256SUMS` into the same folder. There, hold Shift, right-click an empty
place, choose **Open PowerShell window here** or **Open in Terminal**, and paste this line. It shows the zip's name when
the zip is whole, and nothing when it is not:
```powershell
Select-String (Get-FileHash local-transcribe-{version}-windows-x64.zip).Hash SHA256SUMS
```

local-transcribe's own code is under the Apache License 2.0. The Windows zip also holds files of Microsoft's Visual C++
runtime, which are not under that licence. By using that zip, or by passing it on, you accept the terms for those files
in its `licences\microsoft\TERMS.txt`. If you do not accept them, do not use it.

**Linux, x86-64** (Ubuntu 22.04, Debian 12, Fedora 36 or later)
```sh
sha256sum -c --ignore-missing SHA256SUMS                    # once SHA256SUMS is beside the archive
sudo apt install ffmpeg libvulkan1 mesa-vulkan-drivers      # on Ubuntu and Debian; Fedora's packages have other names
tar -xzf local-transcribe-{version}-linux-x64.tar.gz
./local-transcribe-{version}-linux-x64/local-transcribe talk.mp4
./local-transcribe-{version}-linux-x64/local-transcribe-gui     # the window; README.txt lists the libraries it needs
```
The Linux archive of version 0.3.0 was tried on Ubuntu 22.04; that of version 0.2.0 also, without a graphics card, on
24.04 and 26.04. The window was tried from the archive on Ubuntu 22.04, on an X11 server and a Wayland compositor that
have no screen; on a desktop with a screen, from its source only.

The first run downloads the models: about 3.2 GB with a graphics card, 1 GB without. `README.txt`, in each archive, says
what else is needed, what to send with a report, and how to remove it all.

`SHA256SUMS` gives the sha256 of every file here. The Windows zip holds an ffmpeg that is under the GNU Lesser General
Public License, version 2.1 or later. Its source is here too: the `FFmpeg-`, `soxr-`, `zlib-1.3.2` and `mingw-w64_`
archives, with `Dockerfile`, `build.sh` and `sources.sha256`, which build it. Both archives hold Qt, which draws the
window, under the GNU Lesser General Public License, version 3, with Qt for Python and the FFmpeg that Qt plays a video
with. Their source is here as well: the `qt`, `pyside-setup-`, `ffmpeg-9.0.2` and `zlib-1.3.1` archives. `licences/qt`,
in each archive, says which is which. You do not need any of them to run anything.
