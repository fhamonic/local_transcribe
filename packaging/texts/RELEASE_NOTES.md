Local transcription with word times and speakers: a video or audio file in, subtitles and a text out, on your own
computer. It is an early version, for people who do not mind a terminal.

**Windows 10 (22H2) and 11, on x64**
1. Download `local-transcribe-{version}-windows-x64.zip`. You can check it first: see below.
2. Right-click it, Properties, tick **Unblock** at the bottom if it is there, OK. Then right-click it, **Extract All**.
3. Open the new folder, then the one inside it, and drop a video on `local-transcribe.exe`. The subtitles and the text
   go into a folder next to the video.

The program is not signed. Windows may say "Windows protected your PC": **More info**, then **Run anyway**. Where Smart
App Control is on, it cannot run.

The Windows zip of version 0.2.0 was tried on one computer, with Windows 11 (25H2, then 26H2) and an AMD Radeon RX 7900
GRE, on sound files and on a video; and, with a short sound file, on Windows Server 2022 and 2025 without a graphics
card, with Microsoft's Visual C++ runtime and without it (the zip holds its own copy). The download of the models was
tried for the 1 GB that a computer without a graphics card takes. Not tried: the 3.2 GB that one with a card takes,
Windows 10, and an NVIDIA or Intel card.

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
```
The Linux archive was tried on Ubuntu 22.04 and, without a graphics card, on 24.04 and 26.04.

The first run downloads the models: about 3.2 GB with a graphics card, 1 GB without. `README.txt`, in each archive, says
what else is needed, what to send with a report, and how to remove it all.

`SHA256SUMS` gives the sha256 of every file here. The Windows zip holds an ffmpeg that is under the GNU Lesser General
Public License, version 2.1 or later. Its source is here too: the `FFmpeg-`, `soxr-`, `zlib-` and `mingw-w64_` archives,
with `Dockerfile`, `build.sh` and `sources.sha256`, which build it. You do not need them to run anything.
