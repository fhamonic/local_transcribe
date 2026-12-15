# The bundles of the command line

One archive for Linux and one for Windows, each holding its own Python, the core, whisper-server and nemo-speech (and
ffmpeg on Windows), so that a person has nothing to install but a graphics driver, and on Windows Microsoft's Visual C++
runtime.

| File | What it is |
|---|---|
| [bundle.lock.toml](bundle.lock.toml) | every input with its address and its sha256, what is left out of each, the licence texts, and the DLLs a Windows bundle may hold or need |
| [requirements-linux.lock](requirements-linux.lock), [requirements-win.lock](requirements-win.lock) | the wheels |
| [requirements-tests.lock](requirements-tests.lock) | pytest, for smoke_test.py |
| [build_bundle.py](build_bundle.py) | builds both bundles, on Linux |
| [smoke_test.py](smoke_test.py) | tries a bundle, on its own system |
| [launcher/](launcher/) | what the user starts: a shell script, and a small C program for Windows |
| [texts/](texts/) | each bundle's README.txt, and the release's text |
| [licences/](licences/) | the licence texts and notices that no input holds |

## Building

On x86-64 Linux, with Python 3.11 or newer, git, and the mingw-w64 of Ubuntu 22.04 for the Windows launcher
(another version gives a program with another sha256, which the build refuses):

```sh
sudo apt install git gcc-mingw-w64-x86-64
python3 packaging/build_bundle.py --downloads ../bundle-downloads --out dist
```

- `--downloads` is the folder that keeps the inputs, about 300 MB. A file already there is used when it has an input's
  sha256, whatever its name. The two whisper-server archives are assets of this repository's release `engines-140136e`:
  set `GITHUB_REPOSITORY` to `OWNER/NAME` to download them, or put them in the folder.
- It builds the commit checked out, and refuses uncommitted changes. Two builds of a commit give the same `SHA256SUMS`.
- Without a LICENSE file in the repository, nobody else may use a bundle, so it refuses to build one.
  `--for-own-tests` builds it all the same, and says in its `README.txt` and `bundle.json` that it is not to be passed
  on. With it, `--uncommitted` builds the tracked files as they are in the working tree (`git add` a new one first).

## Trying one

```sh
python3 packaging/smoke_test.py dist/local-transcribe-*-linux-x64.tar.gz --models ../models --work ../smoke
```

It takes the archive, unpacks it in a folder with a difficult name, and runs the commands, the unit tests and a
transcription on the CPU with what is in the bundle. The system must have what the bundle's `README.txt` asks for. The
first run downloads 1 GB of models into `--models`.

The workflow [package-cli.yml](../.github/workflows/package-cli.yml), started by hand, does both on clean machines, on
Linux and Windows.

## A new version

The version is the core's `__version__`. The Windows launcher has it written in, so its sha256 changes: build, and write
the one the build prints, with the version, under `[launcher]` of the lock file. A version is given out once: a bundle
that changes has a new one.

## Changing an input

1. Change its version, address, sha256 and size in the lock file, or its line in the two requirements files.
2. Build. It stops when a path to leave out is gone, when a licence text is missing, or when the Windows bundle needs a
   DLL, or holds a file of Microsoft's, that the lock file does not list. Read what changed before you change the list.
3. Look at what the build cannot see: libraries newly linked into an input, whose licences must come along; the version
   named in [licences/](licences/) for whisper.cpp, nemo-speech, the GCC runtime and kaldi-native-fbank. Python's
   archive leaves out the licences of the libraries linked into it: take `python/licenses/` of the same release's
   `pgo+lto-full` archive again, for [licences/python/](licences/python/).

Some inputs decide whether a user's earlier results are reused. A new whisper-server or nemo-speech, or one library more
or less beside it, makes every project transcribed or diarized again; a new ffmpeg makes the audio extracted again, and
the rest too where its samples differ.

### whisper-server's builds

[whisper-vulkan.yml](../.github/workflows/whisper-vulkan.yml) makes them, but a run's artifacts expire after 90 days:
the lock file takes them from a release of this repository. Every copy of whisper-server needs the notices of the code
it holds, so they go with it. From a folder that holds the two archives, checked against the lock file, and the two
texts of [licences/whisper.cpp/](licences/whisper.cpp/):

```sh
gh release create engines-140136e whisper-vulkan-linux-x64-140136e.tar.gz \
  whisper-vulkan-win-x64-140136e-no-vc-runtime.zip THIRD_PARTY_NOTICES.txt Apache-2.0.txt \
  --repo OWNER/NAME --target main --prerelease --title "whisper-server 140136e with Vulkan" --notes "Built from \
whisper.cpp 140136e by run 48129257156 of whisper-vulkan.yml. THIRD_PARTY_NOTICES.txt and Apache-2.0.txt belong to both \
archives. On Windows it needs Microsoft's Visual C++ Redistributable: https://aka.ms/vc14/vc_redist.x64.exe"
```

Published, not a draft: build_bundle.py downloads without signing in.

The Windows zip of 140136e is that of run 48129257156 less `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`,
`vcomp140.dll` and `VC_RUNTIME.txt`, taken out afterwards; its 17 other files kept their bytes. The workflow has left these
out since, but a new run is no replacement: the .exe and .dll files hold the time they were linked, so every project
made on Windows would be transcribed again.

### ffmpeg's builds

ffmpeg's builds are kept by their publisher for two years when they are the last of a month, and for two weeks
otherwise: take one of the first kind.

## What ffmpeg's DLLs lack before a Windows bundle is handed out

They hold, linked in, what some ninety repositories give (dav1d, libvpx, opus, FreeType, OpenSSL...), and the Rust crates
of rav1e and librsvg, at least 87. Many of their licences ask for their notice beside a binary. The bundle has ffmpeg's
own licences and the addresses of those sources, and no such notice. Either collect them, crates included, or take an
ffmpeg built with the few libraries the core needs: soxr and zlib. Until then the build stops without `--for-own-tests`
(`own_tests_only` in the lock file); Linux's bundle has no ffmpeg, and `--target linux-x64` builds it.

## What Windows bundles may hold of Microsoft's

The terms of Visual Studio let only its licensed users hand out the Visual C++ runtime's DLLs. The bundle holds those
that Python, numpy and NVIDIA ship in their own packages, as they ship them, and adds none: whisper-server's build
leaves them out, and the user installs Microsoft's own package. `[windows]` of the lock file lists them all.
