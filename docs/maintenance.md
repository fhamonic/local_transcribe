# Maintaining local-transcribe

For whoever keeps the tool working and puts out its versions, alone or with AI agents. It says what each recurring job
involves, what must change with it, and where its full procedure is. The procedures themselves stay where they are:

- [development.md](development.md): installing it from source, the engines, the tests and the tools;
- [architecture.md](architecture.md): the core's modules, and the rules of their imports and of the tests' patches;
- [cli.md](cli.md): what a user can type, set and get back;
- [packaging/README.md](../packaging/README.md): building the packages, changing their inputs, handing them out;
- [tests/windows/WINDOWS_TEST.md](../tests/windows/WINDOWS_TEST.md): the checks on Windows, and their results;
- [PLAN.md](../PLAN.md): the evidence behind each choice (section 3), the status (section 9), the decisions (section
  10), and what nobody has verified (section 11);
- [AGENTS.md](../AGENTS.md): the rules an AI agent follows here.

## What there is to maintain

| Part | Where it is pinned | What its change costs |
|---|---|---|
| The core, in Python | [core/](../core/) | the tests; on Windows, a session for what runs differently there |
| The window, in Qt for Python | [gui/](../gui/), PySide6's version in its `pyproject.toml`; for the packages, the two requirements files and [bundle.lock.toml](../packaging/bundle.lock.toml), which lists the files of Qt that are kept | its tests, a try on a screen, and a new build of the packages |
| whisper-server, built from whisper.cpp | `WHISPER_SHA` in [whisper-vulkan.yml](../.github/workflows/whisper-vulkan.yml), the archives in [bundle.lock.toml](../packaging/bundle.lock.toml) | every user's projects are transcribed again |
| nemo-speech, NVIDIA's release | [bundle.lock.toml](../packaging/bundle.lock.toml) | every user's projects find their speakers again |
| ffmpeg: built here for Windows, the system's on Linux | [bundle.lock.toml](../packaging/bundle.lock.toml), [packaging/ffmpeg/](../packaging/ffmpeg/) | the audio is extracted again; the rest too where its samples differ |
| Python, the wheels, Microsoft's DLLs (Windows only) | [bundle.lock.toml](../packaging/bundle.lock.toml), `requirements-linux.lock`, `requirements-win.lock` | a new build of the packages that hold them |
| The models | [models.json](../core/src/local_transcribe/models.json) | the work that uses that model is done again |
| The packages | [packaging/](../packaging/) | a new version: a version is given out once |

Some of what a release needs is not in the repository, and exists only with whoever builds it:

- Windows' whisper-server zip, which is published nowhere on its own: keep copies of it, since a new build of it would
  make every Windows project transcribed again (packaging/README.md, "whisper-server's builds");
- a Visual Studio licence, to hand out Microsoft's DLLs in the Windows package;
- a Python that the build and the smoke test take: build_bundle.py asks for 3.11 or newer, smoke_test.py for 3.10.12,
  3.11.4 or newer;
- a Windows PC with a graphics card, a folder that it and the Linux computer both read, and in it the files of
  WINDOWS_TEST.md's section 1: the models can be downloaded again, the 12-minute sample cannot;
- the Windows package last tried on Windows, or at least its `bundle.json`, to compare a new build with;
- any list of private names and ids to check a push against: no tracked file may hold one.

## Rules for every change

- **The repository is public: every push publishes,** the commit messages too. No tracked file holds a recording, a
  transcript or subtitles, a voiceprint, a model file, a built program or library, a token or a cookie; nor a
  recording's id, title or channel, a home path, the name of a computer or of an account on it, or a disk's name. The
  public-domain speeches of [core/tests/fixtures/](../core/tests/fixtures/README.md), and the files made from them, are
  the exception. A person is named only as the author of code or data, in a licence text or an address: tests, examples
  and documents use invented names, such as Zorblat, Quibbix or Trellum. Private material goes in the ignored `local/`
  folder. Before a push, read what it adds: `git log origin/main..HEAD` and `git diff origin/main..HEAD`.
- **Others' binaries go out only on purpose.** A release, an uploaded file or a workflow's artifact hands out the code
  of others under their licences. Microsoft's DLLs go out only inside the Windows package (packaging/README.md,
  "Microsoft's files in the Windows bundle"). A workflow run in this public repository keeps no Windows build of
  whisper-server.
- **A text says what was tried, and nothing more.** README.md, the release notes and each package's `README.txt` say on
  which systems and cards a version was tried. What was not run there "should work", or is said not to be tried.
- **A tunable value goes in [settings.toml](../core/src/local_transcribe/settings.toml)**, with what it does, why it has
  its value, and when a video may want another; [cli.md](cli.md) shows how a user changes it. One of the window goes
  in its own file ("A change to the window").
- **main moves forward to a branch** once [core.yml](../.github/workflows/core.yml) passes there.
- **A commit's first line says what changes, as an order:** "Refuse a path too long for Windows first". The lines below
  it say why.
- **New prose is wrapped at 120 characters,** tables and long addresses apart. PLAN.md and WINDOWS_TEST.md keep a
  paragraph on one line.

## The recurring jobs

### A change to the core

1. The tests, from `core/`, as [development.md](development.md#tests) shows: the unit tests at every change, the engine
   tests when a change touches an engine. [test_layers.py](../core/tests/test_layers.py) checks the rules of
   [architecture.md](architecture.md).
2. A change of what a run writes fails [test_golden.py](../core/tests/test_golden.py). If the change is wanted, run it
   with `LT_WRITE_GOLDEN=1`: it writes `core/tests/golden/` again, and fails on purpose. Read that diff, then run the
   tests again without the variable. Run them without it first, too: if this computer's ffmpeg decodes
   `two_voices.mp3` into other samples than the golden files hold, the test says so, and the files must be written
   where ffmpeg is that of core.yml, Ubuntu 22.04's 4.4.2. Written with another one, they pass here and fail there.
3. A test added or removed, or one that skips on Windows, changes the counts that the Windows run expects. From `core/`:

   ```sh
   PYTHONPATH=tests/tools ../.venv/bin/python -m pytest -q -p no:cacheprovider -p wincount --co
   ```

   It prints `WINCOUNT {...}`. Write the new counts, in the same commit, in `ExpectUnit` of
   [run_windows_tests.ps1](../tests/windows/run_windows_tests.ps1), in step 4 of WINDOWS_TEST.md's section 7, and in
   the last line **Tests** of PLAN.md's section 9. core.yml fails when the first two differ from the prediction; nothing
   checks the third.
   - A new reason in a `skipif` stops the count until [wincount.py](../core/tests/tools/wincount.py) knows it: in its
     list of reasons that skip on Windows, or in that of those that do not. One that skips there goes into the list of
     reasons of step 4 too.
   - A new fixture that skips on Windows, or a skip decided inside a test, counts as passed until wincount.py lists it:
     Linux stays green, and only a run on Windows shows it.
   - An engine test added or removed changes `ExpectEngine` and step 5 the same way, by hand.
4. A new command, option, setting, variable, file or exit code goes into [cli.md](cli.md), and into the README if a user
   meets it.
5. What runs differently on Windows needs a Windows session (below): paths and their length, processes and consoles, the
   code page, DLLs, the launcher. core.yml's Windows job, run by hand from the repository's Actions, measures the unit
   tests' counts there, on GitHub's Windows Server.

The `.ps1` files stay ASCII: Windows PowerShell 5.1 reads a file without a byte order mark in the ANSI code page.
core.yml checks it.

### A change to the window

1. Its tests, from `gui/`: `../.venv/bin/python -m pytest`. They need no screen and no engine. No workflow runs them
   at a push: package-cli.yml runs them before a release, with a package's own Qt. They are not in the Windows counts.
2. The tests stand in for the core's runs and for the screen. A change to the player, to a drop or to what a run shows
   is tried on a screen too, with the engines, and [gui/README.md](../gui/README.md) says what was tried.
3. The window reads the core through the facade, and a run through its events ([cli.md](cli.md#events)): a change
   to `pipeline.open_project`, to an event, or to the first words of a message that opens a step (`runs.py`) changes
   the window with it. So does a change to what it writes with: `profiles.write`, `profiles.set_spelling`.
4. What the window shows is in [gui/src/local_transcribe_gui/languages/](../gui/src/local_transcribe_gui/languages/),
   one file a language, and the code names its key: `t("run.stop")`. A wording added or changed goes into every
   file, under the same key and with the same places in braces. `test_texts.py` checks the keys, the places, and
   that the code holds no two words in a row of its own; a single word left in the code escapes it, and so does the
   translation: someone who reads the language reads the new wording, on a picture of the window, where a word
   longer than the English one may be cut.
5. A value of the window to tune goes in its
   [window.toml](../gui/src/local_transcribe_gui/window.toml), with what it does and when to change it, and its range
   in `window_settings.py`; [gui/README.md](../gui/README.md#its-settings) lists it.
6. On Windows the window has run from a package alone, on one computer (WINDOWS_TEST.md, section 8.13): a change that
   Windows may take another way needs those checks again. The packages hold it with the part of Qt that it loads, and no
   more. A module of Qt that the window newly imports, or a plugin that it newly needs, joins the lists of the lock
   file, with its licence read first; a new language needs Qt's own words for it there
   ([packaging/README.md](../packaging/README.md#qt)). Its version is the core's: the build of the packages stops when
   they differ.

### A model

[models.json](../core/src/local_transcribe/models.json) gives each model its file, its address (at a fixed revision
where the host allows it), its size and sha256, and its licence; a Whisper model also its `dtw` preset, and
`licence_file` names a text that must come along, in
[core/src/local_transcribe/licences/](../core/src/local_transcribe/licences/). The build fills the packages'
`licences/models/README.txt` from models.json; its own sentences, in
[packaging/licences/models/README.txt](../packaging/licences/models/README.txt), name the licence files. With a model,
change also the README's section "The AI models it uses", and for a Whisper model the list of `--model` in
[cli.md](cli.md#transcribe).

### An engine, or another input of the packages

[packaging/README.md](../packaging/README.md#changing-an-input) has the steps, with those for whisper-server's builds
and for ffmpeg. What else changes with them:

- **whisper.cpp at a new commit:** `WHISPER_SHA` in whisper-vulkan.yml, the notices in
  [packaging/licences/whisper.cpp/](../packaging/licences/whisper.cpp/), Linux's build as a new release of this
  repository, `engines-<commit>`, and the install from source in the README and in [development.md](development.md).
  The Windows build comes from a run in a private copy of the repository.
- **nemo-speech:** the lock file, with its list of the DLLs beside it on Windows under `[windows]`, the licences of
  [packaging/licences/](../packaging/licences/), and the install from source in the README and in development.md.
- **Qt for Python:** the version in `gui/pyproject.toml`, the two requirements files, and in the lock file the lists of
  what is kept and the archives of its source; then the notices and SOURCES.txt of
  [packaging/licences/qt/](../packaging/licences/qt/). [packaging/README.md](../packaging/README.md#qt) has the steps.
- Then `git grep -n` the old version or commit, and read each place: WINDOWS_TEST.md and run_windows_tests.ps1 name the
  engines' files, and the tests' stand-ins, [fake_whisper_server.py](../core/tests/fake_whisper_server.py) and
  [fake_nemo_speech.py](../core/tests/fake_nemo_speech.py), copy what that version does. What says what happened with
  an earlier version stays.
- Then a Windows session, a new version of both packages, and a line in PLAN.md's section 9.

### Before a release

- FFmpeg's security fixes, at <https://ffmpeg.org/security.html>: for the ffmpeg built here, and for the one inside
  Qt's package, which changes only with Qt's version.
- A newer package of Microsoft's runtime: winget's public manifests of `Microsoft.VCRedist.2015+.x64`.
- PLAN.md's section 11: what a release would claim, and nobody has verified.

### A release

[packaging/README.md](../packaging/README.md#handing-them-out) gives the commands. In this order:

1. **The version.** It is the core's `__version__`, in
   [core/src/local_transcribe/\_\_init\_\_.py](../core/src/local_transcribe/__init__.py), and the window's, in
   [gui/src/local_transcribe_gui/\_\_init\_\_.py](../gui/src/local_transcribe_gui/__init__.py), which must be the
   same. `git grep -n` with the old version finds the other places: change those that name the coming version, such as
   the zip's name in WINDOWS_TEST.md, and leave those that tell what an earlier one did. The golden files record the
   version: write them again (above). Commit, then build, with every input in the downloads folder: the build stops at
   the launchers, and gives their two new sha256 (packaging/README.md, "A new version"). Write them with the version
   under `[launcher]` in the lock file, and commit again.
2. **Build and try.** Push, let core.yml pass, and build from that commit: build_bundle.py refuses changes that are not
   committed, and a release's files must come from a commit that GitHub has. Try Linux's package with smoke_test.py,
   and Windows' on Windows (below). Keep the Windows zip that was tried.
3. **Say what was tried.** Write it in [packaging/texts/](../packaging/texts/): the release notes, and each package's
   `README.txt`, which is inside the package. Commit, push, and build again. Compare the new Windows package with the
   one tried: `unzip -p <zip> '*/bundle.json'` for each, then a diff. If more than the commit and the sha256 of
   `README.txt` differs, try the new one on Windows again.
4. **The draft.** Make the draft release, and run [package-cli.yml](../.github/workflows/package-cli.yml) with its tag.
   If what it finds changes the texts, go back to step 3: a draft whose files must change is deleted and made again,
   from the same commit as its packages.
5. **Publish** the draft on its page. **A published release is never changed:** no file replaced, none deleted. A
   correction is a new version. The archives of ffmpeg's source, and of Qt's, stay beside the packages as long as
   they are there.
6. **Then point the README to the new version:** its links, the install of the Linux package, and whatever else names
   the version before, which `git grep -n` finds. Download every file without signing in to GitHub, and check it
   against `SHA256SUMS`.

### A Windows session

Needed for a change of what runs differently on Windows, for a new engine, and for a Windows package that differs from
the last one tried by more than its `README.txt` and its commit.

1. The shared folder keeps the files of WINDOWS_TEST.md's section 1 from one session to the next. Put in it `core.zip`,
   made with `git archive --format=zip <commit> core`, with its line in `SHA256SUMS.txt`, and run_windows_tests.ps1 and
   WINDOWS_TEST.md of the same commit (sections 0 and 1). For a change of the core, that is all: the script runs as
   section 0 says. For a package, add its zip with its line in `SHA256SUMS.txt`: the script runs with `-Bundle`
   (section 8.11), and section 8.12's checks are done by hand, their notes written in `results\byhand.txt`. The
   window's checks, of section 8.13, need `gui.zip` and a short video there too, and are written in
   `results\window_byhand.txt`. Write for whoever runs it which command to run, and which checks to do by hand.
2. On Windows, the script runs about 10 minutes; the checks by hand take more than an hour. The script writes
   `results\run-<date>-<time>\` in the shared folder; its `out\summary.txt` says `OK`, `CHECK` or `FAILED` for each
   step, with why.
3. Read every line that is not `OK` before trusting the others. A step can fail because of the script: say so, and
   correct the script.
4. Write the results down: a paragraph "On <date>" in WINDOWS_TEST.md, and the outcome in PLAN.md's section 9.

### A report from a user

The packages' `README.txt` asks for what `--version` and `devices` print, the last lines on the screen, and
`logs\attempt0\whisper-server.log`, with their names replaced. A fault of the speakers logs under `logs\diarize\`,
and a second attempt under `attempt1`. Never ask for a transcript, subtitles, `audio.wav` or the voice library. If a
report shows them anyway, or names and paths, edit them out of the issue. A fault seen on Windows alone needs a Windows
session to be called corrected.

## Where knowledge is kept

- A measurement goes into PLAN.md with its date and what it ran on; a decision into its section 10, with its reason.
- [docs/spikes/](spikes/) holds the probes of Milestone 0 as they ran: they are a record, and are not corrected.
- WINDOWS_TEST.md keeps what each Windows session saw.

## Working with AI agents

The rules an agent follows here are in [AGENTS.md](../AGENTS.md), at the repository's root. Claude Code reads
[CLAUDE.md](../CLAUDE.md), whose first line loads AGENTS.md; another agent that does not read AGENTS.md by itself must
be told to. AGENTS.md repeats this page's rules for every change: change both together.

What an agent does well here:

- a change to the core, with its tests, and the counts and texts that change with it;
- reading the results of a Windows session, or of a workflow on GitHub, and finding why a step failed;
- building the packages and comparing them with those already tried;
- reading a change again, as a second pair of eyes.

What a person decides, or does:

- every push, every release and every upload, and running a workflow on GitHub: an agent asks first;
- what is done on Windows by hand: an agent prepares the files and reads the results;
- licences and terms: Microsoft's, a model's, a new input's;
- what a recording says, and who speaks in it;
- whether something not tried is good enough to hand out.

To give an agent a job, name it and the section of this page that covers it; ask it to stop before any push or
release; ask it to show what it ran and what that printed, and to say what it could not verify. Two agents at work at
once each take a [git worktree](https://git-scm.com/docs/git-worktree) of their own; a new worktree has no `.venv` and
no `local/`, so make one there or name the existing one. For example:

> Update whisper.cpp to commit `<commit>`, as docs/maintenance.md says for an engine. Change and test everything that
> can be done on Linux, say what needs a Windows session, and stop before any push or release.

> Read the Windows results in `<folder>` against what tests/windows/WINDOWS_TEST.md expects. For each step that is not
> `OK`, say whether the program or the script is at fault, and what shows it.

Before a push, read the diff yourself: the texts for users above all, and every claim that something was tried, which
needs the log that shows it. An agent's "it works" is worth the command and the output it gives.

Claude Code can also be told to ask before some commands, whatever it is asked to do, by a `.claude/settings.json` in
the repository, which does not exist yet ([its documentation](https://code.claude.com/docs/en/permissions.md)):

```json
{
  "permissions": {
    "ask": ["Bash(git push *)", "Bash(gh release *)", "Bash(gh workflow run *)"]
  }
}
```

A rule matches the command as it is written: `git -C . push` escapes the first one. It is a net, not a lock. This
example follows the syntax of that page, and has not been tried here.
