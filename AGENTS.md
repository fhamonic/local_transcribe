# Instructions for AI agents

local-transcribe makes subtitles and a text with the speakers' names from a video, on the user's own computer. This
repository is public: whatever is committed and pushed is published.

## Read first

- [docs/maintenance.md](docs/maintenance.md): the recurring jobs, and what must change with each.
- [docs/development.md](docs/development.md): installing it from source, the engines, the tests.
- [docs/architecture.md](docs/architecture.md): the core's modules, the rules of their imports and of the tests'
  patches.
- For the window, [gui/README.md](gui/README.md); for the packages, [packaging/README.md](packaging/README.md); for
  Windows, [tests/windows/WINDOWS_TEST.md](tests/windows/WINDOWS_TEST.md); for why things are as they are, and their
  status, [PLAN.md](PLAN.md).

## Ask the maintainer first

- Before any `git push`, and before anything that changes GitHub: a release, a tag, an uploaded file, a workflow run.
- Before handing out any binary: an engine, a package, a model, Microsoft's DLLs.
- Before changing a licence, the terms in `packaging/licences/`, or what a release says was tried.

## Never in a tracked file

- A recording, a transcript or subtitles, a voiceprint, a model file, a built program or library.
- A recording's id, title or channel, a home path, the name of a computer or of an account on it, a disk's name, a
  token, a cookie.
- A person's name, except as the author of code or data, in a licence text or in an address such as a GitHub
  repository's. Tests, examples and documents use invented names: Zorblat, Quibbix, Trellum.

The public-domain speeches of `core/tests/fixtures/` (its README.md), and the files made from them, are the exception.
Commit messages are published too. Private material belongs in the ignored `local/` folder. Never open or print a
`*.token` file or a cookies file.

## When changing the code

- Run the unit tests from `core/` before calling a change done: `../.venv/bin/python -m pytest -m "not engine"`. The
  engine tests need the engines and the models (docs/development.md).
- Follow the layer rules and the patch-point rule of docs/architecture.md; `core/tests/test_layers.py` checks them.
- After a change to the window, run its tests too, from `gui/`: `../.venv/bin/python -m pytest`. A change to an event
  or to `pipeline.open_project` changes the window with it (docs/maintenance.md).
- Change `core/tests/golden/` only on purpose, with `LT_WRITE_GOLDEN=1` and an ffmpeg that decodes as core.yml's
  does (docs/maintenance.md), and say why.
- A test added, removed, or skipping on Windows changes the predicted Windows counts. Run the count of
  docs/maintenance.md, and change in the same commit `ExpectUnit` in `tests/windows/run_windows_tests.ps1`, step 4 of
  WINDOWS_TEST.md's section 7, and the last line **Tests** in PLAN.md's section 9. A new way of skipping on Windows
  goes into `core/tests/tools/wincount.py` too.
- `.ps1` files stay ASCII.
- A tunable value goes in `core/src/local_transcribe/settings.toml`, with what it does, why, and when to change it;
  one of the window in `gui/src/local_transcribe_gui/window.toml`.
- A wording the window shows goes in every file of `gui/src/local_transcribe_gui/languages/`, under the same key,
  never in the code.
- docs/cli.md changes with any command, option, setting, variable, file or exit code.
- `docs/spikes/` is a record of what ran: leave it as it is.

## When writing texts

- Say only what was tried. What did not run on a system or a card "should work", or is said not to be tried.
  README.md, `packaging/texts/RELEASE_NOTES.md` and the packages' `README-*.txt` say it alike. The texts of the
  packages change before their build, the README's links to a version after its release (docs/maintenance.md).
- Texts for users use plain, short words, and say what to do. New prose is wrapped at 120 characters, tables and long
  addresses apart; PLAN.md and WINDOWS_TEST.md keep a paragraph on one line.

## When reporting

- Say what you ran and what it printed. Name what you could not verify. A change that touches Windows needs the
  maintainer's Windows session: GitHub's Windows Server runs only some of its checks.
- A commit's first line says what changes, as an order; the lines below it say why.
