"""Command line: `local-transcribe transcribe VIDEO`, `local-transcribe devices`, `local-transcribe settings [VIDEO]`,
`local-transcribe profiles`, `local-transcribe name PROJECT [B ...]`, `local-transcribe voices list|add|rename|remove`,
and `local-transcribe VIDEO`, with transcribe's options or none, which is what a video dropped on the executable
gives."""
import argparse
import json
import os
import platform
import re
import sys
from pathlib import Path

from local_transcribe import (__version__, device_info, diarize, fileio, library, paths, pipeline, profiles, settings,
                              startup, vcruntime, whisper)
from local_transcribe.proc import EngineError

COMMANDS = ("transcribe", "devices", "settings", "profiles", "name", "voices")
CANCELLED = "cancelled"  # what a run stopped by Ctrl+C says, and the event it gives
EVENTS_HELP = ("for a program that starts this one: jsonl gives each message, the progress and the result as one JSON "
               "object a line on stdout, and no pause at the end")


class Console:
    """Messages on stderr, and one progress line rewritten in place until the next message ends it."""

    def __init__(self):
        self.stream = sys.stderr
        self.open = False

    def report(self, message: str = "") -> None:
        self.end_line()
        print(message, file=self.stream, flush=True)

    def progress(self, what: str, percent: float) -> None:
        print(f"\r{what}: {percent:.0f}%", end="", file=self.stream, flush=True)
        self.open = True

    def end_line(self) -> None:
        if self.open:
            print(file=self.stream, flush=True)
            self.open = False

    def done(self, **result) -> None:
        """A command's result: the messages have said it already."""


class Events(Console):
    """`--events jsonl`, for a program that starts this one and shows the run itself: what Console prints, as one JSON
    object a line on stdout, `event` saying which. In ASCII, every other character escaped: the pipe's code page then
    changes nothing."""

    def __init__(self):
        super().__init__()
        self.stream = sys.stdout

    def _send(self, event: str, **data) -> None:
        print(json.dumps({"event": event, **data}), file=self.stream, flush=True)

    def report(self, message: str = "") -> None:
        for event in ("warning", "error"):
            if message.startswith(f"{event}: "):
                return self._send(event, text=message[len(event) + 2:])
        if message == CANCELLED:
            return self._send(CANCELLED)
        self._send("message", text=message)

    def progress(self, what: str, percent: float) -> None:
        self._send("progress", what=what, percent=round(percent, 1))

    def done(self, **result) -> None:
        self._send("done", **result)


def device(text: str) -> str:
    if not re.fullmatch(r"auto|cpu|gpu:\d+", text):
        raise argparse.ArgumentTypeError(f"{text!r}: use auto, cpu or gpu:N")
    return text


def profile(text: str) -> str:
    # Empty, as a script's unset variable leaves it, it would be taken for profiles.NONE
    if not text.strip():
        raise argparse.ArgumentTypeError("a profile's name is wanted")
    return text


def _ms(text: str) -> int:
    """[[h:]m:]s[.fff] in milliseconds, minutes and seconds under 60 after a colon. Raises ValueError, saying how to
    write it."""
    parts = text.split(":")
    if not 1 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+", x) for x in parts[:-1]) or not re.fullmatch(
            r"\d+(\.\d{1,3})?", parts[-1]):
        raise ValueError("use start-end, each as [h:]m:ss or seconds, such as 1:02-1:15")
    if any(float(x) >= 60 for x in parts[1:]):
        raise ValueError("minutes and seconds after a colon must be under 60")
    whole = 0
    for part in parts[:-1]:
        whole = 60 * (whole + int(part))
    return round(1000 * (whole + float(parts[-1])))


def time_range(text: str) -> tuple[int, int]:
    """"1:02-1:15" as (62000, 75000) ms."""
    start, _, end = text.partition("-")
    try:
        a, b = _ms(start.strip()), _ms(end.strip())
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{text!r}: {e}")
    if a >= b:
        raise argparse.ArgumentTypeError(f"{text!r}: the end must come after the start")
    return a, b


def version() -> str:
    """What a report of a problem starts with: this core's version and what runs it; in a bundle, the commit and the
    components it was built from."""
    lines = [f"local-transcribe {__version__}", f"Python {platform.python_version()}, {platform.platform()}"]
    app = paths.app_dir()
    if app is not None:
        bundle = fileio.read_json(app / "bundle.json")
        lines.append(f"bundle {bundle.get('target')}, commit {bundle.get('commit')}"
                     + (", for its author's own tests only" if bundle.get("own_tests_only") else ""))
        lines += [f"{c['name']} {c['version']}" for c in bundle.get("components", [])]
    if vcruntime.system32() is not None:
        lines.append(vcruntime.described())
    return "\n".join(lines)


class ShowVersion(argparse.Action):
    """argparse's own `version` action would wrap the lines into a paragraph."""

    def __call__(self, p, namespace, values, option_string=None):
        print(version())
        p.exit()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="local-transcribe", description="Local transcription with word times.")
    p.add_argument("--version", action=ShowVersion, nargs=0, help="the versions of the program and of what it is "
                                                                  "made of, for a report of a problem")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transcribe", help="a video or audio file in, a project folder with subtitles out",
                       epilog="--prompt, --language, --model and --speakers count for this run alone: to keep a "
                              "choice, write it in a settings file or a profile.")
    t.add_argument("source", type=Path)
    t.add_argument("-o", "--out", type=Path, help="project folder (default: <file name>.transcript next to the "
                                                  "source, or in the app's data folder if the source's is read-only)")
    which = t.add_mutually_exclusive_group()
    which.add_argument("--profile", metavar="NAME", type=profile, help="take the settings of this profile, which the "
                                                                       "project then keeps for its later runs "
                                                                       "(local-transcribe profiles lists them)")
    which.add_argument("--no-profile", action="store_true", help="take no profile, and keep none")
    # Without a default, for what a settings file can say too: None then tells that the option is not given
    t.add_argument("--language", choices=["auto", *whisper.LANGUAGES],
                   help="the language spoken (default: the settings', auto unless they change it)")
    t.add_argument("--model", choices=["auto", *pipeline.whisper_models()],
                   help="the Whisper model (default: the settings', auto unless they change it)")
    t.add_argument("--device", default="auto", type=device,
                   help="auto, cpu, or gpu:N as `local-transcribe devices` lists them")
    t.add_argument("--prompt", metavar="TEXT", help="names and terms of the video, spelt right and separated by "
                                                    "commas, for Whisper to copy; it can make Whisper skip speech: see "
                                                    "transcribe.prompt in a settings file (--prompt= for none)")
    t.add_argument("--speakers", action=argparse.BooleanOptionalAction,
                   help="find who speaks when, with nemo-speech (default: the settings', on unless they change it)")
    t.add_argument("--whisper-server", help="path of the whisper-server binary")
    t.add_argument("--nemo-speech", help="path of the nemo-speech binary, which finds the speakers")
    t.add_argument("--models-dir", type=Path, help="where models are kept (default: the app's data folder)")
    t.add_argument("--events", choices=["jsonl"], help=EVENTS_HELP)
    t.add_argument("--redo", action="store_true", help="extract, transcribe and find the speakers again, even when "
                                                       "the project folder holds a result of the same audio, engine, "
                                                       "model and settings (on the CPU with --model auto, also one of "
                                                       "the GPU model, then replaced by the CPU model's); needed after "
                                                       "replacing the video with another file of the same name, size "
                                                       "and modification time")
    d = sub.add_parser("devices", help="the GPUs whisper-server can use, in the order --device gpu:N counts them, "
                                       "where speakers are found for each, and whether voiceprints can be made")
    d.add_argument("--whisper-server", help="path of the whisper-server binary")
    d.add_argument("--nemo-speech", help="path of the nemo-speech binary")
    s = sub.add_parser("settings", help="write a settings file to edit, for every video, for one, or for a kind of "
                                        "video (a profile), unless there is one already, and show the settings in "
                                        "effect and where each comes from")
    s.add_argument("source", nargs="?", type=Path, help="the video whose own settings file to write (default: the data "
                                                        "folder's, for every video)")
    s.add_argument("-o", "--out", type=Path, help="the video's project folder, as transcribe -o gives it")
    s.add_argument("--profile", metavar="NAME", type=profile, help="the profile to write, for the videos transcribed "
                                                                   "with transcribe --profile NAME")
    sub.add_parser("profiles", help="the profiles, settings for a kind of video, and what each one sets")
    n = sub.add_parser("name", help="name a project's speakers again with the voice library and your decisions, after "
                                    "the one given, and write its subtitles and text again")
    n.add_argument("project", type=Path, help="the project folder")
    n.add_argument("speaker", nargs="?", metavar="B", help="a speaker, by its letter as the subtitles show it, or its "
                                                           "label")
    n.add_argument("person", nargs="?", metavar="NAME", help="the speaker's name: a person of the voice library, or "
                                                             "any other name")
    n.add_argument("--register", action="store_true", help="also store the speaker's voiceprint in the voice library, "
                                                           "as a sample of NAME's voice, with their agreement; without "
                                                           "a speaker, that of every speaker named, as a sample of "
                                                           "their name's")
    n.add_argument("--same-person", action="store_true", help="with --register: store it even when it does not sound "
                                                              "like NAME's other samples")
    n.add_argument("--not", dest="refuse", metavar="NAME", help="NAME, a person of the voice library, is never "
                                                                "proposed for the speaker")
    n.add_argument("--unnamed", action="store_true", help="the speaker stays unnamed, never named by voice")
    n.add_argument("--auto", action="store_true", help="drop your decision on the speaker, who is named by voice again "
                                                       "(the people refused with --not stay refused)")
    n.add_argument("--models-dir", type=Path, help="where models are kept, for the voiceprints naming needs (default: "
                                                   "the app's data folder)")
    n.add_argument("--events", choices=["jsonl"], help=EVENTS_HELP)
    v = sub.add_parser("voices", help="the voice library: the people whose voices name the speakers")
    actions = v.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="each person, with their samples")
    a = actions.add_parser("add", help="add a sample of a person's voice, made with them when there is none, with "
                                       "their agreement")
    a.add_argument("person", metavar="NAME")
    a.add_argument("--project", type=Path, help="a project folder: the sample is the voiceprint of its --speaker")
    a.add_argument("--speaker", metavar="B", help="with --project: a speaker's letter, or its label")
    a.add_argument("--file", type=Path, help="a video or audio file: the sample is made of its --range stretches")
    a.add_argument("--range", dest="ranges", action="append", type=time_range, metavar="START-END",
                   help="with --file: a stretch of NAME's speech alone, such as 1:02-1:15, 1 s or more; give several: "
                        "20 at most are used, evenly spread")
    a.add_argument("--same-person", action="store_true", help="add it even when it does not sound like NAME's other "
                                                              "samples")
    a.add_argument("--models-dir", type=Path, help="where models are kept (default: the app's data folder)")
    r = actions.add_parser("rename", help="rename a person; a project shows the new name the next time name or "
                                          "transcribe runs on it")
    r.add_argument("old", metavar="OLD")
    r.add_argument("new", metavar="NEW")
    x = actions.add_parser("remove", help="remove a person and every sample of their voice; a project drops the "
                                          "decisions naming them the next time name or transcribe runs on it")
    x.add_argument("person", metavar="NAME")
    x.add_argument("--yes", action="store_true", help="remove without asking: there is no undoing it")
    return p


def check(p: argparse.ArgumentParser, args) -> None:
    """What argparse cannot check alone: the options that go together. A usage error exits with 2."""
    if args.command == "name":
        chosen = (args.person is not None) + (args.refuse is not None) + args.unnamed + args.auto
        if args.speaker is None and chosen:
            p.error("name: give the speaker B, then NAME, --not NAME, --unnamed or --auto")
        if args.speaker is not None and chosen != 1:
            p.error("name: after the speaker B, give one of NAME, --not NAME, --unnamed and --auto")
        if args.register and args.speaker is not None and args.person is None:
            p.error("name: --register goes with a NAME, or with no speaker for every speaker named")
        if args.same_person and not args.register:
            p.error("name: --same-person goes with --register")
    elif args.command == "settings":
        if args.profile is not None and (args.source is not None or args.out is not None):
            p.error("settings: --profile NAME goes alone: a video, or -o, is for that video's own file")
    elif args.command == "voices" and args.action == "add":
        if (args.project is None) == (args.file is None):
            p.error("voices add: give --project DIR with --speaker B, or --file VIDEO with --range START-END")
        if args.project is not None and (args.speaker is None or args.ranges):
            p.error("voices add: --project goes with --speaker B, and without --range")
        if args.file is not None and (not args.ranges or args.speaker is not None):
            p.error("voices add: --file goes with one --range START-END or more, and without --speaker")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    # Not Path.exists(), which raises for an argument longer than a file's name may be, such as --prompt=TEXT
    dropped = bool(argv) and argv[0] not in COMMANDS and not argv[0].startswith("-") and os.path.exists(argv[0])
    not_one_file = dropped and (os.path.isdir(argv[0]) or len(argv) > 1 and all(os.path.exists(a) for a in argv))
    if dropped:
        argv = ["transcribe", *argv]
    startup.prepare()
    startup.stdout_escapes()
    console = Console()
    try:
        p = parser()
        if not argv:  # a double click on the executable
            p.print_help(sys.stderr)
            console.report("\nDrop a video on this program, or start it in a terminal with a video's path.")
            return 2
        if not_one_file:
            console.report("error: one video at a time: drop or give a single file, not several and not a folder")
            return 2
        if argv[0] not in COMMANDS and not argv[0].startswith("-"):  # not argparse's invalid choice: often a path
            p.error(f"{argv[0] or 'an empty argument'} is neither a file nor a command. A path with spaces goes in "
                    "quotes; --help lists the commands")
        args = p.parse_args(argv)
        check(p, args)
        if getattr(args, "events", None):
            console = Events()
        with startup.signals_end_the_run():
            return run(args, console)
    except KeyboardInterrupt:
        console.report(CANCELLED)
        return 130
    # OSError: a full disk, a read-only folder, a file another program holds open (requests' errors are OSErrors too)
    except (OSError, ValueError, RuntimeError) as e:
        console.report(f"error: {e}")
        return 1
    finally:
        console.end_line()
        # Never for a program that started this one: it shows the run itself, and may hold stdin open
        if not isinstance(console, Events) and startup.own_console():
            try:
                input("Press Enter to close this window.")
            except (EOFError, OSError, KeyboardInterrupt):
                pass


def _coopmat(mode: str | None) -> str:
    return (", tried with cooperative matrices on, then off if that fails" if mode == device_info.ON_THEN_OFF
            else ", cooperative matrices off" if mode == device_info.OFF else "")


def speaker_devices(binary: Path | None, whisper_gpus: list[device_info.Gpu], console: Console) -> None:
    """Where speakers are found: for each of whisper-server's gpu:N, the same GPU as nemo-speech lists it, or the CPU;
    then the GPUs only nemo-speech lists, which it uses by default when they are discrete."""
    if binary is None:
        print(f"speakers: {diarize.not_installed()}")
        return
    try:
        found = device_info.speaker_gpus(binary, whisper_gpus, console.report,
                                         lambda message: console.report(f"warning: {message}"))
    except EngineError as e:  # speakers are optional: the transcription's GPUs above still hold
        print(f"speakers: nemo-speech cannot list its GPUs: {e}")
        return
    for n, gpu in enumerate(found.same):
        where = (f"the same GPU, nemo-speech's vulkan:{gpu.device.index}{_coopmat(gpu.coopmat)}" if gpu is not None
                 else "on the CPU: nemo-speech does not list it")
        print(f"speakers with gpu:{n}: {where}")
    for gpu in found.only:
        d = gpu.device
        use = "integrated: not used" if d.integrated else "discrete: used by default"
        print(f"speakers only: {d.name} ({d.driver}), nemo-speech's vulkan:{d.index}, {use}{_coopmat(gpu.coopmat)}")
    if not found.discrete:
        print("no discrete GPU for nemo-speech: by default speakers are found on the CPU")


def voiceprints_line() -> str:
    """Whether voiceprints can be made, on the CPU, and with which onnxruntime; or why not."""
    found = device_info.voiceprints()
    if found.why_not is not None:
        return f"voiceprints: {found.why_not}"
    return f"voiceprints: on the CPU, with onnxruntime {found.versions['onnxruntime']}"


def show_settings(source: Path | None, out: Path | None, profile: str | None, console: Console) -> int:
    """`settings`: writes the template of the data folder's settings.toml, or with `source` that of its project folder
    (pipeline.video_settings(), which may refuse it), or that of the profile named, unless the file is there; then
    prints the profile the video's project keeps, and the settings in effect for every video, for that one, or with
    that profile, and where each comes from. A settings file that cannot be used raises SettingsError, before anything
    is written."""
    # Read first: the template written below changes none of them
    if source is not None:
        folder, chosen = pipeline.video_settings(source, out, console.report)
        path, which = folder / settings.FILE, settings.VIDEO
    elif out is not None:
        raise ValueError("-o is a video's project folder: give the video too")
    elif profile is not None:
        path, which = profiles.to_edit(profile), settings.PROFILE
        chosen = settings.load(paths.data_dir() / settings.FILE, profile=settings.read_profile(path))
    else:
        path, which = paths.data_dir() / settings.FILE, settings.EVERY
        chosen = settings.load(path)
    if settings.create(path, which):
        print(f"{path}: written, every setting in it commented out at its default; to change one, remove the \"# \" "
              "before its line and edit its value")
    else:
        print(f"{path}: there already, left as it is")
    if source is not None and (said := profiles.line(chosen)) is not None:
        print(said)
    for row in settings.view(chosen):
        origin = "default" if row.origin is None else f"from {row.origin}"
        print(f"{row.name} = {settings.shown(row.value)}  ({origin})")
    for heard, written, origin in settings.spellings(chosen):
        print(f"{settings.SPELLINGS}: {settings.shown(heard)} = {settings.shown(written)}  (from {origin})")
    return 0


def show_profiles() -> int:
    """`profiles`: each profile with the values it sets, or why its file cannot be used."""
    found = profiles.listing()
    if found:
        print(f"{profiles.folder()}: {len(found)} profile{'s' if len(found) > 1 else ''}")
    else:
        print(f"{profiles.folder()}: no profile yet; settings --profile NAME writes one")
    for p in found:
        values = [f"{section}.{key} = {settings.shown(value)}" for section, table in p.values.items()
                  if section != settings.SPELLINGS for key, value in table.items()]
        if entries := len(p.values.get(settings.SPELLINGS, {})):  # counted: a channel's list has a line a name
            values.append(f"{settings.SPELLINGS}: {entries} {'entry' if entries == 1 else 'entries'}")
        print(f"{p.name}: {p.error or ', '.join(values) or 'sets nothing yet'}")
    return 0


def voices(args, console: Console) -> int:
    """`voices list`, `voices add`, `voices rename` and `voices remove`; list and add --file read the data folder's
    settings.toml alone. remove asks first, on a terminal, unless --yes; elsewhere it needs --yes."""
    if args.action == "list":
        values = settings.load(paths.data_dir() / settings.FILE).settings
        found = library.read()
        for name in found.unreadable:
            console.report(f"warning: {found.folder / name} {found.why(name)}: left out")
        for line in library.listing(found, values.voices.same_person_min_score):
            print(line)
    elif args.action == "add" and args.project is not None:
        pipeline.add_from_project(args.person, args.project, args.speaker, args.same_person, console.report,
                                  args.models_dir or paths.models_dir(), console.progress)
    elif args.action == "add":
        pipeline.add_from_file(args.person, args.file, args.ranges, args.same_person,
                               args.models_dir or paths.models_dir(), console.report)
    elif args.action == "rename":
        pipeline.rename_person(args.old, args.new, console.report)
    else:
        name = library.find(args.person)
        if name is None:
            raise ValueError(f"{args.person} is not in the voice library")
        if not args.yes:
            if sys.stdin is None or not sys.stdin.isatty():
                raise ValueError(f"removing {name} cannot be undone: run it in a terminal to be asked, or add --yes")
            console.end_line()
            print(f"remove {name} and every sample of their voice from the voice library? [y/N] ", end="",
                  file=console.stream, flush=True)
            if sys.stdin.readline().strip().lower() not in ("y", "yes"):
                raise ValueError(f"{name} is not removed")
        pipeline.remove_person(name, console.report)
    return 0


def run(args, console: Console) -> int:
    if args.command == "settings":  # needs no engine
        return show_settings(args.source, args.out, args.profile, console)
    if args.command == "profiles":
        return show_profiles()
    if args.command == "name":  # nor these
        change = None if args.speaker is None and not args.register else pipeline.Change(
            args.speaker, args.person, args.register, args.same_person, args.refuse, args.unnamed, args.auto)
        pipeline.name_project(args.project, change, console.report, args.models_dir or paths.models_dir(),
                              console.progress)
        console.done(project=os.path.abspath(args.project))
        return 0
    if args.command == "voices":
        return voices(args, console)
    server = paths.whisper_server(args.whisper_server)
    # Before anything is written or listed: a path given and not found is an error, not a run without speakers
    nemo_bin = paths.nemo_speech(args.nemo_speech) if getattr(args, "speakers", None) is not False else None
    if args.command == "devices":
        gpus = device_info.gpus(server, console.report)
        for n, gpu in enumerate(gpus):
            d = gpu.device
            kind = f"integrated: used only with --device gpu:{n}" if d.integrated else "discrete"
            print(f"gpu:{n}  {d.name} ({d.driver}), {kind}{_coopmat(gpu.coopmat)}")
        if not any(not gpu.device.integrated for gpu in gpus):
            print("no discrete GPU: by default transcription runs on the CPU")
        speaker_devices(nemo_bin, gpus, console)
        print(voiceprints_line())
        return 0
    subtitles = pipeline.transcribe_video(args.source, args.out, server, args.models_dir or paths.models_dir(),
                                          args.model, args.language, args.device, report=console.report,
                                          progress=console.progress, redo=args.redo, nemo_bin=nemo_bin,
                                          speakers=args.speakers, prompt=args.prompt,
                                          profile=profiles.NONE if args.no_profile else args.profile)
    console.done(project=str(subtitles.parent), subtitles=str(subtitles))
    return 0
