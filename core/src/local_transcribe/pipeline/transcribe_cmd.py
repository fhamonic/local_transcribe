"""The `transcribe` command: a video in, a project folder out, with the audio, Whisper's raw result, the speakers, the
transcript, the subtitles and the text, the speakers named by the user or by voice (PLAN.md 5.5, milestones 1 and 2)."""
import os
import time
from dataclasses import asdict
from pathlib import Path

from local_transcribe import (__version__, edits, fileio, library, media, profiles, settings, steps, supervisor,
                              transcript, vulkan)
from local_transcribe.pipeline import (layout, logfiles, model_fetch, render, speakers_step, transcription_step,
                                       voiceprints_step, wording)


def video_settings(source: Path, out_dir: Path | None = None, report=print, profile: str | None = None,
                   options: dict | None = None) -> tuple[Path, settings.Chosen]:
    """The project folder of the video `source` (`out_dir`, or project_folder()'s default, which may refuse it), and the
    settings a `transcribe` of it with `profile` and `options` takes (profiles.in_effect()). Leaves nothing on the
    disk."""
    source = Path(os.path.abspath(source))
    if not source.is_file():
        raise FileNotFoundError(f"{source}: no such file")
    folder = layout.project_folder(source, out_dir, report)
    project = fileio.read_json(folder / "project.json")
    if not layout.is_project_of(project, source):
        # Another video's project, in a folder given with -o, keeps the profile of that video. This one may be that
        # video renamed since, whose user expects the profile
        kept = project.get("profile")
        if profile is None and isinstance(kept, dict) and isinstance(kept.get("name"), str):
            report(f"the project in {folder} is of another video, or of this one under another name: its profile "
                   f"{kept['name']} is not taken; transcribe with --profile {wording.shell_word(kept['name'])} to take "
                   "it")
        project = {}
    return folder, profiles.in_effect(folder, project, profile, options)


def transcribe_video(source: Path, out_dir: Path | None, server_bin: Path, models_dir: Path, model: str | None = None,
                     language: str | None = None, device: str = "auto", report=print, progress=None,
                     redo: bool = False, nemo_bin: Path | None = None, speakers: bool | None = None,
                     prompt: str | None = None, profile: str | None = None) -> Path:
    """Transcribes `source` into its project folder (`out_dir`, or project_folder()'s default), and unless the settings
    say not to, finds who speaks when with nemo-speech `nemo_bin` (None: not installed); returns the path of the
    subtitles. `model`, `language`, `speakers` and `prompt` are the settings of [transcribe] given for this run alone:
    None is "not given", which leaves the choice to the settings files and the profile, while "auto", False or "" given
    wins over them. `profile` is the name of the profile to take, which the project then keeps for its later runs, or
    profiles.NONE for none; None is "not given", and takes the one the project keeps.
    `report(message)` gets each step; `progress(what, percent)`, if given, the progress of downloads and of the
    transcription. Everything that can be refused is checked before anything is written (edits.json, read again before
    its decisions are carried, is refused then too when it became unusable meanwhile). The audio, the transcription
    and the speakers already in the folder are kept when their step records match (PLAN.md 5.5), unless `redo`. When
    the speakers cannot be found, the run ends normally without them, with a warning; so does a run that cannot make
    the voiceprints naming needs, which are made in memory only (voiceprints_step.for_naming()). The subtitles and the
    text (<stem>.txt) name the speakers when two or more have words: by the user's decisions in edits.json, carried to
    this diarization, else by voice from the voice library, which is read and never created here (render.render()).
    The settings are video_settings()'s, reported as profiles.told() says them."""
    t0 = time.monotonic()
    source = Path(os.path.abspath(source))
    # Read before anything is written: a settings file, an option or an edits.json that cannot be used ends the run here
    folder, chosen = video_settings(source, out_dir, report, profile, {
        "language": language, "model": model, "prompt": prompt, "speakers": speakers})
    stat = source.stat()
    for line in profiles.told(chosen):
        report(line)
    values, asked = chosen.settings, chosen.settings.transcribe
    layout.check_lengths(source, folder, speakers=asked.speakers and nemo_bin is not None)
    held = edits.read(folder)  # for the refusals alone: the decisions are read again before they are carried
    for path in layout.outputs(source, folder):
        if layout.same_file(source, path):
            raise ValueError(f"{source} is the project's own {path.name}: it would be overwritten; choose another "
                             "output folder")
    info = media.probe(source)
    if not info.has_audio:
        raise ValueError(f"{source.name} has no audio stream")
    if edits.has_decisions(held) and (other := layout.another_video(
            fileio.read_json(folder / "project.json"), source, info)):
        raise ValueError(f"{folder / edits.FILE} holds decisions on the speakers of {other}, whose project the folder "
                         f"holds: to replace that project with {source.name}'s, delete {edits.FILE}; or choose "
                         "another output folder")
    whisper_lister = transcription_step.listed_once(vulkan.list_devices)
    attempts = supervisor.ladder(server_bin, device, report, lister=whisper_lister)

    folder.mkdir(parents=True, exist_ok=True)
    wav, json_path, _, _, project_path, subtitles, *_ = layout.outputs(source, folder)
    # A folder given with -o may hold another source's project: its id and records are not this one's
    before = fileio.read_json(project_path)
    if not layout.is_project_of(before, source):
        before = {}
    project = {"app": f"local-transcribe-core {__version__}", "id": layout.project_id(before),
               "source": {"path": str(source), "bytes": stat.st_size, "mtime": stat.st_mtime}, "media": asdict(info),
               **({"profile": chosen.profile.kept()} if chosen.profile is not None else {})}
    # Until this run has a result, project.json goes on describing the one the folder holds, with this run's source and
    # its choice of a profile, or of none
    earlier = {k: v for k, v in before.items() if k not in project and k != "profile"}
    earlier_steps = earlier["steps"] if isinstance(earlier.get("steps"), dict) else {}
    # Claims the folder, even for a run that does not finish
    fileio.write_json(project_path, {**project, **earlier})
    seconds, reused = {}, []

    t = time.monotonic()
    audio, kept = transcription_step.audio_step(source, project["source"], wav,
                                                None if redo else steps.stored(before, "audio"), info.duration_s,
                                                report)
    interim = {**project, **earlier, "steps": {**earlier_steps, "audio": audio}}
    if kept:
        reused.append("audio")
    else:
        seconds["audio"] = round(time.monotonic() - t, 1)
        fileio.write_json(project_path, interim)

    fetch = model_fetch.fetcher(models_dir, report, progress)
    warnings = []

    def warn(message: str) -> None:
        # A GPU's language detection, then the result reused after it failed, can give the same warning
        if message not in warnings:
            warnings.append(message)
            report(f"warning: {message}")

    logs = folder / "logs"
    pcm, engine_key = audio["output"]["pcm_sha256"], steps.engine(server_bin)
    earlier_result = fileio.read_json(json_path)
    earlier_record = steps.stored(earlier_result, "transcribe") or {}
    if not redo and earlier_record.get("input") == {"pcm_sha256": pcm}:
        changed = ["{} = {} (it was {})".format(key, *settings.told_apart(now, then))
                   for key, (now, then) in steps.asked_otherwise(earlier_record, asked).items()]
        if changed:
            # Claiming the folder gave the project this run's profile: the next run takes that one, even after a Ctrl+C
            but = ("" if project.get("profile") == before.get("profile") else
                   ", but the project's profile has changed already: its next run may transcribe again")
            report(f"transcribing again with {' and '.join(changed)}; Ctrl+C keeps the transcription there is{but}")
    engine = transcription_step.Transcription(
        server_bin, attempts, asked.model, fetch, logs, report,
        key=lambda name: steps.transcribe(pcm, engine_key, name, transcription_step.VAD_MODEL, asked.language,
                                          asked.prompt),
        stored=lambda expected: None if redo else transcription_step.stored_transcription(earlier_result, expected),
        # whisper.json's and project.json's: after a run stopped between their writes, they name different results;
        # without a record (Milestone 1, or whisper.json deleted), only project.json names one
        keep=(logfiles.result_logs(earlier_record.get("device"), logs, folder)
              + logfiles.result_logs(earlier.get("engine"), logs, folder)),
        progress=progress, prompt=asked.prompt)
    result, record, made = engine.run(wav, asked.language, warn)
    if made:
        seconds["transcription"] = record["seconds"]
        fileio.write_json(json_path, {"steps": {"transcribe": record}, **result})
    else:
        reused.append("transcribe")
        details = (f"{record['model']['name']}, language {record['language']}, made on "
                   f"{record['device'].get('attempt')}")
        if (asked.model == "auto" and record["model"]["name"] != transcription_step.CPU_MODEL
                and all(a.device is None for a in attempts)):
            report(f"reusing whisper.json: same audio, whisper-server and settings ({details}), kept over "
                   f"{transcription_step.CPU_MODEL} on the CPU; --redo transcribes again with "
                   f"{transcription_step.CPU_MODEL}")
        else:
            report(f"reusing whisper.json: same audio, whisper-server, model and settings ({details}); --redo "
                   "transcribes again")
        # A GPU that detected the language before it failed warned about its own detection, not the reused one's
        unclear = transcription_step.unclear(record["language"]) if record.get("language_clear") is False else None
        if engine.unclear not in (None, unclear):
            warnings.remove(engine.unclear)
        if unclear is not None:
            warn(unclear)
    same = f"--profile {wording.shell_word(chosen.profile.name)} " if chosen.profile is not None else ""
    for message in transcription_step.prompt_warnings(record, same):
        warn(message)
    language = record["language"]
    heard = result.get("detected_language")
    if heard and result.get("segments") and heard != transcription_step.FULL_NAMES[language]:
        warn(f"Whisper hears {heard} ({result.get('detected_language_probability', 0):.2f}) in the audio it "
             f"transcribed in {transcription_step.FULL_NAMES[language]}; if the subtitles are in the wrong language, "
             "run again with --language fr or --language en")
    diarization, diarize_record, diarized, diarize_keep, content = None, None, False, [], None
    if asked.speakers:
        diarization, diarize_record, diarized, diarize_keep, content = speakers_step.find_speakers(
            nemo_bin, folder, pcm, device, redo, earlier.get("diarization"), fetch, report, warn,
            whisper_gpus=lambda: vulkan.candidates(server_bin, lister=whisper_lister))
        if diarized:
            seconds["diarization"] = diarize_record["seconds"]
        elif diarize_record is not None:
            reused.append("diarize")
    words = transcript.whisper_words(result)
    # Naming: read without the library's lock, its files being replaced whole. edits.json follows the diarization
    voices, vectors, voiceprints = library.read(), None, None
    # Read again: a `name` run while the engines ran may have written decisions, and exports that are then the core's,
    # not edited by hand
    decided = edits.read(folder)
    now = fileio.read_json(project_path)
    exports = now.get("exports") if now.get("id") == project["id"] else earlier.get("exports")
    if content is not None:
        for line in render.left_out_warnings(voices):
            warn(line)
        carried, told = render.carried_edits(decided, content, voices)
        if carried is not decided:
            fileio.write_json(folder / edits.FILE, carried)
            for line in told:
                report(line)
            decided = carried
        # After both engines have stopped: the voiceprints are made on the CPU
        prints = voiceprints_step.Voiceprints(folder, content, pcm, values.voices.min_speech_ms, fetch, report,
                                              checked=True)
        vectors, voiceprints = voiceprints_step.for_naming(prints, voices, decided, warn)
        if prints.seconds is not None:
            seconds["voiceprints"] = round(prints.seconds, 1)

    def final(rendered: render.Rendered, exports: dict) -> dict:
        said = rendered.said
        return {
            **project,
            "language": language,
            "language_probabilities": record.get("language_probabilities", {}),
            "language_clear": record.get("language_clear"),
            "model": record["model"]["name"],
            "engine": record["device"],
            "diarization": diarization,
            "voiceprints": voiceprints,
            "speakers": rendered.speakers,
            "questions": rendered.questions,
            "attach": said.attachment.counts if said.attachment is not None else None,
            # Here only: until this write, project.json describes the folder's earlier result
            "settings": settings.recorded(values),
            "warnings": warnings,
            "reused": reused,
            "seconds": {**seconds, "total": round(time.monotonic() - t0, 1)},
            "exports": exports,
            # A diarization.json that failed this run's key, of other audio say, is never described as this run's
            "steps": {"audio": audio, "transcribe": record, **({"diarize": diarize_record} if diarize_record else {})},
        }

    took = (f" in {record['seconds']:.0f} s ({info.duration_s / max(record['seconds'], 1e-9):.1f}x real time)"
            if made else "")
    render.render(source, folder, language, words, content, values, render.voices_of(voices, decided, vectors), exports,
                  warn, report, record=lambda known: fileio.write_json(project_path, {**interim, "exports": known}),
                  final=final, always=True, took=took)
    # Only now: until project.json names the new results, it names these logs
    for log in (engine.keep if made else []) + (diarize_keep if diarized else []):
        logfiles.remove_log(log)
    return subtitles
