"""The speakers step of a run: who speaks when, found by nemo-speech in diarize's ladder of devices, or reused from
diarization.json when its record has this run's key; diarization.json written, and the logs its records name kept.
An engine that is missing or fails leaves the run without speakers, with a warning."""
from pathlib import Path

from local_transcribe import diarize, fileio, nemo, steps
from local_transcribe.pipeline import logfiles
from local_transcribe.proc import EngineError


def find_speakers(binary: Path | None, folder: Path, pcm_sha256: str, device: str, redo: bool, earlier_block, fetch,
                  report, warn, whisper_gpus) -> tuple[dict, dict | None, bool, list[Path], dict | None]:
    """The speakers step: (project.json's `diarization` block, the step's record or None when it failed, whether this
    run made the result, the log folders to remove once project.json names it, diarization.json's content or None
    when it failed). An engine that is missing or fails leaves the run without speakers and with a warning;
    diarization.json is written when the run made a result, and when a reused one's turns are not those its
    engine_output gives under this code."""
    nemo.sweep_aside()
    if binary is None:
        reason = diarize.not_installed()
        warn(f"no speakers: {reason}")
        return {"failures": [], "error": reason}, None, False, [], None
    path, logs = folder / "diarization.json", folder / "logs/diarize"
    earlier = fileio.read_json(path)
    # diarization.json's and project.json's, as for the transcription; a failure block names the logs of its attempts
    keep = (logfiles.result_logs((steps.stored(earlier, "diarize") or {}).get("device"), logs, folder)
            + logfiles.result_logs(earlier_block, logs, folder))
    step = diarize.Diarization(binary, folder, pcm_sha256, device, None if redo else earlier, fetch, report, warn,
                               clear_logs=lambda: logfiles.clear_logs(logs, keep), whisper_gpus=whisper_gpus)
    try:
        data, record, made = step.run()
    except (EngineError, OSError) as e:  # a full disk too: the transcription is done, and its subtitles must come
        warn(f"no speakers: {e}")
        return {"failures": step.failures, "error": str(e)}, None, False, [], None
    if made:
        fileio.write_json(path, data)
    else:
        # From NeMo's own output: a file made under another overlap rule, or edited by hand, gives this code's turns
        rebuilt = diarize.turns(data["engine_output"])
        if any(data[k] != turns for k, turns in rebuilt.items()):
            data = {**data, **rebuilt}
            fileio.write_json(path, data)
    return diarize.summary(record, reused=not made), record, made, keep, data
