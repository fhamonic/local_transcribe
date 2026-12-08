"""A video in, a project folder out: audio, raw Whisper result, transcript and subtitles (PLAN.md 5.5, milestone 1)."""
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from local_transcribe import __version__, media, models, srt, supervisor, transcript, whisper

GPU_MODEL = "large-v3"  # 4.6-4.7 GiB on the GPU, 8x real time on an RX 7900 GRE with Vulkan (PLAN.md 3.6)
CPU_MODEL = "large-v3-turbo-q8_0"  # 3.8x real time on an 8-core desktop CPU, against 1.7x for large-v3


def write_json(path: Path, data) -> None:
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(partial, path)


def transcribe_video(source: Path, out_dir: Path, server_bin: Path, models_dir: Path, model: str = "auto",
                     language: str = "auto", device: str = "auto", report=print) -> Path:
    """Transcribes `source` into the project folder `out_dir`; returns the path of the subtitles."""
    t0 = time.monotonic()
    info = media.probe(source)
    if not info.has_audio:
        raise ValueError(f"{source.name} has no audio stream")
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / "audio.wav"
    report(f"extracting the audio ({info.duration_s / 60:.1f} min)")
    media.extract_wav(source, wav)
    catalogue = models.manifest()

    def fetch(name: str) -> Path:
        def progress(have, total):
            report(f"\rdownloading {name}: {100 * have / total:.0f}%", end="") if have < total else report("")
        return models.ensure(name, models_dir, on_progress=progress)

    vad = fetch("silero-v6.2.0")
    attempts = supervisor.ladder(server_bin, device)
    gpu_attempts = [a for a in attempts if a.device is not None]
    cpu_attempts = [a for a in attempts if a.device is None]
    logs = out_dir / "logs"
    server, used_model = None, None
    try:
        for group, auto_model in ((gpu_attempts, GPU_MODEL), (cpu_attempts, CPU_MODEL)):
            if not group:
                continue
            used_model = auto_model if model == "auto" else model
            path = fetch(used_model)
            try:
                server = supervisor.start_first_working(server_bin, path, vad, catalogue[used_model]["dtw"], group, logs,
                                                        report=report)
                break
            except supervisor.EngineError as e:
                if group is cpu_attempts or not cpu_attempts:
                    raise
                report(f"no GPU works, going on with the CPU ({str(e).splitlines()[0]})")
        report(f"whisper-server ready: {server.attempt.description}, model {used_model} on {server.backend}")
        probabilities = {}
        if language == "auto":
            probabilities = whisper.detect_language(server.url, wav)
            language = whisper.pick_language(probabilities)
            report(f"language: {language} (fr {probabilities.get('fr', 0):.2f}, en {probabilities.get('en', 0):.2f})")
        t1 = time.monotonic()
        result = whisper.transcribe(server.url, wav, language, server.log_path,
                                    on_progress=lambda p: report(f"\rtranscribing: {p}%", end=""))
        report("")
        seconds = time.monotonic() - t1
    finally:
        if server:
            server.stop()
    write_json(out_dir / "whisper.json", result)
    words = transcript.whisper_words(result)
    sentences = transcript.sentences(words)
    write_json(out_dir / "transcript.json", {
        "language": language,
        "words": [[w.start_ms, w.end_ms, w.text, w.prob] for w in words],
        "sentences": [[s.first, s.last, s.start_ms, s.end_ms, s.text] for s in sentences],
    })
    subtitles = out_dir / f"{source.stem}.srt"
    subtitles.write_text(srt.render(srt.cues(words, sentences)), encoding="utf-8")
    stat = source.stat()
    write_json(out_dir / "project.json", {
        "app": f"local-transcribe-core {__version__}",
        "source": {"path": str(source.resolve()), "bytes": stat.st_size, "mtime": stat.st_mtime},
        "media": asdict(info),
        "language": language,
        "language_probabilities": {k: probabilities[k] for k in whisper.LANGUAGES if k in probabilities},
        "model": used_model,
        "engine": {"attempt": server.attempt.description, "backend": server.backend, "env": server.attempt.env,
                   "flags": server.attempt.flags},
        "seconds": {"transcription": round(seconds, 1), "total": round(time.monotonic() - t0, 1)},
    })
    report(f"{len(words)} words, {len(sentences)} sentences in {seconds:.0f} s "
           f"({info.duration_s / max(seconds, 1e-9):.1f}x real time); subtitles: {subtitles}")
    return subtitles
