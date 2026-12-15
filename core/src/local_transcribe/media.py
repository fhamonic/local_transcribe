"""ffmpeg: what a video holds, and its audio as 16 kHz mono WAV.

extract_wav() is ported from sniff_machine (helpers/ffmpeg.py: convert_to_16k_mono_wav)."""
import hashlib
import json
import os
import shutil
import subprocess
import wave
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from local_transcribe import paths, proc


def tool(name: str) -> str:
    """ffmpeg or ffprobe: LT_FFMPEG_DIR if set, else the bundle's, which Windows' alone has, else the PATH."""
    folder = os.environ.get("LT_FFMPEG_DIR")
    if folder:
        for candidate in (Path(folder) / name, Path(folder) / f"{name}.exe"):
            if candidate.is_file():
                return str(candidate)
    found = (proc.WINDOWS and paths.bundled(f"engines/ffmpeg/{name}")) or shutil.which(name)
    if not found:
        raise FileNotFoundError(f"{name} not found: install ffmpeg, or set LT_FFMPEG_DIR to the folder holding it")
    return str(found)


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    has_audio: bool
    fps: float | None  # None: no video stream
    variable_fps: bool  # editors assume a constant rate: exports need a constant-rate copy (PLAN.md 6.3)


def probe(path: Path) -> MediaInfo:
    ffprobe = tool("ffprobe")
    out = proc.run([ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    if out.returncode != 0:
        if not out.stderr.strip():  # it did not start, or it crashed: the file may be fine
            raise RuntimeError(f"ffprobe failed with {proc.exit_reason(out.returncode, ffprobe)}")
        raise RuntimeError(f"ffprobe cannot read {path.name}: {out.stderr.strip()[-300:]}")
    info = json.loads(out.stdout)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    fps, variable = None, False
    if video:
        r, avg = _rate(video.get("r_frame_rate")), _rate(video.get("avg_frame_rate"))
        fps = float(avg or r) if (avg or r) else None
        # r_frame_rate is the base rate; an average that differs from it means frames come irregularly
        variable = bool(r and avg and abs(float(r) - float(avg)) / float(r) > 0.01)
    return MediaInfo(float(info.get("format", {}).get("duration") or 0.0),
                     any(s.get("codec_type") == "audio" for s in streams), fps, variable)


def _rate(text: str | None) -> Fraction | None:
    try:
        value = Fraction(text)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


# The options that decide the samples extract_wav() writes, before and after its input: the audio step's record holds
# them, so a change here extracts every project's audio again
INPUT_OPTIONS = ["-fflags", "+discardcorrupt+genpts", "-err_detect", "ignore_err"]
WAV_OPTIONS = ["-vn", "-sn", "-dn", "-map", "0:a:0", "-af", "aresample=async=1:resampler=soxr", "-ac", "1", "-ar",
               "16000", "-c:a", "pcm_s16le"]


def version() -> str:
    """ffmpeg's first `-version` line, such as "ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright (c) ..."."""
    ffmpeg = tool("ffmpeg")
    out = proc.run([ffmpeg, "-version"])
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(f"ffmpeg -version failed with {proc.exit_reason(out.returncode, ffmpeg)}: "
                           f"{out.stderr.strip()[-300:]}")
    return out.stdout.strip().splitlines()[0]


def pcm_sha256(path: Path) -> str:
    """The sha256 of a WAV file's samples: its RIFF 'data' chunk, without the other chunks. The file's own hash would
    change with ffmpeg's version, which it writes into a LIST chunk, even when the samples are the same. A data chunk
    that claims more bytes than the file holds (a header ffmpeg could not go back to) is read to the end of the file."""
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:] != b"WAVE":
            raise ValueError(f"{path.name} is not a RIFF WAVE file")
        while True:
            header = f.read(8)
            if len(header) < 8:
                raise ValueError(f"{path.name} has no data chunk")
            size = int.from_bytes(header[4:], "little")
            if header[:4] == b"data":
                h = hashlib.sha256()
                while size:
                    block = f.read(min(size, 1 << 20))
                    if not block:
                        break
                    h.update(block)
                    size -= len(block)
                return h.hexdigest()
            f.seek(size + size % 2, os.SEEK_CUR)  # chunks are padded to an even size; the pad is not counted


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def extract_wav(source: Path, target: Path, on_line=None) -> None:
    """The first audio stream of `source` as 16 kHz mono 16-bit WAV at `target`."""
    if target.exists() and source.exists() and os.path.samefile(source, target):
        raise ValueError(f"{target} is the source itself: its audio would replace it; choose another output folder")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Written under a temporary name, then renamed: nothing ever reads a half-written wav under the final name
    partial = target.with_name(f"{target.stem}.{os.getpid()}.part{target.suffix}")
    cmd = [tool("ffmpeg"), "-y", "-nostdin", "-hide_banner", *INPUT_OPTIONS, "-i", str(source), *WAV_OPTIONS,
           str(partial)]
    ffmpeg = proc.popen(cmd, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace",
                        bufsize=1)
    last = deque(maxlen=10)
    buffer = ""
    try:
        # stderr is always read: an unread pipe fills up and blocks ffmpeg on long files
        for ch in iter(lambda: ffmpeg.stderr.read(1), ""):
            if ch in "\r\n":
                if buffer.strip():
                    last.append(buffer.strip())
                    if on_line:
                        on_line(buffer.strip())
                buffer = ""
            else:
                buffer += ch
    except BaseException:
        ffmpeg.kill()
        ffmpeg.wait()
        partial.unlink(missing_ok=True)
        raise
    if ffmpeg.wait() != 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed with {proc.exit_reason(ffmpeg.returncode, cmd[0])}:\n" + "\n".join(last))
    try:
        proc.replace(partial, target)
    except OSError:
        partial.unlink(missing_ok=True)
        raise
