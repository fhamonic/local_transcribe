"""Command line: `local-transcribe transcribe VIDEO` and `local-transcribe devices`."""
import argparse
import sys
from pathlib import Path

import requests

from local_transcribe import paths, pipeline, supervisor


def report(message: str = "", end: str = "\n") -> None:
    print(message, end=end, file=sys.stderr, flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="local-transcribe", description="Local transcription with word times.")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transcribe", help="a video or audio file in, a project folder with subtitles out")
    t.add_argument("source", type=Path)
    t.add_argument("-o", "--out", type=Path, help="project folder (default: next to the source, <name>.transcript)")
    t.add_argument("--language", default="auto", choices=["auto", "fr", "en"])
    t.add_argument("--model", default="auto", help="auto, large-v3, large-v3-turbo or large-v3-turbo-q8_0")
    t.add_argument("--device", default="auto", help="auto, cpu, or gpu:N as `local-transcribe devices` lists them")
    t.add_argument("--whisper-server", help="path of the whisper-server binary")
    t.add_argument("--models-dir", type=Path, help="where models are kept (default: the app's data folder)")
    d = sub.add_parser("devices", help="the GPUs whisper-server can use, in the order --device gpu:N counts them")
    d.add_argument("--whisper-server", help="path of the whisper-server binary")
    args = parser.parse_args(argv)
    try:
        server = paths.whisper_server(args.whisper_server)
        if args.command == "devices":
            gpus = [a for a in supervisor.ladder(server) if a.device is not None]
            for n, a in enumerate(gpus):
                kind = "integrated" if a.device.integrated else "discrete"
                print(f"gpu:{n}  {a.description}, {kind}" + (", needs GGML_VK_DISABLE_COOPMAT=1" if a.device.amd_packaged_driver else ""))
            if not gpus:
                print("no GPU: transcription will run on the CPU")
            return 0
        out = args.out or args.source.with_name(args.source.stem + ".transcript")
        pipeline.transcribe_video(args.source, out, server, args.models_dir or paths.models_dir(), args.model,
                                  args.language, args.device, report=report)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, requests.RequestException) as e:
        report(f"error: {e}")
        return 1

