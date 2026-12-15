"""A stand-in for whisper-server, to test the pipeline without a GPU or a model. It takes the real server's flags,
writes the log lines the supervisor and whisper.py read, and serves /health and /inference with a verbose_json built
from the request.

`--help` prints one ggml_vulkan line per entry of FAKE_WHISPER_GPUS: "name,driver[,integrated][,coopmat]", entries
separated by ";". FAKE_WHISPER_DRIVER_GPUS (JSON, driver manifest: entries) replaces that list, for --help and -dev
alike, while VK_ICD_FILENAMES names one of its manifests: a driver that the loader's default choice hides. A server
runs on "cpu" when started with -ng, else on "gpuN" for -dev N. FAKE_WHISPER_FAULTS gives devices a fault, as in
"gpu0=crash,gpu1=die"; "gpuN+coopmat=..." applies only while gpuN runs with cooperative matrices on (its entry has
coopmat, and GGML_VK_DISABLE_COOPMAT is not 1):
- exit: exits with code 3 while loading;
- cpu: the model goes to the CPU whatever -dev says, as with a wrong device index;
- crash: killed by its first request, as AMD's packaged driver on Linux is by the warm-up, and like it drops the
  connection a moment before it can be reaped;
- detect: killed during language detection;
- die: killed halfway through a transcription;
- stall: stops making progress halfway through a transcription, and never answers;
- error: answers a transcription with HTTP 500.

FAKE_WHISPER_LANGUAGES is what detection hears (JSON; default {"en": 0.95, "fr": 0.02}). {} stands for no speech: like
the real server, it then logs no detected language and answers with its previous request's probabilities.
FAKE_WHISPER_TEXT is what a transcription hears, one word per segment spread over the audio. FAKE_WHISPER_VAD is the
speech VAD finds, which the server lists in its log, for each kind of request (JSON: {"detect": [[start, end], ...],
"transcribe": [...]}, in seconds). FAKE_WHISPER_TOKENS is the number of tokens the server counts in a prompt; it logs
that it cuts one for which max_context has no room. FAKE_WHISPER_RECORD names a file that gets a JSON line for each
listing (--help), start, request and SIGTERM; listings and starts carry the variables that steer devices (GGML_*, VK_*,
MESA_VK_*, DISABLE_LAYER_*) as the server got them.

executable() writes a launcher the supervisor starts like the real binary: on Linux a script whose shebang is this
Python. Windows starts only .exe files, so it would need an .exe launcher, such as distlib's (the one pip writes for
console scripts) with this script appended. A .bat runs under cmd.exe, and stopping that (TerminateProcess) would leave
the Python under it running."""
import email.parser
import email.policy
import io
import json
import os
import signal
import socket
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FULL_NAMES = {"en": "english", "fr": "french", "de": "german", "ru": "russian"}
WARM_UP_HEARS = {"en": 0.31, "ru": 0.13, "fr": 0.06}  # what the real server hears in the warm-up's second of silence
STEP_S = 0.02  # between two progress lines


def executable(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "whisper-server"
    path.write_text(f"#!{sys.executable}\nimport runpy\n"
                    f"runpy.run_path({str(Path(__file__).resolve())!r}, run_name='__main__')\n")
    path.chmod(0o755)
    return path


def log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)  # the supervisor sends stdout and stderr to the log


def note(entry: dict) -> None:
    if os.environ.get("FAKE_WHISPER_RECORD"):
        with open(os.environ["FAKE_WHISPER_RECORD"], "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def steering_env() -> dict:
    return {k: v for k, v in os.environ.items() if k.startswith(("GGML_", "VK_", "MESA_VK_", "DISABLE_LAYER_"))}


def gpus() -> list[list[str]]:
    by_driver = json.loads(os.environ.get("FAKE_WHISPER_DRIVER_GPUS") or "{}")
    listed = by_driver.get(os.environ.get("VK_ICD_FILENAMES"), os.environ.get("FAKE_WHISPER_GPUS", ""))
    return [entry.split(",") for entry in listed.split(";") if entry]


def help_text() -> None:
    log(f"ggml_vulkan: Found {len(gpus())} Vulkan devices:")
    for n, (name, driver, *flags) in enumerate(gpus()):
        log(f"ggml_vulkan: {n} = {name} ({driver}) | uma: {int('integrated' in flags)} | fp16: 1 | bf16: 0 | "
            f"warp size: 64 | shared memory: 65536 | int dot: 1 | "
            f"matrix cores: {'KHR_coopmat' if 'coopmat' in flags else 'none'}")
    print("usage: whisper-server [options]")


def kill_self() -> None:
    os.kill(os.getpid(), signal.SIGKILL)  # not os.abort(): no core dump


def wav_seconds(content: bytes) -> float:
    with wave.open(io.BytesIO(content)) as w:
        return w.getnframes() / w.getframerate()


def parse_form(content_type: str, body: bytes) -> tuple[dict, bytes]:
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
    fields, content = {}, b""
    for part in message.iter_parts():
        if part.get_filename() is None:
            fields[part.get_param("name", header="content-disposition")] = part.get_payload(decode=True).decode()
        else:
            content = part.get_payload(decode=True)
    return fields, content


def transcription(fields: dict, seconds: float, heard: dict) -> dict:
    words = os.environ.get("FAKE_WHISPER_TEXT", "And so, my fellow Americans, ask not what your country can do "
                                                "for you.").split()
    segments = []
    for i, word in enumerate(words):
        t0, t1 = round(seconds * i / len(words), 2), round(seconds * (i + 1) / len(words), 2)
        segments.append({"id": i, "text": f" {word}", "start": t0, "end": t1, "tokens": [i],
                         "words": [{"word": f" {word}", "start": t0, "end": t1, "t_dtw": round(100 * t0),
                                    "probability": 0.9}]})
    top = max(heard, key=heard.get) if heard else None
    return {"task": "transcribe", "language": FULL_NAMES.get(fields.get("language"), fields.get("language")),
            "duration": seconds, "text": "".join(f"\n {w}" for w in words), "segments": segments,
            "detected_language": FULL_NAMES.get(top, top or "unknown"),
            "detected_language_probability": heard.get(top, 0.0), "language_probabilities": heard}


def main(args: list[str]) -> None:
    if "--help" in args or "-h" in args:
        note({"listed": steering_env(), "cwd": os.getcwd()})
        help_text()
        return
    device = "cpu" if "-ng" in args else f"gpu{args[args.index('-dev') + 1] if '-dev' in args else 0}"
    faults = dict(item.split("=") for item in os.environ.get("FAKE_WHISPER_FAULTS", "").split(",") if item)
    entry = gpus()[int(device[3:])] if device != "cpu" and int(device[3:]) < len(gpus()) else []
    coopmat = "coopmat" in entry[2:] and os.environ.get("GGML_VK_DISABLE_COOPMAT") != "1"
    fault = (faults.get(f"{device}+coopmat") if coopmat else None) or faults.get(device)
    note({"started": device, "coopmat": coopmat, "argv": args, "cwd": os.getcwd(), "pid": os.getpid(),
          "env": steering_env()})
    signal.signal(signal.SIGTERM, lambda *a: (note({"terminated": device, "pid": os.getpid()}), os._exit(0)))
    if fault == "exit":
        sys.exit(3)
    backend = "CPU" if device == "cpu" or fault == "cpu" else f"Vulkan{device[3:]}"
    log(f"whisper_model_load: {backend} total size =   874.00 MB")
    if backend != "CPU":
        log(f"whisper_backend_init_gpu: using {backend} backend")
    log("whisper_init_state: compute buffer (decode) =  136.12 MB")
    heard = json.loads(os.environ.get("FAKE_WHISPER_LANGUAGES") or '{"en": 0.95, "fr": 0.02}')
    state = {"requests": 0, "last": {}}  # "last": the previous request's probabilities, which no speech returns
    lock = threading.Lock()  # the real server answers one request at a time

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.reply(200, {"status": "ok"})

        def do_POST(self):
            fields, content = parse_form(self.headers["Content-Type"],
                                         self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state["requests"] += 1
                kind = ("detect" if fields.get("detect_language") == "true"
                        else "warm-up" if fields.get("vad") == "false" else "transcribe")
                note({"request": kind, "device": device, "fields": fields})
                for start, end in json.loads(os.environ.get("FAKE_WHISPER_VAD") or "{}").get(kind, []):
                    log(f"whisper_vad: vad_segment_info: orig_start: {start:.2f}, orig_end: {end:.2f}, "
                        f"vad_start: {start:.2f}, vad_end: {end:.2f}")
                if "prompt" in fields:
                    tokens, room = int(os.environ.get("FAKE_WHISPER_TOKENS", 0)), int(fields["max_context"]) - 1
                    if tokens > room:
                        log(f"whisper_full_with_state: initial prompt is too long ({tokens} tokens), will use only the "
                            f"last {room} tokens")
                if fault == "crash" and state["requests"] == 1:
                    self.connection.shutdown(socket.SHUT_RDWR)
                    time.sleep(0.3)
                    kill_self()
                if kind == "warm-up":
                    state["last"] = WARM_UP_HEARS
                    self.reply(200, {"task": "transcribe", "text": "", "segments": []})
                elif kind == "detect":
                    if fault == "detect":
                        kill_self()
                    if heard:
                        top = max(heard, key=heard.get)
                        log(f"whisper_full_with_state: auto-detected language: {top} (p = {heard[top]:.6f})")
                        state["last"] = heard
                    self.reply(200, {"task": "transcribe", "text": "", "segments": [],
                                     "language_probabilities": state["last"]})
                else:
                    self.transcribe(fields, content)

        def transcribe(self, fields, content):
            if fault == "error":
                self.reply(500, {"error": "failed to process audio"})
                return
            for percent in range(5, 101, 5):
                if percent > 50 and fault == "die":
                    kill_self()
                if percent > 50 and fault == "stall":
                    threading.Event().wait()
                log(f"whisper_print_progress_callback: progress = {percent:3d}%")
                time.sleep(STEP_S)
            self.reply(200, transcription(fields, wav_seconds(content), heard))

        def reply(self, status: int, data: dict):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    port = int(args[args.index("--port") + 1])
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        log(f"couldn't bind to server socket: hostname=127.0.0.1 port={port}")
        sys.exit(1)
    httpd.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
