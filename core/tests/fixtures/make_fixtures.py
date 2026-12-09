"""Builds two_voices.mp3 from jfk.mp3 and whisper.cpp's gb1 sample (README.md gives their sources and licences).

    python make_fixtures.py GB1

GB1 is the file whisper.cpp's `make samples` saves as samples/gb1.ogg; its sha256 is checked. ffmpeg comes from the
PATH. The result is voice A (jfk.mp3 up to 4.85 s), then 25.9 s of voice B, then the rest of voice A: the change
points are known by construction (CHANGES). Each piece is cut inside a pause."""
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
GB1_SHA256 = "97a6384767e2fc3fb27c7593831aa19115d909fcdb85a1e389359ecc4b92a1e8"
JFK_SHA256 = "20d3323a2bcce6f25498b8911a397503a0a99fa92b6ba58d62788cb42b6e5459"
A_CUT = 4.85  # inside jfk.mp3's pause from 4.3 to 5.4 s
B_FROM, B_TO = 0.5, 26.4  # gb1.ogg, from inside its first pause to inside the one from 25.7 to 27.1 s
B_GAIN_DB = 7  # gb1 peaks at -9.3 dB, jfk.mp3 at -2.1 dB
CHANGES = (A_CUT, A_CUT + B_TO - B_FROM)  # 4.85 s and 30.75 s: where voice B starts and ends


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(gb1: Path) -> None:
    for path, expected in ((HERE / "jfk.mp3", JFK_SHA256), (gb1, GB1_SHA256)):
        if sha256(path) != expected:
            sys.exit(f"{path}: not the expected file (sha256 {expected})")
    graph = (f"[0:a]atrim=0:{A_CUT},asetpts=N/SR/TB[a1];"
             f"[1:a]atrim={B_FROM}:{B_TO},asetpts=N/SR/TB,volume={B_GAIN_DB}dB[b];"
             f"[0:a]atrim={A_CUT},asetpts=N/SR/TB[a2];"
             "[a1][b][a2]concat=n=3:v=0:a=1,aresample=16000,aformat=channel_layouts=mono[out]")
    out = HERE / "two_voices.mp3"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(HERE / "jfk.mp3"), "-i", str(gb1),
                    "-filter_complex", graph, "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "32k",
                    "-map_metadata", "-1", "-id3v2_version", "0", "-write_xing", "0", str(out)], check=True)
    print(f"{out.name}: {out.stat().st_size} bytes, sha256 {sha256(out)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
