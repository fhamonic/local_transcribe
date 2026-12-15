"""Builds the Windows bundle's ffmpeg from its sources, and puts it in the folder of build_bundle.py's inputs:

    python3 packaging/ffmpeg/make_zip.py --downloads DIR

It needs Docker. The sources of sources.sha256 that DIR lacks are downloaded there; build.sh then compiles them, without
a network, in the image of the Dockerfile. The zip has no date and is not compressed, so that the same programs give the
same bytes everywhere. bundle.lock.toml gives its sha256: with another one, this exits with code 1."""
import argparse
import io
import posixpath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_bundle  # noqa: E402
from build_bundle import WINDOWS, Downloads, Problem, sha256, tool  # noqa: E402

IMAGE = "local-transcribe-ffmpeg"


def docker(*arguments: str, **options) -> subprocess.CompletedProcess:
    done = subprocess.run([tool("docker"), *arguments], **options)
    if done.returncode != 0:
        raise Problem(f"docker {arguments[0]} ended with exit code {done.returncode}")
    return done


def compiled(sources: list[dict], downloads: Downloads) -> bytes:
    """What build.sh writes in its /out, as a tar archive."""
    # The host's network: with some VPNs, Docker's own finds no server
    docker("build", "--network", "host", "-t", IMAGE, str(HERE), stdout=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="ffmpeg-") as folder:
        for i in sources:
            shutil.copyfile(downloads.path(i), Path(folder) / i["attach"])
        # Out through a pipe: files that the container writes in a folder of ours would be root's
        return docker("run", "--rm", "--init", "--network", "none", "-v", f"{folder}:/src:ro",
                      "-v", f"{HERE}:/recipe:ro", IMAGE,
                      "bash", "-c", "mkdir /out && bash /recipe/build.sh >&2 && tar -c -C /out .",
                      stdout=subprocess.PIPE).stdout


def main() -> int:
    p = argparse.ArgumentParser(description="Builds the ffmpeg of the Windows bundle, in Docker.")
    p.add_argument("--downloads", type=Path, required=True, help="the folder that keeps build_bundle.py's inputs")
    args = p.parse_args()
    try:
        lock, downloads = build_bundle.read_lock(), Downloads(args.downloads)
        build_bundle.check_sources(lock)
        ffmpeg = build_bundle.the_input(lock, "ffmpeg", WINDOWS)
        named = (HERE / "sources.sha256").read_text(encoding="utf-8").split()
        sources = [i for i in build_bundle.sources(lock, WINDOWS) if i["attach"] in named]
        for i in sources:
            downloads.fetch(i)
        made = compiled(sources, downloads)
        path = args.downloads / (ffmpeg["file"] + ".new")
        with tarfile.open(fileobj=io.BytesIO(made)) as t, zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
            for m in sorted((m for m in t if m.isreg()), key=lambda m: m.name):
                z.writestr(zipfile.ZipInfo(posixpath.normpath(m.name)), t.extractfile(m).read())
        digest, size = sha256(path), path.stat().st_size
        if digest == ffmpeg["sha256"]:
            path = path.rename(args.downloads / ffmpeg["file"])
    except (Problem, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{path}\nbytes = {size}\nsha256 = \"{digest}\"")
    if digest != ffmpeg["sha256"]:
        print(f"error: bundle.lock.toml gives {ffmpeg['sha256']}. If you changed the recipe or a source, write the new "
              "ones there, once this ffmpeg is tried and its licence notices are read again (packaging/README.md). "
              "Otherwise this build is not the one that was tried", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
