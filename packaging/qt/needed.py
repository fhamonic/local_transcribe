"""Lists what [wheels.keep_only] of bundle.lock.toml has to keep of Qt for Python: the files that some files ask for
when they are loaded, and those that these ask for, and so on.

    python packaging/qt/needed.py TREE ROOT...

TREE is a folder that holds the wheels of one system, unpacked: PySide6-Essentials, PySide6-Addons and shiboken6. Each
ROOT is a path in TREE, or a pattern of paths: the modules that the window imports, and the plugins that Qt loads by
itself, which nothing asks for by name. It prints the files to keep, then the libraries that TREE does not hold: those
are the system's, or missing. Linux files are read with readelf, Windows files as build_bundle.py reads them.

packaging/README.md says how the roots were found.
"""
import fnmatch
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build_bundle  # noqa: E402


def asked_for(file: Path) -> list[str]:
    """The names of the libraries that a program or library asks for."""
    with open(file, "rb") as f:
        start = f.read(4)
    if start[:2] == b"MZ":
        return build_bundle.imported(file.read_bytes())
    if start != b"\x7fELF":
        return []
    out = subprocess.run(["readelf", "-d", str(file)], capture_output=True, text=True, check=True).stdout
    return [line.split("[")[1].split("]")[0] for line in out.splitlines() if "(NEEDED)" in line]


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    tree, patterns = Path(sys.argv[1]), sys.argv[2:]
    files = {p.relative_to(tree).as_posix(): p for p in tree.rglob("*") if p.is_file()}
    named = {}
    for path in files:
        named.setdefault(path.rsplit("/", 1)[-1].lower(), []).append(path)
    unmatched = [p for p in patterns if not fnmatch.filter(files, p)]
    if unmatched:
        print(f"needed.py: nothing in {tree} matches {', '.join(unmatched)}", file=sys.stderr)
        return 1
    kept = {path for pattern in patterns for path in fnmatch.filter(files, pattern)}
    outside, queue = {}, sorted(kept)
    while queue:
        path = queue.pop()
        for name in asked_for(files[path]):
            found = sorted(named.get(name.lower(), []))
            if not found:
                outside.setdefault(name, []).append(path)
                continue
            # Windows looks beside the file first; a wheel for Linux holds each library once
            beside = [f for f in found if f.rsplit("/", 1)[0] == path.rsplit("/", 1)[0]]
            if (beside or found)[0] not in kept:
                kept.add((beside or found)[0])
                queue.append((beside or found)[0])
    for path in sorted(kept):
        print(f"{files[path].stat().st_size / 1e6:8.2f}  {path}")
    print(f"{sum(files[p].stat().st_size for p in kept) / 1e6:8.2f}  MB in {len(kept)} files")
    print("not in the wheels:")
    for name in sorted(outside):
        print(f"  {name:32} asked for by {len(outside[name])} files, such as {sorted(outside[name])[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
