#!/usr/bin/env bash
# Builds a launcher for Windows with Ubuntu's mingw-w64: local-transcribe.exe from local-transcribe.c, a console
# program, or local-transcribe-gui.exe from local-transcribe-gui.c, a program without a console. Two builds with the
# same compiler give the same bytes: the linker writes no time stamp.
# Usage: build.sh VERSION NAME OUT.exe     (VERSION such as 0.2.0, NAME local-transcribe or local-transcribe-gui)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
version=$1 name=$2 out=$(realpath -m "$3")
case $name in
    local-transcribe) subsystem=-mconsole ;;
    local-transcribe-gui) subsystem=-mwindows ;;
    *) echo "build.sh: no launcher is named $name" >&2; exit 2 ;;
esac
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# The object files' paths do not enter the program
cp "$here/$name.c" "$here"/local-transcribe.{rc,manifest} "$tmp"; cd "$tmp"
x86_64-w64-mingw32-windres -DVERSION_COMMAS="${version//./,},0" -DVERSION_TEXT="\\\"$version\\\"" \
    -DNAME_TEXT="\\\"$name\\\"" -DFILE_TEXT="\\\"$name.exe\\\"" -O coff local-transcribe.rc resources.o
x86_64-w64-mingw32-gcc -std=c11 -municode $subsystem -Os -Wall -Wextra -Werror -static -s \
    -Wl,--no-insert-timestamp -Wl,--dynamicbase -Wl,--nxcompat -Wl,--high-entropy-va \
    -o "$out" "$name.c" resources.o
