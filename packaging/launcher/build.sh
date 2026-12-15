#!/usr/bin/env bash
# Builds local-transcribe.exe from local-transcribe.c with Ubuntu's mingw-w64. Two builds with the same compiler give
# the same bytes: the linker writes no time stamp.
# Usage: build.sh VERSION OUT.exe     (VERSION such as 0.2.0)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
version=$1 out=$(realpath -m "$2")
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cp "$here"/local-transcribe.{c,rc,manifest} "$tmp"; cd "$tmp"  # the object files' paths do not enter the program
x86_64-w64-mingw32-windres -DVERSION_COMMAS="${version//./,},0" -DVERSION_TEXT="\\\"$version\\\"" -O coff \
    local-transcribe.rc resources.o
x86_64-w64-mingw32-gcc -std=c11 -municode -mconsole -Os -Wall -Wextra -Werror -static -s \
    -Wl,--no-insert-timestamp -Wl,--dynamicbase -Wl,--nxcompat -Wl,--high-entropy-va \
    -o "$out" local-transcribe.c resources.o
