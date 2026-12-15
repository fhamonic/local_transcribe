#!/bin/bash
# Builds the small ffmpeg of the Windows bundle: FFmpeg with its own decoders and file formats, soxr and zlib, and no
# other library but the compiler's own runtime. Run in the image of the Dockerfile beside it, without a network:
#   docker build -t local-transcribe-ffmpeg THIS_FOLDER
#   docker run --rm --network none -v SOURCES:/src:ro -v OUT:/out -v THIS_FOLDER:/recipe:ro local-transcribe-ffmpeg \
#     bash /recipe/build.sh
# SOURCES holds the three archives of sources.sha256. OUT gets bin/, the programs; configure.txt, what FFmpeg says it
# holds; and objects.txt, every object compiled, to look up the licence of each.
set -euo pipefail
# The name that ffmpeg -version gives: the core keeps that line, and extracts the audio again when it changes
version=9.1-37-g7f29bba21b-soxr-zlib
cross=x86_64-w64-mingw32ucrt  # the C library that Windows 10 and 11 have, not the old msvcrt.dll
pre=/build/prefix
export SOURCE_DATE_EPOCH=0 LC_ALL=C TZ=UTC
(cd /src && sha256sum -c /recipe/sources.sha256)
# Parts of the compiler's runtime end up in every program, so its source is handed out as well: the image must have the
# versions that SOURCES.txt names
runtime=$(dpkg-query -W -f '${Package} ${Version}\n' mingw-w64-ucrt64-dev gcc-mingw-w64-ucrt64 | sort | xargs)
if [ "$runtime" != "gcc-mingw-w64-ucrt64 14.2.0-19+27+b1 mingw-w64-ucrt64-dev 12.0.0-5" ]; then
  echo "error: another runtime than the one whose source goes with these programs: $runtime"; exit 1
fi
mkdir -p /build "$pre"; cd /build
while read -r _ archive; do tar -xf "/src/$archive"; done < /recipe/sources.sha256

( cd zlib-*/; make -s -j"$(nproc)" -f win32/Makefile.gcc PREFIX=$cross- libz.a
  install -D -t "$pre/lib" libz.a; install -D -m644 -t "$pre/include" zlib.h zconf.h )

# OpenMP off: it would bring libgomp and winpthreads in, and ffmpeg's aresample does not use soxr's threads
{ cmake -S soxr-*-Source -B soxr -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=x86_64 \
  -DCMAKE_C_COMPILER=$cross-gcc -DCMAKE_RC_COMPILER=$cross-windres -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$pre" -DBUILD_SHARED_LIBS=OFF -DWITH_OPENMP=OFF -DWITH_LSR_BINDINGS=OFF -DBUILD_TESTS=OFF \
  -DBUILD_EXAMPLES=OFF && cmake --build soxr -j"$(nproc)" && cmake --install soxr
} > soxr.log 2>&1 || { tail -40 soxr.log; exit 1; }

cd FFmpeg-*/
echo "$version" > FF_VERSION
# No --enable-gpl, --enable-version3 or --enable-nonfree: the result stays under the LGPL 2.1 or later.
# perlin and codecview are left out: FFmpeg builds these filters without --enable-gpl, but libavfilter/perlin.c and
# qp_table.c, which they need, are under the GPL.
# -static: libgcc and winpthreads (for two timers) go into the DLLs; else they would ask for libwinpthread-1.dll.
# x86 assembly must stay on (nasm): without it AAC, Opus, Vorbis and MP3 decode to other samples.
PKG_CONFIG_LIBDIR="$pre/lib/pkgconfig" ./configure --prefix=/ffmpeg --arch=x86_64 --target-os=mingw32 \
  --cross-prefix=$cross- --pkg-config=pkg-config --extra-cflags="-I$pre/include" \
  --extra-ldflags="-L$pre/lib -static -Wl,--no-insert-timestamp" \
  --enable-shared --disable-static --disable-autodetect --enable-zlib --enable-libsoxr \
  --disable-filter=perlin --disable-filter=codecview \
  --disable-network --disable-avdevice --disable-doc --disable-ffplay --disable-debug > /out/configure.txt \
  || { tail -30 ffbuild/config.log; exit 1; }
make -s -j"$(nproc)" > /build/make.log 2>&1 || { tail -40 /build/make.log; exit 1; }
# Neither configure nor `ffmpeg -L` tells of a file under the GPL that is compiled all the same, as those two are: look
# in every source and header that make recorded for an object. opt_common.c, itself under the LGPL, holds the text of
# each licence for `ffmpeg -L`.
find . -name '*.d' -exec cat {} + | tr -s ' \\' '\n' | sort -u > /build/depends.txt
compiled=$(while read -r file; do if [ -f "$file" ]; then echo "$file"; fi; done < /build/depends.txt)
if grep -lzP 'GNU[\s*;#/]+General[\s*;#/]+Public' $compiled | grep -vx fftools/opt_common.c; then
  echo "error: these files of FFmpeg are compiled, and are under the GPL"; exit 1
fi
echo "FFmpeg: $(wc -l <<< "$compiled") files compiled or included, none under the GPL"
make -s install DESTDIR=/build/installed > /dev/null 2>&1
mkdir -p /out/bin; cp /build/installed/ffmpeg/bin/*.{exe,dll} /out/bin/
(cd /build; find FFmpeg-* zlib-* soxr -name '*.o' -o -name '*.obj' | sort) > /out/objects.txt
$cross-gcc --version | head -1; nasm -v; ls -l /out/bin
