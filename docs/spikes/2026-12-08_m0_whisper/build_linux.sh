#!/usr/bin/env bash
# Portable Linux whisper-server with the Vulkan backend, built on Ubuntu 22.04 (glibc 2.35 baseline).
#
# Source: whisper.cpp v1.9.5 plus a46fadb (DTW median filter fix), the pin of ../2026-12-08_backend_probe.
# Toolchain: an ubuntu:22.04 container (docker run --rm, bind mounts, no image built) with the LunarG Vulkan SDK
# tarball for current Vulkan headers, glslc and SPIRV-Headers. Every .so lands next to the executables, which
# find them through RUNPATH $ORIGIN; ggml loads the best ggml-cpu-* variant and ggml-vulkan from that folder.
#
#   build_linux.sh            Clone or check the source, build, install into WORK/bin/whisper-vulkan, check glibc.
#
# Environment: SDK_VERSION (default: the version pinned below; "latest" asks vulkan.lunarg.com).
# Rerunning is safe: the clone, the SDK download and the CMake build tree are reused when they match.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
WORK=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["work"])' "$ROOT/local/config.json")

TAG=v1.9.5
TAG_COMMIT=d1be6fde11ac6e0407606b4e42fe72d34add8037
PICK=a46fadb36a9bbaf40021c5135fb3ee34cca6a42b
REPO=https://github.com/ggml-org/whisper.cpp

# Latest LunarG Linux SDK on 2026-12-08 (vulkan.lunarg.com/sdk/latest/linux.txt), sha256 from
# vulkan.lunarg.com/sdk/sha/<version>/linux/vulkan_sdk.tar.xz.json
PINNED_SDK=1.4.363.1
PINNED_SDK_SHA=b7867d8ca658563813af666f34b93db87f1b1c7d9d69d97e924c210c7ba33eb8
SDK_VERSION=${SDK_VERSION:-$PINNED_SDK}
[[ $SDK_VERSION == latest ]] && SDK_VERSION=$(curl -fsS https://vulkan.lunarg.com/sdk/latest/linux.txt)

SRC=$WORK/src/whisper.cpp
BUILD=build-vulkan-linux                       # inside SRC
OUT=$WORK/bin/whisper-vulkan
CACHE=$WORK/cache
mkdir -p "$WORK/src" "$OUT" "$CACHE"

# --- source -----------------------------------------------------------------------------------------------------
if [[ ! -d $SRC/.git ]]; then
    git -c advice.detachedHead=false clone -q --depth=1 --branch "$TAG" "$REPO" "$SRC"
    git -C "$SRC" fetch -q --depth=2 origin "$PICK"
    git -C "$SRC" cherry-pick -n "$PICK"
fi
[[ $(git -C "$SRC" rev-parse HEAD) == "$TAG_COMMIT" ]] || { echo "source: HEAD is not $TAG ($TAG_COMMIT)"; exit 1; }
# The working tree must differ from the tag by exactly the cherry-picked commit.
want=$(git -C "$SRC" show "$PICK" | git -C "$SRC" patch-id --stable | cut -d' ' -f1)
have=$(git -C "$SRC" diff HEAD | git -C "$SRC" patch-id --stable | cut -d' ' -f1)
[[ $want == "$have" ]] || { echo "source: working tree is not $TAG + $PICK"; git -C "$SRC" status --short; exit 1; }
echo "source: $TAG ($TAG_COMMIT) + $PICK"

# --- Vulkan SDK tarball -----------------------------------------------------------------------------------------
SDK_TAR=$CACHE/vulkansdk-linux-x86_64-$SDK_VERSION.tar.xz
if [[ $SDK_VERSION == "$PINNED_SDK" ]]; then
    SDK_SHA=$PINNED_SDK_SHA
else
    SDK_SHA=$(curl -fsS "https://vulkan.lunarg.com/sdk/sha/$SDK_VERSION/linux/vulkan_sdk.tar.xz.json" |
              python3 -I -c 'import json, sys; print(json.load(sys.stdin)["sha"])')
fi
if [[ ! -f $SDK_TAR ]] || ! echo "$SDK_SHA  $SDK_TAR" | sha256sum -c --status; then
    curl -fL --retry 3 -o "$SDK_TAR.part" "https://sdk.lunarg.com/sdk/download/$SDK_VERSION/linux/vulkan_sdk.tar.xz"
    echo "$SDK_SHA  $SDK_TAR.part" | sha256sum -c --status || { echo "SDK sha256 mismatch"; exit 1; }
    mv "$SDK_TAR.part" "$SDK_TAR"
fi
echo "vulkan sdk: $SDK_VERSION sha256 $SDK_SHA"

# --- build in ubuntu:22.04 --------------------------------------------------------------------------------------
# apt needs root inside the container; everything that writes to the bind mounts runs as the host user (setpriv).
NAME=whisper_vulkan_build_$$
docker run --rm --name "$NAME" --network host \
    -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e SDK_VERSION="$SDK_VERSION" -e BUILD="$BUILD" \
    -v "$SRC:/src" -v "$CACHE:/cache" -v "$OUT:/out" \
    ubuntu:22.04 bash -euo pipefail -c '
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends build-essential cmake git curl xz-utils ca-certificates >/dev/null
mkdir -p /opt/vulkan_sdk /tmp/home && chown "$HOST_UID:$HOST_GID" /tmp/home
tar -xJf "/cache/vulkansdk-linux-x86_64-$SDK_VERSION.tar.xz" -C /opt/vulkan_sdk --strip-components=1
set +u; source /opt/vulkan_sdk/setup-env.sh; set -u   # VULKAN_SDK, PATH (glslc), CMAKE_PREFIX_PATH
echo "container: $(. /etc/os-release; echo $PRETTY_NAME), $(ldd --version | head -1), $(cmake --version | head -1), $(gcc --version | head -1), glslc $(glslc --version | head -1)"
as_user() { setpriv --reuid="$HOST_UID" --regid="$HOST_GID" --clear-groups env HOME=/tmp/home "$@"; }
cd /src
as_user mkdir -p "$BUILD"
as_user touch "$BUILD/configure.log" "$BUILD/build.log"   # created by the user, so the root redirections below keep that owner
as_user cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF -DGGML_VULKAN=ON \
    -DCMAKE_INSTALL_RPATH="\$ORIGIN" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DCMAKE_PREFIX_PATH="$VULKAN_SDK" -DGGML_CCACHE=OFF \
    -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=ON -DWHISPER_BUILD_SERVER=ON \
    > "$BUILD/configure.log" 2>&1 || { tail -40 "$BUILD/configure.log"; exit 1; }
# ggml-vulkan drops shader features the glslc at hand lacks: these lines say which ones were kept.
grep -iE "glslc|vulkan|spirv" "$BUILD/configure.log" || true
as_user cmake --build "$BUILD" --config Release -j "$(nproc)" > "$BUILD/build.log" 2>&1 || { grep -E "error" "$BUILD/build.log" | head -30; tail -20 "$BUILD/build.log"; exit 1; }
# Install: the two executables and the ggml and whisper shared objects (symlinks kept), flat, into /out. With
# BUILD_SHARED_LIBS all of them land in $BUILD/bin, the ggml-cpu-* and ggml-vulkan modules included. libparakeet,
# also built there, is needed by neither executable.
as_user find /out -mindepth 1 -delete
as_user cp -a "$BUILD/bin/whisper-server" "$BUILD/bin/whisper-cli" "$BUILD"/bin/libggml*.so* "$BUILD"/bin/libwhisper*.so* /out/
'
# The build tree and outputs are written as the host user; this catches anything that was not.
find "$SRC" "$OUT" "$CACHE" ! -user "$(id -u)" -print -quit | grep -q . && { echo "files not owned by $(id -un) under $SRC $OUT $CACHE"; exit 1; }
docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && { echo "container $NAME still exists"; exit 1; }

# --- checks on the host -----------------------------------------------------------------------------------------
echo "installed into $OUT:"
worst=0
for f in "$OUT"/*; do
    [[ -L $f ]] && continue
    g=$(objdump -T "$f" | grep -o 'GLIBC_[0-9.]*' | sort -V | tail -1)
    r=$(readelf -d "$f" | sed -n 's/.*(RUNPATH).*\[\(.*\)\]/\1/p')
    printf '  %-34s %9s  newest %-12s runpath %s\n' "$(basename "$f")" "$(stat -c %s "$f")" "${g:-none}" "${r:-none}"
    if [[ -n $g && $(printf '%s\nGLIBC_2.35\n' "$g" | sort -V | tail -1) != GLIBC_2.35 ]]; then worst=1; fi
    if [[ -n $r && $r != '$ORIGIN' ]]; then worst=1; fi
done
[[ $worst == 0 ]] || { echo "a file needs a glibc newer than 2.35 or has a RUNPATH other than \$ORIGIN"; exit 1; }
echo "ok: every file needs GLIBC_2.35 or older, RUNPATH \$ORIGIN"
