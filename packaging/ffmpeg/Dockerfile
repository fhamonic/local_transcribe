# The compilers of build.sh, from Debian's archive as it was on one day: the same tools whenever the image is made
FROM debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
ARG DAY=20261123T000000Z
RUN rm /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/%s/%s %s main\n' \
      debian "$DAY" trixie debian-security "$DAY" trixie-security > /etc/apt/sources.list \
 && apt-get update -qq \
 && apt-get install -qq --no-install-recommends \
      gcc libc6-dev gcc-mingw-w64-ucrt64 make cmake nasm pkg-config xz-utils > /dev/null
