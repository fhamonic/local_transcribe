#!/bin/sh
# Runs the bundle's own Python on the core, from wherever the bundle is and through a link to this script
here=$(dirname "$(readlink -f "$0")")
exec "$here/runtime/python/bin/python3.12" -I -B -m local_transcribe "$@"
