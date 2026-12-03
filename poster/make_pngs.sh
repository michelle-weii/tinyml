#!/bin/bash
# Compile visuals/*.tex with Tectonic and save 900-dpi PNGs next to them.  bash poster/make_pngs.sh [name ...]
set -e
cd "$(dirname "$0")/visuals"
T=${TECTONIC:-/data/cl/u/mjwei/bin/tectonic}
export TECTONIC_CACHE_DIR=${TECTONIC_CACHE_DIR:-/data/cl/u/mjwei/.cache/tectonic}
export XDG_CONFIG_HOME=${XDG_CONFIG_HOME:-/data/cl/u/mjwei/coverspec_env/cache}   # ~/.config is not readable from batch shells
[ -x "$T" ] || { echo "no Tectonic at $T"; exit 1; }
mkdir -p "$TECTONIC_CACHE_DIR"
[ $# -gt 0 ] || set -- $(ls *.tex | sed 's/\.tex$//')
for n in "$@"; do
  "$T" "$n.tex"
  gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r900 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile="$n.png" "$n.pdf"
  echo "poster/visuals/$n.png"
done
