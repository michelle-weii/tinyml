#!/bin/bash
# Compile coverspec_poster.tex (needs visuals/*.pdf, see make_pngs.sh) with Tectonic and save a 150-dpi PNG.  bash poster/make_poster.sh
set -e
cd "$(dirname "$0")"
T=${TECTONIC:-/data/cl/u/mjwei/bin/tectonic}
export TECTONIC_CACHE_DIR=${TECTONIC_CACHE_DIR:-/data/cl/u/mjwei/.cache/tectonic}
export XDG_CONFIG_HOME=${XDG_CONFIG_HOME:-/data/cl/u/mjwei/coverspec_env/cache}
"$T" coverspec_poster.tex
gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r150 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile=coverspec_poster.png coverspec_poster.pdf
