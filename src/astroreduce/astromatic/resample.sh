#!/usr/bin/env bash
# Resampling of reduced frames with SWarp: every frame onto one common grid,
# not stacked (coadd.sh does that, after any steps in between). Every
# resampled frame covers the whole grid (as a single-frame coadd: same size
# and WCS for all, so a pixel is the same sky position in every frame).
# The frames carry their WCS in the header (the SCAMP solution of wcs.sh).
# With <frame>.weight.fits next to every frame (hot-pixel mask / maskfits),
# those are the input weights and get resampled too.
#   -> <outdir>/<frame>.resamp.fits         every frame on the whole grid
#   -> <outdir>/<frame>.resamp.weight.fits  its weight map
#   -> <outdir>/grid.head                   the grid (coadd.sh stacks onto it)
#
# Usage: resample.sh [--configs DIR] [--outdir DIR] [--nthreads N] [--python PY]
#                    [--center RA,DEC] [--size W,H] [--resampling TYPE]
#                    [--renormalize-flux] file1.fits [file2.fits ...]
#   --python      interpreter with astroreduce (default: $ASTROPYPE_PYTHON or python3)
#   --center      e.g. 21:29:58.3,+12:10:01 (default: the centre of all frames)
#   --size        grid size in pixels (default: everything the frames cover)
#   --resampling  NEAREST, BILINEAR, LANCZOS2, LANCZOS3, LANCZOS4 (default: swarp.conf)
#   --renormalize-flux  frames of several runs: flux scales from SCAMP's raw
#                 FLXSCRAW, relative to the median of all frames
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIGS="$HERE"
OUTDIR="resampled"
NTHREADS=0
CENTER=""
SIZE=""
RESAMPLING=""
PYTHON="${ASTROPYPE_PYTHON:-python3}"
FILES=()
FLUX_OPTIONS=()

# SWarp may live outside a GUI app's PATH
export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"

help() {
    sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        h|-h|--help) help ;;
        --configs) CONFIGS="$2"; shift 2 ;;
        --outdir) OUTDIR="$2"; shift 2 ;;
        --nthreads|--NTHREADS) NTHREADS="$2"; shift 2 ;;
        --center) CENTER="$2"; shift 2 ;;
        --size) SIZE="$2"; shift 2 ;;
        --resampling) RESAMPLING="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        --renormalize-flux) FLUX_OPTIONS=(--renormalize-flux); shift ;;
        *.weight.fits) shift ;;  # weight maps are found next to their frames
        *.fits) FILES+=("$1"); shift ;;
        *) echo "resample.sh: ignoring argument $1"; shift ;;
    esac
done

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "resample.sh: no *.fits files given"
    exit 1
fi
SWARP="$(command -v swarp || true)"
[[ -n "$SWARP" ]] || { echo "ERROR resample.sh: SWarp not found (swarp)"; exit 1; }

CONFIGS="$(cd "$CONFIGS" && pwd)"
mkdir -p "$OUTDIR"
OUTDIR="$(cd "$OUTDIR" && pwd)"
INPUTS=()
for FILE in "${FILES[@]}"; do
    INPUTS+=("$(cd "$(dirname "$FILE")" && pwd)/$(basename "$FILE")")
done
# frames of an earlier resampling would be stacked along with the new ones
rm -f "$OUTDIR"/*.resamp.fits "$OUTDIR"/*.resamp.weight.fits "$OUTDIR/grid.fits" "$OUTDIR/grid.head"

printf "\n########## Resampling ##########\n\n"
echo "##PROGRESS 1 1 SWarp resampling: ${#INPUTS[@]} frames"

# where and how big: given, or from the frames themselves
if [[ -n "$CENTER" ]]; then
    PLACE=(-CENTER_TYPE MANUAL -CENTER "$CENTER")
else
    PLACE=(-CENTER_TYPE ALL)
fi
PLACE+=(-IMAGE_SIZE "${SIZE:-0}")
OPTIONS=()
[[ -n "$RESAMPLING" ]] && OPTIONS+=(-RESAMPLING_TYPE "$RESAMPLING")
# weight maps (<frame>.weight.fits): used when every frame has one
WEIGHTS=()
for INPUT in "${INPUTS[@]}"; do
    [[ -f "${INPUT%.fits}.weight.fits" ]] && WEIGHTS+=("${INPUT%.fits}.weight.fits")
done
if [[ ${#WEIGHTS[@]} -eq ${#INPUTS[@]} ]]; then
    WEIGHT_LIST="$(IFS=,; echo "${WEIGHTS[*]}")"
    OPTIONS+=(-WEIGHT_TYPE MAP_WEIGHT -WEIGHT_IMAGE "$WEIGHT_LIST")
    echo "~~~~~~~~~~ weight maps for all ${#INPUTS[@]} frames"
else
    [[ ${#WEIGHTS[@]} -gt 0 ]] && echo "WARNING resample.sh: only ${#WEIGHTS[@]} of ${#INPUTS[@]} frames have a weight map: resampling without weights"
    OPTIONS+=(-WEIGHT_TYPE NONE)
fi

swarp_run() {  # SWarp in OUTDIR (it keeps its swap files, VMEM_DIR, there), log without escapes and progress
    (
        cd "$OUTDIR"
        "$SWARP" "${INPUTS[@]}" -c "$CONFIGS/swarp.conf" \
            -IMAGEOUT_NAME grid.fits -WEIGHTOUT_NAME grid.weight.fits \
            -RESAMPLE_DIR "$OUTDIR" -VMEM_DIR "$OUTDIR" -NTHREADS "$NTHREADS" -WRITE_XML N \
            "$@" 2>&1 \
            | sed -E $'s/\x1b\\[[0-9;]*[A-Za-z]//g' | awk '(!/^> / || /Error|WARNING/) && !/header data read in/'
    )
}

# 1) the grid: header only, as an ASCII .head (80-character cards up to END)
GRID_LOG="$(swarp_run -HEADER_ONLY Y "${PLACE[@]}" "${OPTIONS[@]}")"  # printed only if it fails
if [[ -s "$OUTDIR/grid.fits" ]]; then
    fold -w 80 "$OUTDIR/grid.fits" | sed '/^END /q' > "$OUTDIR/grid.head"
fi
rm -f "$OUTDIR/grid.fits" "$OUTDIR/grid.weight.fits"
if ! grep -q '^END' "$OUTDIR/grid.head" 2>/dev/null; then
    rm -f "$OUTDIR/grid.head"
    [[ -n "$GRID_LOG" ]] && echo "$GRID_LOG"
    echo "ERROR resample.sh: SWarp did not write the grid ($OUTDIR/grid.head)"
    exit 1
fi
# 2) every frame onto that grid (grid.head is the header of grid.fits), not stacked
echo "~~~~~~~~~~ SWarp: ${#INPUTS[@]} frames -> $OUTDIR/*.resamp.fits, using ${NTHREADS} thread(s) (0 = all)"
swarp_run -COMBINE N -DELETE_TMPFILES N -COPY_KEYWORDS OBJECT,FILTER,TELESCOP,INSTRUME,DATE-OBS,EGAIN,FLXSCRAW \
    "${OPTIONS[@]}"
STATUS=$?
rm -f "$OUTDIR/grid.fits" "$OUTDIR/grid.weight.fits"
MISSING=0
for INPUT in "${INPUTS[@]}"; do
    NAME="$(basename "${INPUT%.fits}")"
    [[ -s "$OUTDIR/$NAME.resamp.fits" ]] || { echo "WARNING resample.sh: no $NAME.resamp.fits"; MISSING=$((MISSING + 1)); }
done
if [[ $STATUS -ne 0 ]] || [[ $MISSING -eq ${#INPUTS[@]} ]]; then
    echo "ERROR resample.sh: SWarp did not resample the frames"
    exit 1
fi
# SWarp cuts each to its own footprint: into the whole grid, all alike
"$PYTHON" -m astroreduce.resampling --grid "$OUTDIR/grid.head" ${FLUX_OPTIONS[@]+"${FLUX_OPTIONS[@]}"} \
    "$OUTDIR"/*.resamp.fits || {
    echo "ERROR resample.sh: could not put the resampled frames onto the grid"
    exit 1
}
echo "~~~~~~~~~~ resampled: $(( ${#INPUTS[@]} - MISSING )) of ${#INPUTS[@]} frames in $OUTDIR (grid: grid.head)"
