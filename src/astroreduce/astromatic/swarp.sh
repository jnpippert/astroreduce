#!/usr/bin/env bash
# Resampling + stacking of reduced frames with SWarp (after qhyreduce's coadd.sh).
# The frames carry their WCS in the header (the SCAMP solution of wcs.sh).
# With <frame>.weight.fits next to every frame (hot-pixel mask), those are
# the input weights: weight 0 pixels do not enter the stack.
#   -> <outdir>/<name>.fits         the stack
#   -> <outdir>/<name>.weight.fits  its weight map
#
# Usage: swarp.sh [--configs DIR] [--outdir DIR] [--name NAME] [--nthreads N]
#                 [--center RA,DEC] [--size W,H] [--resampling TYPE] [--combine TYPE]
#                 [--keep-resampled] file1.fits [file2.fits ...]
#   --center      e.g. 21:29:58.3,+12:10:01 (default: the centre of all frames)
#   --size        output size in pixels (default: everything the frames cover)
#   --resampling  NEAREST, BILINEAR, LANCZOS2, LANCZOS3, LANCZOS4 (default: swarp.conf)
#   --combine     MEDIAN, AVERAGE, WEIGHTED, CLIPPED, ... (default: swarp.conf)
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIGS="$HERE"
OUTDIR="coadd"
NAME="coadd"
NTHREADS=0
CENTER=""
SIZE=""
RESAMPLING=""
COMBINE=""
KEEP_RESAMPLED=0
FILES=()

# SWarp may live outside a GUI app's PATH
export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"

help() {
    sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        h|-h|--help) help ;;
        --configs) CONFIGS="$2"; shift 2 ;;
        --outdir) OUTDIR="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --nthreads|--NTHREADS) NTHREADS="$2"; shift 2 ;;
        --center) CENTER="$2"; shift 2 ;;
        --size) SIZE="$2"; shift 2 ;;
        --resampling) RESAMPLING="$2"; shift 2 ;;
        --combine) COMBINE="$2"; shift 2 ;;
        --keep-resampled) KEEP_RESAMPLED=1; shift ;;
        *.weight.fits) shift ;;  # weight maps are found next to their frames
        *.fits) FILES+=("$1"); shift ;;
        *) echo "swarp.sh: ignoring argument $1"; shift ;;
    esac
done

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "swarp.sh: no *.fits files given"
    exit 1
fi
SWARP="$(command -v swarp || true)"
[[ -n "$SWARP" ]] || { echo "ERROR swarp.sh: SWarp not found (swarp)"; exit 1; }

CONFIGS="$(cd "$CONFIGS" && pwd)"
mkdir -p "$OUTDIR/resampled"
OUTDIR="$(cd "$OUTDIR" && pwd)"
INPUTS=()
for FILE in "${FILES[@]}"; do
    INPUTS+=("$(cd "$(dirname "$FILE")" && pwd)/$(basename "$FILE")")
done

# where and how big: given, or from the frames themselves
if [[ -n "$CENTER" ]]; then
    PLACE=(-CENTER_TYPE MANUAL -CENTER "$CENTER")
else
    PLACE=(-CENTER_TYPE ALL)
fi
PLACE+=(-IMAGE_SIZE "${SIZE:-0}")
OPTIONS=()
[[ -n "$RESAMPLING" ]] && OPTIONS+=(-RESAMPLING_TYPE "$RESAMPLING")
[[ -n "$COMBINE" ]] && OPTIONS+=(-COMBINE_TYPE "$COMBINE")
# hot-pixel weight maps (<frame>.weight.fits): used when every frame has one
WEIGHTS=()
for INPUT in "${INPUTS[@]}"; do
    [[ -f "${INPUT%.fits}.weight.fits" ]] && WEIGHTS+=("${INPUT%.fits}.weight.fits")
done
if [[ ${#WEIGHTS[@]} -eq ${#INPUTS[@]} ]]; then
    WEIGHT_LIST="$(IFS=,; echo "${WEIGHTS[*]}")"
    OPTIONS+=(-WEIGHT_TYPE MAP_WEIGHT -WEIGHT_IMAGE "$WEIGHT_LIST")
    echo "~~~~~~~~~~ hot-pixel weight maps for all ${#INPUTS[@]} frames"
else
    [[ ${#WEIGHTS[@]} -gt 0 ]] && echo "WARNING swarp.sh: only ${#WEIGHTS[@]} of ${#INPUTS[@]} frames have a weight map: stacking without weights"
    OPTIONS+=(-WEIGHT_TYPE NONE)
fi
if [[ $KEEP_RESAMPLED -eq 1 ]]; then
    OPTIONS+=(-DELETE_TMPFILES N)
else
    OPTIONS+=(-DELETE_TMPFILES Y)
fi

printf "\n########## Resampling and Stacking ##########\n\n"
echo "##PROGRESS 1 1 SWarp: ${#INPUTS[@]} frames"
echo "~~~~~~~~~~ SWarp: ${#INPUTS[@]} frames -> $OUTDIR/$NAME.fits, using ${NTHREADS} thread(s) (0 = all)"
(
    # SWarp keeps its swap files (VMEM_DIR) in the working directory
    cd "$OUTDIR"
    "$SWARP" "${INPUTS[@]}" -c "$CONFIGS/swarp.conf" \
        -IMAGEOUT_NAME "$NAME.fits" -WEIGHTOUT_NAME "$NAME.weight.fits" \
        -RESAMPLE_DIR "$OUTDIR/resampled" -VMEM_DIR "$OUTDIR" \
        -NTHREADS "$NTHREADS" -WRITE_XML N -COPY_KEYWORDS OBJECT,FILTER,TELESCOP,INSTRUME \
        "${PLACE[@]}" "${OPTIONS[@]}" 2>&1 \
        | sed -E $'s/\x1b\\[[0-9;]*[A-Za-z]//g' | awk '!/^> / || /Error|WARNING/'
)
STATUS=$?
[[ $KEEP_RESAMPLED -eq 1 ]] || rmdir "$OUTDIR/resampled" 2>/dev/null
if [[ $STATUS -ne 0 ]] || [[ ! -s "$OUTDIR/$NAME.fits" ]]; then
    echo "ERROR swarp.sh: SWarp did not write $OUTDIR/$NAME.fits"
    exit 1
fi
echo "~~~~~~~~~~ stack written: $OUTDIR/$NAME.fits (weights: $NAME.weight.fits)"
