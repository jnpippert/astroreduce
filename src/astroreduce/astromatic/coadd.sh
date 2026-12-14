#!/usr/bin/env bash
# Coadd (stack) of frames resample.sh put onto one grid, with SWarp: no
# second resampling and no background subtraction, just the combination,
# onto exactly the grid of the resampling (<resampled dir>/grid.head).
# Their weight maps (<frame>.resamp.weight.fits) are the input weights.
#   -> <outdir>/<name>.fits         the stack
#   -> <outdir>/<name>.weight.fits  its weight map
#
# Usage: coadd.sh [--configs DIR] [--resampled DIR] [--outdir DIR] [--name NAME]
#                 [--nthreads N] [--combine TYPE] [--title TEXT] [file1.resamp.fits ...]
#   --resampled   the resampled frames and their grid.head (default: resampled)
#                 without files given, all *.resamp.fits in it are stacked
#   --combine     MEDIAN, AVERAGE, WEIGHTED, CLIPPED, ... (default: swarp.conf)
#   --title       the section title printed (default: Coadd), e.g. for the
#                 background step's median reference
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIGS="$HERE"
RESAMPLED="resampled"
OUTDIR="coadd"
NAME="coadd"
NTHREADS=0
COMBINE=""
TITLE="Coadd"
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
        --resampled) RESAMPLED="$2"; shift 2 ;;
        --outdir) OUTDIR="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --nthreads|--NTHREADS) NTHREADS="$2"; shift 2 ;;
        --combine) COMBINE="$2"; shift 2 ;;
        --title) TITLE="$2"; shift 2 ;;
        *.weight.fits) shift ;;  # weight maps are found next to their frames
        *.fits) FILES+=("$1"); shift ;;
        *) echo "coadd.sh: ignoring argument $1"; shift ;;
    esac
done

[[ -d "$RESAMPLED" ]] || { echo "ERROR coadd.sh: no resampled frames ($RESAMPLED): run the resampling first"; exit 1; }
RESAMPLED="$(cd "$RESAMPLED" && pwd)"
if [[ ${#FILES[@]} -eq 0 ]]; then
    shopt -s nullglob
    FILES=("$RESAMPLED"/*.resamp.fits)
    shopt -u nullglob
fi
if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "ERROR coadd.sh: no *.resamp.fits frames in $RESAMPLED: run the resampling first"
    exit 1
fi
GRID="$RESAMPLED/grid.head"
[[ -s "$GRID" ]] || { echo "ERROR coadd.sh: no grid $GRID: run the resampling first"; exit 1; }
SWARP="$(command -v swarp || true)"
[[ -n "$SWARP" ]] || { echo "ERROR coadd.sh: SWarp not found (swarp)"; exit 1; }

CONFIGS="$(cd "$CONFIGS" && pwd)"
mkdir -p "$OUTDIR"
OUTDIR="$(cd "$OUTDIR" && pwd)"
INPUTS=()
for FILE in "${FILES[@]}"; do
    INPUTS+=("$(cd "$(dirname "$FILE")" && pwd)/$(basename "$FILE")")
done

OPTIONS=()
[[ -n "$COMBINE" ]] && OPTIONS+=(-COMBINE_TYPE "$COMBINE")
WEIGHTS=()
for INPUT in "${INPUTS[@]}"; do
    [[ -f "${INPUT%.fits}.weight.fits" ]] && WEIGHTS+=("${INPUT%.fits}.weight.fits")
done
if [[ ${#WEIGHTS[@]} -eq ${#INPUTS[@]} ]]; then
    WEIGHT_LIST="$(IFS=,; echo "${WEIGHTS[*]}")"
    OPTIONS+=(-WEIGHT_TYPE MAP_WEIGHT -WEIGHT_IMAGE "$WEIGHT_LIST")
else
    [[ ${#WEIGHTS[@]} -gt 0 ]] && echo "WARNING coadd.sh: only ${#WEIGHTS[@]} of ${#INPUTS[@]} frames have a weight map: stacking without weights"
    OPTIONS+=(-WEIGHT_TYPE NONE)
fi

printf "\n########## %s ##########\n\n" "$TITLE"
echo "##PROGRESS 1 1 SWarp $(echo "$TITLE" | tr '[:upper:]' '[:lower:]'): ${#INPUTS[@]} frames"
echo "~~~~~~~~~~ SWarp: ${#INPUTS[@]} resampled frames -> $OUTDIR/$NAME.fits, using ${NTHREADS} thread(s) (0 = all)"
# <name>.head: the output header SWarp reads for <name>.fits, i.e. the grid of the resampling
cp "$GRID" "$OUTDIR/$NAME.head"
(
    # SWarp keeps its swap files (VMEM_DIR) in the working directory
    cd "$OUTDIR"
    "$SWARP" "${INPUTS[@]}" -c "$CONFIGS/swarp.conf" \
        -IMAGEOUT_NAME "$NAME.fits" -WEIGHTOUT_NAME "$NAME.weight.fits" \
        -RESAMPLE N -SUBTRACT_BACK N -FSCALASTRO_TYPE NONE \
        -RESAMPLE_DIR "$OUTDIR" -VMEM_DIR "$OUTDIR" \
        -NTHREADS "$NTHREADS" -WRITE_XML N -COPY_KEYWORDS OBJECT,FILTER,TELESCOP,INSTRUME \
        "${OPTIONS[@]}" 2>&1 \
        | sed -E $'s/\x1b\\[[0-9;]*[A-Za-z]//g' | awk '(!/^> / || /Error|WARNING/) && !/header data read in/'
)
STATUS=$?
rm -f "$OUTDIR/$NAME.head"
if [[ $STATUS -ne 0 ]] || [[ ! -s "$OUTDIR/$NAME.fits" ]]; then
    echo "ERROR coadd.sh: SWarp did not write $OUTDIR/$NAME.fits"
    exit 1
fi
echo "~~~~~~~~~~ stack written: $OUTDIR/$NAME.fits (weights: $NAME.weight.fits)"
