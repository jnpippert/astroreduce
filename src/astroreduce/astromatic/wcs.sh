#!/usr/bin/env bash
# Astrometric (WCS) solution of reduced frames, adapted from qhyreduce's wcs.sh:
#   1) SExtractor: a FITS_LDAC source catalogue per frame       -> <outdir>/<name>.ldac
#      (with <name>.weight.fits next to a frame as its weight map: hot pixels left out)
#   2) SCAMP: one astrometric solution for all catalogues (Gaia) -> <outdir>/<name>.head
#      Reference stars (python -m astroreduce.refcat), in this order:
#        a) the local cache (--refcat-dir) if it covers the field: no network
#        b) SCAMP downloads them itself: from --ref-server (default Strasbourg),
#           else from the next VizieR mirror that answers; the catalogue is
#           then stored in the cache. Needs SCAMP 2.15.1+ for the mirrors.
#      Check plots (scamp.conf CHECKPLOT_*, PNG) land in <outdir> too.
#   3) python -m astroreduce.astrometry: writes each .head into its frame's header,
#      plus SEEING / EPSILON / NSOURCES from the stars of its catalogue
#
# Usage: wcs.sh [--configs DIR] [--outdir DIR] [--nthreads N] [--python PY] [--refcat-dir DIR]
#               [--ref-server HOST] file1.fits ...
#   --ref-server: VizieR server tried first (default: REF_SERVER of scamp.conf)
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIGS="$HERE"
OUTDIR="astrometry"
NTHREADS=1
PYTHON="${PYTHON:-python3}"
REFCAT_DIR="$HOME/.astroreduce/refcat"
REF_SERVER=""
FILES=()

# the astromatic tools may live outside a GUI app's PATH
export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"

help() {
    echo "Usage: wcs.sh [--configs DIR] [--outdir DIR] [--nthreads N] [--python PY] [--refcat-dir DIR] [--ref-server HOST] file1.fits ..."
    echo "e.g.,  wcs.sh reduced/*.fits"
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        h|-h|--help) help ;;
        --configs) CONFIGS="$2"; shift 2 ;;
        --outdir) OUTDIR="$2"; shift 2 ;;
        --nthreads|--NTHREADS) NTHREADS="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        --refcat-dir) REFCAT_DIR="$2"; shift 2 ;;
        --ref-server) REF_SERVER="$2"; shift 2 ;;
        *.weight.fits) shift ;;  # weight maps are found next to their frames
        *.fits) FILES+=("$1"); shift ;;
        *) echo "wcs.sh: ignoring argument $1"; shift ;;
    esac
done

if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "wcs.sh: no *.fits files given"
    exit 1
fi

# SExtractor: 'sex' (also installed as 'source-extractor' by some packages)
SEX="$(command -v sex || command -v source-extractor || true)"
SCAMP="$(command -v scamp || true)"
[[ -n "$SEX" ]] || { echo "ERROR wcs.sh: SExtractor not found (sex / source-extractor)"; exit 1; }
[[ -n "$SCAMP" ]] || { echo "ERROR wcs.sh: SCAMP not found (scamp)"; exit 1; }

CONFIGS="$(cd "$CONFIGS" && pwd)"  # absolute: SCAMP runs inside $OUTDIR
mkdir -p "$OUTDIR"
N=${#FILES[@]}

strip_ansi() {  # SCAMP redraws its '> ...' progress lines with escape codes: keep the rest
    sed -E $'s/\x1b\\[[0-9;]*[A-Za-z]//g' | awk '!/^> / || /Error|WARNING/'
}

catalog() {  # <outdir>/<frame name without .fits>.<ext>
    local name
    name="$(basename "$1")"
    echo "$OUTDIR/${name%.fits}.$2"
}

printf "\n########## Extracting Sources ##########\n\n"
i=0
CATALOGS=()
for FILE in "${FILES[@]}"; do
    i=$((i + 1))
    echo "##PROGRESS $i $N SExtractor $(basename "$FILE")"
    WEIGHT="${FILE%.fits}.weight.fits"
    if [[ -f "$WEIGHT" ]]; then  # hot-pixel weight map: weight 0 pixels are left out
        echo "~~~~~~~~~~ SExtracting $FILE (weights: $(basename "$WEIGHT"))"
        WEIGHT_ARGS=(-WEIGHT_TYPE MAP_WEIGHT -WEIGHT_IMAGE "$WEIGHT")
    else
        echo "~~~~~~~~~~ SExtracting $FILE"
        WEIGHT_ARGS=(-WEIGHT_TYPE NONE)
    fi
    "$SEX" "$FILE" -c "$CONFIGS/sex.conf" \
        -PARAMETERS_NAME "$CONFIGS/sex.param" \
        -STARNNW_NAME "$CONFIGS/default.nnw" \
        -CATALOG_NAME "$(catalog "$FILE" ldac)" "${WEIGHT_ARGS[@]}" \
        -NTHREADS 1 -VERBOSE_TYPE QUIET -WRITE_XML N  # more threads: only the ATLAS warning, no speedup
    CATALOGS+=("$(catalog "$FILE" ldac)")
done

printf "\n########## Solving World Coordinate System ##########\n\n"
echo "##PROGRESS $N $N SCAMP: $N catalogues"
echo "~~~~~~~~~~ Using $NTHREADS core(s) to solve the WCS"
rm -f "${CATALOGS[@]/%.ldac/.head}"  # no stale solutions from an earlier run
[[ -n "$REF_SERVER" ]] || REF_SERVER="$(awk '$1 == "REF_SERVER" {print $2; exit}' "$CONFIGS/scamp.conf")"
REFCAT_ARGS=(--dir "$REFCAT_DIR" --scamp-conf "$CONFIGS/scamp.conf" --server "$REF_SERVER")
REFCAT="$("$PYTHON" -m astroreduce.refcat find "${REFCAT_ARGS[@]}" "${FILES[@]}")"

run_scamp() {  # SCAMP on all catalogues, with the reference-star options "$@"
    (
        # SCAMP writes its .head files (and check plots) next to the catalogues
        cd "$OUTDIR"
        "$SCAMP" "${CATALOGS[@]##*/}" -c "$CONFIGS/scamp.conf" -NTHREADS "$NTHREADS" \
            -WRITE_XML N "$@" 2>&1 | strip_ansi
    )
}

if [[ -n "$REFCAT" ]]; then
    echo "~~~~~~~~~~ Reference stars from the local cache: $REFCAT"
    run_scamp -ASTREF_CATALOG FILE -ASTREFCAT_NAME "$REFCAT"
    SCAMP_STATUS=$?
else
    # SCAMP downloads the stars itself: the selected server, then the mirrors
    SCAMP_STATUS=1
    SERVERS=()
    while IFS= read -r SERVER; do SERVERS+=("$SERVER"); done \
        < <("$PYTHON" -m astroreduce.refcat servers --server "$REF_SERVER")
    for SERVER in "${SERVERS[@]}"; do
        if ! "$PYTHON" -m astroreduce.refcat scamp-ok --server "$SERVER" --scamp-conf "$CONFIGS/scamp.conf"; then
            continue
        fi
        echo "~~~~~~~~~~ SCAMP downloads the reference stars from $SERVER"
        SAVED="$(mktemp -d)"
        run_scamp -REF_SERVER "$SERVER" -SAVE_REFCATALOG Y -REFOUT_CATPATH "$SAVED"
        SCAMP_STATUS=$?
        if [[ $SCAMP_STATUS -eq 0 ]] && [[ -n "$(ls -A "$SAVED")" ]]; then
            "$PYTHON" -m astroreduce.refcat store "${REFCAT_ARGS[@]}" --server "$SERVER" --from "$SAVED" "${FILES[@]}"
        fi
        rm -rf "$SAVED"
        [[ $SCAMP_STATUS -eq 0 ]] && break
        echo "~~~~~~~~~~ SCAMP failed with $SERVER, trying the next server"
    done
    if [[ $SCAMP_STATUS -ne 0 ]]; then  # the header step below reports the frames as unsolved
        echo "ERROR wcs.sh: no reference stars for this field (no cache, no VizieR server worked)"
    fi
fi

printf "\n########## Writing WCS and Quality Header ##########\n\n"
"$PYTHON" -m astroreduce.astrometry --catalogs "$OUTDIR" "${FILES[@]}"
