#!/usr/bin/env bash
# The astroreduce pipeline: one script for every run. astroreduce writes the
# run's config.yaml into a work directory and starts this script on it.
#
# Usage: pipeline.sh WORKDIR|CONFIG.yaml [--python PY] [--nproc N]
#                    [--no-reduction] [--no-mask] [--no-wcs] [--no-resample]
#                    [--no-background] [--no-coadd]
#   WORKDIR       the run's directory with its config.yaml (or the config itself)
#   --python      interpreter with astroreduce (and astropype) installed (default: $ASTROPYPE_PYTHON or python3)
#   --nproc       cores (default: the config's nproc)
#   --no-reduction  skip step 1 (redo astrometry/stack on the existing reduced/)
#   --no-mask       skip maskfits,  --no-wcs  skip step 2,  --no-resample  skip step 3
#   --no-background skip step 4,    --no-coadd  skip step 5 (e.g. --no-resample
#                   alone: stack the existing resampled/ again)
#
# Steps (each one's settings come from config.yaml):
#   1) basic reduction       python -m astroreduce.pipeline     -> reduced/*.fits
#                            (+ reduced/*.weight.fits with a hot-pixel mask or
#                            Mask Satellites, used by SExtractor and SWarp)
#      masks (Mask Satellites) maskfits on reduced/*.fits; the quick-exported
#                            masks are multiplied onto the weight maps -> masks/
#   2) astrometry (wcs)      SExtractor + SCAMP (astromatic/wcs.sh) -> astrometry/,
#                            the solution goes into the headers of reduced/*.fits
#   3) resampling            SWarp (astromatic/resample.sh)   -> resampled/*.resamp.fits
#                            every frame on one grid (resampled/grid.head)
#   4) background            maskfits on the first resampled frame: mask the
#                            sources, quick export (Ctrl+S), close; then a window
#                            to fit (constant / linear gradient) and accept each
#                            frame's background -> background/models.yaml;
#                            the models are subtracted from resampled/*.resamp.fits
#   5) coadd                 SWarp (astromatic/coadd.sh)      -> coadd/<work dir>.fits
#                            the resampled frames stacked onto that grid
# Everything printed also goes into <work dir>/<work dir name>.log.
# SExtractor/SCAMP/SWarp configs: always those in astromatic/ next to this
# script (no copies per run); the run's settings (cores, VizieR server,
# resampling, ...) are passed to the programs as command-line options.
set -uo pipefail

PIPELINE_SH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ASTROMATIC="$(dirname "$PIPELINE_SH")/astromatic"
PYTHON="${ASTROPYPE_PYTHON:-python3}"
TARGET=""
NPROC_ARG=""
NO_REDUCTION=0
NO_MASK=0
NO_WCS=0
NO_RESAMPLE=0
NO_BACKGROUND=0
NO_COADD=0

help() {
    sed -n '2,31p' "$PIPELINE_SH" | sed 's/^# \{0,1\}//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) help ;;
        --python) PYTHON="$2"; shift 2 ;;
        --nproc) NPROC_ARG="$2"; shift 2 ;;
        --no-reduction) NO_REDUCTION=1; shift ;;
        --no-mask) NO_MASK=1; shift ;;
        --no-wcs) NO_WCS=1; shift ;;
        --no-resample) NO_RESAMPLE=1; shift ;;
        --no-background) NO_BACKGROUND=1; shift ;;
        --no-coadd) NO_COADD=1; shift ;;
        -*) echo "pipeline.sh: unknown option $1"; exit 2 ;;
        *) TARGET="$1"; shift ;;
    esac
done

[[ -n "$TARGET" ]] || { echo "Usage: pipeline.sh WORKDIR|CONFIG.yaml [options]  (--help)"; exit 2; }
if [[ -d "$TARGET" ]]; then
    WORKDIR="$(cd "$TARGET" && pwd)"
    CONFIG="$WORKDIR/config.yaml"
else
    WORKDIR="$(cd "$(dirname "$TARGET")" && pwd)"
    CONFIG="$WORKDIR/$(basename "$TARGET")"
fi
[[ -f "$CONFIG" ]] || { echo "pipeline.sh: no config $CONFIG"; exit 2; }
if [[ "$PYTHON" == */* ]] && [[ "$PYTHON" != /* ]]; then  # relative: keep it valid after the cd
    PYTHON="$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")"
fi
cd "$WORKDIR"
LOG="$(basename "$WORKDIR").log"

# the run's settings: NPROC, SOLVE_WCS, REF_SERVER, REFCAT_DIR, RESAMPLE,
# RESAMPLE_ARGS, BACKGROUND, COADD, COADD_ARGS, KEEP_RESAMPLED,
# MASK_SATELLITES, MASKFITS, RUN_LABEL
SETTINGS="$("$PYTHON" -m astroreduce.pipeline "$CONFIG" --shell-settings 2>&1)"
STATUS=$?
eval "$SETTINGS" 2>/dev/null
if [[ $STATUS -ne 0 ]] || [[ -z "${NPROC:-}" ]]; then
    { echo "ERROR pipeline.sh: cannot read the settings of $CONFIG with $PYTHON"
      [[ -n "$SETTINGS" ]] && echo "$SETTINGS"; } | tee -a "$LOG"
    exit 1
fi
[[ -n "$NPROC_ARG" ]] && NPROC="$NPROC_ARG"
[[ $NO_MASK -eq 1 ]] && MASK_SATELLITES=0
[[ $NO_WCS -eq 1 ]] && SOLVE_WCS=0
[[ $NO_RESAMPLE -eq 1 ]] && RESAMPLE=0
[[ $NO_BACKGROUND -eq 1 ]] && BACKGROUND=0
[[ $NO_COADD -eq 1 ]] && COADD=0
export TQDM_DISABLE=1  # no progress bars in the logfile

reduced_frames() {  # FRAMES=(reduced/*.fits), without the weight maps (*.weight.fits)
    local FRAME
    FRAMES=()
    shopt -s nullglob
    for FRAME in reduced/*.fits; do
        [[ "$FRAME" == *.weight.fits ]] || FRAMES+=("$FRAME")
    done
    shopt -u nullglob
}

main() {
    set -e
    echo "=== $(date '+%Y-%m-%d %H:%M:%S') pipeline.sh started: $RUN_LABEL"
    echo "    $WORKDIR, $NPROC core(s), masks $MASK_SATELLITES, wcs $SOLVE_WCS, resample $RESAMPLE, background $BACKGROUND, coadd $COADD"
    echo "    rerun: bash $PIPELINE_SH $WORKDIR --python $PYTHON"

    # 1) basic reduction: masters, overscan, crop, bias, dark, flat, rotation
    if [[ $NO_REDUCTION -eq 1 ]]; then
        echo "basic reduction skipped (--no-reduction)"
    else
        "$PYTHON" -m astroreduce.pipeline "$CONFIG" --no-logfile --nproc "$NPROC"
    fi

    # masks: satellite trails etc. drawn in maskfits, onto the weight maps
    if [[ "$MASK_SATELLITES" == 1 ]]; then
        reduced_frames
        if [[ ${#FRAMES[@]} -gt 0 ]]; then
            printf "\n########## Masking Satellites (maskfits) ##########\n\n"
            echo "##PROGRESS 0 1 maskfits: mask satellites, quick export (Ctrl+S) each frame, close maskfits to go on"
            if ! command -v "$MASKFITS" >/dev/null 2>&1; then
                echo "ERROR pipeline.sh: maskfits not found ($MASKFITS)"
                exit 1
            fi
            NAMES=()
            for FRAME in "${FRAMES[@]}"; do NAMES+=("$(basename "$FRAME")"); done
            echo "~~~~~~~~~~ maskfits on ${#NAMES[@]} frames: quick export (Ctrl+S) the mask of every frame"
            echo "~~~~~~~~~~ with a satellite or anything else to leave out, then close maskfits"
            # in reduced/: maskfits exports next to the file or into its working directory
            (cd reduced && "$MASKFITS" -m s "${NAMES[@]}") \
                || echo "WARNING: maskfits ended with an error - applying the masks exported so far"
            "$PYTHON" -m astroreduce.masking --masks-dir masks "${FRAMES[@]}"
        else
            echo "no reduced frames: masking skipped"
        fi
    fi

    # 2) astrometry: SExtractor catalogues + SCAMP solution (Gaia)
    if [[ "$SOLVE_WCS" == 1 ]]; then
        reduced_frames
        if [[ ${#FRAMES[@]} -gt 0 ]]; then
            bash "$ASTROMATIC/wcs.sh" --configs "$ASTROMATIC" --outdir astrometry --nthreads "$NPROC" \
                --python "$PYTHON" --refcat-dir "$REFCAT_DIR" --ref-server "$REF_SERVER" "${FRAMES[@]}"
        else
            echo "no reduced frames: WCS skipped"
        fi
    fi

    # 3) resampling: SWarp, the frames SCAMP solved onto one grid
    if [[ "$RESAMPLE" == 1 ]]; then
        reduced_frames
        if [[ "$SOLVE_WCS" == 1 ]] && [[ ${#FRAMES[@]} -gt 0 ]]; then
            SOLVED=()
            while IFS= read -r FRAME; do SOLVED+=("$FRAME"); done \
                < <("$PYTHON" -m astroreduce.astrometry --list-solved "${FRAMES[@]}")
            echo "resampling the ${#SOLVED[@]} of ${#FRAMES[@]} frames SCAMP solved"
            FRAMES=(${SOLVED[@]+"${SOLVED[@]}"})
        elif [[ ${#FRAMES[@]} -gt 0 ]]; then
            echo "WARNING: WCS step off: resampling with the telescope's WCS"
        fi
        if [[ ${#FRAMES[@]} -gt 0 ]]; then
            bash "$ASTROMATIC/resample.sh" --configs "$ASTROMATIC" --outdir resampled --python "$PYTHON" \
                --nthreads "$NPROC" ${RESAMPLE_ARGS[@]+"${RESAMPLE_ARGS[@]}"} "${FRAMES[@]}"
        else
            echo "no frames to resample: SWarp skipped"
        fi
    fi

    # 4) background: source mask (maskfits), a model per frame (window), subtracted
    if [[ "$BACKGROUND" == 1 ]]; then
        RESAMPLED=()
        shopt -s nullglob
        for FRAME in resampled/*.resamp.fits; do
            [[ "$FRAME" == *.weight.fits ]] || RESAMPLED+=("$FRAME")
        done
        shopt -u nullglob
        if [[ ${#RESAMPLED[@]} -gt 0 ]]; then
            printf "\n########## Background ##########\n\n"
            if ! command -v "$MASKFITS" >/dev/null 2>&1; then
                echo "ERROR pipeline.sh: maskfits not found ($MASKFITS)"
                exit 1
            fi
            echo "##PROGRESS 0 2 maskfits: mask the sources of $(basename "${RESAMPLED[0]}"), quick export (Ctrl+S), close maskfits"
            echo "~~~~~~~~~~ maskfits on the first resampled frame: mask the sources (draw or automask),"
            echo "~~~~~~~~~~ quick export (Ctrl+S) the mask, then close maskfits"
            rm -f background/source_mask.fits
            (cd resampled && "$MASKFITS" "$(basename "${RESAMPLED[0]}")") \
                || echo "WARNING: maskfits ended with an error - using the mask exported so far"
            "$PYTHON" -m astroreduce.background mask --out background/source_mask.fits "${RESAMPLED[0]}"
            MASK_ARG=()
            [[ -f background/source_mask.fits ]] && MASK_ARG=(--mask background/source_mask.fits)
            echo "##PROGRESS 1 2 background: fit each frame's background and accept it"
            echo "~~~~~~~~~~ background window: pick constant or linear gradient, accept each frame (Return)"
            "$PYTHON" -m astroreduce.background fit --models background/models.yaml \
                ${MASK_ARG[@]+"${MASK_ARG[@]}"} "${RESAMPLED[@]}"
            "$PYTHON" -m astroreduce.background subtract --models background/models.yaml "${RESAMPLED[@]}"
        else
            echo "no resampled frames: background skipped"
        fi
    fi

    # 5) coadd: SWarp stacks the resampled frames onto their grid
    if [[ "$COADD" == 1 ]]; then
        bash "$ASTROMATIC/coadd.sh" --configs "$ASTROMATIC" --resampled resampled --outdir coadd \
            --name "$(basename "$WORKDIR")" --nthreads "$NPROC" ${COADD_ARGS[@]+"${COADD_ARGS[@]}"}
        if [[ "$KEEP_RESAMPLED" != 1 ]]; then  # Delete tmp files: the stack is the result
            rm -rf resampled
            echo "resampled frames deleted (keep them: Delete tmp files off)"
        fi
    fi

    echo "pipeline finished"
}

# stdout and stderr of every step -> terminal/astroreduce and the logfile;
# the exit code is that of main() (pipefail)
main 2>&1 | tee -a "$LOG"
