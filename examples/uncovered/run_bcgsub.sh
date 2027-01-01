#!/usr/bin/env bash
# bCG subtraction of the UNCOVERed MIRI bands of Abell 2744, on this machine.
#
# The F444W template image has the bCG models subtracted and the MIRI mosaics
# do not. Per band this fits the F444W models to the MIRI mosaic (one piece per
# modeled galaxy, weight zero outside the models) and subtracts the fitted
# model. The result, <stem>_bcgsub_drz_sci.fits in the staged tree, is the
# science image of every later run of that band: a2744_<band>.json names it.
#
#   ./run_bcgsub.sh                 # every staged band that still lacks it
#   ./run_bcgsub.sh f770w f1000w    # these bands
#   FORCE=1 ./run_bcgsub.sh f770w   # redo a band
#
# Runs before a release to OzStar (release_ozstar.sh), which uploads the
# subtracted mosaics with the other inputs. One band takes about 2 min and
# 12 GB once its PSF grids exist; the first run of a band builds them
# (about 45 s per epoch).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-$here/../../.venv/bin/python}
DATA=${DATA:-$HOME/Astro/PROJECTS/UNCOVER/sci/miri/data}
STAGE=$DATA/stage/stage_uncover.py
MIRI=$DATA/A2744/m0.2
# trial patch of the standard configs: the cluster core, the same in every band
CENTER=${CENTER:-3.58641 -30.39428}
THREADS=${THREADS:-4}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export NUMEXPR_NUM_THREADS=$THREADS NUMBA_NUM_THREADS=$THREADS VECLIB_MAXIMUM_THREADS=$THREADS

cd "$here"
bands=("$@")
if [[ ${#bands[@]} == 0 ]]; then
    for wcs in "$MIRI"/*_wcs.csv; do
        band=${wcs##*-80mas-}
        bands+=("${band%_wcs.csv}")
    done
fi

for band in "${bands[@]}"; do
    name=a2744_${band}_bcgfit
    stem=$(basename "$(ls "$MIRI"/*-80mas-"${band}"_wcs.csv)" _wcs.csv)
    out=$MIRI/${stem}_bcgsub_drz_sci.fits
    if [[ -e $out && -z ${FORCE:-} ]]; then
        echo "$band: have $(basename "$out")"
        continue
    fi
    echo "=== $band: weight map of the bCG fit, configs"
    "$PY" "$STAGE" bcgs --bands "$band"
    # shellcheck disable=SC2086
    # the laptop's v0.2 staging has the F444W template only (no LW3 stack)
    (cd .. && "$PY" make_uncover_configs.py --data "$DATA" --center $CENTER --template-image f444w)

    # The F444W PSF map is the same for every band and for both runs of a band.
    mkdir -p "$name"
    for donor in a2744_*/a2744_*_psf_hi.fits; do
        [[ -e $donor && ! -L $donor ]] || continue
        for ext in fits geojson; do
            [[ -e $name/${name}_psf_hi.$ext ]] ||
                ln -s "$here/${donor%.fits}.$ext" "$name/${name}_psf_hi.$ext"
        done
        break
    done

    echo "=== $band: fit the bCG models"
    "$PY" -m mophongo.pipeline "$name.json" > "run_$name.log" 2>&1 || {
        echo "$band: bCG fit failed, see run_$name.log" >&2
        exit 1
    }
    grep -h "Scenes\] [0-9]* of" "run_$name.log" | cut -c1-120 || true
    echo "=== $band: subtract"
    "$PY" "$STAGE" bcgsub --config "$name.json" > "bcgsub_$name.log" 2>&1 || {
        echo "$band: bCG subtraction failed, see bcgsub_$name.log" >&2
        exit 1
    }
    grep -E "wrote|pieces fitted" "bcgsub_$name.log" || true

    # the band's standard run can reuse this run's PSF and kernel maps
    std=a2744_$band
    mkdir -p "$std"
    for kind in kernel psf_hi psf_lo; do
        for ext in fits geojson; do
            [[ -e $std/${std}_$kind.$ext || ! -e $name/${name}_$kind.$ext ]] ||
                ln -s "$here/$name/${name}_$kind.$ext" "$std/${std}_$kind.$ext"
        done
    done
done
