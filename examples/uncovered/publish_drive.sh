#!/usr/bin/env bash
# Copy the Abell 2744 mophongo run and what was made from it into the shared
# Drive folder  UNCOVER/Data/UNCOVERed_MIRI/mophongo.
#
#   ./publish_drive.sh light     # tables, logs, configs, overview figures, catalogs, EAZY (about 1 GB)
#   ./publish_drive.sh heavy     # residuals, template stamps, PSF and kernel maps, scene plots (about 42 GB)
#   ./publish_drive.sh inputs    # the staged inputs the run read (about 11 GB)
#
# Drive uploads in the background at the speed of the link, so the heavy part
# can take days from a slow connection. Nothing is deleted on Drive: rsync only
# adds and updates. Layout on Drive:
#
#   mophongo/README.md
#   mophongo/run1/a2744_<band>/...     the run outputs, as on OzStar
#   mophongo/run1/{configs,scripts,rgb,checks}/
#   mophongo/run1/inputs/              staged inputs (with `inputs`)
#   mophongo/catalogs/v<MIRI version>/ the MIRI-added catalog (MIRI v0.1 = run1, v0.2 = run2)
#   mophongo/catalogs/checks/v<MIRI version>/  its calibration checks
#   mophongo/eazy/v<N>/                the EAZY runs, each on a named MIRI version
set -euo pipefail

what=${1:?light, heavy or inputs}
DRIVE="${DRIVE:-$HOME/Google Drive/My Drive/UNCOVER/Data/UNCOVERed_MIRI/mophongo}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
moph="$(cd "$here/../.." && pwd)"
out="$moph/scratch/ozstar/out"
miri="$HOME/Astro/PROJECTS/UNCOVER/sci/miri"
bands=(f560w f770w f1000w f1130w f1280w f1500w f1800w f2100w f2550w)

[[ -d "$DRIVE" ]] || { echo "Drive folder not found: $DRIVE" >&2; exit 1; }
copy() { rsync -a --exclude '.DS_Store' --exclude '__pycache__' --exclude 'bak/' "$@"; }

case "$what" in
light)
    mkdir -p "$DRIVE/run1/configs" "$DRIVE/run1/scripts" "$DRIVE/run1/rgb" "$DRIVE/run1/checks" \
             "$DRIVE/catalogs" "$DRIVE/eazy"
    for b in "${bands[@]}"; do
        mkdir -p "$DRIVE/run1/a2744_$b"
        copy --include 'a2744_*_fit_table*.fits' --include 'a2744_*_templates.fits' \
             --include 'a2744_*_scene_catalog.csv' --include 'a2744_*.log' --include 'a2744_*.json' \
             --include 'a2744_*_scenes.png' --include 'a2744_*_shift_field.png' --include '*.out' \
             --exclude '*' "$out/a2744_$b/" "$DRIVE/run1/a2744_$b/"
        copy "$here/a2744_$b.json" "$here/a2744_${b}_bcgfit.json" "$DRIVE/run1/configs/"
    done
    copy "$here"/{README.md,run_bcgsub.sh,release_ozstar.sh,fetch_public_ozstar.py,oz.sh,summarize_runs.py,residual_rgb.py,publish_drive.sh,run1_summary.md} \
         "$moph/examples/make_uncover_configs.py" "$miri/data/stage/stage_uncover.py" \
         "$miri/data/stage/README.md" "$DRIVE/run1/scripts/"
    copy "$out/rgb/" "$DRIVE/run1/rgb/"
    # run2 (MIRI v0.2): the photometry pass of run1's fits; its links to run1's residuals and
    # stamps are left out (--no-links), its PSF maps go with the heavy part
    if [[ -d "$out/run2" ]]; then
        copy --no-links -m --include '*/' --include 'a2744_*_fit_table*.fits' --include '*.log' \
             --include '*.json' --include 'README.md' --include 'run_passes.py' --include 'code/***' \
             --include 'a2744_repair_cache.fits' --exclude '*' "$out/run2/" "$DRIVE/run2/"
    fi
    copy "$miri/data/stage/catalog_checks" "$miri/data/stage/bcgs_checks" "$DRIVE/run1/checks/"
    copy "$moph/docs/TOTAL_CORRECTIONS.md" "$moph/docs/images/uncover_aperture_offset_stars.png" \
         "$DRIVE/run1/checks/"
    copy --exclude 'control' --exclude '*.log' "$miri/catalogs/" "$DRIVE/catalogs/"
    # the .data.fits and .zout.fits that eazy writes repeat the PHOTOZ table and the h5
    copy --exclude 'control' --exclude 'control.log' --exclude 'inputs/templates/sfhz/*.png' \
         --exclude '*.eazypy.data.fits' --exclude '*.eazypy.zout.fits' "$miri/eazy/" "$DRIVE/eazy/"
    # checks of the catalog (the stellar model files stay local: they are public, see SOURCE.txt)
    mkdir -p "$DRIVE/catalogs/checks"
    copy --exclude 'stellar_models/phoenix/phoenixm*' "$miri/checks/" "$DRIVE/catalogs/checks/"
    copy "$miri/drive_readme/README.md" "$DRIVE/README.md"
    copy "$miri/drive_readme/run1_README.md" "$DRIVE/run1/README.md"
    ;;
heavy)
    for b in "${bands[@]}"; do
        mkdir -p "$DRIVE/run1/a2744_$b"
        # most useful first: residual, then the maps, the scene plots, the template stamps
        for pat in 'a2744_*_residual.fits' 'a2744_*_kernel.*' 'a2744_*_psf_*' 'scenes/***' 'repaired/***' 'a2744_*_stamps.h5'; do
            copy --include "$pat" --exclude '*' "$out/a2744_$b/" "$DRIVE/run1/a2744_$b/"
        done
        # run2 has its own PSF maps (rescaled by the anchor); the rest it shares with run1
        if [[ -d "$out/run2/a2744_$b" ]]; then
            copy --include 'a2744_*_psf_*' --exclude '*' "$out/run2/a2744_$b/" "$DRIVE/run2/a2744_$b/"
        fi
    done
    ;;
inputs)
    mkdir -p "$DRIVE/run1/inputs"
    copy "$miri/data/A2744/" "$DRIVE/run1/inputs/"
    ;;
*)
    echo "unknown part: $what" >&2; exit 1 ;;
esac
echo "copied the $what part into $DRIVE"
