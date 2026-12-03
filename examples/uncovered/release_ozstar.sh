#!/usr/bin/env bash
# UNCOVER Abell 2744 on OzStar: every staged UNCOVERed MIRI band.
#
# The MINERVA release recipe (../ozstar/release.sh) with one step in front.
# MINERVA's inputs are copied to /fred from CANFAR by a datamover job; Abell
# 2744's exist only on this machine (../../../../UNCOVER/sci/miri/data/A2744,
# built by its data/stage/stage_uncover.py), so they are uploaded from here by
# ../ozstar/upload_local.py. After that the campaign is ../ozstar/campaign.py,
# unchanged: config rewrite, environment, PSF grids on the login node, one
# repair job, then the band fits behind it.
#
#   OZSTAR_RUN=run3 ./release_ozstar.sh # full field, into $OZSTAR_RUN (no default)
#   ./release_ozstar.sh --trial         # the configs' own trial patch, _trial
#   ./release_ozstar.sh --dry-run       # print the plan, contact nothing
#   OZSTAR_RUN=run2 ./release_ozstar.sh --note "MIRI v0.3"
#
# THE VERSION IS THE RUN DIRECTORY. Outputs land in
# $OZSTAR_BASE/$OZSTAR_RUN/a2744/a2744_<band>/; bump OZSTAR_RUN for the next
# attempt. The tree is separate from MINERVA's (mophongo_uncover, not
# mophongo), so the two surveys' run numbers, PSF grids and staged inputs do
# not mix. The job-name prefix is shared, though: `submit.py cancel` cancels
# both surveys' queued jobs.
#
# Any other argument is passed through to campaign.py, e.g. `--bands f770w`,
# `--skip psf`, `--note`.
#
# Before a launch: run ./run_bcgsub.sh for the bands (the MIRI science images
# are the bCG-subtracted ones, and that script also regenerates the configs),
# and commit and push anything the fits need, because the cluster runs
# origin/main, not this working tree.
set -euo pipefail

CORES=${CORES:-32}
MEM=${MEM:-}          # empty = campaign.py's default
WALLTIME=${WALLTIME:-24:00:00}
# ozify.py imports the vos client, which lives in this venv. No CADC
# certificate is needed: every input resolves from the manifests that
# upload_local.py writes.
PYTHON=${PYTHON:-$HOME/.venvs/canfar/bin/python}

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../ozstar"

: "${OZSTAR_USER:?set OZSTAR_USER to your cluster username}"
export OZSTAR_BASE=${OZSTAR_BASE:-/fred/${OZSTAR_PROJECT:-oz030}/$OZSTAR_USER/mophongo_uncover}
: "${OZSTAR_RUN:?set OZSTAR_RUN to a new run directory, e.g. run3}"
export OZSTAR_RUN

trial=0
dry=()
pass=()
bands=()
in_bands=0
for opt in "$@"; do
    case "$opt" in
        --trial)   trial=1; in_bands=0 ;;
        --dry-run) dry=(--dry-run); pass+=("$opt"); in_bands=0 ;;
        --bands)   in_bands=1; pass+=("$opt") ;;
        --*)       in_bands=0; pass+=("$opt") ;;
        *)         [[ $in_bands == 1 ]] && bands+=("$opt"); pass+=("$opt") ;;
    esac
done

args=(--config-dir "$here" --cores "$CORES" --time "$WALLTIME")
[[ -n $MEM ]] && args+=(--mem "$MEM")
if [[ $trial == 1 ]]; then
    args+=(--suffix _trial)
    what="trial patch"
else
    args+=(--r-trial 0)
    what="full field"
fi

# The band configs to release: those named by --bands, or all of them. Variants
# (a2744_<band>_bcgfit.json and the like) do not match the pattern.
configs=()
for cfg in "$here"/a2744_f*w.json; do
    [[ -e $cfg ]] || continue
    band=$(basename "$cfg" .json)
    band=${band#a2744_}
    if [[ ${#bands[@]} -gt 0 && ! " ${bands[*]} " == *" $band "* ]]; then
        continue
    fi
    # the science image of a release is the bCG-subtracted mosaic
    sci=$(sed -n 's/.*"sci_lo": *"\(.*\)".*/\1/p' "$cfg")
    if [[ $sci != *_bcgsub_drz_sci.fits || ! -e $sci ]]; then
        echo "$band: no bCG-subtracted mosaic; run ./run_bcgsub.sh $band first" >&2
        exit 1
    fi
    configs+=("$cfg")
done
[[ ${#configs[@]} -gt 0 ]] || {
    echo "no configs in $here; run ./run_bcgsub.sh first" >&2
    exit 1
}

echo "Abell 2744 into $OZSTAR_BASE/$OZSTAR_RUN: ${#configs[@]} band(s), $what"
# The uplink from here is slow. The cluster rebuilds the inputs that are public
# on the web itself (F444W image, weight, frame table: 2.8 GB), checked against
# the staged files by MD5; upload_local.py then sends only what is left.
"$PYTHON" "$here/fetch_public_ozstar.py" ${dry[@]+"${dry[@]}"}
"$PYTHON" upload_local.py "${configs[@]}" ${dry[@]+"${dry[@]}"}
exec "$PYTHON" campaign.py "${args[@]}" ${pass[@]+"${pass[@]}"}
