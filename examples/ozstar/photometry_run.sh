#!/usr/bin/env bash
# A new run directory on OzStar that reuses the fits of an earlier run, for a
# photometry-only pass (the `phot` step) whose results must not overwrite the
# earlier run's.
#
#   OZSTAR_USER=<user> ./photometry_run_ozstar.sh run1 run2
#
# Per band, in <new run>/a2744/a2744_<band>/:
#   copied  the fit tables (all versions), templates, scene catalog and PSF maps:
#           what a photometry pass reads and rewrites or archives
#   linked  the residual, the template stamps, the kernel map and repaired/:
#           read only by the pass, and 1 to 4 GB each
# and the field's saturation-repair cache, copied, so the pass reuses the fit's
# repair. Refuses to touch a run directory that exists.
#
# Then, from ../ozstar with OZSTAR_RUN=<new run>: `submit.py setup` (the run's
# own clone and venv), `ozify.py` and `submit.py push` for the configs, and
# `submit.py run ... --step phot`. See README.md.
set -euo pipefail

src=${1:?earlier run, e.g. run1}
dst=${2:?new run, e.g. run2}
: "${OZSTAR_USER:?set OZSTAR_USER to your cluster username}"
base=${OZSTAR_BASE:-/fred/${OZSTAR_PROJECT:-oz030}/$OZSTAR_USER/mophongo_uncover}

ssh "$OZSTAR_USER@${OZSTAR_HOST:-nt.swin.edu.au}" bash -s -- "$base" "$src" "$dst" <<'REMOTE'
set -euo pipefail
base=$1
src=$base/$2/a2744
dst=$base/$3/a2744
[[ -d $src ]] || { echo "no run at $src" >&2; exit 1; }
[[ -e $dst ]] && { echo "$dst exists; not touching it" >&2; exit 1; }
mkdir -p "$dst"
cp -p "$src/a2744_repair_cache.fits" "$dst/"
for d in "$src"/a2744_f*w; do
    b=$(basename "$d")
    [[ $b == *_trial ]] && continue
    mkdir "$dst/$b"
    cp -p "$d/${b}"_fit_table*.fits "$d/${b}_templates.fits" "$d/${b}_scene_catalog.csv" \
          "$d/${b}"_psf_hi.{fits,geojson} "$d/${b}"_psf_lo.{fits,geojson} "$dst/$b/"
    for f in residual.fits stamps.h5 kernel.fits kernel.geojson; do
        ln -s "$d/${b}_$f" "$dst/$b/${b}_$f"
    done
    ln -s "$d/repaired" "$dst/$b/repaired"
    echo "$b: $(ls "$dst/$b" | wc -l) entries"
done
REMOTE
