#!/usr/bin/env bash
# A new run directory on OzStar that reuses the fits of an earlier run, for a
# photometry-only pass (the `phot` step) whose results must not overwrite the
# earlier run's.
#
#   OZSTAR_USER=<user> ./photometry_run.sh <earlier run> <new run> <field> [<field> ...]
#
#   ./photometry_run.sh run3 run4 uds egs                    # MINERVA ($OZSTAR_BASE default)
#   OZSTAR_BASE=/fred/oz030/<user>/mophongo_uncover \
#       ./photometry_run.sh run1 run3 a2744                  # UNCOVER Abell 2744
#
# Why a new run directory: a pass rewrites the fit table (archiving the old
# one as .v<N>), the total-flux columns, and with psf.ee_anchor the PSF maps
# on disk. In the earlier run's own directory that would change a finished
# run under its README; here the earlier run stays as it was.
#
# Per band directory <field>_f*w of each field, in <new run>/<field>/:
#   copied  the fit tables (all versions), templates, scene catalog and PSF
#           maps: what a pass reads and rewrites or archives
#   linked  the residual, the template stamps and the kernel map: read only by
#           the pass, and 1 to 4 GB each
# plus the field's saturation-repair cache, copied. repaired/ is not linked:
# a pass whose repair cache does not match re-runs the repair and writes
# there, and must not write into the earlier run. Refuses a new run directory
# that exists.
#
# Then, from this directory with OZSTAR_RUN=<new run>:
#   python submit.py setup                       # the run's own clone and venv
#   python ozify.py <source configs>             # configs pointing at the new run
#   python submit.py push <names>
#   python submit.py run <names> --step phot
# ozify.py rewrites the configs from the source configs as they are now, so
# fit.phot (and the catalog it names) is today's: see MANUAL.md 3.6.
set -euo pipefail

src=${1:?earlier run, e.g. run3}
dst=${2:?new run, e.g. run4}
shift 2
[[ $# -gt 0 ]] || { echo "name at least one field, e.g. uds" >&2; exit 1; }
: "${OZSTAR_USER:?set OZSTAR_USER to your cluster username}"
base=${OZSTAR_BASE:-/fred/${OZSTAR_PROJECT:-oz030}/$OZSTAR_USER/mophongo}

ssh "$OZSTAR_USER@${OZSTAR_HOST:-nt.swin.edu.au}" bash -s -- "$base" "$src" "$dst" "$@" <<'REMOTE'
set -euo pipefail
base=$1 src=$base/$2 dst=$base/$3
shift 3
[[ -d $src ]] || { echo "no run at $src" >&2; exit 1; }
[[ -e $dst ]] && { echo "$dst exists; not touching it" >&2; exit 1; }
for field in "$@"; do
    [[ -d $src/$field ]] || { echo "no field $field in $src" >&2; exit 1; }
done
for field in "$@"; do
    mkdir -p "$dst/$field"
    cache=$src/$field/${field}_repair_cache.fits
    [[ -e $cache ]] && cp -p "$cache" "$dst/$field/"
    for d in "$src/$field/${field}"_f*w; do
        [[ -d $d ]] || continue
        b=$(basename "$d")
        mkdir "$dst/$field/$b"
        cp -p "$d/${b}"_fit_table*.fits "$d/${b}_templates.fits" "$d/${b}_scene_catalog.csv" \
              "$d/${b}"_psf_hi.{fits,geojson} "$d/${b}"_psf_lo.{fits,geojson} "$dst/$field/$b/"
        for f in residual.fits stamps.h5 kernel.fits kernel.geojson; do
            ln -s "$d/${b}_$f" "$dst/$field/$b/${b}_$f"
        done
        echo "$field/$b: $(ls "$dst/$field/$b" | wc -l) entries"
    done
done
REMOTE
