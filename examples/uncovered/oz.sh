#!/usr/bin/env bash
# ../ozstar/submit.py pointed at the UNCOVER tree on OzStar.
#
#   ./oz.sh status                       # the queue
#   ./oz.sh logs a2744_f770w_trial       # tail the newest log of a run
#   ./oz.sh fetch                        # download the small outputs
#
# The tree is that of release_ozstar.sh; set OZSTAR_RUN (no default) for the
# commands that work on a run (logs, fetch, run, cancel). `cancel` takes only
# the jobs submitted into $OZSTAR_RUN of this tree; `cancel --any-run` takes
# every job with the prefix, MINERVA's included.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${OZSTAR_USER:?set OZSTAR_USER to your cluster username}"
export OZSTAR_BASE=${OZSTAR_BASE:-/fred/${OZSTAR_PROJECT:-oz030}/$OZSTAR_USER/mophongo_uncover}
cd "$here/../ozstar"
exec "${PYTHON:-$HOME/.venvs/canfar/bin/python}" submit.py "$@"
