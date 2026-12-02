#!/usr/bin/env bash
# ../ozstar/submit.py pointed at the UNCOVER tree on OzStar.
#
#   ./oz.sh status                       # the queue
#   ./oz.sh logs a2744_f770w_trial       # tail the newest log of a run
#   ./oz.sh fetch                        # download the small outputs
#
# The tree and run are those of release_ozstar.sh; set OZSTAR_RUN for another
# run. `cancel` cancels by job-name prefix, which the MINERVA campaigns share:
# it takes their queued jobs with it.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${OZSTAR_USER:?set OZSTAR_USER to your cluster username}"
export OZSTAR_BASE=${OZSTAR_BASE:-/fred/${OZSTAR_PROJECT:-oz030}/$OZSTAR_USER/mophongo_uncover}
export OZSTAR_RUN=${OZSTAR_RUN:-run1}
cd "$here/../ozstar"
exec "${PYTHON:-$HOME/.venvs/canfar/bin/python}" submit.py "$@"
