#!/bin/bash
#SBATCH --job-name=moph-stage
#SBATCH --partition=datamover
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=3g
# 3 GB, not 4: a datamover node advertises 4000 MB and "--mem=4g" is 4096, which
# is refused outright as an impossible node configuration.
#SBATCH --time=24:00:00
#
# Copy one field's inputs from CANFAR arc into $OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>, decompressing the
# gzipped ones on the way.
#
# This runs on the *datamover* partition. Ordinary compute nodes have no
# internet, so they cannot reach arc at all; datamover nodes can, and unlike the
# login node they are meant to hold a transfer open for hours. They have only
# 4 GB of RAM, which is why the decompression is streamed rather than buffered,
# and no /apps module tree, which is why the transfer tools live in venv-vos,
# built from /usr/bin/python3 - the module python does not exist on these nodes.
#
# The partition has to be requested on the sbatch command line: a site plugin
# reassigns the partition of a job that only names it in a #SBATCH directive,
# and the job then lands on a compute node with no route to CANFAR.
#
# $CFGS is a space-separated list of config names whose manifests to process.
# Bands of a field share the F444W mosaic, the weight and the segmap, so all of
# a field's bands belong in one job: the destination list is deduplicated and
# each file transfers once. Already-present files are skipped, so a job that
# ran out of time can simply be resubmitted.
set -euo pipefail
umask 002   # new version directories in the shared MINERVA tree are group-writable (mode 2775), so anyone can add to them
: "${OZSTAR_MINERVA:?OZSTAR_MINERVA not set}" "${DATA:?DATA not set}" "${BASE:?BASE not set}" "${RUN:?RUN not set}" "${CFGDIR:?CFGDIR not set}" "${VENV:?VENV not set}" "${SRC:?SRC not set}" "${CFGS:?CFGS not set}"
JOBS=${JOBS:-6}

export PATH="$VOS/bin:$PATH"
unset PYTHONPATH

M=$OZSTAR_MINERVA
mkdir -p "$DATA"

# MINERVA inputs go to $M/<field>/catalogs/<n#[_m#]_v#> (catalogs, segmaps, EAZY outputs), $M/<field>/mosaics/nircam/<n#>
# (F444W) or $M/<field>/mosaics/miri/<m#> (MIRI); same rule as ozroot.input_dir (tests/test_ozstar_shared_inputs.py holds
# them equal). An input of no MINERVA field stays in the old flat $DATA.
dest_dir() {
    local n=$1 f v d
    if [[ $n =~ MINERVA-(UDS|EGS|COSMOS)_ ]]; then f=${BASH_REMATCH[1]}
    elif [[ $n =~ ^(uds|egs|cosmos)- ]]; then f=${BASH_REMATCH[1]}
    else echo "$DATA"; return; fi
    f=$(tr '[:upper:]' '[:lower:]' <<< "$f")
    if [[ $n == MINERVA-* || $n == SFHZ_BLUE_AGN_* ]]; then
        if [[ $n =~ MINERVA-[A-Z]+_(n[0-9]+\.[0-9]+(_m[0-9]+\.[0-9]+)?_v[0-9]+(\.[0-9]+)*)_ACS ]]; then d=$M/$f/catalogs/${BASH_REMATCH[1]}
        else d=$M/$f/catalogs; fi
    elif [[ $n =~ -sbkgsub-v([0-9]+\.[0-9]+)- ]]; then d=$M/$f/mosaics/miri/m${BASH_REMATCH[1]}
    elif [[ $n =~ ^(uds|cosmos)-v([0-9]+\.[0-9]+)_f[0-9]+w_wcs\.csv$ ]]; then d=$M/$f/mosaics/miri/m${BASH_REMATCH[2]}
    elif [[ $n =~ ^egs-m([0-9]+\.[0-9]+)_f[0-9]+w_wcs\.csv$ ]]; then d=$M/$f/mosaics/miri/m${BASH_REMATCH[1]}
    elif [[ $n =~ -minerva-v([0-9]+\.[0-9]+)- ]]; then d=$M/$f/mosaics/nircam/n${BASH_REMATCH[1]}
    else d=$M/$f/mosaics; fi
    mkdir -p "$d"
    echo "$d"
}

manifests=()
for cfg in $CFGS; do
    m=$CFGDIR/${cfg}_stage.tsv
    [[ -s $m ]] || { echo "no manifest: $m" >&2; exit 1; }
    manifests+=("$m")
done

# What this field still needs, worked out before anything reaches for CANFAR.
# Staged inputs sit above the run directory and are shared by every run in the
# tree, so a re-run of a release that was already staged has nothing to copy,
# and it must not then fail on a certificate it was never going to use. The
# laptop asks the same question before submitting; this is the job's own answer
# for the case where the two disagree - a concurrent job for another field
# having just fetched the shared mosaics, say.
wanted=$(sort -u "${manifests[@]}" | awk -F'\t' '!seen[$2]++ {print $2}')
missing=$(while read -r f; do [[ -s $(dest_dir "$f")/$f ]] || echo "$f"; done <<< "$wanted")
if [[ -z $missing ]]; then
    echo "every input is already in $M; nothing to fetch"
    du -sh "$M"
    echo STAGE_DONE
    exit 0
fi
echo "=== to fetch: $(wc -l <<< "$missing" | tr -d ' ') of $(wc -l <<< "$wanted" | tr -d ' ') file(s)"

command -v vcp > /dev/null || { echo "no vcp; run 'submit.py setup' first" >&2; exit 1; }

[[ -s $HOME/.ssl/cadcproxy.pem ]] || {
    echo "no CADC certificate at $HOME/.ssl/cadcproxy.pem" >&2
    echo "run 'python submit.py cert' from the laptop (it expires after 10 days)" >&2
    exit 1
}

# A cancelled or timed-out job leaves its ".<name>.<pid>" temporaries behind,
# and they are several GB each. Sweep only the old ones: a concurrent staging
# job's temporaries look the same and are still being written.
find "$M"/*/mosaics "$M"/*/catalogs "$DATA" -name '.*.[0-9]*' -mmin +360 -delete 2>/dev/null || true

# One file: fetch to a private temp name, decompress if gzipped, move into
# place. Concurrent jobs of different fields can want the same file, so the
# move is a no-clobber move and a loser just drops its copy.
fetch_one() {
    local src="$1" dst="$2" tmp dir
    dir=$(dest_dir "$dst")
    if [[ -s $dir/$dst ]]; then echo "have     $dst"; return 0; fi
    # A `local:` source is a path on the laptop that wrote the manifest. No
    # node here can reach it, so say whose job the copy is instead of handing
    # vcp a URI it will reject with an error about CANFAR.
    if [[ $src == local:* ]]; then
        echo "FAILED   $dst: not on arc; upload it with upload_local.py" >&2
        return 1
    fi
    # A `fred:` source was staged on the cluster itself (Abell 2744 MIRI v0.3:
    # UNCOVER/sci/miri/data/stage/ozstar_v0.3); there is nothing to fetch it from.
    if [[ $src == fred:* ]]; then
        echo "FAILED   $dst: staged on /fred only, and not in $dir; rerun its staging job" >&2
        return 1
    fi
    tmp="$dir/.$dst.$$"
    for attempt in 1 2 3; do
        if [[ $src == *.gz ]]; then
            echo "fetch    $dst (gz, attempt $attempt)"
            vcp "$src" "$tmp.gz" && gunzip -c "$tmp.gz" > "$tmp" && rm -f "$tmp.gz" && break
        else
            echo "fetch    $dst (attempt $attempt)"
            vcp "$src" "$tmp" && break
        fi
        rm -f "$tmp" "$tmp.gz"
        [[ $attempt == 3 ]] && { echo "FAILED   $dst" >&2; return 1; }
        sleep 20
    done
    if [[ -s $dir/$dst ]]; then
        echo "         ($dst arrived meanwhile, discarding)"
        rm -f "$tmp"
    else
        mv -n "$tmp" "$dir/$dst"
        rm -f "$tmp"
    fi
}
export -f fetch_one dest_dir
export M

# One CANFAR stream is much slower than the link, hence several at once.
# -d '\n' so xargs splits on lines only and leaves quoting alone.
sort -u "${manifests[@]}" | awk -F'\t' '!seen[$2]++' | tr '\t' '\n' |
    xargs -d '\n' -P "$JOBS" -n 2 bash -c 'fetch_one "$0" "$1"'

echo "=== staged:"
cut -f2 "${manifests[@]}" | sort -u | while read -r f; do
    [[ -n $f ]] && ls -lh "$(dest_dir "$f")/$f"
done
du -sh "$M"
echo STAGE_DONE
