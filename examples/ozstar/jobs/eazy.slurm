#!/bin/bash
#SBATCH --job-name=moph-eazy
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120g
#SBATCH --time=04:00:00
#
# EAZY on a MINERVA mMIRI catalog (examples/minerva/run_eazy.py): first a control,
# the release bands only on 2000 objects against the release zout, then the full
# field with the mophongo MIRI bands added. The control stops the job (set -e) if
# the setup cannot be run; read its "subset against" line before using the fit.
#
# Submit from the login node with the inputs exported, e.g.
#
#   sbatch --output=$OUT/eazy-%j.out \
#     --export=ALL,PYTHON=<venv>/bin/python,SRC=<mophongo checkout>,CATALOG=<mMIRI catalog>,\
#   OUT=<version dir>,EAZYCODE=<eazy-photoz checkout>,RELEASE_ZOUT=<staged zout file name> \
#   examples/ozstar/jobs/eazy.slurm
#
# PYTHON is a venv with mophongo and eazy (pip install -e <mophongo>; pip install
# eazy==0.8.6). EAZYCODE is an eazy-photoz clone (commit 0499b4b) with
# filters/FILTER.RES.latest and .info linked to its top. RELEASE_ZOUT is looked up
# in the shared <field>/catalogs/ ($OZSTAR_MINERVA), where minerva_latest.py stages the release photo-z. Leave it empty to
# skip the control. Outputs go to $OUT/eazy_control and $OUT/eazy.
set -euo pipefail
: "${PYTHON:?}" "${SRC:?}" "${CATALOG:?}" "${OUT:?}" "${EAZYCODE:?}"
module load ${PYMODULES:-gcccore/13.3.0 python/3.12.3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
NPROC=${SLURM_CPUS_PER_TASK:-8}
run() { "$PYTHON" "$SRC/examples/minerva/run_eazy.py" "$CATALOG" --inputs "$EAZYCODE" --site ozstar --n-proc "$NPROC" "$@"; }
if [[ -n ${RELEASE_ZOUT:-} ]]; then
    run --out "$OUT/eazy_control" --no-miri --subset 2000 --release-zout "$RELEASE_ZOUT"
fi
run --out "$OUT/eazy"
echo EAZY_DONE
