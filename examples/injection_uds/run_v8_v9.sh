#!/bin/zsh
# v8: INJ_POP=contam_rand (random colors, as v5), v9: INJ_POP=contam_dc (pair colors +-1.5, as v6/v7).
# Both: F770W + F1500W, std catalog only, 10 realizations (vN/, vN/r01-r09; seed 20261218 + N); bright range to MIRI
# S/N ~2500 and pair delta m drawn in F770W so neighbor/own reaches ~2 in both bands (Ivo, 2026-12-19).
# Needs v5/psf, v5/noise and v1/detect/real under INJ_ROOT. Resumes: realizations with logs/chain.done are skipped.
# Env: INJ_ROOT (run output root), INJ_PY (python with mophongo deps), ONECAT_SRC (onecat-seg src).
set -e
HERE=${0:A:h}
REPO=${HERE:h:h}
R=${INJ_ROOT:-$HOME/data/mophongo/injection_uds}
PY=${INJ_PY:-$HOME/Astro/PROJECTS/MOPHONGO/mophongo/mophongo/.venv/bin/python}
cd $HERE
export MPLBACKEND=Agg
export PYTHONPATH=$REPO/src:${ONECAT_SRC:-$HOME/code/onecat-seg/src}
for V in v8 v9; do
  B=$R/$V
  if [ $V = v8 ]; then export INJ_POP=contam_rand; else export INJ_POP=contam_dc; fi
  mkdir -p $B/logs
  for N in 0 1 2 3 4 5 6 7 8 9; do
    if [ $N = 0 ]; then D=$B; export INJ_VERSION=$V; else D=$B/r0$N; export INJ_VERSION=$V/r0$N; fi
    L=$D/logs
    [ -f $L/chain.done ] && continue
    mkdir -p $D/detect $L
    ln -sfn $R/v5/psf $D/psf; ln -sfn $R/v5/noise $D/noise
    ln -sfn $R/v1/detect/real $D/detect/real
    export INJ_REAL=$N
    $PY s2b_inject.py > $L/s2b.out 2>&1
    $PY s3_detect.py mock > $L/s3.out 2>&1
    $PY s3b_kron.py > $L/s3b.out 2>&1
    INJ_BAND=f770w $PY s4_fit.py std_default > $L/s4_f770w.out 2>&1 &
    INJ_BAND=f1500w $PY s4_fit.py std_default > $L/s4_f1500w.out 2>&1 &
    wait
    ls $D/fit/std_default/mock_f770w_std_default_fit_table.fits $D/fit/std_default_f1500w/mock_f1500w_std_default_fit_table.fits > /dev/null
    echo DONE > $L/chain.done
    echo "realization $N done $(date +%H:%M)" >> $B/logs/realizations.log
  done
  INJ_VERSION=$V $PY s9_colors.py > $B/logs/s9.out 2>&1
  INJ_VERSION=$V $PY s10_subtracted.py > $B/logs/s10.out 2>&1
  echo ALL > $B/logs/all.done
done
