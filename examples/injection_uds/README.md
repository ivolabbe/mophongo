# UDS injection test: onecat mock, onecat detection, mophongo F770W photometry

An end-to-end injection test of the MIRI template-fitting chain on a mock with the noise of the real data:
2000 sources in a 4096² F444W mock of the MINERVA-UDS n3.0 section (11951, 11951), and the same sources in a
2048² F770W mock with m_F444W − m_F770W = 0.5. onecat detects them, mophongo fits F770W, basic aperture
photometry runs beside it, and everything is compared with the truth and between methods and fit settings.

Outputs (not in git): `~/data/mophongo/injection_uds/<version>/` (`INJ_OUT`, `INJ_VERSION`), one directory per
stage, a log per stage in `logs/` (code versions first). v1: 2026-12-18, mophongo cdc26d7 (main), onecat
c2656e4 (0.2.0).

## Run

```bash
W=~/Astro/PROJECTS/MOPHONGO/mophongo/wt/injection-uds          # or the mophongo checkout holding this directory
PY=~/Astro/PROJECTS/MOPHONGO/mophongo/mophongo/.venv/bin/python  # mophongo's venv; onecat from source
cd $W/examples/injection_uds
for s in s1_psfs s2a_noise s2b_inject s3_detect s3b_kron s4_fit s5_aper s7a_rephot s6_compare s7_color; do
    PYTHONPATH=$W/src:$HOME/code/onecat-seg/src $PY $s.py || break
done
```

About 20 minutes on the laptop (the ten mophongo fits take 70 s each, two at a time). Inputs: the cached real
F444W section (`common.SECTION_CACHE`), onecat's UDS layout data (exposure tables, noise tables), the MINERVA m3.1
F770W mosaic and rms map, and the STDPSF grids in `mophongo/data/PSF`.

## Stages

| stage | what | output |
|---|---|---|
| `s1_psfs.py` | mophongo's own PSF build (STDPSF at the exposure dates, drizzled through the grizli exposure tables, CRDS EE anchor, MIRI broadening) on empty stand-in mosaics; F444W at the section center, F770W where MIRI covers the section; recentered odd 101² stamps at 40 mas | `psf/` |
| `s2a_noise.py` | noise learned from the data with onecat: F444W per exposure region on the real section (`layout.learn_band_params`: noise factor, drizzle + PSF-scale correlation, sky offsets, bad pixels) and drawn with `layout_band_model` + `survey_mock`; F770W from the best-covered 2048² of the m3.1 mosaic (`noisemock.learn_band_noise`); background excursions checked on block means (lower half, so sources do not count) | `noise/`, `noise_check.png` |
| `s2b_inject.py` | 2000 sources: 1700 uniform + 300 companions at 0.2–1.5″; 10% stars; Sérsic n in three families, r_e from a size–magnitude relation, S/N log-uniform 1–300 (F444W total over the 0.32″ aperture noise); rendered with `onecat.inject.render.render_source` at 40 mas in both bands | `mock/`, `truth.ecsv` |
| `s3_detect.py` | `onecat run`, single band, the release settings; std (p_astro 0.8), deep (p_astro 0.3), and the real section | `detect/` |
| `s3b_kron.py` | SEP Kron flux, 0.2/0.32/0.5/1.0″ aperture fluxes and circularized Kron radius on the mock F444W, for mophongo's `totcor_cat` and est3 | columns added to the catalogs |
| `s4_fit.py` | mophongo, release settings, image PSFs; variants of `template_min_snr` (0, 3, 5) and `psf_wings_snrlo` (0, 5, 15) on both catalogs | `fit/<catalog>_<variant>/` |
| `s5_aper.py` | basic aperture photometry: 0.7″ diameter, point-source aperture correction, empty-aperture errors | `aper/` |
| `s6_compare.py` | matching, completeness, the negated-noise check, F770W recovery by method, environment, size and variant; blend-aware truth in both bands | `compare/` |
| `s7a_rephot.py` | mophongo aperture pass only (`python -m mophongo.pipeline cfg phot`, no refit) with the catalog aperture at D = 0.2, 0.32, 0.5, 1.0″, on copies of the fit products | `fit/color/<run>_D<100D>/` |
| `s7_color.py` | F444W − F770W colors against the truth: est3_D / totcor_D vs f444_D, a basic PSF-matched aperture (F444W smoothed with mophongo's kernel, binned to 80 mas, same D in both bands), model total / Kron total; per environment, size, S/N, and for pair populations per separation and brightness difference | `compare/color_*`, `fig_color_*`, `fig_pairs_color.png` |

## Results (v1)

Report with figures: `<OUT>/report/`. In short, at true F770W S/N > 5:

- Stars: unbiased in every method (−0.4% to +0.5%), pull NMAD 0.94–1.00. The PSFs, kernels and error
  model are right.
- Galaxies are low, more so when larger. Isolated, all sizes: mophongo model −9.8%, est3 −5.9%, basic aperture
  −21.7%; r_e > 0.25″: −16.4%, −10.2%, −39.1%. Cause: outside its segment the template is extended with PSF wings,
  which is right for a point source and too little light for an extended galaxy. est3's Kron correction recovers
  part of it.
- Neighbors (5–50% of the aperture light from others): est3 −5.0%, scatter 16%; basic aperture −15.6%, 24%.
  Crowded (> 50%) has only 39 sources (7 above S/N 5): too few for a number; unresolved blends dominate it.
- Template cut and `psf_wings_snrlo`: in this mock a cut at 5 removes spurious detections (deep: 241 → 41) and
  147 real faint ones; the spurious ones (mostly fragments of real galaxies) left in at a cut of 0 have median
  F770W S/N 0.4–2.1, the same 8 reach S/N 3 in every variant, and their neighbors move by 0.6 pp at most. The mock has no image artifacts, so
  it cannot test the cut's main job on real data. `psf_wings_snrlo` 0 / 5 / 15 changes the faint-template pulls
  by at most 0.2σ.

Not modeled: PSF error (sim and fit share one PSF per band), image artifacts (streaks, bright-star halos, saturated
cores), the data's non-Gaussian noise tails beyond 4σ, F444W sky residuals of the background subtraction, SED
variety (one color), and clustering beyond the 300 companions.

## Versions

| version | population | run with |
|---|---|---|
| v1 | 2000 field sources (300 companions), one color (m444 − m770 = 0.5) | defaults |
| v2 | 1000 pairs, primary F444W S/N 10–300, companion 0–4 mag fainter at 0.2–1.5″ with its own color (−0.5 to 1.5) | `INJ_VERSION=v2 INJ_POP=pairs`; stages s2b–s7 (psf/, noise/, detect/real linked to v1) |
| v3 | as v2 with primaries at F444W S/N 30–3000, so faint members next to brighter partners reach F770W S/N > 5 | `INJ_VERSION=v3 INJ_POP=pairs_bright` |

## Color results (v1, v3)

- Isolated sources: est3 / totcor_D and the PSF-matched basic aperture both within 0.015 mag at D = 0.2–0.5″, flat with size; equal scatter.
- Faint member within 0.7″ of a brighter partner (v3): est3 has 1.5–2× less scatter than the basic aperture but is −0.05 to −0.14 mag blue, because the F444W catalog aperture keeps the partner's light while est3 removes it in F770W. D = 0.5″ doubles that offset. Errors of both are too small there (pull NMAD 1.5–4.9).
- Fainter partners and merged pairs: both methods ≤ 0.015 mag.
| v4 | as v3 with every source's color uniform in −2 to 1 | stopped before completion (superseded by v5) |
| v5 | 1000 field sources (F444W S/N 10–3000) + 500 pairs; m444 − m770 and m444 − m1500 independent, uniform in −2 to 1; F770W and F1500W; std catalog only; 10 realizations (v5/, v5/r01–r09, seed + N) | `logs/run_v5.sh` in the version dir: s1 f1500w, s2a f1500w, then per realization s2b, s3 mock, s3b, s4 (`INJ_BAND=f770w` and `f1500w`), and s9 at the end |

## v5 results (s9_colors.py: est3 vs PSF-matched basic aperture, D = 0.32″)

- Isolated: both within 0.013 mag (F770W) and 0.026 (F1500W); extended-galaxy scatter F770W 0.052 vs 0.064 mag, F1500W 0.087 vs 0.139 (est3 vs basic).
- Crowded (neighbors > 30% of the source's light in the MIRI aperture): F770W scatter 0.20–0.24 mag for both, errors 2–4× too small; F1500W est3 0.12–0.17 vs basic 0.15–0.26.
- Neighbor light ≥ the source's own: basic runs red (+0.13 to +0.46 mag in F770W), est3 less (+0.04 to +0.19).
