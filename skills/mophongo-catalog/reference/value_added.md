# `mophongo.value_added`, header cards, and UNCOVER

Sources: `src/mophongo/value_added.py`, `examples/minerva/make_mmiri_catalog.py`,
`examples/minerva/sites.py`, the UNCOVER project's `sci/miri/catalogs/make_miri_catalog.py`.

## API

```python
from mophongo import value_added

value_added.rename_aperture_columns(base, ["f770w", "f1280w"])   # f_/e_/w_<band> -> f_aper_/e_aper_/w_aper_<band>
cols = value_added.band_columns(base, fit_table, wht_path, x_lo, y_lo)  # one band, on the rows of base
out = value_added.add_band_columns(base, {"f770w": cols}, "10 nJy")      # a copy with the columns placed
out.meta.update(value_added.anchor_meta({"f770w": cols}))                # PSF-scale and code cards
```

- `band_columns(base, fit_table, wht_path, x_lo, y_lo, ref_band="f444w",
  unmeasured_as_faint=False)` returns a `BandColumns` (`flux`, `err`, `weight`, `flag`,
  `meta`). Rows tie on `id`: a fit-table id missing from `base` raises. `x_lo`, `y_lo` are
  each base row's pixel on the band's weight map, 0-indexed, rounded here. `meta` carries
  the fit table's `TABVER`, `PHOTVER`, `PHOTCFG`, `EEANC1`, `EESCL1`, `EEANC0`, `EESCL0`.
- `add_band_columns(base, bands, unit, after=None)` inserts `f_`, `e_`, `w_` per band after
  `after` (default `after_last_band`: the last column of the last band with a `w_` column,
  `w_f480m` in UNCOVER v5.4.1, `t_f480m` in MINERVA) and appends the `miri_flag_` columns.
  Flux columns take the dtype of `f_f444w` where it exists, masked where not finite. A band
  already present raises: call `rename_aperture_columns` first.
- `relative_weight(wht, x, y)`: the `w_` definition (aperpy `SRC_MEDWHT / MAX_WHT`).
- Constants: `FLAG_ASTROMETRY = 1`, `FLAG_SATURATED = 2`, `FLAG_NO_COUNTERPART = 4`,
  `FLAG_NO_REFERENCE = 8`, `DETECTED = FAINT = 5.0` (sigma), `BOX = 4` (9 x 9 box).

Pixel mapping for a band grid that is the detection grid binned by an integer `k` from the
same corner (what the pipeline requires; `make_mmiri_catalog.bin_factor` checks it):

```python
x_lo = (x + 0.5) / k - 0.5
y_lo = (y + 0.5) / k - 0.5
```

## Header cards of an mMIRI catalog

| card | content |
|---|---|
| `MIRIVER` | mMIRI version (`--version`) |
| `MIRIRUN` | mophongo run the tables came from (`--run`) |
| `MIRIPHOT` | `mophongo ap_flux_est3` |
| `MIRICODE` | mophongo version(s) that wrote the aperture columns (`PHOTVER`) |
| `MIRIMOS` | the MIRI mosaics, e.g. `MINERVA UDS MIRI m3.1` |
| `MIRITOT` | `tot_cor_cen, centered apertures` when every band's `PHOTCFG` names `tot_cor_cen`, else `rebuilt from the Kron columns` |
| `MIRIBASE` | base catalog file name (first 68 characters); `run_eazy.py` reads it to pick the release EAZY setup |
| `MIRIPSF` | `CRDS encircled energy`, `stpsf grids` or `mixed` (`psf.ee_anchor` of the bands) |
| `EES<BAND>`, `EESF444W` | PSF stamp scale factor per band, and of F444W |

## UNCOVER (Abell 2744)

The UNCOVER project's `sci/miri/catalogs/make_miri_catalog.py` (on the maintainer's
machine under `~/Astro/PROJECTS/UNCOVER/`) builds the same columns with `value_added`:

```bash
python make_miri_catalog.py {v0.1,v0.2} [--out <file>]
```

- The version picks the run through `../miri_versions.py` (v0.1 is OzStar `run1`, v0.2 is
  `run2`) and names the output, by default
  `catalogs/<version>/UNCOVER_v5.4.1_LW_SUPER_CATALOG_mMIRI_<version>.fits`.
- Base: the release `UNCOVER_v5.4.1_LW_SUPER_CATALOG.fits`; MIRI bands after `w_f480m`.
- Pixel mapping: the staged catalog's `y` is the release `y` minus 1 (`ROW_OFFSET`), and the
  MIRI grid is the staged F444W grid binned by 2.
- `w_` from the `_drz_wht` maps; v0.1 sets bit 4 also where F444W is unmeasured.
- Results and the catalog's place in the release: `examples/uncovered/README.md`,
  "Photometry pass 2, catalog and EAZY".

## Where the catalogs are (checked 2026-12-15)

- UNCOVER + MIRI v0.3, v0.4 and v0.5: on OzStar, in the UNCOVER run tree under `sci_miri/catalogs/v0.<n>/`
  (`UNCOVER_v5.5-setB_..._mMIRI_v0.3.fits`, `UNCOVER_v5.5-setC_..._mMIRI_v0.4.fits`, `..._v0.5.fits`).
  v0.1 and v0.2 (on v5.4.1) were built locally and exist only under the UNCOVER project's
  `sci/miri/catalogs/`.
- MINERVA mMIRI v0.1 (ours): on OzStar, in the photo-z tree under `photoz/{uds,egs}/v0.1/*_wMIRI_mMIRI_v0.1.fits`.
- Alma's MINERVA runs (fit tables, and EAZY v1 with and without MIRI) are on OzStar under Alma's own account.
- UNCOVER v5.5 on the team Drive: `PhotCatalog_Releases/v5.5`, set C (= `latest`) with mMIRI v0.5 in its
  `catalogs/`, and set B.
- Laptop MINERVA catalogs (`~/Astro/PROJECTS/MINERVA/data/<FIELD>/<release>/`) are the team releases
  (`_wMIRI` = release MIRI photometry), staged from CANFAR in 2026-08; no mMIRI catalog is on the laptop.
