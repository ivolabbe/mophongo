# AGENTS.md - Coding Agent Instructions

This file is the single source of agent-facing instructions for Mophongo.
`CLAUDE.md` should be a symlink to this file.

Mophongo is a scientific Python package for PSF modeling, image registration,
image simulation, and template-fitting photometry.

## Development Commands

- Install dependencies: `poetry install`
- Alternative editable install: `pip install -e .`
- Run tests: `poetry run pytest`
- Run one test file: `poetry run pytest tests/test_<module>.py`
- Run one test: `poetry run pytest tests/test_<module>.py::test_function`
- Add dependencies only with Poetry, for example `poetry add <package>`
- Never edit `poetry.lock` directly
- The PSF code is the package `psfquilt` (github.com/ivolabbe/psfquilt), pinned by git tag. To move the pin, change in one
  commit `poetry add "psfquilt @ git+https://github.com/ivolabbe/psfquilt.git@v<new>"` and `_PSF_PACKAGE_VERSION` in
  `src/mophongo/__init__.py`. Then every environment must be installed again; on a cluster, `submit.py setup` per run.

## Required Reading

Before writing or modifying code:

1. Read [GUIDE.md](./GUIDE.md).
2. Check [STATUS.md](./STATUS.md) for recent/current implementation context.
3. Check [TODO.md](./TODO.md) for open future work that may overlap the task.

## Documentation Tracking

`STATUS.md` and `TODO.md` must be kept current. Every implementation turn
that changes behavior, layout, validation state, or future work should update
one or both files before finishing.

- Update `STATUS.md` when a feature, fix, validation run, or behavior/layout
  change is completed.
- Update the `Current Work` section in `STATUS.md` while actively working on a
  multi-step change.
- Update `TODO.md` when future desired features, checks, or investigations are
  added, completed, or clarified.

## Claude Skills

`skills/` holds three Claude Code skills for agents that use mophongo rather
than develop it (a collaborator's agent working on MINERVA or UNCOVER data on a
laptop, OzStar or CANFAR):

| skill | covers | main code |
|---|---|---|
| `mophongo` | install, configs and generators, the CLI, the flux solve, output columns, `phot` passes, OzStar and CANFAR campaigns | `pipeline.py`, `fit.py`, `cli.py`, `examples/ozstar/`, `examples/canfar/` |
| `mophongo-catalog` | the mMIRI value-added catalog: MIRI fluxes added to the release catalog | `value_added.py`, `examples/minerva/make_mmiri_catalog.py`, `sites.py` |
| `mophongo-photoz` | the release EAZY run repeated with the MIRI bands; SED pages | `photoz.py`, `examples/minerva/run_eazy.py`, `examples/minerva/eazy/` |

Each is a short `SKILL.md` (a router) with longer material in its
`reference/*.md`, pointing into `docs/` and `examples/`.

- **Agents: install them before working in or with this repository.** If
  `ls ~/.claude/skills/mophongo*` does not show a link for every
  `skills/<name>/`, run `skills/install.sh` and tell the user in one line.
  Rerun it whenever a commit adds or renames a skill directory.
- `skills/install.sh` (`--dry-run` shows what it would do) symlinks every
  `skills/<name>/` holding a `SKILL.md` into `~/.claude/skills` (or
  `$CLAUDE_SKILLS_DIR`) and never replaces an existing real directory of the
  same name.
- The links point into this checkout, so `git pull` updates the skills with no
  reinstall.
- The skills document behavior: commands, flags, defaults (`fit_method`,
  `aperture_ee`), column names and flag bits, the cluster run layout, the EAZY
  reference setup. A change to any of it updates the skill that documents it in
  the same change. Where a skill and the code disagree, the code wins and the
  skill gets fixed.

## Project Layout

- `src/mophongo/` - main package source code
- `tests/` - pytest-based test suite
- `examples/` - notebooks and runnable examples
- `data/` - test data and PSF files
- `docs/` - longer-form documentation
- `legacy/` - legacy IDL/Pro reference code
- `scratch/` - exploratory scripts and one-off diagnostics
- `skills/` - the Claude Code skills and their installer (see Claude Skills)

## Implementation Workflow

- Add reusable code inside `src/mophongo/`.
- Keep scratch code in `scratch/` only when it is exploratory or not reusable.
- Avoid project-wide refactors unless specifically requested.
- Prefer existing package patterns and helper APIs over new ad hoc utilities.
- Use type hints and Google-style docstrings for new public functions/classes.
- Prefer pure functions where practical.
- Use `logging` for runtime reporting. Do not add new `print` calls in package
  code unless preserving an existing interface.
- Use pytest tests for added functionality.
- Put tests under `tests/`.
- Use temporary files/mocks for FITS I/O in tests when possible.
- Avoid network access or external resources in tests.

## Architecture Overview

The main photometry flow is:

1. Template extraction from a high-resolution detection image
   (`templates.py`).
2. PSF handling and spatial PSF lookup (package `psfquilt`: `psf.py`, `psf_map.py`).
3. PSF matching / convolution kernels (package `psfquilt`: `utils.py`, `psf.py`).
4. Sparse or scene-based fitting (`fit.py`, `scene.py`, `scene_fitter.py`).
5. Pipeline orchestration and diagnostics (`pipeline.py`).

Key components:

- `Template` and `Templates`: source cutout geometry, extraction,
  convolution, block projection, and template collections.
- `SparseFitter`, `Scene`, and `SceneFitter`: flux solving, scene grouping,
  optional astrometric shift blocks, and error estimates.
- `FitConfig`: fitting configuration.
- `PSF`, `DrizzlePSF`, and `PSFRegionMap`: analytic/array PSFs, drizzled JWST
  PSFs, and spatially varying PSF maps.
- `Catalog`: detection, segmentation maps, source catalogs, and catalog-owned
  segmentation helpers.
- `Pipeline`: main entry point for image/template fitting.
- `MockMosaic`: synthetic JWST-like mosaic generation.
- `PSFFactory` (`psfquilt`, `psf_factory.py`): telescope-backend registry and MJD-aware
  PSF generation.
- `saturate.py`: saturated-pixel repair (see Module Boundaries).
- `repair.py`: standalone saturation-repair entry point (`mophongo-repair`
  console script / `python -m mophongo.repair`).
- `cli.py`: command-line access to a finished run's products (`mophongo`
  console script: `psf`, `stamps`, `diag`, `info`, `run`, `config`).
- `template_schemes.py`: self-contained ports of the alternative template build
  schemes (wren fork, IDL classic) selected by `FitConfig.extend_mode`.
- `astrometry.py`: astrometric corrections. Deblending uses `photutils.segmentation.deblend_sources`,
  re-exported from `mophongo/__init__.py`.
- `astrom_robust.py`: robust weighting of a scene's astrometric anchors,
  selected by `FitConfig.astrom_robust`.

## Module Boundaries

Mophongo is being prepared for public release. Keep modules reusable and
separable. Each module should own its own data type and interact with other
modules through numpy arrays, astropy objects, Tables, dicts, or small
dataclasses.

Guiding rules:

- `saturate.py` is pure image-pixel repair. Inputs are `sci`, `wht`, `wcs`,
  and a `DrizzlePSF`. Outputs are a repaired image and flat fit table. It must
  not import segmentation maps, catalogs, or photometry concepts.
- The package `psfquilt` owns drizzling, ePSFs, PSF profiles, region maps, matching kernels and the encircled-energy
  reference. Change PSF code there; it never imports mophongo. `psf.py`, `psf_map.py`, `psf_factory.py`, `jwst_psf.py` and
  `ee_anchor.py` in `src/mophongo/` only keep the old names, and `utils.py` imports the moved functions back.
- `catalog.py` owns segmentation maps, source catalogs, and helpers that act on
  segmentation/catalog state. It can consume flat tables from preprocessing,
  but preprocessing must not import catalog.
- `fit.py`, `templates.py`, `scene.py`, `scene_fitter.py`, and `pipeline.py`
  own the photometry pipeline and should not reach into preprocessing
  utilities.
- `verification.py` owns reusable validation and diagnostic helpers. Keep
  survey/instrument-specific orchestration in examples or scripts.
- `repair.py` is an entry-point orchestrator (like `pipeline.py`): it may
  import both `saturate` and `catalog` to chain image repair and catalog
  flagging, but must hold no algorithmic logic of its own.
- `cli.py` is an entry-point orchestrator as well: argument parsing, path
  resolution, and FITS/PNG writing over existing `Pipeline`/`PSFRegionMap`
  methods. Any computation a subcommand needs belongs in the module that
  owns it, not here.
- `template_schemes.py` holds the alternative build schemes and must stay a
  leaf: pure numpy in, `(composite, info)` dict out, no imports from
  `templates.py`, `fit.py`, `catalog.py` or `pipeline.py`. Dispatch lives in
  `Templates.extract_templates` and `Pipeline._extend_scheme_kwargs` so a
  scheme can be adapted or removed as a unit.
- `astrom_robust.py` is a leaf for the same reason: it takes an anchor table
  (implied shifts, information, basis rows) as plain arrays and returns
  weights, with no imports from `scene.py`, `fit.py` or `templates.py`. The
  measurement that produces the table lives in `scene.py`, which is where the
  template geometry is. Keeping the statistics separable is what lets the
  non-joint path in `astrometry.py` reuse them.

Concrete rule: if module A needs information that module B owns, prefer passing
the result through a flat structure B already exposes rather than importing A
into B.

## Implementation Details To Preserve

- Templates maintain original-image and cutout coordinate systems. Be careful
  with slices and origin conventions.
- Multi-resolution fitting uses WCS-derived bin factors. When upsampling a
  lower-resolution image, science pixels are flux-conserving block-replicated
  and inverse variance is copied then multiplied by `factor**2`.
- Pipeline-facing PSF matching uses unit-sum PSF shapes. Finite PSF stamp sums
  are filter-level throughput metadata for total-flux reporting; do not
  silently renormalize native PSF stamps and lose that information.
- `Pipeline.run()` writes raw fitted template amplitudes as `flux_<i>` and
  throughput-corrected totals as `flux_<i>_total`.
- Photometry problems warn, they do not stop the run (Ivo, 2026-12-22): the
  aperture photometry is cheap to redo without refitting (`mophongo run
  <config> phot`). The warning says how many sources are affected (count and
  percent), which input or catalog column caused it, and how to fix it. Inputs
  that make the fit itself wrong still raise.
- Use standard PSF diagnostic helpers, especially
  `PSF.optimize_matching_kernel_regularization(..., diagnostic_path=...)`,
  instead of reinventing PSF diagnostic figures.
- The cluster configs (`examples/ozstar/*_ozstar.json`,
  `examples/canfar/*`) are generated snapshots, tracked (since 2026-12-07)
  with their staging lists so a campaign's exact inputs are in the history.
  After a significant config-related code change (a `RunConfig`, `FitConfig`,
  `PhotConfig` or `PsfConfig` field added, renamed or given a new default; a
  catalog column `fit.phot` should name; a new staged input), regenerate the
  source configs (`examples/make_minerva_configs.py`,
  `examples/make_uncover_configs.py`) and the cluster configs (`ozify.py`,
  `arcify.py`), commit them with the change, and say that the cluster needs
  `submit.py push` before the next job (`examples/ozstar/MANUAL.md` 3.1).

## Testing And Verification

- Run focused tests for the modules you touched.
- For shared pipeline behavior, run at least the relevant `tests/test_pipeline.py`
  tests.
- For PR preparation or large changes, run `poetry run pytest`.
- When adding diagnostics, make outputs reproducible and write tests for the
  data products or helper behavior, not just the image file existence.
- Long-form reports (`.tex`/`.md` compiled to PDF): plain academic prose, no
  AI narrative tics; run a humanizer pass before finalizing/compiling.

## Branches And Commits

- Do not create a branch, commit, push, or open a PR unless the user asked for
  it in this session. Work in the tree the user left you in.
- Ask before switching branches or moving work onto a new one, even when the
  current branch looks wrong for the change.
- The working tree often carries unrelated work in progress. Commit only the
  files belonging to the task you were given, and say which files you left
  uncommitted.

## Pull Request Preparation

Before preparing a PR:

- Ensure relevant tests pass; use full `poetry run pytest` when feasible.
- Update `STATUS.md` and `TODO.md` as appropriate.
- Verify changes are scoped to relevant modules.
- Do not refactor unrelated modules unless requested.

PR body should include:

- Summary of logic
- Modules modified or added
- Validation/tests run
- Links or references to relevant status/design notes
