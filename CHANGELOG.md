# Changelog

All notable changes to this project are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) from 1.0.0 onward.

Development before the first public release is recorded in the git history rather than here.

## [Unreleased]

Preparation of the first public release.

### Added

- `CITATION.cff` with abstract, keywords and licence metadata; a "Citation" section in the README.
- REUSE-compliant licensing: `REUSE.toml`, `LICENSES/`, and an SPDX header on every ontology file.
- Continuous integration: the full test suite and a wheel install smoke test run on every push and pull request.
- Automatic updates: a GUI launch from a git clone on `main` fast-forwards to the newest published version before the app loads, and says why when it cannot. On by default; `dynamat --set-update off` or `--no-update` to opt out.
- `dynamat --set-sync on|off|default` and `dynamat --sync` to opt in to multi-machine data sync.
- `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue and pull request templates.
- A documentation import lint (`tools/check_readme_imports.py`) in CI, and a `tools/README.md` index.
- SHPB response end (`dyn:hasResponseEndIndex`): the operator marks where the specimen response ends, as a sample on the incident segment, on the alignment page or with `dynamat shpb analyze --response-end N`. The stored series keep the whole segment; the results page, the trust card, the acceptance checks, the run report, the Visualize tab, the PINN calibration loader, the shot predictor's recorded tests, the LS-DYNA boundary curve and run end, and the sim-vs-experiment overlay read the response up to it.
- SHPB shot predictor (Analysis), in place of the Forward Solver tab: plans a shot from a launch pressure, striker velocity, incident-bar stress, applied specimen stress, peak strain or momentum trap gap, using the gun's recorded shots and a calibration card, its network or a catalog power law; sets a recorded test beside the plans; and predicts a material's recorded tests four ways. Nothing is saved.

### Changed

- Licensing is now split by artefact type: source code under MIT, ontology files under CC BY 4.0.
- Data sync is opt-in and off by default. A default install never syncs its data tree and shows no hub indicator; its only network access is the update check.
- The QUDT vocabulary cache moved out of the installed package into the per-user cache directory, so it works with a read-only install and survives upgrades.
- Rendered notebook figures are no longer tracked; run the notebook to regenerate them.
- The aggregate dialog's "Max rows / run" setting is gone: every row of a run is used, and an SHPB test is read up to its own response end.
- The SHPB alignment form no longer shows the segment length (`dyn:hasCenteredSegmentPoints`); every alignment records the length it used. The editable field could store a value other than the length aligned (twelve Ti Grade 5 records store 15000 beside a 25000-point segment).

### Fixed

- A non-editable `pip install` shipped no ontology files and a stray top-level package; the wheel now contains every ontology and stylesheet file, and CI checks it against git.
- The test suite no longer assumes the lab data tree or a notebook environment is present; tests that need lab data skip on a fresh clone.
- Module READMEs referred to functions that had been renamed (`fit_parameters`, `aggregate_params`, `get_params`, `rebuild_cache`) and to files outside the repository.
- A conda install on Windows could not open the window ("DLL load failed while importing QtCore" / "QtGui"): pip's PyQt6 from Qt 6.12 on uses Windows' ICU library, and the conda environment's own ICU was loaded in its place. DynaMat now loads Windows' ICU before Qt, so existing environments work after an update. `environment.yml` also takes Qt from pip only (conda's PyQt6, which lacks WebEngine, was replaced by pip's anyway) and uses `matplotlib-base`, which pulls in no PySide6.
- A mesh k-file written on Windows had CRLF line ends and the locale encoding, so the same mesh had different bytes, and a different checksum, on Windows and on Linux. The k-file exporters (`KFileExporter`, `AleKFileExporter`) now write UTF-8 with LF line ends on every machine.
- A Qt that did not load stopped every command, `--check-ontology` and `--set-data-dir` included, because the command line imported the GUI at startup. Only the window launch imports Qt now; it says what failed and exits 1, and `--info` reports PyQt6 as not loadable.

### Removed

- The Forward Solver tab, which needed a trained network, typed bar values and a known velocity; the shot predictor replaces it.
- Ad-hoc test scripts under `tools/` that duplicated the pytest suite; one-shot data migrations moved to `tools/migrations/`.
- The Autodyn post-processing scripts under `src/postprocessing/`, which were unrelated to the platform and now live in their own repository.
