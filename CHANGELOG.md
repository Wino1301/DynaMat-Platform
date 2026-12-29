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
- Out-of-range warnings for calibration cards. The shot predictor (a plan or a recorded test), the FEA Batch Runner (the strain rate from a specimen's deformation velocity, T* from its temperature rise) and the calibration wizard's Forward Predictions say when what they ask of a card leaves the strain, strain-rate or T* range it was trained over; nothing is blocked. A value is out only when it lies more than 10% of the range's width past an edge (strain rate on a log scale), and a history only when more than 5% of its loading window is out. Every LS-DYNA deck opens with `$` comment lines naming its card, the card's ranges and any warning. Before training, the wizard asks to re-derive the bounds card when the selected tests reach past the span it was derived over; leaving a test out never asks.

### Changed

- Every quality metric of an SHPB test computed from signal samples records the samples it was computed from, as a start and end index (`dyn:hasStartIndex`, `dyn:hasEndIndex`) on the measurement; each metric declares whether they count on the raw record or on the aligned segment (`dyn:hasIndexSpace`). Until now only the science-window metrics said where they were computed, as the text "15%-85% pulse duration" (`dyn:windowSpec`, now deprecated). `tools/migrations/backfill_measurement_windows.py` adds the indices to stored tests whose values a replay of the test reproduces.
- The save gate checks a stored SHPB test's pulse duration and amplitudes against the bar wave speed the test was saved with, not the catalog's current one. A stored speed the catalog no longer gives is reported as information and no longer fails the record.
- Licensing is now split by artefact type: source code under MIT, ontology files under CC BY 4.0.
- Data sync is opt-in and off by default. A default install never syncs its data tree and shows no hub indicator; its only network access is the update check.
- The QUDT vocabulary cache moved out of the installed package into the per-user cache directory, so it works with a read-only install and survives upgrades.
- Rendered notebook figures are no longer tracked; run the notebook to regenerate them.
- The aggregate dialog's "Max rows / run" setting is gone: every row of a run is used, and an SHPB test is read up to its own response end.
- The SHPB alignment form no longer shows the segment length (`dyn:hasCenteredSegmentPoints`); every alignment records the length it used. The editable field could store a value other than the length aligned (twelve Ti Grade 5 records store 15000 beside a 25000-point segment).
- A bounds corridor (`dyn:BoundsQuantityValue`) is stored in its property's storage unit and quantity kind, and the save gate refuses one that is not.

### Fixed

- The transmitted signal-to-noise ratio (`SNR_trs`) was missing from every elastic (bar-on-bar) test's trust card: it was given the incident pulse's position on the raw record to read the aligned segment, an empty range. It now reads the pulse on the segment. Elastic tests analysed before have it after their next analysis.
- A non-editable `pip install` shipped no ontology files and a stray top-level package; the wheel now contains every ontology and stylesheet file, and CI checks it against git.
- The test suite no longer assumes the lab data tree or a notebook environment is present; tests that need lab data skip on a fresh clone.
- Module READMEs referred to functions that had been renamed (`fit_parameters`, `aggregate_params`, `get_params`, `rebuild_cache`) and to files outside the repository.
- A conda install on Windows could not open the window ("DLL load failed while importing QtCore" / "QtGui"): pip's PyQt6 from Qt 6.12 on uses Windows' ICU library, and the conda environment's own ICU was loaded in its place. DynaMat now loads Windows' ICU before Qt, so existing environments work after an update. `environment.yml` also takes Qt from pip only (conda's PyQt6, which lacks WebEngine, was replaced by pip's anyway) and uses `matplotlib-base`, which pulls in no PySide6.
- Saving on Windows no longer fails when another program (a virus scanner, a backup, an editor, git, a file viewer) holds one of the files open for a moment: the save waits up to 5 seconds for the file to be free. This covers every save that renames, replaces or moves a file: SHPB tests and their run reports, calibration runs (export, renumber, checkpoints during training), model bundles, specimen renumbering and the consensus cache; the copies of the test files a run read already waited.
- A mesh k-file written on Windows had CRLF line ends and the locale encoding, so the same mesh had different bytes, and a different checksum, on Windows and on Linux. The k-file exporters (`KFileExporter`, `AleKFileExporter`) now write UTF-8 with LF line ends on every machine.
- A Qt that did not load stopped every command, `--check-ontology` and `--set-data-dir` included, because the command line imported the GUI at startup. Only the window launch imports Qt now; it says what failed and exits 1, and `--info` reports PyQt6 as not loadable.
- The 3-wave particle velocity and bar displacement (`particle_velocity_3w`, `bar_displacement_3w`) were computed from c_b(ε_i + ε_r), the combination for force, which at equilibrium is the output face's velocity, so the 3-wave curve lay on the 1-wave one. They are now the input face's, c_b(ε_i − ε_r), the same as `input_face_velocity`; the stored processed files of 252 SHPB tests were rewritten to match (those two columns only), each record noting the change.
- Re-saving a stored calibration run wrote the assessment CSV's quality values over the card's and dropped the card's applicability ranges and MAT_224 table links. A re-save, a reopened run and each ensemble member now state what the card states, and every card writer takes its quality values from one shared table.
- A bounds card saved from the catalog (the catalog editor or `dynamat catalog`) now carries the checksum of its values, as every other card does; each save stamps it anew from the values saved, so an unchanged card keeps its checksum. A bounds derivation now records the values of the card it started from (the card its carried-over corridors came from), as a calibration run records the values of its bounds card.
- Renumbering a specimen (the contested-ID renumber, `tools/rename_specimen.py`) left the catalog's consensus values naming the old ID: the tests a bar wave speed or a material value was computed from were not searched. Every rename (specimen or calibration run) now updates the records that name the ID in every data root, the catalog included, and reads them again afterwards. A rename also rewrote each record it touched through rdflib, which reformatted the file and cut the stored pulse speed to 7 significant digits; it now changes the ID and nothing else.
- Deleting the newest calibration run gave its number to the next run exported, and every fork, simulation or ensemble that named the deleted run then named the new one. A run number now stays taken while any record names the run, and frees itself once none does. The Export page refuses such a number typed into Run #, and the delete dialog names the records that still name the runs being deleted.
- Renumbering a calibration run now lists, before it asks, every record that will be rewritten (forks, simulations, ensembles, catalog values), checks afterwards that none still names the old number, and sends the rewritten records to the hub with the run. A renumber that left a path naming the old number failed with an error instead of showing its warning.
- Every simulation record named its solver as LS-DYNA R14.0.0, a fixed default, while the runs were solved by R14.1.1. The solver is now one catalog entry, `dyn:LSDYNA_Solver`, and each run records the version, revision and precision LS-DYNA printed when it started (`dyn:hasSolverVersion`, `dyn:hasSolverRevision`, `dyn:hasSolverPrecision`), read from the run's logs; a solve whose logs print none says so. The 308 stored runs were updated to match.
- The specimen, design and batch lists now follow the data tree. A record written while the app was open by a `dynamat` command, another program or the hub sync at launch now appears the next time a list is opened, without a restart, and a record deleted that way disappears. An edited record shows its new values only; before, a refresh after a save kept the old values beside the new ones and went on listing deleted records.

### Removed

- The quality labels and flags of an SHPB test. A test record keeps its quality metrics, with their values, uncertainties and the window they were computed in, and no longer anything that judges the test: the 31 fitness and diagnostic labels (`dqv:hasQualityAnnotation`), `dyn:hasCriticalFailure`, `dyn:isAssessmentOverridden`, `dyn:hasOverrideReason` and the export page's "Override Fitness Assessment" box are gone. Whether a test is good enough belongs to its use: a calibration selects its tests with numeric criteria and saves them, so the wizard's Assessment Label Gates, which required `dyn:ValidForPlasticFlow` by default, are gone too (the numeric defaults are unchanged). A critical failure still stops the evaluation and shows on screen. The terms are marked `owl:deprecated`, since archived records name them, and every reader ignores them; re-saving an older record drops them.
- The Forward Solver tab, which needed a trained network, typed bar values and a known velocity; the shot predictor replaces it.
- Ad-hoc test scripts under `tools/` that duplicated the pytest suite; one-shot data migrations moved to `tools/migrations/`.
- The Autodyn post-processing scripts under `src/postprocessing/`, which were unrelated to the platform and now live in their own repository.
