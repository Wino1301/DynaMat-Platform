# SHPB LS-DYNA Simulation (`mechanical/shpb/sim`)

Programmatically assemble, solve, and post-process a specimen-only, BC-driven SHPB LS-DYNA simulation.

## Role in the Platform

<!-- TODO: verify intent — drafted from module docstrings. -->
This subpackage drives the *experiment → simulation* half of the SHPB
workflow: given a specimen with a generated FEA mesh, an active calibrated
material card, and a processed test CSV, it resolves those inputs,
assembles a full LS-DYNA deck (no template include), solves it on a
workstation, and reduces the solver output to a stress-strain curve that
can be overlaid against the experiment. The portable front half
(`resolver`, `material_cards`, `ic`, `deck_config`, `postprocess` numerics)
runs in any environment and is fully unit-tested; deck assembly needs
`ansys.dyna.core`, and the solve + `binout` read need the LS-DYNA executable
plus `ansys.dpf.core` (both lazily imported / gated). The GUI FEA Batch
Runner (`gui.widgets.analysis.shpb_sim`) is the primary consumer.

## Ontology Terms Used

Classes:
- `dyn:SpecimenModel` subclasses — the FEA mesh bundle's model (`prov:used` on the sim activity): a specimen's `dyn:ModelInstance`, a batch's `dyn:MonolithicManufacturingInstance` / `dyn:LatticeManufacturingInstance`. The class list is read from the ontology (`resolver._mesh_nodes`)
- `dyn:ModelGenArtifact` — the mesh k-file's node in the bundle's record, found by `dyn:hasFileName`; the sim activity `prov:used` it with its checksum as read (`resolver.mesh_file`, taken as the deck is built)
- `dyn:SHPBAnalysisActivity` — the analysis that made the processed CSV the incident velocity is read from; the sim activity is `prov:wasInformedBy` it and its test, and `prov:used` the file (`resolver.source_file`, taken as the deck is built)
- `dyn:JCParameterCard` / `dyn:ZAParameterCard` / `dyn:EnsembleParameterCard` / `dyn:ZAEnsembleParameterCard` — calibrated material card the spec is read from. Nothing here enumerates these classes: the card is resolved by predicate presence (`resolve_card_model`), because a hardcoded class list is how ZA ensemble cards once lost their reference strain rate

Properties:
- `dyn:hasMaterial` — specimen → material individual (canonical, underscore-form URI)
- `dyn:isActive` / `dyn:forMaterial` — selects the active calibration card
- `dyn:hasJCYieldStrength` / `dyn:hasHardeningConstant` / `dyn:hasJCHardeningExponent` / `dyn:hasStrainRateCoefficient` — JC A / B / n / C (A/n are gray-zone subproperties)
- `dyn:hasReferenceStrainRate` — reference strain rate the rate term was calibrated against, in 1/s. Reaches the spec through `CalibrationRunSummary` (one card-class-agnostic reader) and is converted to the deck's 1/ms on the way into `epso` (MAT_098) / `e0` (MAT_065)
- `dyn:hasDensity` / `dyn:hasElasticModulus` / `dyn:hasPoissonsRatio` — material properties
- `dyn:hasOriginalHeight` / `dyn:hasOriginalCrossSection` / `dyn:hasOriginalDiameter` — specimen geometry for the reduction
- `dyn:hasSpecimenBatchID` — links a specimen to its shared batch-level mesh
- `dyn:hasApplicableStrainRange` / `dyn:hasApplicableStrainRateRange` / `dyn:hasApplicableTstarRange` — the active card's ranges, read with the run summary (`CalibrationRunSummary.applicability`); the deck's signal is checked against them
- `dyn:hasMeltingPoint` — the material's, for the signal's T*
- `dyn:hasSoftware` (`dyn:DynaMat_Platform`) / `dyn:hasAppCommit` / `dyn:hasUncommittedChanges` — the code the run was built and post-processed with, on the activity only (`dynamat.ontology.provenance.add_code_stamps`, from `Config.CODE`); written by `run_specimen_simulation` through `SimRunRecord.code`, beside the solver's `dyn:hasSoftwareModel`
- `dyn:hasSoftwareModel` (`dyn:LSDYNA_Solver`) / `dyn:hasSolverVersion` / `dyn:hasSolverRevision` / `dyn:hasSolverPrecision` — the solver, and the build that solved as it printed it (`runner.read_solver_build`, through `SimRunRecord.solver_*`)

Patterns:
- `qudt:QuantityValue` — every measurement read is a BNode unwrapped via `qudt:numericValue`

## Public API

Configuration & inputs:
- `SimDeckConfig` — run-invariant LS-DYNA deck settings (mm-ms-kg units)
- `IncidentVelocity` / `read_incident_velocity(processed_csv) -> IncidentVelocity` — the prescribed-motion IC read from a processed CSV; `IC_COLUMNS` are the columns it needs
- `MaterialCardSpec` — calibrated material parameters in calibration units
- `ResolvedSimInputs` / `MeshCandidate` — resolved inputs + readiness verdict (with the card's `card_ranges` and the signal's `range_warnings`); one mesh a specimen can solve against
- `SimRunOutcome` — result of one specimen's simulation attempt

Material cards:
- `build_material_card(spec)` — build the `*MAT_*` keyword for a spec via its registered builder
- `register_material_builder(builder) -> None` — register/replace a builder for a model key
- `available_models() -> tuple[str, ...]` — model keys with a registered builder
- `to_deck_units(spec) -> dict[str, float]` — pure unit conversion (no ansys dependency)

Deck assembly (needs `ansys.dyna.core`, lazily exported):
- `build_deck(*, mesh_filename, material_specs, incident_velocity, config=None, title=...)` — assemble an `ansys.dyna.core.Deck`
- `export_deck(deck, path) -> Path` — write a deck to disk

Post-processing:
- `compute_stress_strain(time, displacement_z, force_z, *, specimen_height_mm, specimen_area_mm2, ...) -> SimStressStrain` — pure NumPy reduction
- `SimStressStrain` — engineering + true stress-strain response
- `read_binout_series(binout_path)` — read `(time, disp_z, force_z)` from a `binout` (needs `ansys.dpf.core`)

Resolution:
- `resolve_specimen_sim_inputs(om, specimen_id, ...) -> ResolvedSimInputs` — resolve every input + verdict readiness
- `resolve_material_card_spec(om, material_uri, ...) -> MaterialCardSpec | None` — build a deck-ready spec from a material's active card
- `deck_binding(model_key) -> DeckBinding` — which deck builder a calibration model maps to, and the parameters that builder requires
- `list_batch_mesh_candidates(om, batch_uri) -> list[MeshCandidate]` — a batch's shared mesh variants
- `list_specimen_mesh_candidates(om, specimen_id) -> list[MeshCandidate]` — a specimen's run candidates (batch first, then overrides)
- `source_file(resolved) -> tuple[dict[str, str], str | None]` / `mesh_file(resolved) -> dict[str, str]` — the processed file and the mesh k-file a run reads, each by its node with its checksum; called as the deck is built

Orchestration (solve + post-process are gated, workstation-only):
- `run_specimen_simulation(om, specimen_id, *, solve=True, operator_uri, ...) -> SimRunOutcome` — resolve → assemble → (solve) → post-process → write one run; `operator_uri` (the `dyn:User` running it, written as `dyn:hasUser` + `dyn:hasCreatedBy`) is required and checked before the deck is assembled, `app_version` defaults to `Config.VERSION`
- `run_batch(om, specimen_ids, *, mesh_bundles=None, operator_uri, ...) -> list[SimRunOutcome]` — run over the (specimen, mesh) run plan; raises `ValueError` up front without `operator_uri`
- `specimen_geometry(specimen_dir) -> tuple[float | None, float | None]` — read `(height_mm, cross_section_mm2)` from a specimen TTL

Card applicability (`sim.applicability`, not re-exported):
- `kinematic_history(time_s, velocity, height) -> (strain, strain_rate)` — what a compression velocity imposes on a specimen with its back face fixed
- `boundary_warnings(om, ranges, processed_csv, height_mm, material_uri) -> tuple[str, ...]` — where a processed file's deformation velocity (and its T*) leaves a card's ranges
- `deck_comment(card_name, card_uri, ranges, warnings=()) -> str | None` — the deck's `$` comment header
- `strip_materials_from_kfile(text) -> str` — drop every `*MAT` block from a k-file
- `write_material_free_mesh(src_kfile, dst_kfile) -> Path` — write a `*MAT`-stripped mesh copy

## Usage

```python
from dynamat.mechanical.shpb.sim import resolve_specimen_sim_inputs, run_specimen_simulation

# Portable, no ansys: check whether a specimen is sim-ready.
resolved = resolve_specimen_sim_inputs(om, "DYNML-A356-0001")
if not resolved.is_ready:
    print("Blocked:", resolved.issues)        # e.g. mesh lacks *SET_SEGMENT
else:
    # Off-workstation: assemble the deck + write a Planned bundle (no solve).
    outcome = run_specimen_simulation(
        om, "DYNML-A356-0001", solve=False,
        operator_uri="https://dynamat.utep.edu/ontology#User_ErwinCazares",
    )
    print(outcome.status, outcome.deck_path)   # -> "Planned" <run_dir>/..._Sim_001.k

# On a workstation with LS-DYNA configured (config.lsdyna_exe()):
#   outcome = run_specimen_simulation(om, "DYNML-A356-0001", operator_uri=user)  # solves + writes a SimRun bundle
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.config` — specimen/batch dir resolution, LS-DYNA exe + solver-resource settings
  - `dynamat.ontology.query.calibration_browse_queries` — active calibration card lookup
  - `dynamat.ontology.core.namespace_manager` — `resolve_prefixed_uri` / `extract_local_name`
  - `dynamat.lattice_generation.io.kfile` — published boundary set-ID contract (`*SET_NODE` / `*SET_SEGMENT`)
  - `dynamat.gui.parsers.simulation_writer` — SimRun bundle TTL writer
  - `ansys.dyna.core` (optional, deck assembly + solve), `ansys.dpf.core` (optional, `binout` read)
  - `rdflib`, `pandas`, `numpy`, `pyarrow`
- **Downstream** (what imports this module):
  - `dynamat.gui.widgets.analysis.shpb_sim.readiness_rows` — calls `resolve_specimen_sim_inputs`
  - `dynamat.gui.widgets.analysis.shpb_sim.sim_run_worker` — calls `run_batch`
  - `dynamat.gui.widgets.analysis.shpb_sim.fea_batch_runner_widget` — `MeshCandidate` + `list_batch_mesh_candidates`

## Notes / Gotchas

- **The IC is the *deformation* velocity** (`input_face − output_face`), not the raw input-face velocity — with the back face SPC-fixed, that is the true relative-compression curve. Driving with the input-face velocity over-compresses the specimen. See `ic.py`.
- **The IC is read from the processed CSV, not the Parquet (2026-12-19).**  The CSV is the file a calibration reads too, so one kept copy (`dynamat.ontology.kept_analyses`) serves every run of a test version, and its bytes do not depend on the pyarrow version.  Its 6 decimals move the velocity by at most 5e-7 of the peak.
- **The IC stops at the test's response end (2026-12-10).**  `read_incident_velocity` reads `dyn:hasResponseEndIndex` from the test TTL beside the processed CSV and keeps the rows before it (`IncidentVelocity.response_end` / `end_time`); `build_deck` then ends the run at the curve's last time (`endtim = min(config.end_time_ms, end_time)`), since LS-DYNA would extrapolate a curve past its last point.  The comparison overlay's experiment curve stops there too (`gui/widgets/analysis/shpb_sim/comparison_curves.py`).
- **The mesh `*MAT` is stripped at deck-assembly time**, not at mesh-export time — a duplicate `mid` in both the `*INCLUDE`'d mesh and the deck would error in LS-DYNA. `strip_materials_from_kfile` is idempotent.
- **A run records the mesh and card it read, with their checksums (2026-12-22).** The mesh model is found by any `dyn:SpecimenModel` class; until then only `dyn:ModelInstance` was matched, so a run on a batch mesh (a manufacturing instance) recorded no mesh. The k-file is recorded by its node in the bundle's record with its SHA-256 as the deck was built (`mesh_file`), so a mesh generated again in place is told apart; a record that does not describe the k-file gives none. The card is recorded with the checksum of its values (`dyn:SHA256_ValueDigest`), read with them from the run summary (`CalibrationRunSummary.card_digest`), so it matches what the deck holds.
- **The card is asked only what it was trained on (2026-12-27).** The deck imposes the deformation velocity; the card was trained on strain rate. So the resolver works out what the signal imposes, `L(t) = L0 - integral of v dt`, true strain `ln(L0 / L)`, true strain rate `v / L` (`applicability.kinematic_history`; a velocity set by hand would give its rate the same way), takes T* from the same file's `adiabatic_temp_rise_1w` as the calibration loader does (melting point, 293 K room), and checks them against the active card's ranges by the Shot Predictor's rule: over the loader's loading window while the specimen flows, with the tolerance of `models/calibration/io/applicability.py` (10 % of a range's width past it, the rate in log10; more than 5 % of the window out). A signal out of them is a warning, not an issue: `ResolvedSimInputs.range_warnings` (also in `warnings`), the batch runner's amber "Ready, outside the card's ranges", a logged warning per run, and the deck's `$` header, which names the card, its URI and its ranges in every deck and adds the warnings when there are any (lines kept to the keyword file's 80 columns, but a URI). On the live SS316 tests (Ensemble 004 card, 218-4743 /s) the check is quiet. The kinematic rate agrees with the 3-wave rate within a few percent (DYNML-SS316-0020: 3095 vs 2974 /s at the peak, with a 6.35 mm stand-in for its 6.6 mm height).
- **Sim-ready meshes carry the P3 boundary sets** (`*SET_SEGMENT` on the loading face). Pre-P3 meshes are flagged as a blocking issue (regenerate); an `.npz` companion makes them re-exportable.
- **One active card per material, and the user picks it.** `resolve_material_card_spec` selects purely on `dyn:isActive` — zero active cards is a blocking issue, and more than one is a logged warning plus an arbitrary pick, so the flag is load-bearing. Nothing here promotes a card; the Calibration wizard's Model Browser (Set / Clear Active) is the only writer, deliberately, so the deck's provenance traces to a decision rather than to discovery order. The resolved run name comes back through the `provenance` out-param (`run_name`) for the batch runner's Card column.
- **`deck_binding` is the single source for "is this card deck-ready?"** Johnson-Cook binds to `*MAT_SIMPLIFIED_JOHNSON_COOK`, which has no thermal-softening term, so a JC card needs only `A/B/n/C` and may omit `m`; every other family needs its full parameter set. Both this resolver and the Model Browser's promote guard read it — if they drift, the browser shows an active card the runner then refuses to build a deck from.
- **A run states the solver build that solved it (2026-12-28, H35).**  After the solve, `read_solver_build` reads the `Version :`, `Revision:` and `Precision :` fields of LS-DYNA's start-up banner from the first of `messag`, `lsrun.out.txt`, `d3hsp` that prints it (the first 200 lines only: `d3hsp` runs to MBs) and the record stores them as printed (`smp d R14`, `R14.1.1-8-g2ef819c24f`, `Double precision (I8R8)`).  The solver individual is `dyn:LSDYNA_Solver`, the program only, as `dyn:DynaMat_Platform` is for the code (its commit is the run's); until then every record named `dyn:LSDYNA_R14`, which said R14.0.0, while every kept log printed R14.1.1.  A solve whose logs print no banner states no build and the outcome warns; a deck-only run states none.  The logs themselves are not synced (the data repo ignores them), so the record is the only place the build survives.
- **`solve=False` (or an unconfigured `lsdyna_exe`) writes a `Planned` bundle** with the assembled deck only — useful for inspecting the deck off-workstation.
- **Private RDF reads**: specimen / card / bundle TTLs are user data, deliberately **not** loaded into the central `OntologyManager` index. The shared `_rdf.parse_ttl` / `_rdf.qv_numeric` helpers read them from per-call private graphs. <!-- TODO: confirm phrasing -->
- A platform-wide `qudt:numericValue` graph reader recurs in ~12 modules; converging them onto one canonical helper is a deferred cross-module pass (this subpackage's `_rdf.qv_numeric` is the local copy).

## See Also

- `src/dynamat/mechanical/shpb/io/README.md` — the experimental SHPB I/O counterpart
- `src/dynamat/models/calibration_io/README.md` — the JC parameter card these specs read from
- `src/dynamat/lattice_generation/io/` — `kfile` mesh + boundary set-ID emitter
