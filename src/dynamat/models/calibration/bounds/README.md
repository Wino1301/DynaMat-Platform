# bounds — versioned parameter-bounds cards from unbounded fits

Derives the `dyn:JCParameterBounds` / `dyn:ZAParameterBounds` corridor cards the calibration methods consume.

## Role in the Platform

Third member of the calibration umbrella, beside `pinn` and `fit` — but inverted: the other two *consume* a bounds card, this one *produces* it. A derivation runs a free (box-less) Levenberg-Marquardt reference fit over a DQV-gated dataset, proposes a corridor per parameter as `center ± k·sigma`, lets the operator edit those corridors, and writes a versioned card plus its `dyn:BoundsDerivationActivity` under `calibration/<material-slug>/bounds/`.

The fit's own parameters are never a calibration deliverable — they are corridor-authoring evidence and are never exported to FEA. Cards written here are discovered by `dynamat.ontology.query.bounds_card_index`, which also resolves which card is currently active for a material.

## Ontology Terms Used

Classes:
- `dyn:JCParameterBounds` / `dyn:ZAParameterBounds` — the versioned corridor cards produced
- `dyn:BoundsDerivationActivity` — the activity recorded per derivation
- `dyn:UnboundedFit` — the method individual stamped on that activity

Properties:
- `dyn:BoundsQuantityValue` — class of every corridor BNode on the card (one per `model.bounds_props` entry, plus the three derivation spans)
- `dyn:SpecifiedValue` / `dyn:DeterminedValue` — value roles: the parameter corridors and the reference strain rate are specified (the box later calibrations search in), the derivation spans determined
- `qudt:lowerBound` / `qudt:upperBound` — corridor endpoints on those BNodes
- `dyn:hasProposalSigmaMultiplier` — the `k` in `center ± k·sigma`
- `dyn:hasSurfaceTstarRef` — informational reference `T*` on the card (not read by the fit; a consuming run's default surface slice, via `dynamat.ontology.query.resolve_surface_tstar_ref`)
- `dyn:hasCorridorProvenanceFlag` — marks corridors carried over from another card
- `dyn:hasTargetMaterial` — card → material
- `dyn:supersededBy` — predecessor chaining
- `prov:wasGeneratedBy` — card → activity
- `prov:wasInformedBy` / `prov:used` — activity → each included test and its analysis / each file read and the card it started from
- `prov:qualifiedUsage` (`dyn:UsageShape`) — the same link with its checksum as read: a file's bytes (`dyn:SHA256_Checksum`), the starting card's values (`dyn:SHA256_ValueDigest`, `payload_checksum.write_used_values`)
- `dyn:hasSoftware` (`dyn:DynaMat_Platform`) / `dyn:hasAppCommit` / `dyn:hasUncommittedChanges` — the code the derivation ran with, on the activity only (`dynamat.ontology.provenance.add_code_stamps`, from `Config.CODE`)

Patterns:
- `qudt:QuantityValue` — the point-valued reference strain rate (see `rdf_core`)

## Public API

Classes:
- `UnboundedFitResult` — `params`, `sigma`, `rms_residual`, `n_tests`, `n_effective`, `fixed_params`, `model_key` for one free fit

Functions:
- `run_unbounded_fit(dataset, model=JOHNSON_COOK, fixed_params=None, x0=None) -> UnboundedFitResult` — free Levenberg-Marquardt reference fit
- `propose_corridors(result, k=2.0, carry_over=None, sigma_override=None) -> dict` — turn fitted theta ± `k`·sigma into `(lower, upper)` per parameter
- `cluster_bootstrap_sigma(dataset, ...) -> dict` — whole-test bootstrap sigma; supersedes the Jacobian estimate, which treats ~250k correlated points as independent and proposes corridors a fraction of an MPa wide

`writer` is imported directly rather than re-exported through `__init__`:
- `allocate_bounds_slot(bounds_root, family, material_slug) -> tuple[str, int]` — next free `<PREFIX>BOUNDS_<MAT>_<NNN>` slot
- `write_bounds_derivation(..., created_by_uri=...) -> Path` — write one derivation folder (card TTL + activity TTL + JSON record); `created_by_uri` is required (`ValueError` without it) and lands as `dyn:hasCreatedBy` on the card and the activity and as the activity's `dyn:hasUser`, next to `dyn:hasCreatedDate` / `dyn:hasAppVersion`.  Once written, the version of each included test is kept (`dynamat.ontology.kept_analyses`); one analysed again since the fit stays listed, without its file, and the export page says so.  `predecessor_uri=` / `predecessor_digest=`: the card the derivation started from and the checksum of its values as read (`prov:used` + `prov:qualifiedUsage` on the activity)
- `mark_superseded(card_folder, successor_uri) -> None` — amend a folder card in place with `dyn:supersededBy`

## Usage

```python
from pathlib import Path

from dynamat.models.calibration.bounds import run_unbounded_fit, propose_corridors
from dynamat.models.calibration.bounds.writer import write_bounds_derivation
from dynamat.models.constitutive import JOHNSON_COOK

# 1. Free reference fit over a gated dataset
result = run_unbounded_fit(dataset, model=JOHNSON_COOK)

# 2. Propose corridors as center +/- k*sigma (the operator may edit these)
corridors = propose_corridors(result, k=2.0)

# 3. Write the versioned dyn:JCParameterBounds card + its activity
folder = write_bounds_derivation(
    calibration_root=Path("calibration"),
    material_slug="SS316",
    material_uri="https://dynamat.utep.edu/ontology#SS316",
    model=JOHNSON_COOK,
    result=result,
    corridors=corridors,
    sigma_multiplier=2.0,
    created_by_uri="https://dynamat.utep.edu/ontology#User_ErwinCazares",
)
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.models.constitutive` — `ConstitutiveModel` descriptors supplying `param_names` / `bounds_props`
  - `scipy.optimize.least_squares` — the Levenberg-Marquardt driver
  - `rdflib` — card + activity serialisation
- **Downstream** (what imports this module):
  - `dynamat.gui.widgets.analysis.bounds_derivation` — the derivation wizard (`state`, `workers`, `pages.unbounded_fit_page`, `pages.export_page`)
  - `dynamat.ontology.query.bounds_card_index` — reads the folders written here

## Notes / Gotchas

- **Slots are never reused.** `allocate_bounds_slot` takes `max(NNN) + 1`, matching the run-finalize allocator — an occupied slot stays occupied even if its folder is later removed.
- **`write_bounds_derivation` fails loudly on a partial or inverted corridor set.** A card missing a parameter, or with `lower > upper`, would be rejected by the discovery layer's consumers anyway; failing at write time keeps the folder tree free of dead cards.
- **Predecessor chaining is half the caller's job.** Passing `predecessor_uri` records the link on the *new* derivation's activity (`prov:used`); amending the *old* card is separate — `mark_superseded` for a folder card, manual for a legacy graph card in `user_data/individuals/`.
- **`window_settings` round-trips through four places**: the export page builds it, the activity TTL and the JSON record store it, and the wizard's Revise seed (`BoundsDerivationWizard._seed_from_card`) restores it. A new window knob goes in all of them; `equilibrium_gated_start` was missing until 2026-12-15, so a revised card lost it.
- **Every corridor is typed `dyn:BoundsQuantityValue`** (`_corridor_bnode`), parameter corridors and derivation spans alike; the reference strain rate is the one point value (`qudt:QuantityValue`).  Pinned by `TestRoundTrip::test_corridors_are_typed` in `tests/models/calibration/bounds/test_engine_writer.py`.  Each node also carries its value role (2026-12-10): `dyn:SpecifiedValue` on the parameter corridors and the reference strain rate, `dyn:DeterminedValue` on the derivation spans (`TestRoundTrip::test_value_roles`).
- **The card carries the checksum of its values** (`stamp_card_digest`, `dyn:SHA256_ValueDigest`; 2026-12-22): its corridors and reference strain rate.  Discovery computes the same checksum on reading a card (`BoundsCardSummary.value_digest`), whether or not it was stamped, and a calibration run records it with its link to the card, so editing a corridor afterwards shows on the runs that searched in the old one.
- **A derivation records the values of the card it started from** (2026-12-28).  The corridors carried over (`dyn:hasCorridorProvenanceFlag "m=carried_over"`) come from the predecessor's values, so `predecessor_digest` (the predecessor's `card_value_digest` as the wizard read it: `BoundsCardSummary.value_digest` of the card file, or `ParameterBounds.value_digest` of the graph the loader read a catalog card's corridors from) goes on the activity as a `prov:qualifiedUsage` of the predecessor, as a calibration run records its bounds card.  A derivation without a predecessor, or with one read without a checksum, writes no usage.  Nothing reads it back yet: the landing page's details come from the JSON record, and there is no reopen check for derivations; a later one compares it with `card_value_digest` of the card as it is then (`payload_checksum.read_used_values`).
- The card TTL shape is pinned by `tests/ontology/query/test_bounds_card_index.py` — that test is the discovery contract, so changing the emitted shape means changing it there first.

## See Also

- `src/dynamat/models/calibration/README.md`
- `src/dynamat/models/constitutive/README.md`
- `src/dynamat/ontology/query/bounds_card_index.py`
