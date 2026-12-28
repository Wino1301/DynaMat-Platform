"""Shared state for the bounds-derivation wizard.

Role
----
Extends :class:`~..strength_model_calibration.state.calibration_state.CalibrationState`
with the bounds-derivation outputs so the reused setup / exploration
pages (which read the calibration fields) and the new fit / export pages
(which read the fields below) share one object.  The inherited
calibration-run fields (``method_uri``, ``training_result``, …) stay at
their defaults — a derivation is not a calibration run.

Ontology Terms
--------------
- ``dyn:hasReferenceStrainRate`` — the rate the authored card anchors at
- ``dyn:hasProposalSigmaMultiplier`` — the ``k`` in ``center +/- k*sigma``
- ``dyn:hasSurfaceTstarRef`` — informational reference ``T*`` carried
  onto the card

Related Modules
---------------
- :mod:`dynamat.models.calibration.bounds.engine` — produces
  :attr:`fit_result` / :attr:`bootstrap_sigma`.
- :mod:`dynamat.models.calibration.bounds.writer` — consumes the
  corridor + provenance fields at export.
- :mod:`.derivation_wizard` — owns the instance.

Public API
----------
- :class:`BoundsState`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..strength_model_calibration.state.calibration_state import CalibrationState


@dataclass
class BoundsState(CalibrationState):
    """Wizard-wide state for the 4-page bounds-derivation workflow.

    Attributes
    ----------
    fit_result : UnboundedFitResult or None
        Output of :func:`~dynamat.models.calibration.bounds.engine.run_unbounded_fit`.
    fit_model : ConstitutiveModel or None
        The resolved model the fit ran with (JC, or the crystal-resolved
        ZA variant).  Kept separate from ``model_family`` so the export
        page writes with exactly the model the numbers came from.
    bootstrap_sigma : dict or None
        ``{param: sigma}`` from the cluster bootstrap — the sigma the
        corridor proposal is authored from (the Jacobian sigma on
        ``fit_result`` is degenerate on SHPB data).
    fit_dataset : CalibrationDataset or None
        The dataset the fit ran on.  A new load or an Include toggle
        replaces :attr:`dataset`, and the fit is then stale
        (:meth:`fit_is_stale`).
    n_bootstrap, bootstrap_seed : int
        Replicate settings actually used, recorded on the JSON record.
    sigma_multiplier : float
        The ``k`` in center ± k·sigma, recorded via
        ``dyn:hasProposalSigmaMultiplier``.
    corridors : dict or None
        ``{param: (lo, hi)}`` — the authored corridors (post operator
        editing), the card's payload.
    carried_over : dict or None
        ``param -> source`` for corridors NOT derived from this dataset
        (the fixed-parameter case, e.g. ``m``).  Source is the
        predecessor card URI, or ``"manual"`` when the operator typed
        the corridor with no predecessor to carry from.
    bounds_edot_ref : float or None
        Reference strain rate (/s) the fit ran at and the card declares
        via ``dyn:hasReferenceStrainRate`` — load-bearing (anchors the
        rate term / f_rate branch).
    bounds_tstar_ref : float or None
        Informational ``dyn:hasSurfaceTstarRef`` for the card.
    predecessor_uri : str or None
        URI of the card this derivation supersedes / carries from
        (folder card or legacy material-specific graph card); ``None``
        when only a class-level fallback existed.
    predecessor_folder : Path or None
        Derivation folder of a folder-card predecessor — the only kind
        :func:`~dynamat.models.calibration.bounds.writer.mark_superseded`
        can amend.  ``None`` for legacy graph cards.
    predecessor_digest : str or None
        The checksum of the predecessor's values as read here
        (``value_digest`` of the card summary or the resolved
        ``ParameterBounds``, computed from the graph its corridors were
        read from), recorded on the derivation's ``prov:qualifiedUsage``
        of the predecessor.  Set and cleared with :attr:`predecessor_uri`.
    written_folder : Path or None
        Set by the export page after a successful write; gates Finish.
    """

    fit_result: Any = None
    fit_model: Any = None
    bootstrap_sigma: dict | None = None
    fit_dataset: Any = None
    n_bootstrap: int = 50
    bootstrap_seed: int = 0
    sigma_multiplier: float = 2.0
    corridors: dict | None = None
    carried_over: dict | None = None
    bounds_edot_ref: float | None = None
    bounds_tstar_ref: float | None = None
    predecessor_uri: str | None = None
    predecessor_folder: Path | None = None
    predecessor_digest: str | None = None
    written_folder: Path | None = None
    #: The BoundsCardSummary being revised, when the wizard was opened
    #: through the landing table's Revise action.  Cards are immutable —
    #: revising seeds this wizard from the card's derivation record and
    #: exports a superseding successor.  ``None`` for fresh derivations.
    revise_source: Any = None

    def has_fit(self) -> bool:
        """Whether the unbounded fit has produced a result."""
        return self.fit_result is not None

    def fit_is_stale(self) -> bool:
        """Whether the fit ran on a dataset that has since been replaced."""
        return self.has_fit() and self.fit_dataset is not self.dataset
