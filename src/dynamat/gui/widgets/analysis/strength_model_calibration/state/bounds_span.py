"""
Whether the tests a calibration trains on reach past its bounds card's span.

Role
----
A bounds card's corridors were fitted to the tests the Bounds Derivation
Tool loaded, and the card records the span they covered
(``dyn:hasDerivation*Range``).  Before training, the wizard compares the
span of the tests now selected, measured the same way
(:meth:`~dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset.suggested_input_domain`),
with the card's, by the rule every consumer of a card's ranges uses
(:func:`~dynamat.models.calibration.io.applicability.check_span`: 10 % of
the span's width past it, the strain rate in log10).  Leaving tests out
only narrows the span, so it never warns.  A card found only in the
ontology graph (the legacy hand-authored cards) states no span and is not
checked.

:class:`TestSelection` carries the wizard's selection of tests to the
Bounds Derivation Tool when the user chooses to re-derive.  The module
imports no Qt itself (its parent packages do).

Ontology Terms
--------------
- ``dyn:hasDerivationStrainRange`` / ``dyn:hasDerivationStrainRateRange``
  / ``dyn:hasDerivationTstarRange`` — read by
  :mod:`dynamat.ontology.query.bounds_card_index`
  (``BoundsCardSummary.derivation_ranges``).

Related Modules
---------------
- :mod:`..pages.training_config_page` — asks before training.
- :mod:`dynamat.gui.widgets.analysis.bounds_derivation` — re-derives from
  a :class:`TestSelection`.

Public API
----------
- :func:`bounds_card_of`
- :func:`bounds_span_warnings`
- :class:`TestSelection`
"""
from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dynamat.models.calibration.io.applicability import (
    ApplicabilityRanges,
    RangeWarning,
    check_span,
)

if TYPE_CHECKING:
    from dynamat.ontology.query.bounds_card_index import BoundsCardSummary
    from dynamat.ontology.query.calibration_experiment_loader import CalibrationDataset

    from .calibration_state import CalibrationState

#: The quantities a derivation span can state (``BoundsCardSummary`` keys).
_QUANTITIES = ("strain", "strain_rate", "tstar")
#: The state fields a selection carries.
_FIELDS = (
    "material_uri", "material_name", "model_family", "batch_uris", "excluded_test_uris",
    "quality_measurement_criteria", "calibration_config_form_data",
)

def bounds_card_of(
    dataset: "CalibrationDataset", roots: Iterable[Path] | None = None,
) -> "BoundsCardSummary | None":
    """
    The folder card a dataset's bounds came from.

    Parameters
    ----------
    dataset : CalibrationDataset
        Its ``jc_bounds.source_uri`` names the card.
    roots : iterable of Path, optional
        Calibration roots; default ``config.calibration_roots()``.

    Returns
    -------
    BoundsCardSummary or None
        ``None`` for a card not found in a derivation folder of the
        material (a graph card, or none).
    """
    from dynamat.config import config
    from dynamat.ontology.query.bounds_card_index import list_bounds_cards
    from dynamat.ontology.query.calibration_browse_queries import _material_slug

    card_uri = getattr(dataset.jc_bounds, "source_uri", "")
    if not card_uri:
        return None
    roots = list(config.calibration_roots() if roots is None else roots)
    slugs = dict.fromkeys(  # the display name first, as the loader probes
        _material_slug(name)
        for name in (dataset.material_name, dataset.material_uri.rsplit("#", 1)[-1]))
    for slug in slugs:
        if slug == "unknown":
            continue
        for card in list_bounds_cards(roots, slug, dataset.material_uri):
            if card.card_uri == card_uri:
                return card
    return None


def bounds_span_warnings(
    dataset: "CalibrationDataset", card: "BoundsCardSummary | None" = None,
) -> list[RangeWarning]:
    """
    Where the dataset's span passes the span its bounds card was derived over.

    Parameters
    ----------
    dataset : CalibrationDataset
        The tests now selected.
    card : BoundsCardSummary, optional
        Its bounds card; default :func:`bounds_card_of`.

    Returns
    -------
    list of RangeWarning
        One per edge beyond the card's span by the margin; empty when
        within it or when the card states no span.
    """
    if card is None:
        card = bounds_card_of(dataset)
    if card is None or not card.derivation_ranges:
        return []
    known = {k: v for k, v in card.derivation_ranges.items() if k in _QUANTITIES}
    domain = dataset.suggested_input_domain()
    return check_span(
        ApplicabilityRanges(**known),
        ApplicabilityRanges(strain=domain["eps"], strain_rate=domain["rate"],
                            tstar=domain["tstar"]))


@dataclass(frozen=True)
class TestSelection:
    """
    The tests a calibration wizard selected, for a bounds derivation over them.

    The fields are :class:`CalibrationState`'s, which the Bounds Derivation
    Tool's state extends: its setup and exploration pages restore them.

    Attributes
    ----------
    material_uri, material_name : str
        The material.
    model_family : str
        ``"johnson_cook"`` or ``"zerilli_armstrong"``.
    batch_uris, excluded_test_uris : list of str or None
        The batches loaded and the tests left out: by hand, or held out
        as the calibration's validation set.
    quality_measurement_criteria : dict or None
        The trust-card filters.
    calibration_config_form_data : dict or None
        The loading-window settings.
    """

    __test__ = False  # not a pytest class

    material_uri: str
    material_name: str
    model_family: str
    batch_uris: list[str] | None = None
    excluded_test_uris: list[str] | None = None
    quality_measurement_criteria: dict[str, Any] | None = None
    calibration_config_form_data: dict[str, Any] | None = None

    @classmethod
    def of(cls, state: "CalibrationState") -> "TestSelection":
        """The selection *state* holds (copied: the two wizards do not share it).

        The tests *state* holds out as its validation set are left out with
        its exclusions: a bounds card fitted to them would carry them into
        the training through its corridors.
        """
        fields = {name: copy.deepcopy(getattr(state, name)) for name in _FIELDS}
        held_out = getattr(state, "validation_test_uris", None) or ()
        if held_out:
            fields["excluded_test_uris"] = sorted(
                {*(fields["excluded_test_uris"] or ()), *held_out}
            )
        return cls(**fields)

    def apply_to(self, state: "CalibrationState") -> None:
        """Set *state*'s selection fields to this selection's."""
        for name in _FIELDS:
            setattr(state, name, copy.deepcopy(getattr(self, name)))
