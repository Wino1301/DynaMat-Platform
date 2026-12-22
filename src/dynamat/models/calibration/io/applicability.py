"""The ranges a parameter card applies over, read off its calibration dataset.

Every producer of a card (the fit writer, the PINN ensemble runner and the
calibration wizard, the in-place rewrites included) builds its
``applicability`` payload here, and
:meth:`~dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter._write_applicability_condition`
writes it.  Each condition names the property that says what the range is of:
strain and T* are both dimensionless, so the corridor node alone does not.

Ontology Terms
--------------
Names, for the writer:

- ``dyn:hasApplicableStrainRange`` / ``dyn:hasApplicableStrainRateRange`` /
  ``dyn:hasApplicableTstarRange`` (sub-properties of
  ``dyn:hasApplicabilityCondition``).
- ``qkdv:DimensionlessRatio`` / ``qkdv:StrainRate`` and ``unit:UNITLESS`` /
  ``unit:PER-SEC``: each property's declared quantity kind and unit.

Public API
----------
- :class:`ApplicabilityCondition`
- :func:`applicability_conditions`
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import CalibrationDataset

#: Dataset attribute -> the property, quantity kind and unit of its range.
_RANGES: tuple[tuple[str, str, str, str], ...] = (
    ("strain_range", "dyn:hasApplicableStrainRange", "qkdv:DimensionlessRatio", "unit:UNITLESS"),
    ("strain_rate_range", "dyn:hasApplicableStrainRateRange", "qkdv:StrainRate", "unit:PER-SEC"),
    ("T_star_range", "dyn:hasApplicableTstarRange", "qkdv:DimensionlessRatio", "unit:UNITLESS"),
)


class ApplicabilityCondition(TypedDict):
    """One range of a card's ``applicability`` payload; URIs are prefixed."""

    property: str
    quantity_kind: str
    lower: float
    upper: float
    unit: str


def applicability_conditions(dataset: "CalibrationDataset | None") -> list[ApplicabilityCondition]:
    """
    The strain, strain-rate and T* ranges of *dataset*, in that order.

    Parameters
    ----------
    dataset : CalibrationDataset or None
        The tests a card is calibrated on.  ``None``, or a dataset without
        one of the three ranges, gives no condition for it.

    Returns
    -------
    list of ApplicabilityCondition
    """
    conditions: list[ApplicabilityCondition] = []
    for attribute, prop, quantity_kind, unit in _RANGES:
        span = getattr(dataset, attribute, None)
        if span is not None:
            conditions.append({"property": prop, "quantity_kind": quantity_kind,
                               "lower": span[0], "upper": span[1], "unit": unit})
    return conditions
