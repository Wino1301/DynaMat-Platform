"""Shared constants for the SHPB wizard module."""

DYN_NS = "https://dynamat.utep.edu/ontology#"

# dc:source text for a QuantityValue the wizard computes rather than the
# operator types (pulse characteristics, rise time, measured wave speed), and
# the "User" / "Computed" pair of dyn:hasWindowSource and of dc:source on a
# result shift (dyn:hasShiftSource on records written before 2026-10-16).
# Defined once in dynamat.ontology.types; re-exported here for the pages.
from dynamat.ontology.types import COMPUTED_SOURCE, USER_SOURCE  # noqa: F401
