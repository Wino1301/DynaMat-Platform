"""Shared constants for the SHPB wizard module."""

DYN_NS = "https://dynamat.utep.edu/ontology#"

# dc:source text for a QuantityValue the wizard computes rather than the
# operator types (pulse characteristics, rise time, measured wave speed), and
# the "User" / "Computed" pair of dyn:hasWindowSource / dyn:hasShiftSource.
# Defined once in dynamat.ontology.types; re-exported here for the pages.
from dynamat.ontology.types import COMPUTED_SOURCE, USER_SOURCE  # noqa: F401
