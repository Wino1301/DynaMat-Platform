"""Shared constants for the SHPB wizard module."""

DYN_NS = "https://dynamat.utep.edu/ontology#"

# dc:source text for a QuantityValue the wizard computes rather than the
# operator types (pulse characteristics, rise time, measured wave speed).
# Sits beside the stored vocabulary "Literature" / "User" / "Experimental"
# (ProvenancedQuantityValueWidget.SOURCE_CATEGORIES) and "Consensus"
# (ontology.consensus); not a user choice, so not in that widget's list.
COMPUTED_SOURCE = "Computed"
