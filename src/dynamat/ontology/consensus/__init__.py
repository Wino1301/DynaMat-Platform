"""
Consensus module — aggregate measured values into catalog consensus.

Role
----
Public entry point of the consensus pipeline.  Exposes
:class:`ConsensusRunner`, which queries test TTL files, delegates
inverse-variance weighted aggregation to
:mod:`dynamat.ontology.consensus.aggregation`, and writes the result as
a ``qudt:QuantityValue`` BNode on the target catalog individual.
Literature values (``dc:source "Literature"``) are preserved; only the
consensus BNode (``dc:source "Consensus"``) is replaced on each update.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — BNode pattern written back to catalog individuals
- ``dc:source`` — provenance marker; only ``"Consensus"`` BNodes are replaced
- ``dyn:hasWaveSpeed`` — consensus target on material individuals
- ``dyn:hasRiseTime`` — consensus target on pulse-shaper individuals, one value per bar system (``dyn:forIncidentBar``)

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.consensus_runner` — workflow layer (TTL I/O).
- :mod:`dynamat.ontology.consensus.measured_tests` — reads the test files, each once and again only when it changed.
- :mod:`dynamat.ontology.consensus.aggregation` — pure-math aggregator.
"""

from .consensus_runner import ConsensusRunner

__all__ = ['ConsensusRunner']
