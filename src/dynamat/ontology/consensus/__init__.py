"""Consensus module — aggregate measured values into catalog consensus.

Provides :class:`ConsensusRunner` which queries test TTL files, computes
inverse-variance weighted means, and writes consensus QuantityValue BNodes
back to catalog individual files (materials, pulse shapers).  Literature
values (``dc:source "Literature"``) are preserved; only the consensus
BNode (``dc:source "Consensus"``) is replaced on each update.
"""

from .consensus_runner import ConsensusRunner

__all__ = ['ConsensusRunner']
