"""Pipeline stage: specimen shaping (cylindrical clip, outer ring, symmetry crop)."""

from dynamat.lattice_generation.shaping.clipper import SpecimenClipper
from dynamat.lattice_generation.shaping.symmetry import SymmetryCropper

__all__ = ["SpecimenClipper", "SymmetryCropper"]
