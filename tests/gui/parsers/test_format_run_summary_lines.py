"""Unit tests for the Run-summary line formatter.

``format_run_summary_lines`` builds the extra-summary text the preview
Summary tab appends below the standard VoxelResult stats.  Sources:
porosity targets (FEA runs), realised MeshStats (k-file runs), and the
per-specimen lattice transform.

Pinned behaviours:
- All-empty inputs → empty list (clean Summary tab, no clutter).
- MeshStats with all fields → one section listing element / node count,
  mean element size, element type (URI suffix only).
- Porosity targets only the non-zero fields surface (interface, bulk
  per phase for lattice; ``bulk_fraction`` for monolithic).
- Specimen transform — identity (all zeros) is skipped; only the
  non-zero translation / rotation lines emit.
- Section separation: a blank line between sections, none before the
  first.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from dynamat.gui.parsers.lattice_writer_helpers import format_run_summary_lines
from dynamat.lattice_generation.io.mesh_stats import MeshStats


class TestEmptyInputs:
    def test_all_none_returns_empty(self):
        assert format_run_summary_lines() == []

    def test_identity_transform_skipped(self):
        out = format_run_summary_lines(
            specimen_transform={
                "translation_mm": (0.0, 0.0, 0.0),
                "rotation_deg": (0.0, 0.0, 0.0),
            },
        )
        assert out == []


class TestMeshStats:
    def test_full_meshstats_block(self):
        stats = MeshStats(
            element_count=1617536,
            node_count=1663068,
            mean_element_size_mm=0.05,
            element_type_uri="dyn:HexElement",
        )
        out = format_run_summary_lines(mesh_stats=stats)
        joined = "\n".join(out)
        assert "K-file mesh (realised)" in joined
        assert "1,617,536" in joined  # thousands sep
        assert "1,663,068" in joined
        assert "0.0500 mm" in joined
        assert "HexElement" in joined

    def test_partial_meshstats_only_emits_set_fields(self):
        stats = MeshStats(element_count=42)
        out = format_run_summary_lines(mesh_stats=stats)
        joined = "\n".join(out)
        assert "Elements: 42" in joined
        assert "Nodes" not in joined
        assert "Mean element size" not in joined


class TestPorosityTargets:
    def test_lattice_porosity_fields(self):
        cfg = SimpleNamespace(
            interface_fraction=0.10,
            bulk_fraction_phase1=0.05,
            bulk_fraction_phase2=0.03,
        )
        out = format_run_summary_lines(porosity_config=cfg)
        joined = "\n".join(out)
        assert "Porosity targets" in joined
        assert "Interface void target: 10.00%" in joined
        assert "Phase 1 bulk void target: 5.00%" in joined
        assert "Phase 2 bulk void target: 3.00%" in joined

    def test_zero_fractions_skipped(self):
        cfg = SimpleNamespace(
            interface_fraction=0.0,
            bulk_fraction_phase1=0.05,
            bulk_fraction_phase2=0.0,
        )
        out = format_run_summary_lines(porosity_config=cfg)
        joined = "\n".join(out)
        # Only the non-zero entry surfaces.
        assert "Interface" not in joined
        assert "Phase 1 bulk void target: 5.00%" in joined
        assert "Phase 2" not in joined

    def test_monolithic_bulk_fraction(self):
        cfg = SimpleNamespace(bulk_fraction=0.08)
        out = format_run_summary_lines(porosity_config=cfg)
        joined = "\n".join(out)
        assert "Bulk void target: 8.00%" in joined


class TestSpecimenTransform:
    def test_non_zero_translation_emitted(self):
        out = format_run_summary_lines(specimen_transform={
            "translation_mm": (0.3, 0.0, -0.15),
            "rotation_deg": (0.0, 0.0, 0.0),
        })
        joined = "\n".join(out)
        assert "Specimen transform" in joined
        assert "X=0.300" in joined
        assert "Z=-0.150" in joined
        assert "Rotation" not in joined  # rotation all zero → skipped

    def test_non_zero_rotation_emitted(self):
        out = format_run_summary_lines(specimen_transform={
            "translation_mm": (0.0, 0.0, 0.0),
            "rotation_deg": (15.0, 0.0, 45.0),
        })
        joined = "\n".join(out)
        assert "Rotation" in joined
        assert "X=15.00" in joined
        assert "Z=45.00" in joined
        assert "Translation (mm)" not in joined


class TestSectionLayout:
    def test_blank_line_between_sections(self):
        cfg = SimpleNamespace(interface_fraction=0.1)
        stats = MeshStats(element_count=100)
        out = format_run_summary_lines(porosity_config=cfg, mesh_stats=stats)
        # Mesh first, then a blank line, then porosity.
        assert out[0].startswith("K-file mesh")
        # Find the blank separator before the porosity heading.
        porosity_idx = next(i for i, ln in enumerate(out)
                            if ln.startswith("Porosity"))
        assert out[porosity_idx - 1] == ""

    def test_no_leading_blank(self):
        stats = MeshStats(element_count=10)
        out = format_run_summary_lines(mesh_stats=stats)
        assert out[0] != ""
