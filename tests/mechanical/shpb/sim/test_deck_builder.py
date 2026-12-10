"""Tests for the SHPB LS-DYNA deck assembler.

Deck assembly needs ``ansys.dyna.core`` — gated behind ``importorskip``.
Builds a deck for a material-free mesh + one JC material + a synthetic
incident-velocity curve and asserts the produced keywords reference the
locked set-ID contract and carry the deck-unit material values.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dynamat.mechanical.shpb.sim.deck_config import SimDeckConfig
from dynamat.mechanical.shpb.sim.ic import IncidentVelocity
from dynamat.mechanical.shpb.sim.material_cards import MaterialCardSpec


class TestSimDeckConfig:

    def test_defaults_are_mm_ms_kg(self):
        cfg = SimDeckConfig()
        assert cfg.end_time_ms == 0.2
        assert cfg.velocity_lcid == 1
        assert cfg.velocity_sf == -1.0
        assert cfg.dt2msf == 0.95

    def test_frozen(self):
        cfg = SimDeckConfig()
        with pytest.raises(Exception):
            cfg.end_time_ms = 1.0  # type: ignore[misc]


@pytest.fixture
def material_free_mesh(tmp_path):
    """A tiny material-free mesh k-file (block, Z = loading axis)."""
    from dynamat.lattice_generation.io.kfile import KFileExporter
    vr = SimpleNamespace(phases=np.ones((2, 2, 3), dtype=int), voxel_to_mm=(0.5, 0.5, 0.5))
    path, _ = KFileExporter().export(
        vr, tmp_path / "mesh.k", emit_materials=False,
    )
    return path


@pytest.fixture
def ss316_spec():
    return MaterialCardSpec(
        mid=1, name="SS316",
        density_kg_m3=7944.0, youngs_modulus_mpa=193974.0, poisson_ratio=0.29,
        params={"A": 324.0, "B": 1195.0, "n": 0.3129, "C": 0.015},
    )


@pytest.fixture
def incident_velocity():
    return IncidentVelocity(
        time=np.linspace(0.0, 0.2, 50),
        velocity=np.linspace(0.0, 20.0, 50),
        source="(synthetic)",
    )


class TestBuildDeck:

    def test_export_contains_all_cards(
        self, tmp_path, material_free_mesh, ss316_spec, incident_velocity,
    ):
        pytest.importorskip("ansys.dyna.core")
        from dynamat.mechanical.shpb.sim import build_deck, export_deck

        deck = build_deck(
            mesh_filename="mesh.k",
            material_specs=[ss316_spec],
            incident_velocity=incident_velocity,
        )
        out = export_deck(deck, tmp_path / "sim.k")
        txt = out.read_text()
        for card in (
            "*INCLUDE",
            "*CONTROL_TERMINATION",
            "*CONTROL_TIMESTEP",
            "*DATABASE_NODFOR",
            "*DATABASE_NODOUT",
            "*DATABASE_NODAL_FORCE_GROUP",
            "*DATABASE_HISTORY_NODE_SET",
            "*BOUNDARY_SPC_SET",
            "*BOUNDARY_PRESCRIBED_MOTION_SET_SEGMENT",
            "*MAT_SIMPLIFIED_JOHNSON_COOK",
            "*DEFINE_CURVE",
        ):
            assert card in txt, f"missing {card}"

    def test_boundary_cards_reference_locked_set_ids(
        self, material_free_mesh, ss316_spec, incident_velocity,
    ):
        pytest.importorskip("ansys.dyna.core")
        from dynamat.lattice_generation.io.kfile import (
            SET_NODE_BACK_FACE,
            SET_NODE_LOADING_FACE,
            SET_SEGMENT_LOADING_FACE,
        )
        from dynamat.mechanical.shpb.sim import build_deck

        deck = build_deck(
            mesh_filename="mesh.k",
            material_specs=[ss316_spec],
            incident_velocity=incident_velocity,
        )
        by_type: dict[str, object] = {}
        for kw in deck.keywords:
            by_type.setdefault(type(kw).__name__, kw)

        # SPC on the back face, fixed in Z.
        spc = by_type["BoundarySpcSet"]
        assert spc.nsid == SET_NODE_BACK_FACE
        assert spc.dofz == 1
        # Transmitted-force group on the back face.
        assert by_type["DatabaseNodalForceGroup"].nsid == SET_NODE_BACK_FACE
        # Displacement history on the loading face.
        assert by_type["DatabaseHistoryNodeSet"].id1 == SET_NODE_LOADING_FACE
        # Prescribed motion on the loading-face segment set, Z dof, flipped.
        motion = by_type["BoundaryPrescribedMotionSetSegment"]
        assert motion.sid == SET_SEGMENT_LOADING_FACE
        assert motion.dof == 3
        assert motion.sf == -1.0
        assert motion.lcid == 1

    def test_the_run_ends_at_a_cut_curve(self, material_free_mesh, ss316_spec, incident_velocity):
        """A curve cut at the response end ends the run there (2026-12-10); else the config's end."""
        pytest.importorskip("ansys.dyna.core")
        from dynamat.mechanical.shpb.sim import SimDeckConfig, build_deck

        def endtim(ic):
            deck = build_deck(mesh_filename="mesh.k", material_specs=[ss316_spec], incident_velocity=ic)
            return next(kw for kw in deck.keywords if type(kw).__name__ == "ControlTermination").endtim

        assert endtim(incident_velocity) == pytest.approx(SimDeckConfig().end_time_ms)
        cut = IncidentVelocity(time=incident_velocity.time[:20], velocity=incident_velocity.velocity[:20],
                               source="(synthetic)", response_end=20)
        assert endtim(cut) == pytest.approx(float(incident_velocity.time[19]))

    def test_material_card_in_deck_units(
        self, material_free_mesh, ss316_spec, incident_velocity,
    ):
        pytest.importorskip("ansys.dyna.core")
        from dynamat.mechanical.shpb.sim import build_deck

        deck = build_deck(
            mesh_filename="mesh.k",
            material_specs=[ss316_spec],
            incident_velocity=incident_velocity,
        )
        mat = next(
            kw for kw in deck.keywords
            if type(kw).__name__ == "MatSimplifiedJohnsonCook"
        )
        assert mat.a == pytest.approx(0.324)
        assert mat.ro == pytest.approx(7.944e-6)

    def test_two_materials_for_two_phase_mesh(
        self, material_free_mesh, ss316_spec, incident_velocity,
    ):
        pytest.importorskip("ansys.dyna.core")
        from dynamat.mechanical.shpb.sim import build_deck

        spec2 = MaterialCardSpec(
            mid=2, name="A356",
            density_kg_m3=2713.0, youngs_modulus_mpa=68948.0, poisson_ratio=0.33,
            params={"A": 140.0, "B": 180.0, "n": 0.23, "C": 0.031},
        )
        deck = build_deck(
            mesh_filename="mesh.k",
            material_specs=[ss316_spec, spec2],
            incident_velocity=incident_velocity,
        )
        mids = sorted(
            kw.mid for kw in deck.keywords
            if type(kw).__name__ == "MatSimplifiedJohnsonCook"
        )
        assert mids == [1, 2]
