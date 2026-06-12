"""Tests for the SHPB simulation post-processor (pure stress-strain core).

``compute_stress_strain`` is pure NumPy and fully tested; the
binout-reading seam (``read_binout_series``) needs ansys.dpf + a real
solver output and is not exercised here.
"""
from __future__ import annotations

import numpy as np
import pytest

from dynamat.mechanical.shpb.sim.postprocess import compute_stress_strain


class TestComputeStressStrain:

    def test_compressive_displacement_gives_positive_strain(self):
        # Loading face moves -0.636 mm into a 6.36 mm specimen -> 0.10 strain.
        res = compute_stress_strain(
            time=np.array([0.0, 1.0]),
            displacement_z=np.array([0.0, -0.636]),
            force_z=np.array([0.0, 1.0]),
            specimen_height_mm=6.36,
            specimen_area_mm2=31.8,
        )
        assert res.strain[1] == pytest.approx(0.10)

    def test_stress_scaled_to_mpa(self):
        # force 1 kN over 1 mm^2 = 1 GPa -> 1000 MPa with the default scale.
        res = compute_stress_strain(
            time=np.array([0.0]),
            displacement_z=np.array([0.0]),
            force_z=np.array([1.0]),
            specimen_height_mm=6.0,
            specimen_area_mm2=1.0,
        )
        assert res.stress[0] == pytest.approx(1000.0)

    def test_true_strain_and_stress_formulas(self):
        res = compute_stress_strain(
            time=np.array([0.0, 1.0]),
            displacement_z=np.array([0.0, -0.6]),
            force_z=np.array([0.0, 2.0]),
            specimen_height_mm=6.0,
            specimen_area_mm2=1.0,
        )
        eng_strain = 0.6 / 6.0  # 0.10
        eng_stress = 2.0 * 1000.0  # 2000 MPa
        assert res.true_strain[1] == pytest.approx(-np.log(1 - eng_strain))
        assert res.true_stress[1] == pytest.approx(eng_stress * (1 - eng_strain))

    def test_custom_unit_scale(self):
        res = compute_stress_strain(
            time=np.array([0.0]),
            displacement_z=np.array([0.0]),
            force_z=np.array([1.0]),
            specimen_height_mm=6.0,
            specimen_area_mm2=1.0,
            stress_unit_scale=1.0,
        )
        assert res.stress[0] == pytest.approx(1.0)

    def test_strain_past_unity_clipped(self):
        # An unphysical diverged state (strain > 1) must not log a
        # non-positive argument — true_strain stays finite.
        res = compute_stress_strain(
            time=np.array([0.0]),
            displacement_z=np.array([-12.0]),  # > height -> strain 2.0
            force_z=np.array([1.0]),
            specimen_height_mm=6.0,
            specimen_area_mm2=1.0,
        )
        assert np.isfinite(res.true_strain[0])

    def test_non_positive_height_rejected(self):
        with pytest.raises(ValueError, match="specimen_height_mm"):
            compute_stress_strain(
                time=np.array([0.0]), displacement_z=np.array([0.0]),
                force_z=np.array([0.0]),
                specimen_height_mm=0.0, specimen_area_mm2=1.0,
            )

    def test_non_positive_area_rejected(self):
        with pytest.raises(ValueError, match="specimen_area_mm2"):
            compute_stress_strain(
                time=np.array([0.0]), displacement_z=np.array([0.0]),
                force_z=np.array([0.0]),
                specimen_height_mm=6.0, specimen_area_mm2=-1.0,
            )

    def test_length_mismatch_rejected(self):
        with pytest.raises(ValueError, match="same length"):
            compute_stress_strain(
                time=np.array([0.0, 1.0]), displacement_z=np.array([0.0]),
                force_z=np.array([0.0]),
                specimen_height_mm=6.0, specimen_area_mm2=1.0,
            )

    def test_to_dataframe_columns(self):
        res = compute_stress_strain(
            time=np.array([0.0, 1.0]),
            displacement_z=np.array([0.0, -0.6]),
            force_z=np.array([0.0, 2.0]),
            specimen_height_mm=6.0, specimen_area_mm2=1.0,
        )
        df = res.to_dataframe()
        assert list(df.columns) == [
            "time", "displacement", "force",
            "strain", "stress", "true_strain", "true_stress",
        ]
        assert len(df) == 2
