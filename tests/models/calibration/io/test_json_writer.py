"""Tests for dynamat.models.calibration.io.json_writer.

``TrainingCardWriter`` serialises a calibration reproducibility
record as JSON.  Pure-JSON sibling of the TTL writers — no ontology
coupling.  Tests focus on:

- The recursive ``_sanitize`` walk that converts numpy types to
  Python natives.
- The ``_json_default`` fallback that catches the residue
  ``_sanitize`` doesn't reach.
- The two auto-added metadata fields (``timestamp`` + ``generator``)
  with the documented "set only if absent" semantics.

Validates that:
- ``write`` round-trips a dict of plain values to disk and the
  loaded JSON matches the input.
- numpy scalars (``np.float64``, ``np.int64``) round-trip as
  Python ``float`` / ``int``.
- ``np.ndarray`` round-trips as a Python list.
- ``Path`` values round-trip as strings.
- Nested dicts recurse correctly.
- Lists of mixed numpy / dict / scalar elements are sanitised
  element-wise.
- Missing ``timestamp`` / ``generator`` keys are auto-populated;
  caller-supplied values are preserved.
- ``_json_default`` raises ``TypeError`` for opaque types with no
  ``__dict__`` (fail-loudly contract documented in the source).
- ``_json_default`` handles ``np.ndarray`` / ``np.integer`` /
  ``np.floating`` / ``Path`` as documented.
- ``write`` returns the same ``path`` argument it was given (for
  caller chaining).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dynamat.models.calibration.io.json_writer import TrainingCardWriter


@pytest.fixture
def writer():
    return TrainingCardWriter()


# ============================================================================
# Round-trip + path return
# ============================================================================

class TestRoundTrip:

    def test_returns_same_path(self, writer, tmp_path):
        out = tmp_path / "training_card.json"
        result = writer.write({"seed": 0}, out)
        assert result is out

    def test_writes_file(self, writer, tmp_path):
        out = tmp_path / "training_card.json"
        writer.write({"seed": 0}, out)
        assert out.exists()

    def test_plain_dict_round_trips(self, writer, tmp_path):
        data = {"seed": 42, "material_uri": "dyn:A356"}
        out = tmp_path / "card.json"
        writer.write(data, out)
        loaded = json.loads(out.read_text())
        assert loaded["seed"] == 42
        assert loaded["material_uri"] == "dyn:A356"


# ============================================================================
# numpy type sanitisation
# ============================================================================

class TestNumpySanitisation:

    def test_np_float64_becomes_python_float(self, writer, tmp_path):
        out = tmp_path / "card.json"
        writer.write({"jc_A": np.float64(123.5)}, out)
        loaded = json.loads(out.read_text())
        assert loaded["jc_A"] == 123.5
        assert isinstance(loaded["jc_A"], float)

    def test_np_int64_becomes_python_int(self, writer, tmp_path):
        out = tmp_path / "card.json"
        writer.write({"epoch": np.int64(500)}, out)
        loaded = json.loads(out.read_text())
        assert loaded["epoch"] == 500
        assert isinstance(loaded["epoch"], int)

    def test_np_ndarray_becomes_list(self, writer, tmp_path):
        out = tmp_path / "card.json"
        writer.write({"residuals": np.array([1.0, 2.0, 3.0])}, out)
        loaded = json.loads(out.read_text())
        assert loaded["residuals"] == [1.0, 2.0, 3.0]
        assert isinstance(loaded["residuals"], list)

    def test_path_becomes_string(self, writer, tmp_path):
        out = tmp_path / "card.json"
        writer.write({"output_dir": Path("/tmp/x")}, out)
        loaded = json.loads(out.read_text())
        # Path serializes to its string form; cross-platform exact match
        # depends on the platform, so just check the type.
        assert isinstance(loaded["output_dir"], str)


# ============================================================================
# Recursion + list element walks
# ============================================================================

class TestRecursiveSanitisation:

    def test_nested_dict_sanitised(self, writer, tmp_path):
        out = tmp_path / "card.json"
        data = {
            "convergence": {"epoch": np.int64(10), "converged": True},
        }
        writer.write(data, out)
        loaded = json.loads(out.read_text())
        assert loaded["convergence"]["epoch"] == 10
        assert isinstance(loaded["convergence"]["epoch"], int)

    def test_list_of_dicts_sanitised(self, writer, tmp_path):
        out = tmp_path / "card.json"
        data = {
            "tests": [
                {"test_id": "T1", "n_points": np.int64(100)},
                {"test_id": "T2", "n_points": np.int64(200)},
            ],
        }
        writer.write(data, out)
        loaded = json.loads(out.read_text())
        assert loaded["tests"][0]["n_points"] == 100
        assert isinstance(loaded["tests"][0]["n_points"], int)

    def test_list_of_ndarrays_sanitised(self, writer, tmp_path):
        out = tmp_path / "card.json"
        data = {
            "matrices": [np.array([1.0, 2.0]), np.array([3.0, 4.0])],
        }
        writer.write(data, out)
        loaded = json.loads(out.read_text())
        assert loaded["matrices"] == [[1.0, 2.0], [3.0, 4.0]]

    def test_list_of_numpy_scalars_sanitised(self, writer, tmp_path):
        out = tmp_path / "card.json"
        data = {"values": [np.float64(1.5), np.float64(2.5)]}
        writer.write(data, out)
        loaded = json.loads(out.read_text())
        assert loaded["values"] == [1.5, 2.5]


# ============================================================================
# Auto-populated metadata
# ============================================================================

class TestAutoPopulatedMetadata:

    def test_timestamp_added_when_absent(self, writer, tmp_path):
        out = tmp_path / "card.json"
        writer.write({"seed": 0}, out)
        loaded = json.loads(out.read_text())
        assert "timestamp" in loaded

    def test_generator_added_when_absent(self, writer, tmp_path):
        out = tmp_path / "card.json"
        writer.write({"seed": 0}, out)
        loaded = json.loads(out.read_text())
        assert "generator" in loaded
        assert "JC-PINN" in loaded["generator"]

    def test_existing_timestamp_preserved(self, writer, tmp_path):
        out = tmp_path / "card.json"
        writer.write({"timestamp": "2026-01-01T00:00:00"}, out)
        loaded = json.loads(out.read_text())
        assert loaded["timestamp"] == "2026-01-01T00:00:00"

    def test_existing_generator_preserved(self, writer, tmp_path):
        out = tmp_path / "card.json"
        writer.write({"generator": "custom-tool-v3"}, out)
        loaded = json.loads(out.read_text())
        assert loaded["generator"] == "custom-tool-v3"


# ============================================================================
# _json_default fallback
# ============================================================================

class TestJsonDefaultFallback:
    """Catches residue ``_sanitize`` doesn't reach."""

    def test_handles_ndarray(self, writer):
        result = writer._json_default(np.array([1.0, 2.0]))
        assert result == [1.0, 2.0]

    def test_handles_np_integer(self, writer):
        result = writer._json_default(np.int64(42))
        assert result == 42
        assert isinstance(result, int)

    def test_handles_np_floating(self, writer):
        result = writer._json_default(np.float64(1.5))
        assert result == 1.5
        assert isinstance(result, float)

    def test_handles_path(self, writer):
        result = writer._json_default(Path("/tmp/x"))
        assert isinstance(result, str)

    def test_falls_back_to_str_for_objects_with_dict(self, writer):
        class _Opaque:
            def __init__(self):
                self.x = 1

            def __repr__(self):
                return "OpaqueObj"

        result = writer._json_default(_Opaque())
        # Any object with __dict__ falls back to str(obj).
        assert isinstance(result, str)
        assert result == "OpaqueObj"

    def test_raises_type_error_for_opaque_types(self, writer):
        # set() has no __dict__ and no numpy conversion path.
        with pytest.raises(TypeError):
            writer._json_default(set([1, 2, 3]))


# ============================================================================
# Stateless contract
# ============================================================================

class TestStatelessContract:
    """Source docstring: writer is stateless; instances share fine."""

    def test_two_writes_with_same_instance(self, writer, tmp_path):
        out1 = tmp_path / "first.json"
        out2 = tmp_path / "second.json"
        writer.write({"seed": 1}, out1)
        writer.write({"seed": 2}, out2)
        assert json.loads(out1.read_text())["seed"] == 1
        assert json.loads(out2.read_text())["seed"] == 2
