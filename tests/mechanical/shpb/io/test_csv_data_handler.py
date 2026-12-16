"""Unit tests for dynamat.mechanical.shpb.io.csv_data_handler module.

Pins the validate-and-save contract of :class:`CSVDataHandler`:

- All five failure modes of :meth:`validate_structure` (missing
  columns, too few rows, non-numeric dtype, NaN / Inf, non-monotonic
  time) raise ``ValueError`` with the diagnostic message naming the
  offending column / count.
- The "extra columns" branch warns but does not raise.
- :meth:`save_to_csv` writes UTF-8, comma-delimited, ``%.6f`` floats,
  with header, no index, and creates parent dirs if missing.
- The CSV roundtrip preserves the wrapped DataFrame, and gives
  :func:`round_raw_signals` output back bit for bit.

Validates that:
- Missing required columns raise ValueError.
- Insufficient row count raises ValueError.
- Non-numeric column raises ValueError.
- NaN or Inf raise ValueError.
- Non-monotonic time raises ValueError.
- Extra columns warn but do not raise.
- save_to_csv writes the canonical format and creates missing dirs.
"""

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb.io.csv_data_handler import CSVDataHandler, round_raw_signals


# ============================================================================
# Fixtures
# ============================================================================

def _make_valid_df(n=20, dt=1e-6):
    return pd.DataFrame({
        'time': np.arange(n) * dt,
        'incident': np.linspace(0.0, 1.0, n),
        'transmitted': np.linspace(0.0, 0.5, n),
    })


@pytest.fixture
def valid_df():
    return _make_valid_df()


@pytest.fixture
def handler(valid_df):
    return CSVDataHandler(valid_df)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:
    def test_stores_dataframe(self, valid_df):
        h = CSVDataHandler(valid_df)
        assert h.data is valid_df

    def test_required_columns_constant(self):
        assert CSVDataHandler.REQUIRED_COLUMNS == [
            'time', 'incident', 'transmitted'
        ]

    def test_min_data_points_constant(self):
        assert CSVDataHandler.MIN_DATA_POINTS == 10


# ============================================================================
# validate_structure — happy path
# ============================================================================

class TestValidateStructureHappyPath:
    def test_valid_dataframe_passes(self, handler):
        handler.validate_structure()  # no raise

    def test_extra_columns_warn_not_fail(self, valid_df, caplog):
        df = valid_df.copy()
        df['reflected'] = np.linspace(0, 0.1, len(df))
        h = CSVDataHandler(df)
        with caplog.at_level('WARNING'):
            h.validate_structure()
        assert any('extra columns' in r.message for r in caplog.records)

    def test_exactly_min_rows_passes(self):
        df = _make_valid_df(n=CSVDataHandler.MIN_DATA_POINTS)
        CSVDataHandler(df).validate_structure()


# ============================================================================
# validate_structure — raise paths
# ============================================================================

class TestValidateStructureRaises:

    def test_missing_required_column_raises(self):
        df = pd.DataFrame({
            'time': np.arange(20) * 1e-6,
            'incident': np.linspace(0.0, 1.0, 20),
            # 'transmitted' missing
        })
        with pytest.raises(ValueError, match="missing required columns"):
            CSVDataHandler(df).validate_structure()

    def test_all_required_columns_missing_raises(self):
        df = pd.DataFrame({'foo': [1.0] * 20, 'bar': [2.0] * 20})
        with pytest.raises(ValueError, match="missing required columns"):
            CSVDataHandler(df).validate_structure()

    def test_too_few_rows_raises(self):
        df = _make_valid_df(n=CSVDataHandler.MIN_DATA_POINTS - 1)
        with pytest.raises(ValueError, match="insufficient data points"):
            CSVDataHandler(df).validate_structure()

    def test_empty_dataframe_raises_either_missing_or_few(self):
        # Empty df can be flagged for either missing columns (no cols at all)
        # or insufficient rows depending on construction; both are valid.
        df = pd.DataFrame()
        with pytest.raises(ValueError):
            CSVDataHandler(df).validate_structure()

    def test_non_numeric_column_raises(self, valid_df):
        df = valid_df.copy()
        df['incident'] = ['x'] * len(df)
        with pytest.raises(ValueError, match="must be numeric"):
            CSVDataHandler(df).validate_structure()

    def test_nan_in_incident_raises(self, valid_df):
        df = valid_df.copy()
        df.loc[5, 'incident'] = np.nan
        with pytest.raises(ValueError, match="NaN values"):
            CSVDataHandler(df).validate_structure()

    def test_nan_in_transmitted_raises(self, valid_df):
        df = valid_df.copy()
        df.loc[3, 'transmitted'] = np.nan
        with pytest.raises(ValueError, match="NaN values"):
            CSVDataHandler(df).validate_structure()

    def test_nan_in_time_raises(self, valid_df):
        df = valid_df.copy()
        df.loc[7, 'time'] = np.nan
        with pytest.raises(ValueError, match="NaN values"):
            CSVDataHandler(df).validate_structure()

    def test_inf_in_incident_raises(self, valid_df):
        df = valid_df.copy()
        df.loc[2, 'incident'] = np.inf
        with pytest.raises(ValueError, match="Inf values"):
            CSVDataHandler(df).validate_structure()

    def test_negative_inf_raises(self, valid_df):
        df = valid_df.copy()
        df.loc[2, 'transmitted'] = -np.inf
        with pytest.raises(ValueError, match="Inf values"):
            CSVDataHandler(df).validate_structure()

    def test_non_monotonic_time_raises(self, valid_df):
        df = valid_df.copy()
        df.loc[10, 'time'] = df.loc[5, 'time']  # back in time
        with pytest.raises(ValueError, match="monotonically increasing"):
            CSVDataHandler(df).validate_structure()

    def test_duplicate_time_raises(self, valid_df):
        df = valid_df.copy()
        df.loc[5, 'time'] = df.loc[4, 'time']  # equal, not strictly >
        with pytest.raises(ValueError, match="monotonically increasing"):
            CSVDataHandler(df).validate_structure()


# ============================================================================
# save_to_csv
# ============================================================================

class TestSaveToCSV:

    def test_writes_file_at_path(self, handler, tmp_path):
        out = tmp_path / "out.csv"
        handler.save_to_csv(out)
        assert out.is_file()

    def test_creates_missing_parent_dirs(self, handler, tmp_path):
        out = tmp_path / "nested" / "deeper" / "out.csv"
        handler.save_to_csv(out)
        assert out.is_file()

    def test_writes_header_row(self, handler, tmp_path):
        out = tmp_path / "out.csv"
        handler.save_to_csv(out)
        first_line = out.read_text(encoding='utf-8').splitlines()[0]
        assert first_line == "time,incident,transmitted"

    def test_does_not_write_index_column(self, handler, tmp_path):
        out = tmp_path / "out.csv"
        handler.save_to_csv(out)
        first_line = out.read_text(encoding='utf-8').splitlines()[0]
        # Index column would prepend an empty header field
        assert not first_line.startswith(",")

    def test_uses_six_decimal_float_format(self, handler, tmp_path):
        out = tmp_path / "out.csv"
        handler.save_to_csv(out)
        # Second line is first data row
        second = out.read_text(encoding='utf-8').splitlines()[1]
        # Each numeric field must have exactly 6 decimals
        for field in second.split(','):
            decimals = field.split('.')[-1]
            assert len(decimals) == 6, f"Expected 6 decimals, got: {field!r}"

    def test_rounded_signals_are_what_the_stored_file_gives_back(self, valid_df, tmp_path):
        """Bit for bit, so a first analysis can be repeated from the stored file."""
        rng = np.random.default_rng(0)
        recorded = valid_df.assign(incident=rng.uniform(-5, 5, len(valid_df)),
                                   transmitted=rng.uniform(-1e-3, 1e-3, len(valid_df)))
        rounded = round_raw_signals(recorded)
        CSVDataHandler(rounded).save_to_csv(tmp_path / "raw.csv")
        stored = pd.read_csv(tmp_path / "raw.csv")
        assert (stored.to_numpy() == rounded.to_numpy()).all()
        assert not (stored["incident"] == recorded["incident"]).any()

    def test_roundtrip_preserves_shape(self, handler, tmp_path):
        out = tmp_path / "out.csv"
        handler.save_to_csv(out)
        roundtripped = pd.read_csv(out)
        assert roundtripped.shape == handler.data.shape
        assert list(roundtripped.columns) == list(handler.data.columns)

    def test_roundtrip_preserves_values_at_six_decimals(
        self, handler, tmp_path
    ):
        out = tmp_path / "out.csv"
        handler.save_to_csv(out)
        roundtripped = pd.read_csv(out)
        for col in CSVDataHandler.REQUIRED_COLUMNS:
            np.testing.assert_allclose(
                roundtripped[col].values,
                handler.data[col].values,
                atol=1e-6,
            )

    def test_utf8_encoding(self, handler, tmp_path):
        out = tmp_path / "out.csv"
        handler.save_to_csv(out)
        # Read as bytes; absence of UTF-16 BOM is enough
        raw = out.read_bytes()
        assert not raw.startswith(b'\xff\xfe')
        assert not raw.startswith(b'\xfe\xff')

    def test_oserror_wrapped_and_chained(self, handler, monkeypatch, tmp_path):
        # Force to_csv to raise OSError
        def _raise(*a, **kw):
            raise OSError("disk full simulated")
        monkeypatch.setattr(
            handler.data, "to_csv", _raise
        )
        with pytest.raises(OSError, match="Could not save CSV file"):
            handler.save_to_csv(tmp_path / "out.csv")

    def test_save_only_writes_required_columns_or_all(
        self, valid_df, tmp_path
    ):
        # The save path uses self.data.to_csv with no column subset,
        # so extra columns flow through. This pins that contract.
        df = valid_df.copy()
        df['extra'] = np.zeros(len(df))
        h = CSVDataHandler(df)
        out = tmp_path / "out.csv"
        h.save_to_csv(out)
        first_line = out.read_text(encoding='utf-8').splitlines()[0]
        assert 'extra' in first_line
