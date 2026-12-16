"""CSV ingest validator + writer for SHPB raw-signal DataFrames.

Role
----
Single-purpose helper around the raw-CSV path of the SHPB wizard:
validate that a freshly-loaded DataFrame carries the three columns
(``time`` / ``incident`` / ``transmitted``) the analysis pipeline
expects, that the values are finite numerics, and that the time
column is monotonically increasing — then write the validated
DataFrame back to disk in the canonical CSV format
(UTF-8, comma-delimited, ``%.6f`` float precision).
:func:`round_raw_signals` brings a recording to that same precision when
it is loaded, so an analysis uses exactly the numbers the stored file
holds and can be repeated from it.

Pure data-quality work — no RDF coupling, no Qt, no transformation
of the underlying signals.  The wizard's raw-data page constructs
one of these per dropped CSV; the validation is a tripwire that
surfaces malformed input loudly before the rest of the pipeline
picks up garbage data downstream.

Ontology Terms
--------------
None — this layer operates on raw CSV files before they are bound
to any ``dyn:DataSeries`` instance.  RDF assembly happens later in
:mod:`dynamat.mechanical.shpb.io.results_graph_builder`.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.raw_data_loader` — primary
  consumer; wraps this validator behind the wizard's drag-drop
  raw-CSV input.
- :mod:`dynamat.mechanical.shpb.io.calculator_builder` — downstream
  consumer of validated data via the wizard's analysis state.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .processed_files import CSV_LINE_END

logger = logging.getLogger(__name__)

# Decimals of the stored raw CSV: 1 uV for the gauges, 1 ns for the time (ms).
RAW_DECIMALS = 6


def round_raw_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """Round a recording to the decimals the stored raw CSV keeps.

    Applied where a recording enters the analysis, after its unit
    conversion.  Without it a first analysis uses digits the stored file
    does not have, and :mod:`dynamat.mechanical.shpb.regenerate` cannot
    give its processed file back (the work-hardening rate, a derivative,
    moves by up to 1e-3).

    Parameters
    ----------
    frame : pandas.DataFrame
        Raw columns, in the units they are stored in.

    Returns
    -------
    pandas.DataFrame
        A rounded copy; columns that are not numbers are left alone.
    """
    return frame.round(RAW_DECIMALS)


class CSVDataHandler:
    """Validate and save SHPB raw-signal DataFrames.

    Validates that a DataFrame has the three required columns
    (``time`` / ``incident`` / ``transmitted``), all values are
    finite numerics, the time column is monotonically increasing,
    and the row count meets the minimum threshold.  Writes the
    validated frame to CSV with the canonical SHPB raw-data
    formatting.

    Parameters
    ----------
    data : pandas.DataFrame
        The DataFrame to wrap.  Must contain at least the three
        :attr:`REQUIRED_COLUMNS` once :meth:`validate_structure` is
        called.

    Attributes
    ----------
    data : pandas.DataFrame
        The wrapped DataFrame, exposed read-only by convention.
    REQUIRED_COLUMNS : list of str
        ``['time', 'incident', 'transmitted']`` — the three columns
        the SHPB analysis pipeline consumes from raw CSVs.
    OPTIONAL_COLUMNS : list of str
        ``['laser']`` — optional raw channels (``dyn:hasOptionalRawSeries``),
        checked like the required ones when present.
    MIN_DATA_POINTS : int
        ``10`` — minimum row count below which
        :meth:`validate_structure` raises.

    Examples
    --------
    >>> import pandas as pd
    >>> from pathlib import Path
    >>> df = pd.DataFrame({
    ...     'time': [0.0, 0.001, 0.002],
    ...     'incident': [0.1, 0.2, 0.3],
    ...     'transmitted': [0.05, 0.1, 0.15],
    ... })
    >>> handler = CSVDataHandler(df)
    >>> handler.validate_structure()
    >>> handler.save_to_csv(Path('output.csv'))
    """

    REQUIRED_COLUMNS = ['time', 'incident', 'transmitted']
    OPTIONAL_COLUMNS = ['laser']
    MIN_DATA_POINTS = 10

    def __init__(self, data: pd.DataFrame):
        self.data = data
        logger.debug(f"CSVDataHandler initialized with DataFrame shape: {data.shape}")

    def validate_structure(self):
        """Validate DataFrame structure and data quality.

        Checks the wrapped DataFrame for the five conditions the
        downstream pipeline assumes:

        1. The three :attr:`REQUIRED_COLUMNS` are present.
        2. Row count is at least :attr:`MIN_DATA_POINTS`.
        3. Each required column (and each :attr:`OPTIONAL_COLUMNS`
           column present) has a numeric dtype.
        4. No NaN or Inf values in those columns.
        5. The ``time`` column is strictly monotonically increasing.

        Other columns trigger a warning but do not fail validation;
        :meth:`save_to_csv` writes them unchecked.

        Raises
        ------
        ValueError
            On any of the five failure modes above, with a message
            naming the column / count / index that triggered the
            failure.
        """
        # Check required columns exist
        missing_cols = set(self.REQUIRED_COLUMNS) - set(self.data.columns)
        if missing_cols:
            raise ValueError(
                f"DataFrame missing required columns: {missing_cols}. "
                f"Required: {self.REQUIRED_COLUMNS}, "
                f"Found: {list(self.data.columns)}"
            )

        # Check for extra columns (warn but don't fail)
        extra_cols = set(self.data.columns) - set(self.REQUIRED_COLUMNS) - set(self.OPTIONAL_COLUMNS)
        if extra_cols:
            logger.warning(f"DataFrame contains extra columns (saved, not validated): {extra_cols}")
        checked = self.REQUIRED_COLUMNS + [c for c in self.OPTIONAL_COLUMNS if c in self.data.columns]

        # Check minimum data points
        if len(self.data) < self.MIN_DATA_POINTS:
            raise ValueError(
                f"DataFrame has insufficient data points. "
                f"Minimum: {self.MIN_DATA_POINTS}, Found: {len(self.data)}"
            )

        # Check data types are numeric
        for col in checked:
            if not pd.api.types.is_numeric_dtype(self.data[col]):
                raise ValueError(
                    f"Column '{col}' must be numeric, "
                    f"found type: {self.data[col].dtype}"
                )

        # Check for NaN values
        for col in checked:
            nan_count = self.data[col].isna().sum()
            if nan_count > 0:
                raise ValueError(
                    f"Column '{col}' contains {nan_count} NaN values. "
                    f"All values must be valid numbers."
                )

        # Check for Inf values
        for col in checked:
            inf_count = np.isinf(self.data[col]).sum()
            if inf_count > 0:
                raise ValueError(
                    f"Column '{col}' contains {inf_count} Inf values. "
                    f"All values must be finite."
                )

        # Check time column is monotonically increasing
        time_diff = self.data['time'].diff()[1:]  # Skip first NaN
        if (time_diff <= 0).any():
            raise ValueError(
                "Time column must be monotonically increasing. "
                "Found non-increasing values."
            )

        logger.info(
            f"DataFrame validation passed: {len(self.data)} data points, "
            f"columns: {list(self.data.columns)}"
        )

    def save_to_csv(self, output_path: Path):
        """Save the DataFrame to *output_path* in canonical SHPB raw-CSV format.

        Format: UTF-8 encoding, comma delimiter, header row included,
        six-decimal-place float precision (``float_format='%.6f'``), CRLF
        line endings on every operating system, so the same signals always
        give the same file checksum.
        The parent directory is created if missing.

        Parameters
        ----------
        output_path : pathlib.Path
            Destination file path.  Parent directory will be
            created via ``mkdir(parents=True, exist_ok=True)``.

        Raises
        ------
        OSError
            If the file cannot be written (permission denied, disk
            full, etc.).  The original exception is preserved as
            ``__cause__``.

        Examples
        --------
        >>> handler.save_to_csv(Path('data/raw_signals.csv'))
        """
        try:
            # Ensure parent directory exists
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Save with specific formatting
            self.data.to_csv(
                output_path,
                index=False,
                encoding='utf-8',
                float_format=f'%.{RAW_DECIMALS}f',
                lineterminator=CSV_LINE_END,
            )

            file_size = output_path.stat().st_size
            logger.info(
                f"DataFrame saved to {output_path} "
                f"({len(self.data)} rows, {file_size} bytes)"
            )

        except OSError as e:
            logger.error(f"Failed to save CSV to {output_path}: {e}")
            raise OSError(f"Could not save CSV file: {e}") from e

