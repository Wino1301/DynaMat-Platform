"""
The bytes of a processed SHPB file: one format, whoever writes it.

Role
----
A test's processed signals are stored twice: a CSV any tool reads and a
Parquet twin that loads fast.  The test-record writer produces them after an
analysis, and the regenerator again on a computer that has only the raw
signals and the record.  Both take the bytes from here, so a regenerated
CSV is identical to the exported one and matches the checksum on the record.

Ontology Terms
--------------
None: the record writer describes the files (``dyn:AnalysisFile``).

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- writes them with their record
- :mod:`dynamat.mechanical.shpb.regenerate` -- writes them again from a record
- :mod:`dynamat.ontology.payload_checksum` -- the checksum of those bytes

Notes
-----
The line ending is part of the format.  It is CRLF, what every file written
before it was fixed has; the default depends on the operating system, so the
same analysis would give another checksum on Linux.

Public API
----------
- :data:`CSV_LINE_END` / :data:`PARQUET_ROW_GROUP` / :data:`PARQUET_COMPRESSION`
- :func:`csv_bytes` / :func:`parquet_bytes`
"""

from __future__ import annotations

import logging
from io import BytesIO
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

#: Line ending of every SHPB CSV, raw and processed.
CSV_LINE_END = "\r\n"
#: Rows per group of the Parquet twin (``dyn:hasRowGroupSize``).
PARQUET_ROW_GROUP = 10000
#: Codec of the Parquet twin (``dyn:hasCompression``).
PARQUET_COMPRESSION = "snappy"


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """Return *frame* as a processed CSV: UTF-8, 7 significant digits, CRLF."""
    return frame.to_csv(index=False, float_format="%.6e", lineterminator=CSV_LINE_END).encode("utf-8")


def parquet_bytes(frame: pd.DataFrame) -> bytes | None:
    """Return *frame* as the Parquet twin; ``None`` when pyarrow is not installed."""
    buffer = BytesIO()
    try:
        frame.to_parquet(buffer, engine="pyarrow", compression=PARQUET_COMPRESSION,
                         row_group_size=PARQUET_ROW_GROUP, index=False)
    except ImportError:
        logger.warning("pyarrow not installed — skipping the Parquet twin")
        return None
    return buffer.getvalue()
