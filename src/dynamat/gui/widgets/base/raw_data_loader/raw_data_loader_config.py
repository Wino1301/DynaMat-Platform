"""
Configuration dataclass for :class:`RawDataLoaderWidget`.

Role
----
Holds the parameters that drive the raw-data loader's behaviour:
which ontology class supplies the required series list (via
``dyn:hasRawSeries``) and the optional one (``dyn:hasOptionalRawSeries``),
file-dialog filters, default directory, and preview row count. Supports
both ontology-driven and manual modes.

Ontology Terms
--------------
- ``dyn:hasRawSeries`` — followed when ``test_class_uri`` is set
- ``dyn:hasOptionalRawSeries`` — followed when ``test_class_uri`` is set
- ``dyn:SHPBCompression`` — typical ``test_class_uri`` value

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.raw_data_loader.raw_data_loader_widget`
  — consumes this config
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RawDataLoaderConfig:
    """
    Configuration for :class:`RawDataLoaderWidget`.

    Supports two construction modes that are mutually optional but
    require at least one to be set (enforced by :meth:`__post_init__`):

    1. **Ontology-driven** (preferred): set ``test_class_uri`` — the
       widget queries the ontology via
       :meth:`OntologyManager.domain_queries.get_raw_series_for_class`
       for the required series list.
    2. **Manual**: pass ``required_series`` with explicit dicts.
       Useful for tests or non-ontology contexts.

    Parameters
    ----------
    test_class_uri : str or None, optional
        Prefixed or full ontology class URI (e.g. ``"dyn:SHPBCompression"``).
        Drives ontology-mode series discovery.
    required_series : list of dict or None, optional
        Manual series definitions. Each dict needs keys ``key``,
        ``label``, ``default_column``, ``quantity_kind``, ``unit``.
    file_filters : str, optional
        Qt file-dialog filter string. Default supports CSV, TXT, XLSX,
        and "All files".
    default_directory : Path or None, optional
        Initial directory used by the embedded file browser.
    separator_options : list of tuple or None, optional
        Iterable of ``(display_name, separator_value)`` pairs. When
        ``None``, falls back to comma / tab / semicolon / space.
    preview_rows : int, optional
        Number of dataframe rows to render in the preview table.
        Default ``10``.

    Examples
    --------
    >>> # Ontology-driven mode
    >>> config = RawDataLoaderConfig(test_class_uri="dyn:SHPBCompression")  # doctest: +SKIP

    >>> # Manual mode
    >>> config = RawDataLoaderConfig(                                       # doctest: +SKIP
    ...     required_series=[
    ...         {"key": "time", "label": "Time", "default_column": "time",
    ...          "quantity_kind": "qkdv:Time", "unit": "unit:MilliSEC"},
    ...     ]
    ... )
    """

    test_class_uri: str | None = None
    required_series: list[dict[str, Any]] | None = None

    file_filters: str = (
        "CSV Files (*.csv);;Text Files (*.txt);;"
        "Excel Files (*.xlsx);;All Files (*)"
    )
    default_directory: Path | None = None
    separator_options: list[tuple[str, str]] | None = None

    preview_rows: int = 10

    def __post_init__(self) -> None:
        """Validate that at least one source mode is configured."""
        if self.test_class_uri is None and self.required_series is None:
            raise ValueError(
                "RawDataLoaderConfig requires either test_class_uri or required_series"
            )
        if self.separator_options is None:
            self.separator_options = [
                ("Comma (,)", ","),
                ("Tab (\\t)", "\t"),
                ("Semicolon (;)", ";"),
                ("Space", " "),
            ]
