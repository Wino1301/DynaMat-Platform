"""
Raw-data import primitives — file widget + column-mapping widget.

Role
----
Provides :class:`RawDataLoaderWidget` for ingesting CSV / TSV / Excel
files into a wizard. The widget queries the ontology for required
``dyn:DataSeries`` types via ``dyn:hasRawSeries`` and renders one
column-mapping row per series with name-then-position auto-mapping
and a QUDT-driven unit selector. The lower-level
:class:`DataFileWidget` handles file selection, separator selection
(driven by ``dyn:ColumnSeparator`` individuals), and header-skip
handling on its own and is reusable in non-mapping contexts.

Ontology Terms
--------------
- ``dyn:hasRawSeries`` — drives the required-series list
- ``dyn:hasDefaultColumnName`` — drives auto-mapping by column name
- ``dyn:ColumnSeparator`` — populates the separator combo
- ``dyn:hasDelimiterCharacter`` — supplies the actual delimiter string
- ``qudt:hasQuantityKind`` — drives the per-row unit dropdown

Related Modules
---------------
- :mod:`dynamat.ontology.qudt` — supplies the QUDT unit lists used by
  the per-row unit dropdowns
- :mod:`dynamat.ontology.query.domain_queries` — supplies
  :meth:`get_raw_series_for_class`
"""

from .data_file_widget import DataFileWidget
from .raw_data_loader_config import RawDataLoaderConfig
from .raw_data_loader_widget import RawDataLoaderWidget

__all__ = [
    "RawDataLoaderConfig",
    "RawDataLoaderWidget",
    "DataFileWidget",
]
