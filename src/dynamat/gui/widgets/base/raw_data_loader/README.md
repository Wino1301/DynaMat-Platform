# Raw Data Loader

Ontology-driven CSV / TSV / Excel ingestion with column-to-series mapping.

## Role in the Platform

The platform's reusable file-load widget for any wizard that ingests raw tabular data. Reads required `dyn:DataSeries` types from the ontology via `dyn:hasRawSeries`, builds one column-mapping row per series with a QUDT unit dropdown, auto-maps columns by name (`dyn:hasDefaultColumnName`) and falls back to position. Optional series (`dyn:hasOptionalRawSeries`, e.g. the SHPB laser gate channel) get a row marked "(optional)" after the required ones: mapped by name or by hand, never by position, and not needed for a complete mapping. The lower-level `DataFileWidget` handles file selection, separator, and header-skip on its own and is reusable in non-mapping contexts.

## Ontology Terms Used

Properties:
- `dyn:hasRawSeries` — drives the required-series list (consumed via `domain_queries.get_raw_series_for_class`)
- `dyn:hasOptionalRawSeries` — drives the optional rows (consumed via `domain_queries.get_optional_raw_series_for_class`)
- `dyn:hasDefaultColumnName` — drives auto-mapping by column name
- `dyn:hasDelimiterCharacter` — supplies the actual separator character
- `qudt:hasQuantityKind` — drives the per-row unit dropdown contents
- `gui:hasDisplayOrder` — orders the separator dropdown entries

Classes:
- `dyn:ColumnSeparator` — class queried for separator individuals (CommaSeparator, TabSeparator, etc.)
- `dyn:DataSeries` — one row per `dyn:SeriesType` required by the test class
- `dyn:SHPBCompression` — typical `test_class_uri` value

## Public API

- `RawDataLoaderConfig` — config dataclass; ontology-driven (`test_class_uri`) or manual (`required_series`)
- `RawDataLoaderWidget` — full file-load + mapping + preview widget
- `DataFileWidget` — standalone file-selection sub-widget (separator + skip rows + browse)

Re-exported from parent: `from dynamat.gui.widgets.base import RawDataLoaderConfig, RawDataLoaderWidget`

## Usage

Ontology-driven (preferred):

```python
from dynamat.gui.widgets.base.raw_data_loader import (
    RawDataLoaderConfig, RawDataLoaderWidget,
)

loader = RawDataLoaderWidget(
    config=RawDataLoaderConfig(test_class_uri="dyn:SHPBCompression"),
    ontology_manager=om,
    qudt_manager=om.qudt_manager,
)
loader.data_loaded.connect(self._on_data_loaded)
loader.error_occurred.connect(self._on_error)
layout.addWidget(loader)
```

Manual (no ontology):

```python
config = RawDataLoaderConfig(
    required_series=[
        {"key": "time",  "label": "Time",  "default_column": "time",
         "quantity_kind": "qkdv:Time",  "unit": "unit:MilliSEC"},
        {"key": "force", "label": "Force", "default_column": "force",
         "quantity_kind": "qkdv:Force", "unit": "unit:N"},
    ],
)
loader = RawDataLoaderWidget(config, ontology_manager=om, qudt_manager=qudt)
```

`data_loaded` payload:

```python
{
    "dataframe": pd.DataFrame,
    "column_mapping": {"time": "Time(ms)", "incident": "Channel0"},
    "unit_mapping": {"time": {"unit": "unit:MilliSEC", "symbol": "ms"}, ...},
    "file_path": Path("/path/to/file.csv"),
    "sampling_interval": 0.0001,        # median diff of time column, in selected time unit
    "total_samples": 160004,
    "separator": ",",                    # actual delimiter character
    "separator_uri": "dyn:CommaSeparator",
}
```

Standalone file widget:

```python
from dynamat.gui.widgets.base.raw_data_loader import DataFileWidget

file_widget = DataFileWidget(ontology_manager=om)
file_widget.file_loaded.connect(lambda df: print(df.shape))
layout.addWidget(file_widget)
```

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widgets
  - `pandas` — file parsing
  - `numpy` — sampling-interval calculation
  - `dynamat.ontology` — `OntologyManager` and `domain_queries.get_raw_series_for_class`
  - `dynamat.ontology.qudt` — `QUDTManager` for unit lists per quantity kind
- **Downstream**:
  - `dynamat.gui.widgets.shpb.pages.raw_data_page` — primary consumer
  - Future analysis pathways via `analysis.shared.raw_input.*` (Phase 5 reorganisation)

## Notes / Gotchas

- **Auto-mapping runs in two passes.** First case-insensitive name-match against `dyn:hasDefaultColumnName`, then position-fill for unmatched series. Disable by clearing `dyn:hasDefaultColumnName` on the series individuals.
- **Separator combo populates from ontology when available.** When `ontology_manager` is supplied, `DataFileWidget` queries `dyn:ColumnSeparator` individuals and orders by `gui:hasDisplayOrder`. Falls back to comma / tab / semicolon / space when the query is empty.
- **Skip rows preserves the header.** The spinbox value is the count of rows *after* the header to discard (e.g. a units row, blank row). Pandas' `skiprows` with a plain integer would drop the header itself, so the widget builds an explicit `range(1, 1+skip)` list.
- **Sampling interval uses the time column's selected unit.** `_update_sampling_info` reads the median of `np.diff(time_column)` and labels it with whatever unit is currently selected in the time row's unit combo. Switching from `MilliSEC` to `MicroSEC` re-labels but does not re-scale the value.
- **Excel support is opt-in.** Loading `.xlsx` requires `openpyxl`; the widget surfaces a friendly error when the import fails.
- **Logging:** enable debug visibility with `logging.getLogger("dynamat.gui.widgets.base.raw_data_loader").setLevel(logging.DEBUG)`.

## See Also

- `src/dynamat/gui/widgets/base/README.md` — base widgets overview
- `src/dynamat/ontology/query/domain_queries.py` — `get_raw_series_for_class`
- `src/dynamat/ontology/qudt/manager.py` — `QUDTManager`
- `src/dynamat/ontology/class_individuals/data_series_individuals.ttl` — `dyn:ColumnSeparator` individuals
