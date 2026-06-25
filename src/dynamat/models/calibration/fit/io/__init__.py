"""JC_fit output driver: TTL + JSON serialisation.

Role
----
:func:`write_outputs` orchestrates the shared
:mod:`dynamat.models.calibration.io` writers to produce the standard
calibration artefact trio (activity TTL + parameter-card TTL +
training-card JSON) for a JC simplified fit.

This subpackage owns no RDF emission itself — every triple goes
through :class:`dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter`
or :class:`dynamat.models.calibration.io.json_writer.TrainingCardWriter`.
The driver's job is to assemble the input dicts in the shape those
writers expect.

Ontology Terms
--------------
None directly — see :mod:`.writer` for the URI inventory of what gets
emitted via the shared calibration_io writers.

Public API
----------
- :func:`write_outputs`
"""

from .writer import write_outputs

__all__ = ["write_outputs"]
