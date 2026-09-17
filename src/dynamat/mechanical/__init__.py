"""
Mechanical-testing analysis modules.

Role
----
Container package for the mechanical-testing toolkits. It currently
holds one subpackage, :mod:`dynamat.mechanical.shpb`, the Split
Hopkinson Pressure Bar pipeline (signal processing, RDF I/O, trust-card
metrics, LS-DYNA simulation). Future test types (e.g. quasi-static or
Taylor impact) belong here as sibling subpackages.

This file exists so the package is a regular package rather than an
implicit namespace package: setuptools discovery, wheel contents and
``import dynamat.mechanical`` all behave like every other package under
:mod:`dynamat`.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb` — the SHPB toolkit facade
"""
