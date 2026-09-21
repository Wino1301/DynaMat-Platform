## What this changes

A short description, and the issue it closes if there is one.

## Why

The problem being solved or the behaviour being added.

## How it was tested

Which tests you ran (for example `pytest tests/ontology`) and anything you checked by hand.

## Checklist

- [ ] One concern per pull request.
- [ ] Tests added or updated so the change would fail without them.
- [ ] Docstrings and the module `README.md` updated where behaviour or a public signature changed.
- [ ] `python tools/kg/extractors/sparql_binding.py` passes, if a SPARQL query was touched.
- [ ] `python tools/check_readme_imports.py` passes, if a public name was renamed or moved.
- [ ] New ontology files carry the SPDX header; new properties carry their GUI annotations.
- [ ] No data files, rendered figures or restricted material data included.
- [ ] `CHANGELOG.md` updated under "Unreleased" for a user-visible change.
