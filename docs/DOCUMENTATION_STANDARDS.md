# DynaMat Documentation Standards

Defines how we write **docstrings** (Python source) and **README files** (module directories) across the DynaMat Platform. The goal is consistency, readability for lab users, and **maximum usefulness to the federated knowledge graph** (`tools/kg/`).

---

## 1. Why a standard

Every docstring and README eventually gets read by three audiences:

1. **Humans** — lab members, collaborators, future-you.
2. **The knowledge graph** — the docs layer (LLM-extracted entities + community summaries), the bridge layer (URI references), the code layer (SCIP indexing).
3. **Automated skills** — `/kg`, `/kg-rebuild`, code review bots, validators.

A random writing style works for humans only. A structured style works for all three. We optimize for structure where it's cheap, freeform where it isn't.

### What this standard gives the KG

| Missing from KG today | How the standard fixes it |
|---|---|
| Bridge only catches prefixed URIs (`dyn:hasX`), not bare local names → 56 % recall | **Always cite URIs in prefixed form** inside docstrings and READMEs |
| No semantic grouping of modules → poor community summaries | **"Role in the platform"** section on every README |
| Orphan classes/properties hard to spot | **"Ontology Terms Used"** list per README / per module docstring |
| Code graph misses dynamic dispatch | **Type hints** on all public APIs |
| No cross-module navigation | **"Related Modules" / "Dependencies"** sections in READMEs |

---

## 2. Docstring Standard — NumPy-style

We use the [NumPy docstring convention](https://numpydoc.readthedocs.io/en/latest/format.html). It is scientific-Python native, Sphinx-compatible, and readable as plain text.

### 2.1 Module docstring (top of every `.py` file)

```python
"""
One-line summary of what this module does.

Role
----
2-3 sentences on what this module does and why it exists. Explain its
place in the platform — what consumes it, what it consumes.

Ontology Terms
--------------
- ``dyn:Specimen`` — main class written by this module
- ``dyn:hasOriginalLength`` — measurement read via ``qudt:QuantityValue``
- ``qudt:QuantityValue`` — pattern used for all measurements

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` — shared RDF plumbing
- :mod:`dynamat.ontology.query.instance_query` — reader counterpart

Notes
-----
Any non-obvious invariant, known gotcha, or historical context worth
preserving. Omit if none.
"""
```

**Required sections**: `Role`, `Ontology Terms` (if the module touches any), `Related Modules`.
**Optional**: `Notes`, `Examples`, `References`.

### 2.2 Class docstring

```python
class InstanceWriter:
    """
    Write specimen and test instances to TTL following the QuantityValue pattern.

    Serializes form data into RDF graphs, applies SHACL validation, and saves
    to ``user_data/specimens/``. Measurement values become ``qudt:QuantityValue``
    blank nodes with unit, quantity kind, and optional uncertainty.

    Parameters
    ----------
    ontology_manager : OntologyManager
        The loaded ontology instance used to resolve prefixes and validate.
    output_dir : Path, optional
        Where to write TTL files. Defaults to ``user_data/specimens/``.

    Attributes
    ----------
    graph : rdflib.Graph
        The in-memory RDF graph being built.

    See Also
    --------
    IndividualWriter : Sibling class for catalog individuals.
    rdf_core.create_quantity_value : Underlying QV BNode builder.

    Examples
    --------
    >>> writer = InstanceWriter(ontology_manager)
    >>> writer.write_specimen(form_data)
    PosixPath('user_data/specimens/DYNML-A356-00001/DYNML-A356-00001_specimen.ttl')
    """
```

**Required**: one-line summary, expanded description (2-5 sentences), `Parameters`, `Attributes` (if stateful).
**Encouraged**: `See Also`, `Examples`, `Notes` for invariants.

### 2.3 Function docstring

```python
def extract_numeric_value(value: float | dict | None) -> float | None:
    """
    Normalize a measurement value to a plain float.

    Handles the two shapes a measurement can arrive in: a bare float (legacy
    flat TTL) or a dict from a ``qudt:QuantityValue`` BNode. Returns ``None``
    for missing values so callers can branch on existence.

    Parameters
    ----------
    value : float or dict or None
        A numeric literal, a QV-shaped dict with key ``numericValue``, or None.

    Returns
    -------
    float or None
        The numeric value if present, otherwise None.

    Raises
    ------
    TypeError
        If ``value`` is a dict without a ``numericValue`` key.

    Examples
    --------
    >>> extract_numeric_value(10.5)
    10.5
    >>> extract_numeric_value({"numericValue": 6.5, "unit": "unit:MilliM"})
    6.5
    >>> extract_numeric_value(None) is None
    True
    """
```

**Required**: one-line summary, `Parameters`, `Returns`.
**Required if applicable**: `Raises`.
**Encouraged**: `Examples` (doctest-style), `See Also`, `Notes`.

### 2.4 Rules that always apply

- **Type hints on every public function and method.** NumPy-style `Parameters` blocks do not replace type hints; they complement them. The code graph uses annotations for cross-reference resolution.
- **Cite ontology URIs in prefixed form** inside docstring prose: write ``dyn:hasOriginalLength``, not `hasOriginalLength`, whenever referring to an ontology term. Use double-backticks for inline code. This feeds the KG bridge.
- **One-line summary must fit on one line** (≤ 80 chars). It becomes the node label in the KG.
- **Private helpers** (leading underscore) need at minimum a one-line summary. Parameters optional.
- **No marketing fluff.** "Handles X" and "manages Y" are banned. Say what it does.

---

## 3. README Standard — per-module

Every Python package directory under `src/dynamat/` that contains non-trivial code (more than 2 files, or any public API) **must** have a `README.md`. Template:

````markdown
# <Module Name>

<One-sentence purpose. Shows up verbatim as the module's KG label.>

## Role in the Platform

2-5 sentences describing why this module exists, what it depends on,
and what depends on it. Avoid repeating the one-liner.

## Ontology Terms Used

Classes:
- `dyn:ClassX` — <one-line role>
- `dyn:ClassY` — <one-line role>

Properties:
- `dyn:hasA` — <one-line role>
- `dyn:hasB` — <one-line role>

Patterns:
- `qudt:QuantityValue` — for all measurements (see `rdf_core`)

## Public API

Classes:
- `ClassName` — <one-line purpose>

Functions:
- `function_name(args) -> Type` — <one-line purpose>

Constants:
- `CONSTANT_NAME` — <one-line purpose>

## Usage

```python
from dynamat.<module> import ClassName

# minimal end-to-end example using prefixed URIs in comments
# e.g. this writes a dyn:Specimen instance to user_data/specimens/
obj = ClassName(arg)
result = obj.method()
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.ontology.manager` — ontology loading
  - `dynamat.gui.parsers.rdf_core` — RDF plumbing
- **Downstream** (what imports this module):
  - `dynamat.gui.widgets.shpb.pages` — calls the writer on save

## Notes / Gotchas

- Non-obvious invariant 1
- Known limitation 2
- Cross-reference to related design doc: `improvements/X.md`

## See Also

- `src/dynamat/<sibling-module>/README.md`
- `docs/<relevant-spec>.md`
````

### Which sections are mandatory

| Section | Required? | Why |
|---|---|---|
| One-line purpose (under title) | ✅ | KG label |
| Role in the Platform | ✅ | Docs community summary input |
| Ontology Terms Used | ✅ if any | Bridge recall |
| Public API | ✅ | KG callers / search |
| Usage | ✅ | Onboarding, doc search |
| Dependencies | ✅ | Graph traversal |
| Notes / Gotchas | optional | Don't invent content |
| See Also | optional | Cross-linking |

### READMEs outside `src/`

- `tools/<tool>/README.md` — same template; "Public API" becomes "CLI commands".
- `notebooks/<area>/README.md` — lighter; one-liner + list of notebooks with purpose.
- `improvements/*.md` — design docs, not READMEs; no template enforced.

---

## 4. Ontology URI Conventions in Documentation

These rules apply to **both docstrings and READMEs**.

1. **Always prefixed, never bare.** Write ``dyn:hasOriginalLength``, not `hasOriginalLength`. The bridge extractor grabs prefixed URIs; bare names are invisible to it.
2. **Inline code formatting.** Double-backticks in docstrings (`` ``dyn:X`` ``), single backticks in Markdown (`` `dyn:X` ``).
3. **Use the canonical prefix**: `dyn:`, `qudt:`, `qkdv:`, `unit:`, `gui:`, `dcat:`, `prov:`, `dc:`. Do not invent new short forms.
4. **Class vs property disambiguation**: use PascalCase for classes (``dyn:Specimen``), camelCase starting with a verb for properties (``dyn:hasOriginalLength``).
5. **If you must refer to an ontology term abstractly**, still write it in prefixed form once and then use plain English: "A ``dyn:Specimen`` (specimen) has a material."

---

## 5. Type Hints

- Every public function and method: full parameter + return type annotations.
- Private helpers: annotations encouraged but not required.
- Prefer `X | None` over `Optional[X]` (Python 3.10+ style; the project is 3.11+).
- Prefer concrete types over `Any`. If truly dynamic, use `object` and narrow inside.
- Complex signatures should use `typing.Protocol` or `typing.TypedDict` rather than bare `dict`.

Type hints feed the SCIP code indexer. Missing hints mean missing cross-references in `/kg callers`.

---

## 6. Quick Checklists

### Before committing a new Python file

- [ ] Module docstring with `Role`, `Ontology Terms` (if any), `Related Modules`
- [ ] Every public class has a class docstring with `Parameters`, `Attributes`
- [ ] Every public function has `Parameters`, `Returns`, `Raises` (if applicable)
- [ ] Type hints on all public signatures
- [ ] Ontology URIs cited in prefixed form

### Before committing a new module (directory)

- [ ] `README.md` present following the template
- [ ] One-line purpose under the title
- [ ] `Role in the Platform` written
- [ ] `Ontology Terms Used` lists all referenced URIs
- [ ] `Public API` matches what `__init__.py` exports
- [ ] `Dependencies` lists upstream + downstream
- [ ] `Usage` block runs as-is (copy-paste friendly)

### Before merging a refactor

- [ ] Moved / renamed symbols reflected in every README that referenced them
- [ ] Deprecated exports removed from `Public API` lists
- [ ] Run `/kg-rebuild all` and sanity-check `/kg summary` shows no drop in coverage

---

## 7. Tooling

Two skills automate the boilerplate:

- **`/write-readme <module-path>`** — drafts a `README.md` by reading `__init__.py`,
  scanning the module for ontology URIs, and filling the template. Asks you to
  write the `Role in the Platform` and `Notes / Gotchas` sections by hand.

- **`/write-docstrings <file-path>`** — scans a Python file for functions, classes,
  and methods missing docstrings. Drafts NumPy-style stubs with parameters
  and returns inferred from signatures. Asks you to fill in intent.

Both skills follow the standard defined above. They draft; you edit.

---

## 8. References

- [NumPy docstring standard](https://numpydoc.readthedocs.io/en/latest/format.html)
- [PEP 257 — Docstring Conventions](https://peps.python.org/pep-0257/)
- [PEP 484 — Type Hints](https://peps.python.org/pep-0484/)
- `tools/kg/README.md` — how the KG consumes these docs
- `.claude/agents/ontology-semantic-validator.md` — ontology annotation standard
