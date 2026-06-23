"""
RDF namespace registry — binds prefixes and resolves prefixed URIs.

Role
----
Extracted from :mod:`dynamat.ontology.manager` for separation of
concerns.  Owns the canonical prefix → :class:`rdflib.Namespace` table
for the platform, binds those prefixes onto newly loaded graphs,
resolves prefixed URI strings (``'dyn:Specimen'``, ``'unit:MilliM'``)
into :class:`rdflib.URIRef` values, and extracts the inverse — the
local name fragment — via :meth:`NamespaceManager.extract_local_name`.
Every reader and writer in the platform relies on this single registry
rather than hand-rolling prefix resolution.

Ontology Terms
--------------
This module does not reference any specific class or property — it
registers the *prefixes* under which those URIs live.  Registered
families (``name : base URI``):

- ``dyn:`` — ``https://dynamat.utep.edu/ontology#``
- ``gui:`` — ``https://dynamat.utep.edu/ontology/gui#``
- ``qudt:`` — ``http://qudt.org/schema/qudt/``
- ``unit:`` — ``http://qudt.org/vocab/unit/``
- ``qkdv:`` — ``http://qudt.org/vocab/quantitykind/``
- ``sh:`` — ``http://www.w3.org/ns/shacl#``
- ``dc:`` — ``http://purl.org/dc/terms/``
- ``prov:`` — ``http://www.w3.org/ns/prov#``
- ``dce:`` — ``http://purl.org/dc/elements/1.1/``
- ``dqv:`` — ``http://www.w3.org/ns/dqv#``
- ``oa:`` — ``http://www.w3.org/ns/oa#``
- ``skos:`` — ``http://www.w3.org/2004/02/skos/core#``
- Plus the stdlib ``rdf:``, ``rdfs:``, ``owl:``, ``xsd:`` from
  :mod:`rdflib.namespace`.

Related Modules
---------------
- :mod:`dynamat.ontology.manager` — primary consumer; constructs the
  single platform-wide instance.
- :mod:`dynamat.ontology.query.sparql_executor` — injects the prefix
  block into SPARQL queries.
- :mod:`dynamat.ontology.query.domain_queries`,
  :mod:`dynamat.ontology.schema.gui_schema_builder` — resolve prefixed
  URIs via :meth:`NamespaceManager.resolve_prefixed_uri`.
"""

import logging
from typing import Dict, Optional

from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, OWL, XSD

logger = logging.getLogger(__name__)


#: Canonical base URI for the DynaMat ontology.  Single source of
#: truth — :meth:`NamespaceManager._setup_namespace_uris` constructs
#: ``self.DYN`` from this; downstream helpers that need the raw
#: string (e.g. URI-rewrite passes that can't instantiate a
#: NamespaceManager) read this module-level constant directly.
DYN_NAMESPACE_URI: str = "https://dynamat.utep.edu/ontology#"

#: Canonical base URI for the GUI annotation vocabulary
#: (constraints + form-display annotations, merged from the legacy
#: ``gui/constraints#`` namespace per commit ``cbe5b94``).
GUI_NAMESPACE_URI: str = "https://dynamat.utep.edu/ontology/gui#"

#: QUDT vocabulary base URIs.  Single-sourced here so both the instance
#: ``Namespace`` registry (``self.UNIT`` / ``self.QKDV``) and the pure
#: :meth:`NamespaceManager.normalize_qudt_uri` static helper expand
#: ``unit:`` / ``qkdv:`` prefixes off the same constant — the OM-free
#: base widgets that can't reach the instance registry stay in sync.
QUDT_SCHEMA_URI: str = "http://qudt.org/schema/qudt/"
UNIT_NAMESPACE_URI: str = "http://qudt.org/vocab/unit/"
QKDV_NAMESPACE_URI: str = "http://qudt.org/vocab/quantitykind/"


class NamespaceManager:
    """
    Registry of platform-wide RDF namespaces with binding and resolution helpers.

    Initialises a fixed set of DynaMat and external-vocabulary
    namespaces on construction.  Exposes each as a typed attribute
    (``DYN``, ``QUDT``, ``UNIT``, …) for direct use by callers building
    triples, and a prefix-keyed dict (``namespaces``) for generic
    lookup, prefix binding on graphs, and prefixed-URI resolution.

    Parameters
    ----------
    graph : rdflib.Graph, optional
        Optional graph to record as the default namespace source.  When
        set, :meth:`get_all_namespaces` merges the graph's live
        namespace bindings with the registry.  Does **not** bind
        prefixes onto the graph — call :meth:`setup_graph_namespaces`
        for that.

    Attributes
    ----------
    graph : rdflib.Graph or None
        The graph passed at construction (or ``None``).
    namespaces : dict[str, rdflib.Namespace]
        Prefix → Namespace registry; used by every lookup path.
    DYN, GUI, QUDT, UNIT, QKDV, SH, DC, PROV, DC_ELEMENTS, DQV, OA, SKOS : rdflib.Namespace
        Platform and external-vocabulary namespaces, exposed as
        attributes for ergonomic triple construction.

    See Also
    --------
    dynamat.ontology.manager.OntologyManager :
        Constructs the single platform-wide instance.
    """

    def __init__(self, graph: Optional[Graph] = None):
        self.graph = graph
        self._setup_namespace_uris()
        logger.info("Namespace manager initialized")

    def _setup_namespace_uris(self):
        """Populate the prefix → Namespace registry and mirror onto attributes."""
        # Core DynaMat namespace
        self.DYN = Namespace(DYN_NAMESPACE_URI)
        self.GUI = Namespace(GUI_NAMESPACE_URI)

        # External vocabularies
        self.QUDT = Namespace(QUDT_SCHEMA_URI)
        self.UNIT = Namespace(UNIT_NAMESPACE_URI)
        self.QKDV = Namespace(QKDV_NAMESPACE_URI)
        self.SH = Namespace("http://www.w3.org/ns/shacl#")
        self.DC = Namespace("http://purl.org/dc/terms/")
        self.PROV = Namespace("http://www.w3.org/ns/prov#")
        self.DC_ELEMENTS = Namespace("http://purl.org/dc/elements/1.1/")
        self.DQV = Namespace("http://www.w3.org/ns/dqv#")
        self.OA = Namespace("http://www.w3.org/ns/oa#")
        self.SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")

        # Store all namespaces
        self.namespaces = {
            'dyn': self.DYN,
            'gui': self.GUI,
            'qudt': self.QUDT,
            'unit': self.UNIT,
            'qkdv': self.QKDV,
            'sh': self.SH,
            'dc': self.DC,
            'prov': self.PROV,
            'dce': self.DC_ELEMENTS,
            'dqv': self.DQV,
            'oa': self.OA,
            'skos': self.SKOS,
            'rdf': RDF,
            'rdfs': RDFS,
            'owl': OWL,
            'xsd': XSD
        }

    def setup_graph_namespaces(self, graph: Graph):
        """
        Bind every registered prefix onto *graph*.

        Calls :meth:`rdflib.Graph.bind` for each prefix/namespace pair
        so subsequent serialisations emit short prefixed forms.  Safe
        to call more than once on the same graph.

        Parameters
        ----------
        graph : rdflib.Graph
            The graph to bind prefixes onto.
        """
        # Bind custom namespaces. ``override=True, replace=True`` forces our
        # canonical bindings to win against rdflib's auto-bound defaults
        # (which include e.g. ``dc → dcelements``); without these flags rdflib
        # silently renames our binding to ``dc1`` and downstream serializers
        # emit ``dc1:source`` instead of ``dc:source``.
        graph.bind("dyn", self.DYN, override=True, replace=True)
        graph.bind("gui", self.GUI, override=True, replace=True)
        graph.bind("qudt", self.QUDT, override=True, replace=True)
        graph.bind("unit", self.UNIT, override=True, replace=True)
        graph.bind("qkdv", self.QKDV, override=True, replace=True)
        graph.bind("sh", self.SH, override=True, replace=True)
        graph.bind("dc", self.DC, override=True, replace=True)
        graph.bind("prov", self.PROV, override=True, replace=True)
        graph.bind("dce", self.DC_ELEMENTS, override=True, replace=True)
        graph.bind("dqv", self.DQV, override=True, replace=True)
        graph.bind("oa", self.OA, override=True, replace=True)
        graph.bind("skos", self.SKOS, override=True, replace=True)

        # Bind standard namespaces
        graph.bind("rdf", RDF, override=True, replace=True)
        graph.bind("rdfs", RDFS, override=True, replace=True)
        graph.bind("owl", OWL, override=True, replace=True)
        graph.bind("xsd", XSD, override=True, replace=True)

        logger.debug("All namespaces bound to graph")

    def get_namespace(self, prefix: str) -> Namespace:
        """
        Look up a registered namespace by prefix.

        Parameters
        ----------
        prefix : str
            Namespace prefix (e.g. ``'dyn'``, ``'qudt'``).

        Returns
        -------
        rdflib.Namespace
            The namespace object.

        Raises
        ------
        KeyError
            If *prefix* is not registered.
        """
        if prefix not in self.namespaces:
            raise KeyError(f"Namespace prefix '{prefix}' not found")
        return self.namespaces[prefix]

    def get_all_namespaces(self) -> Dict[str, Namespace]:
        """
        Return a merged prefix → Namespace map.

        When a graph was supplied at construction, the graph's live
        namespace bindings are merged over the registry (graph wins on
        prefix collisions).  Otherwise returns a copy of the registry.

        Returns
        -------
        dict[str, rdflib.Namespace]
            Prefix → Namespace mapping.
        """
        if self.graph is not None:
            # Get namespaces from the actual ontology graph. Explicit ``is not
            # None`` check — ``rdflib.Graph.__bool__`` returns False on empty
            # graphs, so ``if self.graph:`` would silently skip the merge for
            # any graph supplied before its first triple was added.
            graph_namespaces = dict(self.graph.namespaces())
            # Combine with manually registered ones
            all_namespaces = {**self.namespaces, **graph_namespaces}
            return all_namespaces
        else:
            # Fallback to manually registered namespaces only
            return self.namespaces.copy()

    def get_dyn_namespace(self) -> Namespace:
        """Return the main ``dyn:`` namespace."""
        return self.DYN

    def get_qudt_namespace(self) -> Namespace:
        """Return the ``qudt:`` schema namespace."""
        return self.QUDT

    def get_unit_namespace(self) -> Namespace:
        """Return the ``unit:`` namespace."""
        return self.UNIT

    def get_quantity_kind_namespace(self) -> Namespace:
        """Return the ``qkdv:`` quantity-kind namespace."""
        return self.QKDV

    def get_shapes_namespace(self) -> Namespace:
        """Return the ``sh:`` SHACL namespace."""
        return self.SH

    def resolve_prefixed_uri(self, uri_string: str) -> URIRef:
        """
        Resolve a prefixed or full URI string to an ``rdflib.URIRef``.

        Full ``http(s)://`` URIs pass through unchanged.  Prefixed
        forms (``'dyn:Specimen'``, ``'unit:MilliM'``) expand via the
        registry; unknown prefixes fall through as opaque URIRefs.
        Bare local names (no colon, no scheme) default to ``dyn:``.

        Parameters
        ----------
        uri_string : str
            Full URI, ``prefix:local`` form, or bare local name.

        Returns
        -------
        rdflib.URIRef
            The resolved URI reference.
        """
        if uri_string.startswith("http"):
            return URIRef(uri_string)
        if ":" in uri_string:
            prefix, local = uri_string.split(":", 1)
            ns = self.namespaces.get(prefix)
            if ns is not None:
                return URIRef(ns[local])
            return URIRef(uri_string)
        return URIRef(self.DYN[uri_string])

    @staticmethod
    def extract_local_name(uri_string: str) -> str:
        """
        Inverse of :meth:`resolve_prefixed_uri` — return the local part of a URI.

        Handles the three URI shapes that circulate through the platform:
        full URIs with a ``#`` fragment (preferred form in DynaMat and
        QUDT), full path-style URIs, and prefixed short forms.

        Parameters
        ----------
        uri_string : str
            Any of: full URI ``'…#Local'`` or ``'…/Local'``, prefixed
            short form ``'prefix:Local'``, or a bare local name.

        Returns
        -------
        str
            The final fragment / local name.  Input with no separator
            is returned unchanged.

        Examples
        --------
        >>> NamespaceManager.extract_local_name(
        ...     "https://dynamat.utep.edu/ontology#Specimen"
        ... )
        'Specimen'
        >>> NamespaceManager.extract_local_name("dyn:Specimen")
        'Specimen'
        >>> NamespaceManager.extract_local_name("unit:MilliM")
        'MilliM'
        """
        if "#" in uri_string:
            return uri_string.rsplit("#", 1)[-1]
        if uri_string.startswith("http"):
            return uri_string.rsplit("/", 1)[-1]
        if ":" in uri_string:
            return uri_string.rsplit(":", 1)[-1]
        return uri_string

    @staticmethod
    def normalize_qudt_uri(uri: str) -> str:
        """Expand a prefixed ``unit:`` / ``qkdv:`` URI to full QUDT IRI form.

        Pure, instance-free counterpart to :meth:`resolve_prefixed_uri`
        for the QUDT measurement prefixes only — so the OM-free base
        widgets (:class:`QuantityValueWidget`,
        :class:`BoundsQuantityValueWidget`, the raw-data loader) that
        can't reach an instance registry share one expansion instead of
        each re-hardcoding the QUDT base URLs.  Bases come from the
        module-level :data:`UNIT_NAMESPACE_URI` / :data:`QKDV_NAMESPACE_URI`
        constants, the same values the instance ``self.UNIT`` / ``self.QKDV``
        namespaces are built from.

        Surrounding whitespace and wrapping quotes are stripped first
        (combo-box / TTL-literal inputs).  Full URIs, empty input, and
        any non-QUDT prefix (``dyn:``, bare names) pass through
        unchanged — matching the legacy per-widget behaviour exactly.

        Parameters
        ----------
        uri : str
            Prefixed (``'unit:MilliM'``), full, or empty URI string.

        Returns
        -------
        str
            ``'http://qudt.org/vocab/unit/MilliM'`` for ``unit:`` /
            ``qkdv:`` prefixes; the input (trimmed) otherwise; ``''`` for
            falsy input.

        Examples
        --------
        >>> NamespaceManager.normalize_qudt_uri("unit:MilliM")
        'http://qudt.org/vocab/unit/MilliM'
        >>> NamespaceManager.normalize_qudt_uri("qkdv:Length")
        'http://qudt.org/vocab/quantitykind/Length'
        >>> NamespaceManager.normalize_qudt_uri("dyn:Specimen")
        'dyn:Specimen'
        """
        if not uri:
            return ""
        uri = str(uri).strip().strip('"\'')
        if ":" in uri and not uri.startswith("http"):
            prefix, local = uri.split(":", 1)
            if prefix == "unit":
                return f"{UNIT_NAMESPACE_URI}{local}"
            if prefix == "qkdv":
                return f"{QKDV_NAMESPACE_URI}{local}"
        return uri

    @staticmethod
    def looks_like_uri(value: str) -> bool:
        """Return ``True`` when *value* has the shape of a full URI.

        Recognises full URI fragment form (``...#Local``) and full
        path-style URLs (``http://.../Local``) — the two shapes that
        can be wrapped directly in :class:`rdflib.URIRef`.  Does NOT
        match prefixed short forms (``prefix:Local``); those need
        :meth:`resolve_prefixed_uri` before they become URIRef-able.

        Centralises the ``'#' in s or '/' in s`` idiom that used to be
        hand-rolled in URI-vs-literal branches across the platform.

        Parameters
        ----------
        value : str
            String to test.  Empty / ``None`` returns ``False``.

        Returns
        -------
        bool
            ``True`` when *value* contains ``#`` or ``/``, else ``False``.

        Examples
        --------
        >>> NamespaceManager.looks_like_uri(
        ...     "https://dynamat.utep.edu/ontology#Specimen"
        ... )
        True
        >>> NamespaceManager.looks_like_uri("dyn:Specimen")
        False
        >>> NamespaceManager.looks_like_uri("A356")
        False
        """
        if not value:
            return False
        return "#" in value or "/" in value

    @staticmethod
    def uri_slug(name: str) -> str:
        """Build a URI-safe local-name slug from a free-form string.

        Replaces any non-alphanumeric character with an underscore and
        collapses repeated underscores so two filenames that differ
        only in punctuation don't collide on the URI local name.
        Falls back to ``"file"`` when the input slugifies to empty.

        Used to mint per-file ``dyn:AnalysisFile`` URI fragments from
        filesystem paths inside the calibration export pipeline (and
        the JC-PINN ensemble runner, which can't import from
        :mod:`gui.parsers` due to the GUI→models architectural
        boundary — this static method lives in the lower-level
        ontology layer that both can call).

        Parameters
        ----------
        name : str
            Free-form filename / label.

        Returns
        -------
        str
            Local-name slug.  Alphanumerics + underscores only;
            trimmed of leading / trailing underscores.

        Examples
        --------
        >>> NamespaceManager.uri_slug("epoch_metrics")
        'epoch_metrics'
        >>> NamespaceManager.uri_slug("per-test_metrics")
        'per_test_metrics'
        >>> NamespaceManager.uri_slug("checkpoint.final")
        'checkpoint_final'
        >>> NamespaceManager.uri_slug("---")
        'file'
        """
        import re
        cleaned = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        return cleaned or "file"
