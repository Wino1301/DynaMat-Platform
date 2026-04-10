"""Shared RDF namespace definitions for JC-PINN TTL writers."""

from rdflib import Graph, Namespace, XSD

DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
PROV = Namespace("http://www.w3.org/ns/prov#")
DQV = Namespace("http://www.w3.org/ns/dqv#")
DC = Namespace("http://purl.org/dc/terms/")
OWL = Namespace("http://www.w3.org/2002/07/owl#")


def bind_namespaces(g: Graph) -> None:
    """Bind all DynaMat RDF namespaces to a graph."""
    g.bind("dyn", DYN)
    g.bind("gui", GUI)
    g.bind("qudt", QUDT)
    g.bind("unit", UNIT)
    g.bind("qkdv", QKDV)
    g.bind("prov", PROV)
    g.bind("dqv", DQV)
    g.bind("dc", DC)
    g.bind("owl", OWL)
    g.bind("xsd", XSD)
