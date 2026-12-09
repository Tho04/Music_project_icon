"""Ontologia leggera (OWL, via owlready2) del dominio musicale.

Vocabolario: brani, generi con gerarchia di sottoclassi (Elettronica -> House,
Ambient) e proprietà audio. Il motore di regole usa la gerarchia (issubclass)
per dedurre a quali generi foglia si applica una conclusione.
"""
from functools import lru_cache

from owlready2 import DataProperty, FunctionalProperty, ObjectProperty, Thing, get_ontology

IRI = "http://example.org/musica-generi.owl"

# Classi foglia: il target della classificazione.
GENERI_TARGET = ["Rock", "Pop", "Jazz", "Classica", "HipHop", "House", "Ambient"]

PROPRIETA_AUDIO = [
    "tempo_bpm",
    "energia",
    "valenza",
    "danzabilita",
    "acusticita",
    "strumentalita",
    "parlato",
]


@lru_cache(maxsize=1)
def costruisci_ontologia():
    """Crea (una sola volta per processo) l'ontologia e la restituisce."""
    onto = get_ontology(IRI)
    with onto:
        class Brano(Thing):
            pass

        class Genere(Thing):
            pass

        class Rock(Genere):
            pass

        class Pop(Genere):
            pass

        class Jazz(Genere):
            pass

        class Classica(Genere):
            pass

        class HipHop(Genere):
            pass

        class Elettronica(Genere):
            pass

        class House(Elettronica):
            pass

        class Ambient(Elettronica):
            pass

        class ha_genere(ObjectProperty, FunctionalProperty):
            domain = [Brano]
            range = [Genere]

        class tempo_bpm(DataProperty, FunctionalProperty):
            domain = [Brano]
            range = [float]

        class energia(DataProperty, FunctionalProperty):
            domain = [Brano]
            range = [float]

        class valenza(DataProperty, FunctionalProperty):
            domain = [Brano]
            range = [float]

        class danzabilita(DataProperty, FunctionalProperty):
            domain = [Brano]
            range = [float]

        class acusticita(DataProperty, FunctionalProperty):
            domain = [Brano]
            range = [float]

        class strumentalita(DataProperty, FunctionalProperty):
            domain = [Brano]
            range = [float]

        class parlato(DataProperty, FunctionalProperty):
            domain = [Brano]
            range = [float]

    return onto


def salva_ontologia(percorso):
    """Salva l'ontologia in RDF/XML (apribile con Protégé)."""
    costruisci_ontologia().save(file=percorso, format="rdfxml")
