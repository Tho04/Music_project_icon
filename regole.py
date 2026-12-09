"""Motore di regole spiegabile per il genere musicale, con soglie parametriche.

Ogni regola usa SOLO feature audio e propone un bersaglio: un genere foglia
(es. "House") oppure un genere astratto della KB (es. "Elettronica"). Un
bersaglio astratto distribuisce il peso ai sottogeneri foglia, usando la
gerarchia dell'ontologia.

Le soglie sono in SOGLIE_BASE, scritte a mano da conoscenza musicale generale.
esperimento.py le può tarare sul solo training di ogni fold. La stessa
definizione serve sia al singolo brano (classifica) sia al dataset (predici).
"""
import operator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ontologia import GENERI_TARGET, costruisci_ontologia

GENERE_DEFAULT = "Pop"
OPS = {">=": operator.ge, "<=": operator.le}


@dataclass(frozen=True)
class Regola:
    nome: str
    bersaglio: str
    peso: float
    descrizione: str
    clausole: tuple  # (feature, operatore, chiave della soglia nella regola)


REGOLE = (
    Regola("R1", "House", 2.0, "danzabilità e energia alte, poca acusticità, tempo da house",
           (("danzabilita", ">=", "danz_min"), ("energia", ">=", "energia_min"),
            ("acusticita", "<=", "acus_max"), ("tempo_bpm", ">=", "tempo_min"),
            ("tempo_bpm", "<=", "tempo_max"))),
    Regola("R2", "Ambient", 2.0, "energia bassa, forte strumentalità, poca danzabilità",
           (("energia", "<=", "energia_max"), ("strumentalita", ">=", "strum_min"),
            ("danzabilita", "<=", "danz_max"))),
    Regola("R3", "Classica", 2.0, "molta acusticità e strumentalità, quasi nessun parlato",
           (("acusticita", ">=", "acus_min"), ("strumentalita", ">=", "strum_min"),
            ("parlato", "<=", "parlato_max"))),
    Regola("R4", "HipHop", 2.0, "parlato marcato, danzabilità alta, voce presente",
           (("parlato", ">=", "parlato_min"), ("danzabilita", ">=", "danz_min"),
            ("strumentalita", "<=", "strum_max"))),
    Regola("R5", "Jazz", 1.0, "acusticità media, energia moderata, niente parlato",
           (("acusticita", ">=", "acus_min"), ("strumentalita", ">=", "strum_min"),
            ("parlato", "<=", "parlato_max"), ("energia", ">=", "energia_min"),
            ("energia", "<=", "energia_max"))),
    Regola("R6", "Pop", 1.0, "valenza e danzabilità alte, voce presente, poca acusticità",
           (("valenza", ">=", "valenza_min"), ("danzabilita", ">=", "danz_min"),
            ("parlato", "<=", "parlato_max"), ("acusticita", "<=", "acus_max"),
            ("strumentalita", "<=", "strum_max"))),
    Regola("R7", "Rock", 1.0, "energia alta, poca acusticità, danzabilità non alta",
           (("energia", ">=", "energia_min"), ("acusticita", "<=", "acus_max"),
            ("danzabilita", "<=", "danz_max"), ("strumentalita", "<=", "strum_max"))),
    Regola("R8", "Elettronica", 1.0, "tratti elettronici generici (bersaglio astratto della KB)",
           (("danzabilita", ">=", "danz_min"), ("energia", ">=", "energia_min"),
            ("acusticita", "<=", "acus_max"))),
    # Regole aggiunte dopo l'analisi degli errori sul pool (non sul test finale).
    Regola("R9", "Jazz", 1.0, "jazz cantato: acusticità alta, poca strumentalità, poco parlato",
           (("acusticita", ">=", "acus_min"), ("strumentalita", "<=", "strum_max"),
            ("parlato", "<=", "parlato_max"), ("energia", ">=", "energia_min"),
            ("energia", "<=", "energia_max"))),
    Regola("R10", "HipHop", 1.0, "parlato presente con energia e ritmo non bassi",
           (("parlato", ">=", "parlato_min"), ("energia", ">=", "energia_min"),
            ("danzabilita", ">=", "danz_min"))),
    Regola("R11", "Ambient", 1.0, "energia molto bassa, acusticità e strumentalità alte",
           (("energia", "<=", "energia_max"), ("acusticita", ">=", "acus_min"),
            ("strumentalita", ">=", "strum_min"))),
)

# Soglie iniziali per ogni regola. Le chiavi devono essere uniche dentro la regola.
SOGLIE_BASE = {
    "R1": dict(danz_min=0.7, energia_min=0.6, acus_max=0.2, tempo_min=118.0, tempo_max=132.0),
    "R2": dict(energia_max=0.35, strum_min=0.5, danz_max=0.4),
    "R3": dict(acus_min=0.7, strum_min=0.6, parlato_max=0.05),
    "R4": dict(parlato_min=0.33, danz_min=0.6, strum_max=0.1),
    "R5": dict(acus_min=0.4, strum_min=0.2, parlato_max=0.06, energia_min=0.25, energia_max=0.65),
    "R6": dict(valenza_min=0.5, danz_min=0.6, parlato_max=0.05, acus_max=0.4, strum_max=0.1),
    "R7": dict(energia_min=0.7, acus_max=0.3, danz_max=0.6, strum_max=0.5),
    "R8": dict(danz_min=0.6, energia_min=0.5, acus_max=0.2),
    "R9": dict(acus_min=0.5, strum_max=0.3, parlato_max=0.08, energia_min=0.2, energia_max=0.6),
    "R10": dict(parlato_min=0.2, energia_min=0.4, danz_min=0.5),
    "R11": dict(energia_max=0.2, acus_min=0.5, strum_min=0.4),
}


def _clausole_vere(f, clausole, s):
    """Congiunzione delle clausole. f: dict di scalari oppure DataFrame."""
    ris = True
    for feat, op, chiave in clausole:
        ris = ris & OPS[op](f[feat], s[chiave])
    return ris


def attivazioni(f, soglie):
    """Matrice booleana (N, R): quali regole scattano per ogni riga."""
    colonne = [_clausole_vere(f, r.clausole, soglie[r.nome]) for r in REGOLE]
    if isinstance(f, pd.DataFrame):
        return np.column_stack([np.asarray(c, dtype=bool) for c in colonne])
    return np.array([[bool(c) for c in colonne]])


def matrice_pesi(onto):
    """W (R, K): peso di ogni regola verso ciascun genere foglia, via gerarchia KB."""
    foglie = [getattr(onto, n) for n in GENERI_TARGET]
    W = np.zeros((len(REGOLE), len(GENERI_TARGET)))
    for i, r in enumerate(REGOLE):
        bersaglio = getattr(onto, r.bersaglio)
        idx = [k for k, leaf in enumerate(foglie) if issubclass(leaf, bersaglio)]
        for k in idx:
            W[i, k] = r.peso / len(idx)
    return W


def predici(df, soglie, onto=None):
    """Genere predetto per ogni riga del DataFrame, in forma vettoriale."""
    onto = onto or costruisci_ontologia()
    S = attivazioni(df, soglie).astype(float) @ matrice_pesi(onto)
    idx = S.argmax(axis=1)
    idx = np.where(S.sum(axis=1) > 0, idx, GENERI_TARGET.index(GENERE_DEFAULT))
    return np.array(GENERI_TARGET)[idx]


def classifica(brano, onto=None, soglie=None):
    """Restituisce (genere_predetto, regole_attivate_a_favore_del_genere).

    Se nessuna regola scatta, restituisce il genere di default con lista vuota.
    In caso di parità vince il genere che compare prima in GENERI_TARGET.
    """
    onto = onto or costruisci_ontologia()
    soglie = soglie or SOGLIE_BASE
    A = attivazioni(brano, soglie)[0]
    W = matrice_pesi(onto)
    S = A.astype(float) @ W
    if S.sum() == 0:
        return GENERE_DEFAULT, []
    k = int(S.argmax())
    trace = [r for i, r in enumerate(REGOLE) if A[i] and W[i, k] > 0]
    return GENERI_TARGET[k], trace


def spiega(trace):
    if not trace:
        return f"nessuna regola attivata: genere di default ({GENERE_DEFAULT})"
    return "; ".join(f"{r.nome} ({r.descrizione})" for r in trace)
