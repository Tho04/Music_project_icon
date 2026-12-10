"""Rete bayesiana discreta: structure learning + inferenza sul genere.

Tutto ciò che dipende dai dati (cut-point della discretizzazione, struttura, parametri)
viene appreso SOLO sul training del fold. Il test riceve solo le evidenze e
l'inferenza usa il modello già addestrato.
"""
import numpy as np
import pandas as pd

from modelli import COLONNE_INPUT

try:
    from pgmpy.models import DiscreteBayesianNetwork as BN
except ImportError:  # pgmpy < 1.0
    from pgmpy.models import BayesianNetwork as BN
from pgmpy.estimators import HillClimbSearch
from pgmpy.inference import VariableElimination

try:
    from pgmpy.parameter_estimator import DiscreteBayesianEstimator
except ImportError:  # versioni precedenti
    from pgmpy.estimators import BayesianEstimator as DiscreteBayesianEstimator

TARGET = "genere_vero"
ETICHETTE = ["basso", "medio", "alto"]


def fit_discretizzatore(df_tr, n_bins=3):
    """Cut-point per quantili calcolati sul solo training."""
    bordi = {}
    for c in COLONNE_INPUT:
        q = np.quantile(df_tr[c].to_numpy(), np.linspace(0, 1, n_bins + 1)[1:-1])
        bordi[c] = np.unique(q)
    return bordi


def discretizza(df, bordi):
    out = pd.DataFrame(index=df.index)
    for c in COLONNE_INPUT:
        out[c] = pd.cut(df[c], bins=np.concatenate([[-np.inf], bordi[c], [np.inf]]),
                        labels=ETICHETTE[: len(bordi[c]) + 1]).astype(str)
    return out


def struttura_appresa(dati_disc, max_parents=2):
    """Hill climbing con score BIC, sulle variabili discrete incluso il genere."""
    hc = HillClimbSearch(dati_disc)
    return hc.estimate(scoring_method="bic-d", max_indegree=max_parents,
                       show_progress=False)


def addestra(df_tr, bordi=None):
    """Restituisce (modello, bordi). Struttura e parametri stimati sul solo df_tr."""
    bordi = bordi or fit_discretizzatore(df_tr)
    dati = discretizza(df_tr, bordi)
    dati[TARGET] = df_tr[TARGET].to_numpy()
    struttura = struttura_appresa(dati)
    modello = BN(ebunch=list(struttura.edges()))
    for nodo in dati.columns:
        if nodo not in modello.nodes():
            modello.add_node(nodo)
    modello.fit(dati, estimator=DiscreteBayesianEstimator(prior_type="BDeu"))
    return modello, bordi


def predici(modello, bordi, df_te, classi):
    """Genere a massima probabilità a posteriori, per ogni riga di df_te."""
    inf = VariableElimination(modello)
    disc = discretizza(df_te, bordi)
    preds = []
    for _, riga in disc.iterrows():
        ev = {c: riga[c] for c in COLONNE_INPUT if c in modello.nodes()}
        q = inf.query(variables=[TARGET], evidence=ev, show_progress=False)
        stati = list(q.state_names[TARGET])
        preds.append(stati[int(np.argmax(q.values))])
    return np.array(preds)
