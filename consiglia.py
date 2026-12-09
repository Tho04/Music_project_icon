"""Suggerimenti spiegabili: brani dello stesso genere predetto dalle regole, vicini nelle feature.

La motivazione è la catena di regole attivate, non un punteggio opaco.
Il modulo è volutamente semplice: il cuore del progetto è il ragionamento sulla KB.
"""
import numpy as np

from ontologia import PROPRIETA_AUDIO
from regole import classifica, spiega


def _vettore(brano):
    v = [float(brano[f]) for f in PROPRIETA_AUDIO]
    v[0] /= 200.0  # scala il tempo in bpm per non dominare la distanza
    return np.array(v)


def suggerisci(seme, catalogo, onto, n=3):
    genere, trace = classifica(seme, onto)
    v_seme = _vettore(seme)
    candidati = []
    for b in catalogo:
        if b["track_id"] == seme["track_id"]:
            continue
        g, tr = classifica(b, onto)
        if g != genere:
            continue
        dist = float(np.linalg.norm(v_seme - _vettore(b)))
        candidati.append((dist, b, tr))
    candidati.sort(key=lambda x: x[0])
    suggerimenti = [
        {"track_id": b["track_id"], "distanza": round(d, 3), "motivazione": spiega(tr)}
        for d, b, tr in candidati[:n]
    ]
    return genere, spiega(trace), suggerimenti
