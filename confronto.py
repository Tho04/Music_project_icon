"""Confronto completo: regole, modelli BASE, modelli BASE+KB e rete bayesiana.

BASE+KB: alle feature audio si aggiungono le uscite della KB (punteggio di ogni genere
dalle regole di base, e le regole attivate). Queste uscite non dipendono dalle etichette,
quindi non introducono leakage. Le soglie di base sono fisse.

La rete bayesiana impara discretizzazione, struttura e parametri SOLO sul training del fold.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)

import bayes
from esperimento import _riga, tara_soglie
from modelli import COLONNE_INPUT, modelli_candidati, pipeline
from ontologia import GENERI_TARGET, costruisci_ontologia
from regole import REGOLE, SOGLIE_BASE, attivazioni, matrice_pesi, predici


def caratteristiche_kb(df, onto=None):
    """Uscite simboliche della KB come feature numeriche (soglie di base, nessuna etichetta)."""
    onto = onto or costruisci_ontologia()
    A = attivazioni(df, SOGLIE_BASE).astype(float)
    S = A @ matrice_pesi(onto)
    cols = {}
    for i, r in enumerate(REGOLE):
        cols[f"kb_att_{r.nome}"] = A[:, i]
    for k, g in enumerate(GENERI_TARGET):
        cols[f"kb_score_{g}"] = S[:, k]
    return pd.DataFrame(cols, index=df.index)


def matrice_con_kb(df, onto=None):
    """Feature BASE + KB, in un unico DataFrame con indice allineato a df."""
    base = df[COLONNE_INPUT].reset_index(drop=True)
    kb = caratteristiche_kb(df, onto).reset_index(drop=True)
    return pd.concat([base, kb], axis=1)


def _ml(nome, est, griglia, X_tr, y_tr, X_te, seed):
    gs = GridSearchCV(pipeline(est), griglia,
                      cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                      scoring="f1_macro")
    gs.fit(X_tr, y_tr)
    return gs.predict(X_te)


def valuta_completa(pool, onto=None, k=5, ripetizioni=3, seed=0):
    onto = onto or costruisci_ontologia()
    y = pool["genere_vero"].to_numpy()
    X_base = pool[COLONNE_INPUT].reset_index(drop=True)
    X_kb = matrice_con_kb(pool, onto)
    pred_base = predici(pool, SOGLIE_BASE, onto)

    rskf = RepeatedStratifiedKFold(n_splits=k, n_repeats=ripetizioni, random_state=seed)
    righe, soglie_per_fold = [], []
    for fold, (tr, te) in enumerate(rskf.split(X_base, y)):
        yt, pb = y[te], pred_base[te]
        righe.append(_riga("Regole (KB, base)", fold, yt, pb, 1.0))

        s_f = tara_soglie(pool.iloc[tr], onto)
        soglie_per_fold.append(s_f)
        pt = predici(pool.iloc[te], s_f, onto)
        righe.append(_riga("Regole (KB, tarate)", fold, yt, pt, np.nan))

        for nome, (est, griglia) in modelli_candidati().items():
            p = _ml(nome, est, griglia, X_base.iloc[tr], y[tr], X_base.iloc[te], seed)
            righe.append(_riga(nome, fold, yt, p, float(np.mean(p == pb))))
        for nome, (est, griglia) in modelli_candidati().items():
            p = _ml(nome, est, griglia, X_kb.iloc[tr], y[tr], X_kb.iloc[te], seed)
            righe.append(_riga(f"{nome} + KB", fold, yt, p, float(np.mean(p == pb))))

        modello, bordi = bayes.addestra(pool.iloc[tr])
        p = bayes.predici(modello, bordi, pool.iloc[te], GENERI_TARGET)
        righe.append(_riga("Rete bayesiana", fold, yt, p, float(np.mean(p == pb))))
    return pd.DataFrame(righe), soglie_per_fold


def valutazione_finale_completa(pool, finale, onto=None):
    """Una sola valutazione sul test chiuso, con tutto addestrato sul pool."""
    onto = onto or costruisci_ontologia()
    y_pool = pool["genere_vero"].to_numpy()
    y_fin = finale["genere_vero"].to_numpy()
    X_base_pool = pool[COLONNE_INPUT]
    X_base_fin = finale[COLONNE_INPUT]
    X_kb_pool = matrice_con_kb(pool, onto)
    X_kb_fin = matrice_con_kb(finale, onto)
    p_base = predici(finale, SOGLIE_BASE, onto)
    soglie = tara_soglie(pool, onto)
    p_tar = predici(finale, soglie, onto)

    righe = [
        _riga("Regole (KB, base)", "finale", y_fin, p_base, 1.0),
        _riga("Regole (KB, tarate sul pool)", "finale", y_fin, p_tar, np.nan),
    ]
    for nome, (est, griglia) in modelli_candidati().items():
        p = _ml(nome, est, griglia, X_base_pool, y_pool, X_base_fin, 0)
        righe.append(_riga(nome, "finale", y_fin, p, float(np.mean(p == p_base))))
    for nome, (est, griglia) in modelli_candidati().items():
        p = _ml(nome, est, griglia, X_kb_pool, y_pool, X_kb_fin, 0)
        righe.append(_riga(f"{nome} + KB", "finale", y_fin, p, float(np.mean(p == p_base))))
    modello, bordi = bayes.addestra(pool)
    p = bayes.predici(modello, bordi, finale, GENERI_TARGET)
    righe.append(_riga("Rete bayesiana", "finale", y_fin, p, float(np.mean(p == p_base))))
    return pd.DataFrame(righe), soglie


def riepilogo_completo(risultati):
    g = risultati.groupby("modello", sort=False)
    tab = pd.DataFrame({
        "accuracy_media": g["accuracy"].mean(),
        "accuracy_sd": g["accuracy"].std(),
        "macro_f1_media": g["macro_f1"].mean(),
        "macro_f1_sd": g["macro_f1"].std(),
        "accordo_con_regole_base": g["accordo_con_regole_base"].mean(),
    })
    return tab.round(3)
