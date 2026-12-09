"""Confronto tra regole (KB) e modelli statistici con cross-validation annidata.

Per ogni fold esterno:
- le regole di base (SOGLIE_BASE) sono valutate sul test, senza nessun adattamento;
- le soglie vengono tarate SOLO sul training del fold (tara_soglie), poi valutate sul test;
- i modelli ML fanno il GridSearch interno sul training.
Così il test non influenza né le soglie né gli iperparametri.
"""
import copy

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)

from modelli import COLONNE_INPUT, modelli_candidati, pipeline
from ontologia import GENERI_TARGET, costruisci_ontologia
from regole import REGOLE, SOGLIE_BASE, classifica, predici, spiega

DELTA_RATIO = [-0.1, -0.05, 0.05, 0.1]
DELTA_TEMPO = [-10, -5, 5, 10]


def _limiti(chiave):
    return (50.0, 180.0) if "tempo" in chiave else (0.0, 1.0)


def _delta(chiave):
    return DELTA_TEMPO if "tempo" in chiave else DELTA_RATIO


def _punteggio(df_tr, y_tr, soglie, onto):
    p = predici(df_tr, soglie, onto)
    return f1_score(y_tr, p, average="macro", labels=GENERI_TARGET, zero_division=0)


def tara_soglie(df_tr, onto=None, passate=2):
    """Coordinate search sulle soglie, massimizzando il macro-F1 sul solo training."""
    onto = onto or costruisci_ontologia()
    y_tr = df_tr["genere_vero"].to_numpy()
    soglie = copy.deepcopy(SOGLIE_BASE)
    migliore = _punteggio(df_tr, y_tr, soglie, onto)
    for _ in range(passate):
        for r in REGOLE:
            for chiave in list(soglie[r.nome]):
                lo, hi = _limiti(chiave)
                v0 = soglie[r.nome][chiave]
                best_v, best_sc = v0, migliore
                for d in _delta(chiave):
                    nv = round(v0 + d, 4)
                    if not lo <= nv <= hi:
                        continue
                    prova = copy.deepcopy(soglie)
                    prova[r.nome][chiave] = nv
                    sc = _punteggio(df_tr, y_tr, prova, onto)
                    if sc > best_sc + 1e-9:
                        best_v, best_sc = nv, sc
                if best_v != v0:
                    soglie[r.nome][chiave] = best_v
                    migliore = best_sc
    return soglie


def _riga(modello, fold, yt, p, accordo):
    return {
        "modello": modello, "fold": fold,
        "accuracy": accuracy_score(yt, p),
        "macro_f1": f1_score(yt, p, average="macro", labels=GENERI_TARGET, zero_division=0),
        "accordo_con_regole_base": accordo,
    }


def valuta(df, onto=None, k=5, ripetizioni=3, seed=0, tara=True):
    onto = onto or costruisci_ontologia()
    X = df[COLONNE_INPUT]
    y = df["genere_vero"].to_numpy()
    pred_base = predici(df, SOGLIE_BASE, onto)

    rskf = RepeatedStratifiedKFold(n_splits=k, n_repeats=ripetizioni, random_state=seed)
    righe, soglie_per_fold = [], []
    for fold, (tr, te) in enumerate(rskf.split(X, y)):
        yt, pb = y[te], pred_base[te]
        righe.append(_riga("Regole (KB, base)", fold, yt, pb, 1.0))
        if tara:
            s_f = tara_soglie(df.iloc[tr], onto)
            soglie_per_fold.append(s_f)
            pt = predici(df.iloc[te], s_f, onto)
            righe.append(_riga("Regole (KB, tarate)", fold, yt, pt, np.nan))
        for nome, (stimatore, griglia) in modelli_candidati().items():
            gs = GridSearchCV(
                pipeline(stimatore), griglia,
                cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                scoring="f1_macro",
            )
            gs.fit(X.iloc[tr], y[tr])
            p = gs.predict(X.iloc[te])
            righe.append(_riga(nome, fold, yt, p, float(np.mean(p == pb))))
    return pd.DataFrame(righe), soglie_per_fold


def riepilogo(risultati):
    g = risultati.groupby("modello", sort=False)
    tab = pd.DataFrame({
        "accuracy_media": g["accuracy"].mean(),
        "accuracy_sd": g["accuracy"].std(),
        "macro_f1_media": g["macro_f1"].mean(),
        "macro_f1_sd": g["macro_f1"].std(),
        "accordo_con_regole_base": g["accordo_con_regole_base"].mean(),
    })
    return tab.round(3)


def analisi_disaccordi(df, onto=None, n=8, seed=0):
    """Hold-out 20%: casi in cui le regole di base e il Random Forest predicono generi diversi."""
    onto = onto or costruisci_ontologia()
    X = df[COLONNE_INPUT]
    y = df["genere_vero"].to_numpy()
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=seed)
    rf = pipeline(RandomForestClassifier(n_estimators=200, random_state=0))
    rf.fit(X.iloc[tr], y[tr])
    p_rf = rf.predict(X.iloc[te])

    righe = []
    for i, p in zip(te, p_rf):
        brano = df.iloc[i].to_dict()
        p_reg, trace = classifica(brano, onto)
        if p_reg != p:
            righe.append({
                "track_id": brano["track_id"], "vero": brano["genere_vero"],
                "regole": p_reg, "random_forest": p,
                "regole_corrette": p_reg == brano["genere_vero"],
                "rf_corretta": p == brano["genere_vero"],
                "motivazione_regole": spiega(trace),
            })
    dis = pd.DataFrame(righe)
    print(f"Disaccordi regole (base) vs Random Forest: {len(dis)} su {len(te)} casi di test")
    return dis.head(n)


def valutazione_finale(pool, finale, onto=None):
    """Valutazione UNA SOLA VOLTA sul test finale, con modelli e soglie addestrati sul pool."""
    onto = onto or costruisci_ontologia()
    X_pool, y_pool = pool[COLONNE_INPUT], pool["genere_vero"].to_numpy()
    X_fin, y_fin = finale[COLONNE_INPUT], finale["genere_vero"].to_numpy()
    p_base = predici(finale, SOGLIE_BASE, onto)
    soglie = tara_soglie(pool, onto)
    p_tar = predici(finale, soglie, onto)
    righe = [
        _riga("Regole (KB, base)", "finale", y_fin, p_base, 1.0),
        _riga("Regole (KB, tarate sul pool)", "finale", y_fin, p_tar, np.nan),
    ]
    for nome, (stimatore, griglia) in modelli_candidati().items():
        gs = GridSearchCV(pipeline(stimatore), griglia,
                          cv=StratifiedKFold(3, shuffle=True, random_state=0),
                          scoring="f1_macro")
        gs.fit(X_pool, y_pool)
        p = gs.predict(X_fin)
        righe.append(_riga(nome, "finale", y_fin, p, float(np.mean(p == p_base))))
    return pd.DataFrame(righe), soglie


def matrice_confusione_media(pool, onto=None, k=5, ripetizioni=3, seed=0):
    """Matrice di confusione media sulle stesse 15 partizioni della CV (solo regole base e RF).

    Restituisce: dict modello -> DataFrame con la media dei conteggi per fold, e
    la stessa matrice normalizzata per riga (recall per classe sulla diagonale).
    """
    onto = onto or costruisci_ontologia()
    X = pool[COLONNE_INPUT]
    y = pool["genere_vero"].to_numpy()
    pred_base = predici(pool, SOGLIE_BASE, onto)
    rskf = RepeatedStratifiedKFold(n_splits=k, n_repeats=ripetizioni, random_state=seed)
    acc = {"Regole (KB, base)": [], "Random Forest": []}
    for tr, te in rskf.split(X, y):
        acc["Regole (KB, base)"].append(
            confusion_matrix(y[te], pred_base[te], labels=GENERI_TARGET))
        stimatore, griglia = modelli_candidati()["Random Forest"]
        gs = GridSearchCV(pipeline(stimatore), griglia,
                          cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                          scoring="f1_macro")
        gs.fit(X.iloc[tr], y[tr])
        acc["Random Forest"].append(
            confusion_matrix(y[te], gs.predict(X.iloc[te]), labels=GENERI_TARGET))
    out = {}
    for nome, mats in acc.items():
        media = np.mean(mats, axis=0)
        conteggi = pd.DataFrame(media, index=GENERI_TARGET, columns=GENERI_TARGET).round(1)
        norm = conteggi.div(conteggi.sum(axis=1), axis=0).round(3)
        out[nome] = (conteggi, norm)
    return out
