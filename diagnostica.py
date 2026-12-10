"""Diagnostica dei modelli: learning curves e importanza delle feature.

Le learning curves usano solo il pool. La permutation importance è calcolata su un
hold-out del pool (20%), mai sul test finale.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split

from confronto import matrice_con_kb
from modelli import COLONNE_INPUT, pipeline
from ontologia import costruisci_ontologia


def learning_curves(pool, out_png, out_csv, onto=None):
    onto = onto or costruisci_ontologia()
    y = pool["genere_vero"].to_numpy()
    X_base = pool[COLONNE_INPUT].reset_index(drop=True)
    X_kb = matrice_con_kb(pool, onto)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    dimensioni = np.linspace(0.1, 1.0, 6)
    righe = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for nome, X in [("Random Forest", X_base), ("Random Forest + KB", X_kb)]:
        model = pipeline(RandomForestClassifier(n_estimators=200, random_state=0))
        n, tr_sc, te_sc = learning_curve(model, X, y, train_sizes=dimensioni, cv=cv,
                                         scoring="accuracy", n_jobs=1)
        for i, n_i in enumerate(n):
            righe.append({"modello": nome, "n_train": int(n_i),
                          "train_acc": tr_sc[i].mean(), "cv_acc": te_sc[i].mean(),
                          "cv_sd": te_sc[i].std()})
        ax.errorbar(n, te_sc.mean(axis=1), yerr=te_sc.std(axis=1), marker="o",
                    capsize=3, label=f"{nome} (CV)")
    ax.set_xlabel("Brani di training")
    ax.set_ylabel("Accuratezza")
    ax.set_title("Learning curve sul pool di sviluppo")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    pd.DataFrame(righe).round(4).to_csv(out_csv, index=False)


def importanza_feature(pool, out_png, out_csv, onto=None, seed=0):
    """Permutation importance della Random Forest BASE+KB su hold-out del pool."""
    onto = onto or costruisci_ontologia()
    X = matrice_con_kb(pool, onto)
    y = pool["genere_vero"].to_numpy()
    tr, te = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=seed)
    rf = pipeline(RandomForestClassifier(n_estimators=200, random_state=0))
    rf.fit(X.iloc[tr], y[tr])
    res = permutation_importance(rf, X.iloc[te], y[te], n_repeats=10,
                                 random_state=seed, scoring="accuracy", n_jobs=1)
    imp = pd.DataFrame({"feature": X.columns, "importanza_media": res.importances_mean,
                        "sd": res.importances_std}).sort_values("importanza_media",
                                                                ascending=False)
    imp.round(4).to_csv(out_csv, index=False)

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importanza_media"], xerr=top["sd"], color="#4a6fa5")
    ax.set_xlabel("Calo di accuratezza alla permutazione")
    ax.set_title("Importanza delle feature (Random Forest + KB, hold-out del pool)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    return imp
