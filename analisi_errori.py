"""Analisi degli errori delle regole sul POOL DI SVILUPPO (mai sul test finale).

Mostra: matrice di confusione, recall per classe, quota di brani senza nessuna regola
attivata (copertura) e, per ogni classe, le feature medie dei brani classificati male.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from dati import carica_dataset
from ontologia import GENERI_TARGET, costruisci_ontologia
from regole import SOGLIE_BASE, attivazioni, predici
from split import separa
from modelli import COLONNE_INPUT


def main():
    onto = costruisci_ontologia()
    df = carica_dataset()
    pool, _finale = separa(df)
    y = pool["genere_vero"].to_numpy()
    p = predici(pool, SOGLIE_BASE, onto)

    print(f"Pool di sviluppo: {len(pool)} brani (test finale escluso)\n")
    cm = confusion_matrix(y, p, labels=GENERI_TARGET)
    print("Matrice di confusione (righe = vero, colonne = predetto):")
    print(pd.DataFrame(cm, index=GENERI_TARGET, columns=GENERI_TARGET).to_string())

    recall = np.diag(cm) / cm.sum(axis=1)
    print("\nRecall per classe:")
    print(pd.Series(recall, index=GENERI_TARGET).round(3).to_string())

    A = attivazioni(pool, SOGLIE_BASE)
    copertura = A.any(axis=1).mean()
    print(f"\nCopertura (almeno una regola attiva): {copertura:.1%}")
    print(pd.Series(pool.assign(cop=A.any(axis=1))
                    .groupby("genere_vero")["cop"].mean()).round(3).to_string())

    sbagliati = pool[y != p].assign(predetto=p[y != p])
    print("\nFeature medie: corretti vs sbagliati, per classe vera")
    rows = []
    for g in GENERI_TARGET:
        corr = pool[(y == g) & (p == g)][COLONNE_INPUT].mean()
        err = sbagliati[sbagliati["genere_vero"] == g][COLONNE_INPUT].mean()
        rows.append(pd.concat({"corretti": corr, "sbagliati": err}, axis=1).T.assign(classe=g))
    print(pd.concat(rows).round(2).to_string())


if __name__ == "__main__":
    main()
