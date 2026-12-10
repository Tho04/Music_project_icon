"""Esegue l'intera pipeline sul dataset Spotify e salva i risultati in output/."""
import json
import os

from confronto import riepilogo_completo, valuta_completa, valutazione_finale_completa
from consiglia import suggerisci
from dati import carica_dataset
from diagnostica import importanza_feature, learning_curves
from esperimento import analisi_disaccordi, matrice_confusione_media
from ontologia import costruisci_ontologia, salva_ontologia
from split import separa

OUT = "output"


def main():
    os.makedirs(OUT, exist_ok=True)

    print("1) Ontologia")
    onto = costruisci_ontologia()
    salva_ontologia(f"{OUT}/generi.owl")
    print(f"   classi: {sorted(c.name for c in onto.classes())}")

    print("\n2) Dataset Spotify (pulito)")
    df = carica_dataset()
    df.to_csv(f"{OUT}/dataset_pulito.csv", index=False)
    print(f"   brani: {len(df)}")
    print(df["genere_vero"].value_counts().to_string())

    pool, finale = separa(df)
    print(f"\n   pool di sviluppo: {len(pool)} | test finale (chiuso): {len(finale)}")

    print("\n3) CV esterna x3 ripetizioni, 5 fold, sul pool (BASE, BASE+KB, rete bayesiana)")
    risultati, soglie_fold = valuta_completa(pool, onto)
    risultati.to_csv(f"{OUT}/risultati_per_fold.csv", index=False)
    with open(f"{OUT}/soglie_per_fold.json", "w", encoding="utf-8") as fh:
        json.dump(soglie_fold, fh, indent=2)
    tab = riepilogo_completo(risultati)
    tab.to_csv(f"{OUT}/riepilogo.csv")
    print(tab.to_string())

    print("\n4) Matrice di confusione media sulla CV (regole base e Random Forest)")
    for nome, (conteggi, norm) in matrice_confusione_media(pool, onto).items():
        print(f"   {nome}:")
        print(norm.to_string())
        slug = nome.split(" ")[0].lower()
        norm.to_csv(f"{OUT}/matrice_{slug}_norm.csv")
        conteggi.to_csv(f"{OUT}/matrice_{slug}_conteggi.csv")

    print("\n5) Learning curves e importanza delle feature (solo pool)")
    learning_curves(pool, f"{OUT}/learning_curves.png", f"{OUT}/learning_curves.csv", onto)
    imp = importanza_feature(pool, f"{OUT}/importanza_feature.png",
                             f"{OUT}/importanza_feature.csv", onto)
    print(imp.round(4).head(10).to_string(index=False))

    print("\n6) Disaccordi regole (base) vs Random Forest, sul pool")
    dis = analisi_disaccordi(pool, onto)
    dis.to_csv(f"{OUT}/disaccordi.csv", index=False)

    print("\n7) Valutazione FINALE sul test chiuso (eseguita una sola volta)")
    fin, soglie_finali = valutazione_finale_completa(pool, finale, onto)
    fin.to_csv(f"{OUT}/risultati_finali.csv", index=False)
    with open(f"{OUT}/soglie_finali.json", "w", encoding="utf-8") as fh:
        json.dump(soglie_finali, fh, indent=2)
    print(fin.drop(columns=["fold"]).round(3).to_string(index=False))

    print("\n8) Suggerimento spiegabile (dal pool)")
    seme = pool.iloc[0].to_dict()
    genere, motiv, sugg = suggerisci(seme, pool.to_dict("records"), onto)
    print(f"   seme {seme['track_id']} (vero: {seme['genere_vero']}) -> predetto: {genere}")
    print(f"   motivazione: {motiv}")
    for s in sugg:
        print(f"   - {s['track_id']} distanza={s['distanza']}: {s['motivazione']}")


if __name__ == "__main__":
    main()
