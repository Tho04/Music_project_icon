"""Esegue l'intera pipeline sul dataset Spotify e salva i risultati in output/."""
import json
import os

from consiglia import suggerisci
from dati import carica_dataset
from esperimento import (analisi_disaccordi, matrice_confusione_media, riepilogo,
                         valuta, valutazione_finale)
from split import separa
from ontologia import costruisci_ontologia, salva_ontologia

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

    print("\n3) CV esterna x3 ripetizioni, 5 fold, sul pool")
    risultati, soglie_fold = valuta(pool, onto)
    risultati.to_csv(f"{OUT}/risultati_per_fold.csv", index=False)
    with open(f"{OUT}/soglie_per_fold.json", "w", encoding="utf-8") as fh:
        json.dump(soglie_fold, fh, indent=2)
    if soglie_fold:
        print("   soglie tarate (fold 1):", soglie_fold[0])
    tab = riepilogo(risultati)
    tab.to_csv(f"{OUT}/riepilogo.csv")
    print(tab.to_string())

    print("\n3b) Matrice di confusione media sulla CV (recall sulla diagonale)")
    for nome, (conteggi, norm) in matrice_confusione_media(pool, onto).items():
        print(f"   {nome}:")
        print(norm.to_string())
        norm.to_csv(f"{OUT}/matrice_{nome.split(' ')[0].lower()}_norm.csv")
        conteggi.to_csv(f"{OUT}/matrice_{nome.split(' ')[0].lower()}_conteggi.csv")

    print("\n4) Disaccordi regole (base) vs Random Forest, sul pool")
    dis = analisi_disaccordi(pool, onto)
    dis.to_csv(f"{OUT}/disaccordi.csv", index=False)
    if len(dis):
        print(dis[["track_id", "vero", "regole", "random_forest",
                   "motivazione_regole"]].to_string(index=False))

    print("\n5) Valutazione FINALE sul test chiuso (eseguita una sola volta)")
    fin, soglie_finali = valutazione_finale(pool, finale, onto)
    fin.to_csv(f"{OUT}/risultati_finali.csv", index=False)
    with open(f"{OUT}/soglie_finali.json", "w", encoding="utf-8") as fh:
        json.dump(soglie_finali, fh, indent=2)
    print(fin.drop(columns=["fold"]).round(3).to_string(index=False))

    print("\n6) Suggerimento spiegabile (dal pool)")
    seme = pool.iloc[0].to_dict()
    genere, motiv, sugg = suggerisci(seme, pool.to_dict("records"), onto)
    print(f"   seme {seme['track_id']} (vero: {seme['genere_vero']}) -> predetto: {genere}")
    print(f"   motivazione: {motiv}")
    for s in sugg:
        print(f"   - {s['track_id']} distanza={s['distanza']}: {s['motivazione']}")


if __name__ == "__main__":
    main()
