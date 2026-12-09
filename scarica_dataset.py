"""Esporta il dataset Spotify (maharshipandya) in un CSV pronto per il progetto.

Eseguire SUL TUO computer (la sandbox non raggiunge Hugging Face):
    pip install datasets pandas
    python scarica_dataset.py

Output: spotify_generi.csv nella cartella corrente, da caricare nella sessione.
Lo script stampa anche i generi disponibili: controlla che i sette generi scelti
siano presenti e, se non lo sono, modifica GENERI_SCELTI.
"""
import pandas as pd
from datasets import load_dataset

# Generi del dataset corrispondenti alle classi dell'ontologia.
# Verifica i nomi esatti stampati dallo script.
GENERI_SCELTI = ["rock", "pop", "jazz", "classical", "hip-hop", "house", "ambient"]

COLONNE = [
    "track_id", "track_name", "artists", "track_genre",
    "tempo", "energy", "valence", "danceability",
    "acousticness", "instrumentalness",
]


def main():
    ds = load_dataset("maharshipandya/spotify-tracks-dataset", split="train")
    df = ds.to_pandas()

    print(f"Brani totali: {len(df)}")
    print(f"Generi disponibili: {df['track_genre'].nunique()}")

    mancanti = [g for g in GENERI_SCELTI if g not in set(df["track_genre"])]
    if mancanti:
        print(f"ATTENZIONE generi non trovati, correggi GENERI_SCELTI: {mancanti}")
        print("Esempi di nomi disponibili:", sorted(df["track_genre"].unique())[:40])
        return

    out = df[df["track_genre"].isin(GENERI_SCELTI)][COLONNE].drop_duplicates("track_id")
    out = out.reset_index(drop=True)
    print("\nBrani per genere scelto:")
    print(out["track_genre"].value_counts().to_string())

    out.to_csv("spotify_generi.csv", index=False)
    print(f"\nSalvato spotify_generi.csv con {len(out)} brani.")


if __name__ == "__main__":
    main()
