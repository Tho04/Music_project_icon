"""Caricamento e pulizia del dataset Spotify (maharshipandya/spotify-tracks-dataset).

Passi:
1. tiene solo i sette generi corrispondenti alle classi dell'ontologia;
2. scarta i brani presenti sotto più di uno dei sette generi (etichetta ambigua);
3. scarta i brani con tempo non valido (0 bpm);
4. rinomina le colonne con i nomi dell'ontologia e rimuove i duplicati.
"""
import pandas as pd

from ontologia import PROPRIETA_AUDIO

MAPPA_GENERI = {
    "rock": "Rock",
    "pop": "Pop",
    "jazz": "Jazz",
    "classical": "Classica",
    "hip-hop": "HipHop",
    "house": "House",
    "ambient": "Ambient",
}

RINOMINA = {
    "tempo": "tempo_bpm",
    "energy": "energia",
    "valence": "valenza",
    "danceability": "danzabilita",
    "acousticness": "acusticita",
    "instrumentalness": "strumentalita",
    "speechiness": "parlato",
}


def carica_dataset(percorso="data/dataset_raw.csv"):
    """Restituisce un DataFrame con colonne: track_id, genere_vero, feature audio."""
    raw = pd.read_csv(percorso)
    richieste = ["track_id", "track_genre", "tempo", *RINOMINA.keys()]
    mancanti = [c for c in richieste if c not in raw.columns]
    if mancanti:
        raise ValueError(f"Colonne mancanti: {mancanti}")

    s = raw[raw["track_genre"].isin(MAPPA_GENERI)].copy()

    generi_per_brano = s.groupby("track_id")["track_genre"].nunique()
    ambigui = generi_per_brano[generi_per_brano > 1].index
    s = s[~s["track_id"].isin(ambigui)]
    s = s[s["tempo"] > 0]

    s = s.drop_duplicates("track_id")
    out = pd.DataFrame({
        "track_id": s["track_id"].to_numpy(),
        "genere_vero": s["track_genre"].map(MAPPA_GENERI).to_numpy(),
    })
    for colonna_csv, nome in RINOMINA.items():
        out[nome] = s[colonna_csv].to_numpy()
    out = out[["track_id", "genere_vero", *PROPRIETA_AUDIO]].reset_index(drop=True)
    return out
