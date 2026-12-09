"""Separazione fissa del test finale.

Il 20% stratificato viene messo da parte e NON va usato per analisi degli errori,
revisione delle regole o scelta di iperparametri. Viene valutato una sola volta,
alla fine. Il restante 80% è il pool di sviluppo (CV annidata e analisi degli errori).
"""
from sklearn.model_selection import train_test_split

SEED_SPLIT = 0


def separa(df):
    pool, finale = train_test_split(
        df, test_size=0.2, stratify=df["genere_vero"], random_state=SEED_SPLIT
    )
    return pool.reset_index(drop=True), finale.reset_index(drop=True)
