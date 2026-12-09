"""Modelli statistici (scikit-learn) per il confronto con il motore di regole.

I modelli ricevono solo le feature audio: il genere NON è un input, altrimenti
il target leakerebbe nei dati di ingresso.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ontologia import PROPRIETA_AUDIO

COLONNE_INPUT = list(PROPRIETA_AUDIO)


def pipeline(modello):
    """Scala le feature e applica il modello; lo scaler viene rifittato in ogni fold."""
    return Pipeline([("scala", StandardScaler()), ("clf", modello)])


def modelli_candidati():
    """Nome -> (stimatore, griglia di iperparametri per GridSearchCV)."""
    return {
        "Regressione logistica": (
            LogisticRegression(max_iter=3000),
            {"clf__C": [0.1, 1, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=0),
            {"clf__max_depth": [4, 8, None]},
        ),
        "SVM (RBF)": (
            SVC(),
            {"clf__C": [0.5, 2, 8], "clf__gamma": ["scale"]},
        ),
    }
