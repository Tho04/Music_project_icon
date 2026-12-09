# Classificazione di generi musicali: KB + regole vs modelli statistici

Progetto ICon. Un sistema che predice il genere di un brano da feature audio, con
una knowledge base (ontologia OWL e regole spiegabili) confrontata con modelli di
machine learning.

## Dati

Dataset `maharshipandya/spotify-tracks-dataset` (licenza BSD), 114 000 brani.
Usiamo sette generi, uno per classe dell'ontologia: Rock, Pop, Jazz, Classica,
HipHop, House, Ambient. Pulizia: si scartano i brani presenti in più generi scelti
(etichetta ambigua) e quelli con tempo nullo. Restano 6 547 brani.

Il file `data/dataset_raw.csv` non è incluso nello zip per dimensione: va messo in `data/`.

## Struttura

| File | Ruolo | Tema ICon |
|---|---|---|
| `ontologia.py` | Ontologia OWL (owlready2): generi con gerarchia (Elettronica → House, Ambient) | Rappresentazione |
| `regole.py` | Otto regole su feature audio; un bersaglio astratto (Elettronica) si distribuisce ai sottogeneri via KB | Ragionamento |
| `modelli.py` | Regressione logistica, Random Forest, SVM su sole feature audio | Apprendimento |
| `esperimento.py` | CV esterna ripetuta (5 fold × 3) + GridSearch interno; media ± sd; disaccordi | Valutazione |
| `consiglia.py` | Brani dello stesso genere predetto, motivati dalle regole | Spiegabilità |
| `dati.py` | Caricamento e pulizia del dataset | Dati |
| `scarica_dataset.py` | Esporta un sottoinsieme in CSV (eseguito in locale) | Dati |
| `split.py` | Separazione fissa del test finale | |
| `analisi_errori.py` | Matrice di confusione, recall e copertura sul solo pool | |
| `test_regole.py` | 10 test unitari su ontologia, regole e coerenza vettoriale | |

## Esecuzione

```bash
pip install owlready2 scikit-learn pandas numpy
python -m unittest test_regole -v
python main.py
```

## Protocollo

1. Il 20% stratificato (1 310 brani) è messo da parte come **test finale** e valutato una sola volta.
2. Il restante 80% (5 237 brani) è il **pool di sviluppo**: analisi degli errori, revisione delle regole, CV esterna 5 fold × 3 ripetizioni con taratura delle soglie per fold (solo sul training) e GridSearch interno.
3. Le soglie finali sono tarate sull'intero pool; modelli e soglie vengono poi valutati sul test finale.

## Risultati

Pool (CV, media ± sd sui 15 fold):

| Modello | Accuracy | Macro-F1 |
|---|---|---|
| Random Forest | 0.719 ± 0.011 | 0.716 ± 0.011 |
| SVM (RBF) | 0.622 ± 0.011 | 0.613 ± 0.012 |
| Regressione logistica | 0.550 ± 0.014 | 0.538 ± 0.014 |
| Regole (KB), tarate per fold | 0.475 ± 0.015 | 0.477 ± 0.017 |
| Regole (KB), soglie di base | 0.378 ± 0.016 | 0.376 ± 0.017 |

Test finale (1 310 brani, valutazione unica):

| Modello | Accuracy | Macro-F1 |
|---|---|---|
| Random Forest | 0.734 | 0.730 |
| SVM (RBF) | 0.644 | 0.636 |
| Regressione logistica | 0.563 | 0.555 |
| Regole (KB), tarate sul pool | 0.466 | 0.466 |
| Regole (KB), soglie di base | 0.365 | 0.365 |

Le regole sono state rivedute dopo l'analisi degli errori sul pool: tre regole aggiunte
hanno portato la copertura dal 54% al 73%. Il test finale è coerente con la CV, quindi la
revisione non si è adattata al test. Le regole restano sotto i modelli: Classica e Ambient
sono confuse perché le feature audio non le separano bene, e le regole usano soglie rigide.

## Matrice di confusione media (CV sul pool, recall sulla diagonale)

Random Forest: la classe più difficile è Classica, con recall 0.689; il 18,5% dei brani
classici è predetto come Ambient, e il 13,4% degli Ambient come Classica. Le regole di base
mostrano lo stesso schema in modo più marcato (42% dei Classica predetti come Ambient). Le
file `output/matrice_*_norm.csv` e `output/matrice_*_conteggi.csv` contengono i valori completi.

## Limiti da dichiarare

- Le soglie sono tarate **solo sul training di ogni fold** o sul pool, mai sul test finale.
- Le regole sono state modificate dopo l'analisi degli errori sul pool: il test finale è rimasto chiuso fino alla fine, ma le regole non sono state scelte in modo indipendente dal pool.
- I modelli usano solo feature audio, senza il genere come input, per evitare leakage.
- Le metriche sono medie su fold; la matrice di confusione media per classe non è ancora nel codice.

## Prossimi passi

1. Separare meglio Classica e Ambient, ad esempio con feature di tempo o di contesto che il dataset non ha.
2. Confrontare Classica e Ambient con altre feature, se disponibili (la matrice conferma che è la confusione principale).
3. Scrivere la documentazione con le scelte di rappresentazione, le soglie e i limiti.
