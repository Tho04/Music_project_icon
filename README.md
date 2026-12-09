# Classificazione del genere musicale: KB e modelli statistici

Progetto per il corso di Ingegneria della Conoscenza (ICon). Il sistema predice il genere di un brano a partire da feature audio, confrontando un ragionamento basato su una knowledge base (ontologia OWL e regole spiegabili) con modelli di machine learning.

Per il dettaglio delle scelte tecniche, del protocollo di valutazione e dei limiti, vedi [`DOCUMENTAZIONE.md`](DOCUMENTAZIONE.md).

## Dati

Dataset `maharshipandya/spotify-tracks-dataset` su Hugging Face (licenza BSD), con 114.000 brani. Il progetto usa sette generi, uno per classe dell'ontologia: Rock, Pop, Jazz, Classica, HipHop, House, Ambient.

Dopo la pulizia restano 6.547 brani. Sono esclusi i brani presenti sotto più generi scelti e quelli con tempo nullo.

Il dataset non è incluso nel repository. Per ottenerlo:

```bash
pip install datasets pandas
python scarica_dataset.py
```

Lo script crea `spotify_generi.csv`. Per la pipeline serve il file completo del dataset in `data/dataset_raw.csv`, che puoi scaricare dalla pagina del dataset su Hugging Face.

## Installazione

```bash
pip install -r requirements.txt
```

## Esecuzione

```bash
python -m unittest test_regole -v   # 10 test unitari
python main.py                      # pipeline completa, risultati in output/
python analisi_errori.py            # analisi degli errori sul solo pool di sviluppo
```

I risultati vengono salvati in `output/`: ontologia `generi.owl`, risultati per fold, soglie tarate, matrici di confusione e disaccordi.

## Struttura

| File | Contenuto |
|---|---|
| `ontologia.py` | Ontologia OWL (owlready2) con gerarchia dei generi |
| `regole.py` | Otto regole spiegabili, soglie di base e classificazione |
| `modelli.py` | Pipeline e griglie dei modelli statistici |
| `esperimento.py` | Protocollo di valutazione, taratura delle soglie, matrici di confusione |
| `consiglia.py` | Suggerimenti di brani motivati dalle regole |
| `dati.py` | Caricamento e pulizia del dataset |
| `split.py` | Separazione del test finale |
| `analisi_errori.py` | Analisi degli errori sul solo pool |
| `main.py` | Pipeline completa |
| `test_regole.py` | Test unitari |
| `scarica_dataset.py` | Esportazione del dataset in CSV |

## Protocollo

1. Il 20% stratificato (1.310 brani) è il **test finale**: viene valutato una sola volta.
2. Il restante 80% (5.237 brani) è il **pool di sviluppo**: analisi degli errori, revisione delle regole, cross-validation.
3. La cross-validation è esterna, a 5 fold e ripetuta 3 volte. Su ogni fold le soglie delle regole vengono tarate solo sul training, e i modelli usano un GridSearch interno.

## Risultati

Test finale (1.310 brani, valutazione unica):

| Modello | Accuratezza | Macro-F1 |
|---|---|---|
| Random Forest | 0,734 | 0,730 |
| SVM (RBF) | 0,644 | 0,636 |
| Regressione logistica | 0,563 | 0,555 |
| Regole, soglie tarate sul pool | 0,466 | 0,466 |
| Regole, soglie di base | 0,365 | 0,365 |

La confusione più frequente è tra Classica e Ambient, per tutti i modelli. Le feature audio disponibili non bastano a separare bene questi due generi.

## Limiti

- Le sette feature audio non bastano a separare generi acusticamente simili.
- Le regole R9–R11 sono state aggiunte dopo l'analisi degli errori sul pool, non indipendentemente da esso. Il test finale è rimasto chiuso fino alla valutazione.
- Le soglie di base derivano da conoscenza musicale generale e non sono state validate da esperti.
- Il sistema è testato su sette generi su 114 e non è generalizzabile automaticamente agli altri.

## Sviluppi possibili

- Aggiungere feature come timbro o struttura armonica, per separare Classica e Ambient.
- Validare le soglie di base con un esperto di musica.
- Confrontare con un ragionamento probabilistico, ad esempio una rete bayesiana, per gestire l'incertezza tra generi vicini.
- Estendere il sistema ad altri generi e valutarlo su un secondo dataset.
