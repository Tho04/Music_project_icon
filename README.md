# Classificazione del genere musicale: KB, regole, modelli statistici e rete bayesiana

Progetto per il corso di Ingegneria della Conoscenza (ICon). Il sistema predice il genere di un brano a partire da feature audio. Confronta quattro approcci: regole su una knowledge base (ontologia OWL), modelli statistici con e senza conoscenza simbolica, e una rete bayesiana.

Per le scelte tecniche, il protocollo e i limiti vedi [`DOCUMENTAZIONE.md`](DOCUMENTAZIONE.md).

## Dati

Dataset `maharshipandya/spotify-tracks-dataset` su Hugging Face (licenza BSD), con 114.000 brani. Il progetto usa sette generi, uno per classe dell'ontologia: Rock, Pop, Jazz, Classica, HipHop, House, Ambient.

Dopo la pulizia restano 6.547 brani: si escludono i brani presenti sotto più generi scelti e quelli con tempo nullo.

Il dataset non è incluso nel repository. Per ottenerlo:

```bash
pip install datasets pandas
python scarica_dataset.py
```

Per la pipeline serve il file completo in `data/dataset_raw.csv`, scaricabile dalla pagina del dataset su Hugging Face.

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

`main.py` salva in `output/`: ontologia `generi.owl`, risultati per fold, soglie tarate, matrici di confusione, learning curves, importanza delle feature e risultati finali.

## Struttura

| File | Contenuto |
|---|---|
| `ontologia.py` | Ontologia OWL (owlready2) con gerarchia dei generi |
| `regole.py` | Undici regole spiegabili, soglie di base e classificazione |
| `modelli.py` | Pipeline e griglie dei modelli statistici |
| `bayes.py` | Rete bayesiana: discretizzazione, structure learning, inferenza |
| `confronto.py` | Confronto completo: regole, modelli BASE e BASE+KB, rete bayesiana |
| `esperimento.py` | Taratura delle soglie, valutazione di base, matrici di confusione |
| `diagnostica.py` | Learning curves e importanza delle feature |
| `consiglia.py` | Suggerimenti di brani motivati dalle regole |
| `dati.py` | Caricamento e pulizia del dataset |
| `split.py` | Separazione del test finale |
| `analisi_errori.py` | Analisi degli errori sul solo pool |
| `main.py` | Pipeline completa |
| `test_regole.py` | Test unitari |
| `scarica_dataset.py` | Esportazione del dataset in CSV |

## Protocollo

1. Il 20% stratificato (1.310 brani) è il **test finale**, valutato una sola volta.
2. Il restante 80% (5.237 brani) è il **pool di sviluppo**: analisi degli errori, revisione delle regole, cross-validation.
3. La cross-validation è esterna, a 5 fold e ripetuta 3 volte. Su ogni fold: le soglie delle regole vengono tarate solo sul training, la rete bayesiana impara struttura e parametri solo sul training, e i modelli statistici usano un GridSearch interno.

## Risultati

Test finale (1.310 brani, valutazione unica):

| Modello | Accuratezza | Macro-F1 |
|---|---|---|
| Random Forest | 0,734 | 0,730 |
| Random Forest + KB | 0,727 | 0,723 |
| SVM (RBF) | 0,644 | 0,636 |
| SVM (RBF) + KB | 0,616 | 0,611 |
| Regressione logistica + KB | 0,572 | 0,565 |
| Regressione logistica | 0,563 | 0,555 |
| Rete bayesiana | 0,537 | 0,523 |
| Regole, soglie tarate sul pool | 0,466 | 0,466 |
| Regole, soglie di base | 0,365 | 0,365 |

Il protocollo completo, i risultati di CV (media ± deviazione standard su 15 fold) e le matrici di confusione sono nella documentazione.

Due risultati da discutere:
- L'integrazione della KB nei modelli non migliora la Random Forest, perché le uscite simboliche sono funzioni delle stesse feature audio.
- La confusione tra Classica e Ambient è presente per tutti i modelli: le feature disponibili non le separano bene.

## Limiti

- Le sette feature audio non bastano a separare generi acusticamente simili.
- Le regole R9–R11 sono state aggiunte dopo l'analisi degli errori sul pool; il test finale è rimasto chiuso fino alla valutazione.
- Le soglie di base derivano da conoscenza musicale generale, non da una validazione con esperti.
- La Random Forest è in overfitting e la sua curva di apprendimento non si è ancora stabilizzata.
- Il sistema è testato su sette generi su 114: i risultati non si estendono automaticamente agli altri.

## Sviluppi possibili

- Aggiungere feature che separino Classica e Ambient, come timbro o armonia.
- Aumentare il dataset, per ridurre l'overfitting.
- Cercare relazioni tra brani (playlist, transizioni), per regole ricorsive.
- Validare le soglie con un esperto di musica.
- Analizzare la stabilità della struttura bayesiana tra fold.
