# Progetto ICon: classificazione del genere musicale con KB e modelli statistici

**Componenti del gruppo:** progetto individuale
**Nome, matricola, utenza:** Gianthomas De Crescenzo, matricola 829927, g.decrescenzo2@studenti.uniba.it
**Repository del codice:** https://github.com/Tho04/Music_project_icon
**Appello di consegna:** [da completare]

---

## 1. Obiettivo

Il progetto realizza un prototipo di sistema basato sulla conoscenza che predice il
genere musicale di un brano a partire da feature audio. Il sistema combina:

- una **rappresentazione della conoscenza** in ontologia OWL (classi, gerarchia dei
  generi, proprietà dei brani);
- un **motore di regole spiegabile**, che usa la gerarchia dell'ontologia per
  distribuire le conclusioni ai generi foglia;
- **modelli statistici** (regressione logistica, SVM, Random Forest) addestrati sulle
  stesse feature, per il confronto.

L'obiettivo di valutazione non è massimizzare l'accuratezza, ma capire quando e perché
il ragionamento simbolico e quello statistico danno risposte diverse, e discuterne.

## 2. Dati

- **Fonte:** dataset `maharshipandya/spotify-tracks-dataset` su Hugging Face, licenza BSD,
  114.000 brani su 114 generi.
- **Generi scelti:** sette, uno per classe foglia dell'ontologia: Rock, Pop, Jazz,
  Classica, HipHop, House, Ambient. Sono stati scelti perché rappresentano stili
  distinti e hanno un numero di brani sufficiente.
- **Feature usate:** tempo (bpm), energia, valenza, danzabilità, acusticità,
  strumentalità, parlato. Sono le feature audio descritte dalla fonte; il genere non è
  mai un input dei modelli.
- **Pulizia:**
  - 181 brani presenti sotto più di uno dei sette generi sono stati esclusi, perché
    l'etichetta sarebbe ambigua;
  - 157 brani con tempo pari a zero sono stati esclusi, perché il valore non è valido;
  - sono rimasti **6.547 brani**, distribuiti in modo quasi bilanciato (da 874 a 991
    per genere).
- **Limite:** il dataset non ha etichette di contesto d'ascolto. Per questo il target
  è il genere, che è un'etichetta reale; una versione precedente del progetto usava
  un contesto d'ascolto costruito, che avrebbe reso la valutazione circolare, ed è
  stata abbandonata.

## 3. Rappresentazione della conoscenza

L'ontologia è costruita con owlready2 e salvata in RDF/XML (`output/generi.owl`,
apribile con Protégé).

- **Classi:** `Brano`, `Genere`, e le sottoclassi `Rock`, `Pop`, `Jazz`, `Classica`,
  `HipHop`, `Elettronica`, `House`, `Ambient`.
- **Gerarchia:** `House` e `Ambient` sono sottoclassi di `Elettronica`, che è
  sottoclasse di `Genere`. Questa gerarchia è il cuore della rappresentazione: il
  motore di regole la interroga con `issubclass`.
- **Proprietà dei dati:** `tempo_bpm`, `energia`, `valenza`, `danzabilita`,
  `acusticita`, `strumentalita`, `parlato`, tutte funzionali e di dominio `Brano`.
- **Proprietà oggetto:** `ha_genere`, funzionale, da `Brano` a `Genere`.

**Scelta di progetto.** Ho usato la gerarchia per le regole che parlano di famiglie di
generi (ad esempio "tratti elettronici"), invece di duplicare le condizioni su ogni
sottogenere. Così una conclusione su `Elettronica` si distribuisce a `House` e `Ambient`
in modo esplicito e spiegabile.

## 4. Ragionamento: il motore di regole

Il motore applica otto regole. Ogni regola ha:

- un **bersaglio**, cioè un genere foglia o un genere astratto della KB;
- un **peso**, con valore 2 per le regole più specifiche e 1 per le altre;
- **clausole** su feature audio, con soglie definite in `SOGLIE_BASE`.

Il punteggio di un genere foglia è la somma dei pesi delle regole che lo raggiungono. Un
bersaglio astratto distribuisce il proprio peso in parti uguali ai sottogeneri foglia
dichiarati dalla KB. Vince il genere con punteggio più alto; in caso di parità, il primo
in ordine di `GENERI_TARGET`. Se nessuna regola scatta, il genere è `Pop`, il default.

| Regola | Bersaglio | Peso | Clausole principali (soglie di base) |
|---|---|---|---|
| R1 | House | 2 | danzabilità ≥ 0,7; energia ≥ 0,6; acusticità ≤ 0,2; tempo tra 118 e 132 bpm |
| R2 | Ambient | 2 | energia ≤ 0,35; strumentalità ≥ 0,5; danzabilità ≤ 0,4 |
| R3 | Classica | 2 | acusticità ≥ 0,7; strumentalità ≥ 0,6; parlato ≤ 0,05 |
| R4 | HipHop | 2 | parlato ≥ 0,33; danzabilità ≥ 0,6; strumentalità ≤ 0,1 |
| R5 | Jazz | 1 | acusticità ≥ 0,4; strumentalità ≥ 0,2; parlato ≤ 0,06; energia tra 0,25 e 0,65 |
| R6 | Pop | 1 | valenza ≥ 0,5; danzabilità ≥ 0,6; parlato ≤ 0,05; acusticità ≤ 0,4; strumentalità ≤ 0,1 |
| R7 | Rock | 1 | energia ≥ 0,7; acusticità ≤ 0,3; danzabilità ≤ 0,6; strumentalità ≤ 0,5 |
| R8 | Elettronica | 1 | danzabilità ≥ 0,6; energia ≥ 0,5; acusticità ≤ 0,2 |
| R9 | Jazz | 1 | acusticità ≥ 0,5; strumentalità ≤ 0,3; parlato ≤ 0,08; energia tra 0,2 e 0,6 |
| R10 | HipHop | 1 | parlato ≥ 0,2; energia ≥ 0,4; danzabilità ≥ 0,5 |
| R11 | Ambient | 1 | energia ≤ 0,2; acusticità ≥ 0,5; strumentalità ≥ 0,4 |

**Spiegabilità.** Per ogni brano il sistema restituisce il genere e l'elenco delle regole
attivate, con la loro descrizione in linguaggio naturale. Un esempio di output è in
`output/` e nel modulo `consiglia.py`.

**Origine delle soglie.** Le soglie di base sono scritte a mano a partire da conoscenza
musicale generale (ad esempio, il tempo tipico della house, o la strumentalità alta
dell'ambient). Non sono state apprese dai dati, tranne nella fase di taratura descritta
nella sezione 6.

## 5. Apprendimento: i modelli statistici

I modelli sono pipeline scikit-learn che scalano le feature (`StandardScaler`) e poi
applicano il classificatore. Lo scaler viene rifittato in ogni fold, per evitare data
leakage.

- **Regressione logistica**, con C scelto in {0,1; 1; 10}.
- **Random Forest**, con 200 alberi e profondità massima scelta in {4; 8; illimitata}.
- **SVM con kernel RBF**, con C in {0,5; 2; 8} e gamma `scale`.

Gli iperparametri sono scelti con GridSearchCV, con validazione incrociata interna a 3
fold sul solo training esterno.

## 6. Protocollo di valutazione

Il protocollo è stato pensato per evitare che il test influenzi le scelte.

1. **Test finale chiuso.** Il 20% stratificato del dataset (1.310 brani, seed 0) è messo
   da parte e valutato una sola volta, alla fine.
2. **Pool di sviluppo.** Il restante 80% (5.237 brani) serve per l'analisi degli errori,
   la revisione delle regole, la CV e la taratura.
3. **CV esterna** a 5 fold, ripetuta 3 volte (15 valutazioni). Su ogni fold:
   - le regole di base vengono valutate senza adattamenti;
   - le soglie vengono tarate con una coordinate search che massimizza il macro-F1 **solo
     sul training del fold** (due passate, passi di ±0,05 o ±0,1 per le soglie in [0, 1]
     e di ±5 o ±10 bpm per il tempo);
   - i modelli statistici eseguono il GridSearch interno.
4. **Valutazione finale** sul test chiuso, con soglie tarate sull'intero pool e modelli
   addestrati sul pool.

**Revisione delle regole.** Dopo l'analisi degli errori sul pool ho aggiunto tre regole
(R9, R10, R11). Il motivo è stato la copertura bassa: il 46% dei brani non attivava alcuna
regola e veniva assegnato al default. Dichiaro che le regole non sono state scelte in modo
indipendente dal pool; il test finale è rimasto chiuso fino alla valutazione, e il suo
risultato è coerente con la CV, quindi la revisione non sembra essersi adattata al test.

## 7. Risultati

**CV sul pool** (media ± deviazione standard su 15 fold):

| Modello | Accuratezza | Macro-F1 |
|---|---|---|
| Random Forest | 0,719 ± 0,011 | 0,716 ± 0,011 |
| SVM (RBF) | 0,622 ± 0,011 | 0,613 ± 0,012 |
| Regressione logistica | 0,550 ± 0,014 | 0,538 ± 0,014 |
| Regole, soglie tarate per fold | 0,475 ± 0,015 | 0,477 ± 0,017 |
| Regole, soglie di base | 0,378 ± 0,016 | 0,376 ± 0,017 |

**Test finale** (1.310 brani, valutazione unica):

| Modello | Accuratezza | Macro-F1 |
|---|---|---|
| Random Forest | 0,734 | 0,730 |
| SVM (RBF) | 0,644 | 0,636 |
| Regressione logistica | 0,563 | 0,555 |
| Regole, soglie tarate sul pool | 0,466 | 0,466 |
| Regole, soglie di base | 0,365 | 0,365 |

**Matrice di confusione media** (CV sul pool, recall sulla diagonale, Random Forest):
la classe più difficile è Classica (0,689), con il 18,5% dei brani predetti come Ambient;
Ambient viene predetto come Classica nel 13,4% dei casi. Le matrici complete sono in
`output/matrice_*`.

**Lettura dei risultati.** La Random Forest è il modello più accurato, come atteso su
feature continue con interazioni non lineari. Le regole sono più deboli, ma la taratura
le migliora di circa 10 punti sul test finale. La confusione Classica/Ambient è presente
anche per il modello statistico, quindi il problema non dipende dalle sole regole: le feature
disponibili non separano bene questi due generi.

## 8. Limiti

- **Feature limitate.** Le sette feature audio non bastano a separare generi acusticamente
  simili, come Classica e Ambient. Servirebbero informazioni su struttura armonica, timbro
  o contesto di ascolto, non presenti nel dataset.
- **Regole non indipendenti dal pool.** Le regole R9–R11 sono state aggiunte dopo
  l'analisi degli errori sul pool.
- **Soglie di base soggettive.** Le soglie derivano da conoscenza musicale generale, non da
  una validazione con esperti.
- **Generi scelti.** Sono sette generi su 114; i risultati non si estendono automaticamente
  agli altri generi.
- **Qualità dei dati.** I dati provengono da una fonte aggregata, non da un'annotazione
  diretta; le etichette di genere del dataset sono quelle della fonte.

## 9. Lavori futuri

- Aggiungere feature che separino Classica e Ambient (ad esempio timbro o armonia).
- Validare le soglie di base con un esperto di musica.
- Confrontare con un ragionamento probabilistico (rete bayesiana) per gestire l'incertezza
  tra generi vicini.
- Estendere il sistema ad altri generi e valutare la generalità su un secondo dataset.

## 10. Come riprodurre

```bash
pip install owlready2 scikit-learn pandas numpy
# dataset: data/dataset_raw.csv (esportato con scarica_dataset.py o scaricato dalla fonte)
python -m unittest test_regole -v   # 10 test
python main.py                      # pipeline completa, risultati in output/
python analisi_errori.py            # analisi degli errori sul pool
```

## 11. File del progetto

| File | Contenuto |
|---|---|
| `ontologia.py` | Ontologia OWL e vocabolario |
| `regole.py` | Regole, soglie di base, classificazione e spiegazioni |
| `modelli.py` | Pipeline e griglie dei modelli statistici |
| `esperimento.py` | Protocollo di valutazione, taratura delle soglie, matrici di confusione |
| `consiglia.py` | Suggerimenti spiegabili |
| `dati.py` | Caricamento e pulizia del dataset |
| `split.py` | Separazione del test finale |
| `analisi_errori.py` | Analisi degli errori sul solo pool |
| `main.py` | Pipeline completa |
| `test_regole.py` | Test unitari |
| `scarica_dataset.py` | Esportazione del dataset in CSV |
