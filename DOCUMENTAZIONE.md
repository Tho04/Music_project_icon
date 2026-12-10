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

## 5. Apprendimento, integrazione simbolica e ragionamento probabilistico

I modelli statistici sono pipeline scikit-learn che scalano le feature (`StandardScaler`) e poi
applicano il classificatore. Lo scaler viene rifittato in ogni fold, per evitare data
leakage.

- **Regressione logistica**, con C scelto in {0,1; 1; 10}.
- **Random Forest**, con 200 alberi e profondità massima scelta in {4; 8; illimitata}.
- **SVM con kernel RBF**, con C in {0,5; 2; 8} e gamma `scale`.

Gli iperparametri sono scelti con GridSearchCV, con validazione incrociata interna a 3
fold sul solo training esterno.

### 5.1 Integrazione della KB nel ML (BASE+KB)

Alle sette feature audio si aggiungono 18 feature simboliche: le attivazioni delle undici
regole (0 o 1) e il punteggio di ciascun genere calcolato dalla KB. Le soglie usate sono
quelle di base, fisse, e le uscite non dipendono dalle etichette: non introducono leakage.
Ogni modello viene confrontato nella versione BASE e nella versione BASE+KB, sugli stessi
fold.

### 5.2 Rete bayesiana

La rete bayesiana discreta è costruita così:

- **Discretizzazione** in tre classi (basso, medio, alto) per quantili, calcolati sul solo
  training del fold.
- **Structure learning** con hill climbing e punteggio BIC discreto, con al massimo due
  genitori per nodo, sulle variabili discrete incluso il genere.
- **Parametri** stimati con lo stimatore bayesiano di pgmpy (prior BDeu).
- **Inferenza** per eliminazione di variabili: per ogni brano si calcola la probabilità a
  posteriori del genere dato le evidenze, e si sceglie la classe più probabile.

Tutto è appreso sul training del fold: il test riceve solo le evidenze.

### 5.3 Diagnostica

Le learning curves sono calcolate sul pool (CV a 5 fold, con sei dimensioni di training).
L'importanza delle feature è una permutation importance della Random Forest BASE+KB su un
hold-out del 20% del pool, mai sul test finale.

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
| Random Forest + KB | 0,712 ± 0,008 | 0,708 ± 0,008 |
| SVM (RBF) | 0,622 ± 0,011 | 0,613 ± 0,012 |
| SVM (RBF) + KB | 0,597 ± 0,010 | 0,589 ± 0,011 |
| Regressione logistica | 0,550 ± 0,014 | 0,538 ± 0,014 |
| Regressione logistica + KB | 0,571 ± 0,018 | 0,561 ± 0,018 |
| Rete bayesiana | 0,526 ± 0,018 | 0,511 ± 0,018 |
| Regole, soglie tarate per fold | 0,475 ± 0,015 | 0,477 ± 0,017 |
| Regole, soglie di base | 0,378 ± 0,016 | 0,376 ± 0,017 |

**Test finale** (1.310 brani, valutazione unica):

| Modello | Accuratezza | Macro-F1 |
|---|---|---|
| Random Forest | 0,734 | 0,730 |
| Random Forest + KB | 0,727 | 0,723 |
| SVM (RBF) | 0,644 | 0,636 |
| SVM (RBF) + KB | 0,616 | 0,611 |
| Regressione logistica | 0,563 | 0,555 |
| Regressione logistica + KB | 0,572 | 0,565 |
| Rete bayesiana | 0,537 | 0,523 |
| Regole, soglie tarate sul pool | 0,466 | 0,466 |
| Regole, soglie di base | 0,365 | 0,365 |

**Matrice di confusione media** (CV sul pool, recall sulla diagonale, Random Forest): la
classe più difficile è Classica (0,689), con il 18,5% dei brani predetti come Ambient;
Ambient viene predetto come Classica nel 13,4% dei casi. Le matrici complete sono in
`output/matrice_*`.

**Lettura dei risultati.**

- **La KB non migliora il modello più forte.** La Random Forest con KB è leggermente sotto
  la versione BASE (0,712 contro 0,719 in CV, 0,727 contro 0,734 nel test). Per la
  regressione logistica l'integrazione aiuta (+2,1 punti in CV, +0,9 nel test), mentre per
  la SVM peggiora (−2,5 punti in CV).
- **La rete bayesiana** (0,526 in CV, 0,537 nel test) è sotto i modelli discriminativi ma sopra
  le regole di base. Ha vincoli di indipendenza più forti e questo si paga in accuratezza.
- **La Random Forest è in overfitting.** L'accuratezza di training è 1,0, mentre quella di CV
  cresce ancora alla dimensione massima di training (0,716 con 4.189 brani): più dati
  migliorerebbero il modello.
- **Importanza delle feature.** L'acusticità domina (0,110), seguita da strumentalità,
  valenza, danzabilità ed energia. Le feature della KB hanno importanza quasi nulla, perché
  sono funzioni delle feature di base e non portano informazione nuova alla Random Forest.
  Questo spiega perché l'integrazione non la migliora.
- **La confusione Classica/Ambient** è presente anche per i modelli statistici, quindi non
  dipende solo dalle regole: le feature disponibili non separano bene questi due generi.

## 8. Limiti

- **Feature limitate.** Le sette feature audio non bastano a separare generi acusticamente
  simili, come Classica e Ambient. Servirebbero informazioni su struttura armonica, timbro
  o contesto di ascolto, non presenti nel dataset.
- **Ridondanza della KB.** Le uscite simboliche sono calcolate dalle stesse feature dei
  modelli, quindi portano poca informazione aggiuntiva. Una KB più ricca dovrebbe contenere
  conoscenza esterna ai dati, non solo soglie sulle stesse variabili.
- **Overfitting e dimensione del dataset.** La Random Forest memorizza il training, e la
  curva di apprendimento non si è ancora stabilizzata. Il dataset ha 6.547 brani.
- **Regole non indipendenti dal pool.** Le regole R9–R11 sono state aggiunte dopo
  l'analisi degli errori sul pool.
- **Soglie di base soggettive.** Le soglie derivano da conoscenza musicale generale, non da
  una validazione con esperti.
- **Struttura bayesiana appresa dai dati.** La struttura cambia tra fold e non è stata
  analizzata nella stabilità; con più dati potrebbe essere più affidabile.
- **Generi scelti.** Sono sette generi su 114; i risultati non si estendono automaticamente
  agli altri generi.
- **Qualità dei dati.** I dati provengono da una fonte aggregata, non da un'annotazione
  diretta; le etichette di genere del dataset sono quelle della fonte.

## 9. Lavori futuri

- Aggiungere feature che separino Classica e Ambient (ad esempio timbro o armonia).
- Aumentare il dataset, per ridurre l'overfitting della Random Forest.
- Cercare relazioni tra brani (playlist, transizioni), che permetterebbero regole ricorsive
  e catene di inferenza non riducibili a soglie su un singolo brano.
- Validare le soglie di base con un esperto di musica.
- Analizzare la stabilità della struttura bayesiana tra fold.
- Estendere il sistema ad altri generi e valutare la generalità su un secondo dataset.

## 10. Come riprodurre

```bash
pip install -r requirements.txt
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
| `bayes.py` | Rete bayesiana: discretizzazione, structure learning, inferenza |
| `confronto.py` | Confronto completo: regole, BASE, BASE+KB, rete bayesiana |
| `esperimento.py` | Taratura delle soglie, protocollo di base, matrici di confusione |
| `diagnostica.py` | Learning curves e importanza delle feature |
| `consiglia.py` | Suggerimenti spiegabili |
| `dati.py` | Caricamento e pulizia del dataset |
| `split.py` | Separazione del test finale |
| `analisi_errori.py` | Analisi degli errori sul solo pool |
| `main.py` | Pipeline completa |
| `test_regole.py` | Test unitari |
| `scarica_dataset.py` | Esportazione del dataset in CSV |
