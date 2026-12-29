# Riconoscere i rumour su Twitter con un Multilayer Perceptron, e bilanciare i dati con l'AI generativa

Progetto del corso di Data Mining and Text Analytics, Università IULM, a.a. 2026/27.

Il progetto addestra un Multilayer Perceptron (MLP) con scikit-learn che distingue i tweet che diffondono **rumour** (informazioni non ancora verificate al momento della pubblicazione) dai tweet **non-rumour**, cioè non classificati come rumour dagli annotatori, durante eventi di breaking news. Un rumour non è per forza falso: può rivelarsi vero, falso o restare non verificato. I dati sono quelli del dataset pubblico PHEME, in cui i rumour sono circa un terzo dei tweet: le classi sono sbilanciate.

Il progetto risponde a due domande:

1. **In che misura** un MLP, addestrato su caratteristiche del testo, dell'account e delle prime reazioni, riesce a distinguere i rumour dai non-rumour?
2. **Quanto funziona l'AI generativa come tecnica di data augmentation?** Confrontiamo il modello addestrato sui dati sbilanciati con lo stesso modello addestrato su dati bilanciati in tre modi: duplicando rumour reali, con SMOTE e con rumour sintetici generati da un'AI generativa.

## Struttura del repository

```
rumour-mlp/
├── README.md
├── LICENSE
├── ACKNOWLEDGMENTS.md
├── environment.yml                  # ambiente conda
├── requirements.txt                 # alternativa con pip
├── prompts/
│   └── prompt_template.txt          # istruzioni date all'AI generativa
├── data/
│   ├── raw/                         # dati PHEME scaricati (non inclusi, vedi sotto)
│   ├── features.csv                 # variabili di ogni tweet reale + divisione train/test
│   └── synthetic/
│       ├── risposte/                # risposte grezze dell'AI generativa
│       ├── registro_generazione.md  # modello, data e impostazioni di ogni generazione
│       ├── esempi_usati.csv         # quali tweet reali sono stati mostrati come esempio
│       └── synthetic_features.csv   # rumour sintetici dopo i filtri
├── src/
│   ├── feature_extractor.py         # dal thread PHEME al record, dal record alle variabili
│   ├── prepare_features.py          # crea features.csv e fissa la divisione train/test
│   ├── models.py                    # MLP e regressione logistica (scikit-learn)
│   ├── balancing.py                 # oversampling, SMOTE, aggiunta dei sintetici
│   ├── make_prompts.py              # prepara i prompt per l'AI generativa
│   ├── build_synthetic.py           # filtra i sintetici e ne misura la qualità
│   ├── train_mlp.py                 # addestramento, valutazione, esperimenti
│   └── tune_mlp.py                  # scelta degli iperparametri (cross-validation)
└── results/                         # grafici e tabelle generati
    ├── epoche_60/                   # curva di loss con 60 epoche
    └── scelta_batch_mlp.csv         # confronto tra dimensioni del mini-batch
```

## Come riprodurre il progetto

### 1. Requisiti

- [Anaconda](https://www.anaconda.com/download) (o Miniconda)
- [Visual Studio Code](https://code.visualstudio.com/) con l'estensione Python
- Git

### 2. Scaricare il repository

```bash
git clone https://github.com/Mariagiuliaparente/rumour-mlp.git
cd rumour-mlp
```

### 3. Creare l'ambiente virtuale con conda

```bash
conda env create -f environment.yml
conda activate rumour_mlp
```

In alternativa, da Anaconda Navigator: *Environments → Import* e selezionare `environment.yml`. In Visual Studio Code, cliccare sulla versione di Python in basso a destra e selezionare l'interprete `rumour_mlp`.

**Librerie da installare**

Il progetto usa **Python 3.13** e le seguenti librerie:

- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `nltk`

Si installano tutte insieme creando l'ambiente conda dal file `environment.yml`.

**Primo avvio.** La prima volta serve una connessione a internet: il programma scarica da solo il lessico VADER di NLTK, usato per calcolare il sentiment. Dalle volte successive funziona anche offline.

### 4. Eseguire gli esperimenti (dati già inclusi)

`data/features.csv` e `data/synthetic/synthetic_features.csv` sono nel repository, quindi gli esperimenti si possono ripetere subito:

```bash
# 1. Baseline: MLP sui dati sbilanciati, prestazioni in training e in test
python src/train_mlp.py

# 2. Baseline lineare (regressione logistica), per confronto
python src/train_mlp.py --model logistica

# 3. Un singolo metodo di bilanciamento
python src/train_mlp.py --bilanciamento smote
python src/train_mlp.py --bilanciamento llm

# 4. Confronto completo: 4 metodi x 5 semi casuali
python src/train_mlp.py --esperimenti

# 5. Contributo di ciascun gruppo di variabili
python src/train_mlp.py --confronto

# 6. Robustezza: test su un evento escluso dall'addestramento
python src/train_mlp.py --test_event germanwings --results_dir results/germanwings

# 7. Scelta degli iperparametri: cross-validation a 5 fold sul solo training set
python src/tune_mlp.py
# Confronto tra dimensioni del mini-batch con la configurazione scelta
python src/tune_mlp.py --neuroni 16 --passi 0.01 --epoche 10 --batch 16 32 64 128 256 --nome_file scelta_batch_mlp.csv
```

### 5. Rigenerare tutto da zero (facoltativo)

1. Scaricare l'archivio da [PHEME dataset for Rumour Detection and Veracity Classification](https://figshare.com/articles/dataset/PHEME_dataset_for_Rumour_Detection_and_Veracity_Classification/6392078) ed estrarlo in `data/raw/`.
2. Estrarre le variabili: `python src/prepare_features.py --data_dir data/raw`
3. Preparare i prompt: `python src/make_prompts.py`
4. Incollare ogni prompt di `data/synthetic/prompts/` in un'AI generativa e salvare la risposta in `data/synthetic/risposte/`.
5. Filtrare i sintetici: `python src/build_synthetic.py`

Le risposte di un'AI generativa cambiano a ogni richiesta: ripetendo i punti 3-5 si ottengono sintetici diversi. Per questo le risposte usate nei nostri esperimenti sono salvate nel repository e documentate in `registro_generazione.md`.

## Metodo

**Dati.** Usiamo i 5 eventi principali di PHEME (Charlie Hebdo, Ferguson, Germanwings, Ottawa, Sydney): 5.802 thread, di cui 1.972 rumour. I 4 eventi minori della versione estesa sono esclusi, per rendere i risultati confrontabili con la letteratura e il test su un evento escluso significativo per ogni evento (`prepare_features.py --eventi tutti` li include).

**Variabili (14).** Linguistiche: lunghezza, parole, punti esclamativi e interrogativi, quota di maiuscole, presenza di link, hashtag, sentiment (VADER). Fonte: follower in scala logaritmica, account verificato, età dell'account. Conversazione: rapporto follower/following, profondità della conversazione. Prime reazioni: risposte nei primi 30 minuti.

**Modello.** MLP di scikit-learn (`MLPClassifier`) con uno strato nascosto da 16 neuroni (ReLU) e un'uscita sigmoide, addestrato per 10 epoche (scelte sulla curva di validazione: oltre, la loss di validazione risale) minimizzando la binary cross-entropy con l'ottimizzatore Adam (discesa del gradiente a mini-batch da 64 esempi, passo 0,01). La baseline lineare è una regressione logistica, cioè un MLP senza strato nascosto.

**Scelta degli iperparametri.** Abbiamo confrontato 4, 8, 16, 32 e 64 neuroni nascosti, due valori del passo (0,001 e 0,01) e 10 o 30 epoche con una cross-validation a 5 fold sul solo training set, senza usare il test set (`python src/tune_mlp.py`). La ROC-AUC di validazione varia tra 0,70 e 0,72 per quasi tutte le configurazioni con passo 0,01, una differenza inferiore alla variabilità tra i fold (circa 0,02). Le reti più grandi aumentano invece il divario tra training e validazione: con 64 neuroni e 30 epoche passa da 0,03 a 0,11, segno di overfitting. Con il passo 0,001 e 10 epoche il modello non arriva a convergenza. Abbiamo quindi tenuto la configurazione più semplice tra le migliori: 16 neuroni, passo 0,01, 10 epoche (ROC-AUC di validazione 0,714). Il seme 42 fissa la divisione in fold; ogni fold usa un seme diverso (0–4) per i pesi iniziali. Con la configurazione scelta abbiamo confrontato anche la dimensione del mini-batch (16, 32, 64, 128 e 256 esempi): la ROC-AUC di validazione resta tra 0,710 e 0,718, una differenza inferiore alla variabilità tra i fold. Il modello non è quindi sensibile a questo iperparametro e abbiamo tenuto 64, un valore intermedio (tabella in `results/scelta_batch_mlp.csv`).

**Regole degli esperimenti.**
- La divisione training/test (80/20, stratificata) è fissata una sola volta.
- Il test set è sempre reale e sbilanciato come nella realtà; il bilanciamento si applica solo al training set.
- Gli esempi mostrati all'AI generativa vengono solo dal training set.
- Ogni metodo è ripetuto con 5 semi casuali, e riportiamo media e deviazione standard.

**Controlli sui dati sintetici** (`build_synthetic.py`). Scartiamo i sintetici in tre casi:
- non sono plausibili;
- sono duplicati;
- sono troppo simili a un rumour reale, nel testo (indice di Jaccard) o nelle variabili (distanza dal rumour reale più vicino).

Misuriamo poi la varietà rispetto ai dati reali e quanto un classificatore riesce a distinguerli dai reali.

## Risultati

### Esperimento 1 – Il modello sui dati sbilanciati

5 eventi principali di PHEME (5.802 tweet, 34% rumour). Training 3.944 tweet (tolto il 15% di validation), test 1.161 tweet. MLP con 16 neuroni nascosti e 10 epoche, una sola esecuzione con il seme 42 (`python src/train_mlp.py` e `python src/train_mlp.py --model logistica`).

| Modello | Recall rumour | Precision rumour | F1 rumour | F1 macro | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Regressione logistica | 0,266 | 0,583 | 0,365 | 0,578 | 0,677 | 0,509 |
| MLP | 0,342 | 0,608 | 0,438 | 0,617 | 0,706 | 0,550 |

**Effetto dello sbilanciamento.** L'MLP riconosce l'89% dei non-rumour ma solo il 34% dei rumour, e la differenza è già presente in training (36%). Il modello prevede "rumour" per il 19% dei tweet, contro il 34% reale. L'accuratezza (70,1%) è di poco superiore al 66% di un modello che risponde sempre "non-rumour".

**Scelta delle epoche.** Con 60 epoche la loss di validazione toccava il minimo intorno all'epoca 5-7 e poi risaliva (overfitting). Con 10 epoche resta piatta e il divario tra training e test scende da 5-11 a 1-5 punti. La cross-validation (vedi Scelta degli iperparametri) lo conferma: con 16 neuroni, passare da 10 a 30 epoche non migliora la ROC-AUC di validazione (0,714 contro 0,715) e aumenta il divario tra training e validazione da 0,03 a 0,05.
Il grafico con 60 epoche è in `results/epoche_60/loss_mlp_nessuno.png` (`python src/train_mlp.py --max_iterations 60 --results_dir results/epoche_60`).

![Loss con 10 epoche](results/loss_mlp_nessuno.png)

![Loss con 60 epoche](results/epoche_60/loss_mlp_nessuno.png)

**Contributo dei gruppi di variabili** (MLP, test set):

| Gruppo | F1 rumour | F1 macro | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- |
| Linguistiche | 0,316 | 0,551 | 0,664 | 0,491 |
| Conversazione | 0,158 | 0,473 | 0,601 | 0,423 |
| Fonte | 0,044 | 0,418 | 0,592 | 0,419 |
| Reazioni | 0,000 | 0,398 | 0,542 | 0,368 |
| Tutti | 0,438 | 0,617 | 0,706 | 0,550 |

Le variabili linguistiche portano la maggior parte del segnale. Con le sole prime reazioni il modello non riconosce nessun rumour: con un segnale così debole si rifugia nella classe maggioritaria.

**Ipotesi per l'Esperimento 2.** Bilanciare il training dovrebbe alzare la recall dei rumour, abbassare la precision e cambiare poco ROC-AUC e PR-AUC. Se un metodo migliorasse anche le AUC, vorrebbe dire che aggiunge informazione e non si limita a spostare la soglia.


### Esperimento 2: sbilanciamento delle classi e dati sintetici

**Domande.** (1) Lo sbilanciamento del dataset (34% di rumour) influisce sulle prestazioni del modello sul test? (2) Rumour sintetici generati con l'AI generativa funzionano come tecnica di data augmentation per bilanciare le classi?

**Come è stato condotto.** Il training set reale (3.944 tweet, dopo aver separato il 15% per la validation) è stato portato al 50% di rumour aggiungendo 1.264 rumour con tre metodi, confrontati con l'assenza di bilanciamento:

- **oversampling**: duplicazione casuale di rumour reali;
- **smote**: nuovi rumour creati per interpolazione tra rumour reali vicini;
- **llm**: rumour sintetici generati con Claude Opus 5.5 (ragionamento Medio) a partire da 30 prompt con 10 esempi reali ciascuno, presi solo dal training. Dei 1.500 generati ne restano 1.482 dopo i filtri (formato, duplicati, somiglianza testuale, distanza dai rumour reali). Procedura in `data/synthetic/registro_generazione.md`, controllo di qualità in `results/qualita_sintetici.txt`.

Il test set è sempre reale e non viene mai bilanciato (1.161 tweet, 34% rumour). Ogni metodo è stato eseguito con 5 semi casuali (0–4): la tabella riporta media ± deviazione standard. Comando: `python src/train_mlp.py --esperimenti`.

| Bilanciamento | Recall rumour | Precision rumour | F1 rumour | F1 macro | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| nessuno | 0,405 ± 0,039 | 0,557 ± 0,010 | 0,468 ± 0,025 | 0,623 ± 0,011 | 0,695 ± 0,006 | 0,535 ± 0,012 |
| oversampling | 0,663 ± 0,039 | 0,473 ± 0,013 | 0,551 ± 0,007 | 0,620 ± 0,010 | 0,694 ± 0,004 | 0,531 ± 0,007 |
| smote | 0,664 ± 0,042 | 0,468 ± 0,009 | 0,548 ± 0,014 | 0,616 ± 0,008 | 0,690 ± 0,007 | 0,529 ± 0,014 |
| llm | 0,563 ± 0,046 | 0,471 ± 0,008 | 0,513 ± 0,019 | 0,611 ± 0,007 | 0,665 ± 0,002 | 0,470 ± 0,006 |

![Confronto dei metodi di bilanciamento](results/esperimenti_mlp.png)

Matrici di confusione sul test con il seme 42 (`python src/train_mlp.py --bilanciamento smote` e `--bilanciamento llm`):

| Bilanciamento | Rumour trovati | Rumour persi | Falsi allarmi | Non-rumour corretti |
|---|---|---|---|---|
| nessuno | 135 | 260 | 87 | 679 |
| smote | 268 | 127 | 290 | 476 |
| llm | 203 | 192 | 235 | 531 |

**Nota sui numeri.** La riga "nessuno" non coincide con l'Esperimento 1 (F1 0,438, ROC-AUC 0,706) perché l'Esperimento 1 è una singola esecuzione con il seme 42, mentre qui si riporta la media di 5 semi. Il confronto tra i metodi va fatto all'interno di questa tabella.

**Risultati.**

1. *Lo sbilanciamento ha un effetto sul test.* Addestrato sui dati originali, il modello favorisce la classe maggioritaria e riconosce solo il 40% dei rumour. Oversampling e SMOTE portano la recall al 66% e abbassano la precision dal 56% al 47%, mentre ROC-AUC e PR-AUC restano invariate. Il bilanciamento non migliora la capacità del modello di distinguere le classi: sposta solo il punto in cui decide "rumour". L'F1 dei rumour sale, ma l'F1 macro resta intorno a 0,62 perché il guadagno sui rumour è compensato da più falsi allarmi (con SMOTE circa 1,5 per ogni rumour in più trovato).
2. *I dati sintetici generati con l'AI funzionano peggio delle tecniche semplici.* Rispetto a SMOTE, l'llm alza meno la recall (0,56 contro 0,66) e costa circa 2,2 falsi allarmi per ogni rumour in più trovato. È l'unico metodo che abbassa ROC-AUC (0,695 → 0,665) e PR-AUC (0,535 → 0,470), con differenze molto più grandi della variabilità tra i semi. La spiegazione più probabile è lo stereotipo emerso nel controllo di qualità: i rumour sintetici sono più spesso dubitativi (punti interrogativi), scritti da account piccoli e non verificati, con pochi link e hashtag, mentre i rumour reali contengono spesso un link (64%) e vengono da account verificati (67%). Un classificatore distingue i sintetici dai reali con ROC-AUC 0,889: il modello impara in parte da un tipo di rumour che nel test non c'è.

In tutti i metodi il divario tra training e test resta piccolo (in media al massimo 0,07), quindi il bilanciamento non introduce overfitting.

**Limiti.** I risultati riguardano un solo modello di AI generativa, un solo prompt e 14 variabili numeriche: un prompt diverso o la generazione del testo completo dei tweet potrebbero dare dati più realistici. Inoltre l'effetto di oversampling e SMOTE è simile a un abbassamento della soglia di decisione, che si potrebbe testare direttamente senza aggiungere dati.
Infine il modello usa le risposte ricevute nei primi 30 minuti e la profondità della conversazione, informazioni che non esistono ancora quando il tweet viene pubblicato. Così com'è, quindi, non può riconoscere un rumour appena esce.

**Generalizzazione a eventi nuovi.** Nella divisione casuale training/test i tweet di uno stesso evento compaiono in entrambi gli insiemi. Per una prova più severa abbiamo escluso un evento alla volta dall'addestramento e lo abbiamo usato come test (senza bilanciamento, seme 42):

| Evento escluso | Tweet di test | Quota di rumour | Recall rumour | F1 macro | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Charlie Hebdo | 2.079 | 22,0% | 0,655 | 0,602 | 0,714 |
| Ferguson | 1.143 | 24,8% | 0,141 | 0,519 | 0,556 |
| Germanwings | 469 | 50,7% | 0,265 | 0,501 | 0,563 |
| Ottawa | 890 | 52,8% | 0,219 | 0,488 | 0,671 |
| Sydney | 1.221 | 42,8% | 0,241 | 0,535 | 0,673 |

Con la divisione casuale la ROC-AUC è 0,706. Su Charlie Hebdo il risultato è simile, su Ottawa e Sydney scende a circa 0,67, mentre su Ferguson e Germanwings è poco sopra il caso (0,5). La capacità di riconoscere i rumour dipende quindi molto dall'evento, e i risultati della divisione casuale non si possono estendere automaticamente a un evento nuovo. Una spiegazione possibile è che la quota di rumour e il modo di scrivere cambiano da un evento all'altro. I valori vengono da una sola esecuzione per evento. Comando: `python src/train_mlp.py --test_event <evento> --results_dir results/<evento>`, dove `<evento>` è `charliehebdo`, `ferguson`, `germanwings`, `ottawashooting` o `sydneysiege`.
    
## Nota etica sui dati sintetici

I rumour sintetici sono contenuti inventati da un'AI generativa e riguardano eventi fittizi. Sono stati creati solo per addestrare il modello e non devono essere diffusi come se fossero tweet reali. Per generare i dati sintetici, piccoli gruppi di tweet pubblici del training set sono stati inviati come esempi a Claude Opus 5.5 (ragionamento Medio).

## Licenza

Il codice è rilasciato con licenza **MIT** (vedi `LICENSE`). L'abbiamo scelta dopo averla confrontata su [choosealicense.com](https://choosealicense.com/) con la GPL-3.0 e la Apache-2.0. La MIT permette a chiunque di usare, modificare e ridistribuire il codice, anche in progetti chiusi o commerciali, con un solo obbligo: mantenere i nomi degli autori e il testo della licenza. La GPL-3.0 avrebbe obbligato chi riusa il nostro codice a rilasciare anche il proprio progetto con la stessa licenza: per un progetto didattico, pensato per essere riprodotto e riutilizzato, ci è sembrato un vincolo eccessivo. La Apache-2.0 è altrettanto permissiva, ma aggiunge clausole sui brevetti e l'obbligo di segnalare le modifiche apportate ai file, che per un progetto di queste dimensioni non servono. La MIT è infine breve, facile da capire e la più diffusa su GitHub, coerente con l'obiettivo di rendere il progetto visibile e riproducibile.

La licenza MIT riguarda il codice. I dati derivati da PHEME restano soggetti alla licenza CC-BY del dataset originale, che chiede di citarne gli autori.

I **tweet reali** non sono inclusi: le annotazioni di PHEME sono rilasciate con licenza CC-BY, ma il contenuto dei tweet resta di proprietà di Twitter/X. Il repository contiene quindi solo numeri e ID (`features.csv`) e le istruzioni per scaricare i dati originali.

## Acknowledgments e ruoli

Vedi [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).

## Fonti

- Kochkina, E., Liakata, M., Zubiaga, A. (2018), *PHEME dataset for Rumour Detection and Veracity Classification*, [figshare](https://figshare.com/articles/dataset/PHEME_dataset_for_Rumour_Detection_and_Veracity_Classification/6392078).
- Kochkina, E., Liakata, M., Zubiaga, A. (2018), *All-in-one: Multi-task Learning for Rumour Verification*, COLING.
- Chawla, N. V. et al. (2002), *SMOTE: Synthetic Minority Over-sampling Technique*, Journal of Artificial Intelligence Research.
