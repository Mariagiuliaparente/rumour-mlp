# Acknowledgments

Gli autori ringraziano:

- gli autori del dataset **PHEME** (A. Zubiaga, M. Liakata, R. Procter, G. Wong Sak Hoi, E. Kochkina, Università di Warwick, con Swissinfo), usato per tutti gli esperimenti;
- il **Prof. Alessandro Bruno**, il cui repository [perceptron](https://github.com/alessandrobruno10/perceptron) è servito da modello per la struttura del progetto;
- gli strumenti di **AI generativa** usati nel progetto: **Claude Opus 5.5** (Anthropic, tramite claude.ai), con cui abbiamo sviluppato in vibe coding il codice e la prima stesura della documentazione e generato i rumour sintetici (ragionamento Medio, una chat nuova ed in incognito per ogni prompt; dettagli in `data/synthetic/registro_generazione.md`); **GitHub Copilot** in Visual Studio Code, usato per farci spiegare il codice e per correggere gli errori durante lo sviluppo.

## Contributi degli autori

M.P. ha scaricato ed esplorato il dataset PHEME e ha scritto l'estrazione delle variabili. Tutte le altre attività sono state svolte insieme da M.P., E.C. e L.M.C., lavorando in parallelo: la configurazione e l'addestramento del Multilayer Perceptron con la libreria scikit-learn (`MLPClassifier`), gli esperimenti sullo sbilanciamento, la generazione e il filtraggio dei dati sintetici con l'AI generativa, la scrittura della documentazione, il debugging in Visual Studio Code con Copilot e il caricamento della versione finale su GitHub.
