"""
Addestra e valuta il modello, confrontando le prestazioni in TRAINING e in TEST.

Esempi:
    python src/train_mlp.py                                  # MLP sui dati sbilanciati
    python src/train_mlp.py --model logistica                # baseline lineare
    python src/train_mlp.py --bilanciamento smote            # training bilanciato con SMOTE
    python src/train_mlp.py --bilanciamento llm              # ... con rumour generati dall'AI
    python src/train_mlp.py --esperimenti                    # tutti i metodi, 5 semi casuali
    python src/train_mlp.py --confronto                      # contributo dei gruppi di variabili
    python src/train_mlp.py --test_event germanwings         # test su un evento escluso

Regole valide in ogni esperimento:
  - il test set è sempre lo stesso, reale e sbilanciato come nella realtà;
  - il bilanciamento si applica solo al training set;
  - lo scaler si calcola solo sui rumour e non-rumour REALI del training set.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # salva i grafici su file senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from balancing import METODI, balance
from feature_extractor import FEATURE_GROUPS
from models import build_logistic, build_mlp, train_mlp


# ----------------------------------------------------------------------
# Dati
# ----------------------------------------------------------------------
def split_data(df, columns, args):
    """Training e test: la divisione fissa di prepare_features.py, oppure un evento escluso."""
    if args.test_event:
        test_mask = df["evento"] == args.test_event
        if not test_mask.any():
            raise SystemExit(f"Evento '{args.test_event}' non trovato. "
                             f"Eventi disponibili: {sorted(df['evento'].unique())}")
    else:
        test_mask = df["split"] == "test"
    train, test = df[~test_mask], df[test_mask]
    return train[columns].values, test[columns].values, train["label"].values, test["label"].values


def load_synthetic(path, columns):
    if not Path(path).exists():
        return None
    return pd.read_csv(path)[columns].values


# ----------------------------------------------------------------------
# Metriche
# ----------------------------------------------------------------------
def metrics(model, X, y):
    y_pred = model.predict(X)  # classe prevista: rumour se la probabilità supera 0,5
    p = model.predict_proba(X)[:, 1]
    return {
        "accuratezza": accuracy_score(y, y_pred),
        "precision_rumour": precision_score(y, y_pred, zero_division=0),
        "recall_rumour": recall_score(y, y_pred),
        "f1_rumour": f1_score(y, y_pred),
        "recall_non_rumour": recall_score(y, y_pred, pos_label=0),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
    }


# ----------------------------------------------------------------------
# Un esperimento
# ----------------------------------------------------------------------
def run(df, gruppi, metodo, args, seed, verbose=True):
    columns = [c for g in gruppi for c in FEATURE_GROUPS[g]]
    X_train, X_test, y_train, y_test = split_data(df, columns, args)

    # Validation set ricavato dal training REALE: serve solo per le curve di loss
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=args.val_size,
        random_state=args.random_state, stratify=y_train)

    # Standardizzazione calcolata solo sui dati reali di training
    scaler = StandardScaler().fit(X_fit)
    X_fit, X_val, X_test = scaler.transform(X_fit), scaler.transform(X_val), scaler.transform(X_test)

    X_sint = None
    if metodo == "llm":
        X_sint = load_synthetic(args.synthetic_file, columns)
        X_sint = None if X_sint is None else scaler.transform(X_sint)

    # Bilanciamento: solo sul training set
    rng = np.random.default_rng(seed)
    X_bal, y_bal = balance(metodo, X_fit, y_fit, rng, quota=args.quota, X_sintetici=X_sint)

    loss = None
    if args.model == "logistica":
        model = build_logistic(seed).fit(X_bal, y_bal)
    else:
        model = build_mlp(args.n_hidden, args.learning_rate, seed=seed)
        loss = train_mlp(model, X_bal, y_bal, X_val, y_val, epochs=args.max_iterations,
                         registra_loss=verbose)

    # Prestazioni sul training REALE (senza i campioni aggiunti) e sul test
    m_train, m_test = metrics(model, X_fit, y_fit), metrics(model, X_test, y_test)

    if verbose:
        print(f"\nModello: {args.model}   Bilanciamento: {metodo}   Seme: {seed}")
        print(f"Variabili ({len(columns)}): {', '.join(columns)}")
        print(f"Training reale: {len(y_fit)} tweet, rumour {y_fit.mean():.1%}")
        print(f"Training dopo il bilanciamento: {len(y_bal)} tweet, rumour {y_bal.mean():.1%}")
        print(f"Test (reale, mai bilanciato): {len(y_test)} tweet, rumour {y_test.mean():.1%}")
        tabella = pd.DataFrame({"training": m_train, "test": m_test}).round(3)
        tabella["differenza"] = (tabella["training"] - tabella["test"]).round(3)
        print("\nPrestazioni in training e in test:")
        print(tabella.to_string())
        print("\nClassification report sul test:")
        print(classification_report(y_test, model.predict(X_test),
                                    target_names=["Non-rumour", "Rumour"]))
        print("Matrice di confusione sul test (righe = vero, colonne = previsto):")
        print(confusion_matrix(y_test, model.predict(X_test)))

    risultati = {"metodo": metodo, "seme": seed, "gruppi": " + ".join(gruppi),
                 **{f"train_{k}": v for k, v in m_train.items()},
                 **{f"test_{k}": v for k, v in m_test.items()}}
    return model, risultati, loss


# ----------------------------------------------------------------------
# Grafici
# ----------------------------------------------------------------------
def save_loss_plot(loss, path):
    loss_train, loss_val = loss
    plt.figure(figsize=(6, 4))
    plt.plot(loss_train, label="training")
    if loss_val:
        plt.plot(loss_val, label="validation (reale, sbilanciato)")
    plt.xlabel("Epoca")
    plt.ylabel("Binary cross-entropy")
    plt.title("Loss durante l'addestramento")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Grafico della loss salvato in {path}")


def save_experiment_plot(sintesi, path):
    misure = ["test_recall_rumour", "test_f1_rumour", "test_f1_macro", "test_pr_auc"]
    etichette = ["Recall rumour", "F1 rumour", "F1 macro", "PR-AUC"]
    x = np.arange(len(misure))
    larghezza = 0.8 / len(sintesi)
    plt.figure(figsize=(8, 4.5))
    for i, (metodo, riga) in enumerate(sintesi.iterrows()):
        medie = [riga[(m, "mean")] for m in misure]
        dev = [riga[(m, "std")] for m in misure]
        plt.bar(x + i * larghezza, medie, larghezza, yerr=dev, capsize=3, label=metodo)
    plt.xticks(x + larghezza * (len(sintesi) - 1) / 2, etichette)
    plt.ylabel("Valore sul test set (media ± dev. std sui semi)")
    plt.ylim(0, 1)
    plt.legend(title="Bilanciamento del training set", ncol=len(sintesi),
               loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Grafico del confronto salvato in {path}")


# ----------------------------------------------------------------------
# Programma principale
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Addestra e valuta MLP o regressione logistica")
    parser.add_argument("--features_file", type=str, default="data/features.csv")
    parser.add_argument("--synthetic_file", type=str,
                        default="data/synthetic/synthetic_features.csv")
    parser.add_argument("--model", choices=["mlp", "logistica"], default="mlp")
    parser.add_argument("--gruppi", nargs="+", choices=list(FEATURE_GROUPS),
                        default=list(FEATURE_GROUPS))
    parser.add_argument("--bilanciamento", choices=METODI, default="nessuno")
    parser.add_argument("--quota", type=float, default=1.0,
                        help="Quota della differenza tra classi da colmare (1 = classi pari)")
    parser.add_argument("--n_hidden", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--max_iterations", type=int, default=60, help="Epoche dell'MLP")
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--test_event", type=str, default=None)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--semi", type=int, default=5, help="Ripetizioni negli esperimenti")
    parser.add_argument("--esperimenti", action="store_true",
                        help="Confronta tutti i metodi di bilanciamento su più semi")
    parser.add_argument("--confronto", action="store_true",
                        help="Un modello per ogni gruppo di variabili e uno con tutte")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()

    df = pd.read_csv(args.features_file)
    out = Path(args.results_dir)
    out.mkdir(exist_ok=True)

    if args.esperimenti:
        metodi = [m for m in METODI
                  if m != "llm" or Path(args.synthetic_file).exists()]
        if "llm" not in metodi:
            print("Dati sintetici non trovati: il metodo 'llm' viene saltato.")
        righe = []
        for metodo in metodi:
            for seed in range(args.semi):
                print(f"Esperimento: {metodo}, seme {seed}")
                _, r, _ = run(df, list(FEATURE_GROUPS), metodo, args, seed, verbose=False)
                righe.append(r)
        dettaglio = pd.DataFrame(righe)
        dettaglio.to_csv(out / f"esperimenti_dettaglio_{args.model}.csv", index=False)
        colonne = ["train_f1_rumour", "test_recall_rumour", "test_precision_rumour",
                   "test_f1_rumour", "test_f1_macro", "test_roc_auc", "test_pr_auc"]
        sintesi = dettaglio.groupby("metodo", sort=False)[colonne].agg(["mean", "std"])
        sintesi.round(3).to_csv(out / f"esperimenti_{args.model}.csv")
        print("\nRisultati medi sul test set (media e deviazione standard sui semi):")
        print(sintesi.round(3).to_string())
        save_experiment_plot(sintesi, out / f"esperimenti_{args.model}.png")
        return

    if args.confronto:
        righe = []
        for gruppi in [[g] for g in FEATURE_GROUPS] + [list(FEATURE_GROUPS)]:
            _, r, _ = run(df, gruppi, args.bilanciamento, args, args.random_state, verbose=False)
            righe.append({k: r[k] for k in ["gruppi", "test_f1_rumour", "test_f1_macro",
                                             "test_roc_auc", "test_pr_auc"]})
        tabella = pd.DataFrame(righe).round(3)
        print("\nConfronto tra gruppi di variabili (test set):")
        print(tabella.to_string(index=False))
        tabella.to_csv(out / f"confronto_gruppi_{args.model}.csv", index=False)
        return

    _, _, loss = run(df, args.gruppi, args.bilanciamento, args, args.random_state)
    if args.model == "mlp":
        save_loss_plot(loss, out / f"loss_mlp_{args.bilanciamento}.png")


if __name__ == "__main__":
    main()
