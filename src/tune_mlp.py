"""
Scelta degli iperparametri dell'MLP con una cross-validation a 5 fold sul solo training set.
Il test set non viene mai usato, così i risultati finali restano una stima imparziale.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from feature_extractor import ALL_FEATURES
from models import build_mlp, train_mlp

# partial_fit un'epoca alla volta genera avvisi di convergenza: qui non servono
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def valuta(X, y, n_hidden, learning_rate, batch_size, epochs, n_fold, random_state):
    """Media e deviazione standard delle misure sui fold di validazione."""
    fold = StratifiedKFold(n_splits=n_fold, shuffle=True, random_state=random_state)
    righe = []
    for i, (idx_fit, idx_val) in enumerate(fold.split(X, y)):
        # Standardizzazione calcolata solo sulla parte usata per addestrare
        scaler = StandardScaler().fit(X[idx_fit])
        X_fit, X_val = scaler.transform(X[idx_fit]), scaler.transform(X[idx_val])

        model = build_mlp(n_hidden, learning_rate, batch_size, seed=i)
        train_mlp(model, X_fit, y[idx_fit], epochs=epochs, registra_loss=False)

        p_fit = model.predict_proba(X_fit)[:, 1]
        p_val = model.predict_proba(X_val)[:, 1]
        righe.append({
            "roc_auc_training": roc_auc_score(y[idx_fit], p_fit),
            "roc_auc_validazione": roc_auc_score(y[idx_val], p_val),
            "pr_auc_validazione": average_precision_score(y[idx_val], p_val),
            "f1_rumour_validazione": f1_score(y[idx_val], p_val > 0.5),
        })
    tabella = pd.DataFrame(righe)
    return tabella.mean(), tabella.std()


def main():
    parser = argparse.ArgumentParser(description="Confronto degli iperparametri dell'MLP")
    parser.add_argument("--features_file", type=str, default="data/features.csv")
    parser.add_argument("--neuroni", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--passi", type=float, nargs="+", default=[0.001, 0.01])
    parser.add_argument("--epoche", type=int, nargs="+", default=[10, 30])
    parser.add_argument("--batch", type=int, nargs="+", default=[64],
                        help="Dimensioni del mini-batch da confrontare")
    parser.add_argument("--n_fold", type=int, default=5)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--nome_file", type=str, default="scelta_iperparametri_mlp.csv",
                        help="Nome della tabella salvata in results_dir")
    args = parser.parse_args()

    df = pd.read_csv(args.features_file)
    train = df[df["split"] == "train"]  # il test set resta escluso
    X, y = train[ALL_FEATURES].values, train["label"].values
    print(f"Training set: {len(y)} tweet, rumour {y.mean():.1%}, {args.n_fold} fold\n")

    righe = []
    for n_hidden in args.neuroni:
        for passo in args.passi:
            for epoche in args.epoche:
                for batch in args.batch:
                    media, dev = valuta(X, y, n_hidden, passo, batch, epoche,
                                        args.n_fold, args.random_state)
                    righe.append({"neuroni": n_hidden, "passo": passo, "epoche": epoche,
                                  "batch": batch, **media.to_dict(),
                                  "dev_std_roc_auc_validazione": dev["roc_auc_validazione"]})
                    print(f"neuroni {n_hidden:>2}, passo {passo}, epoche {epoche:>2}, "
                          f"batch {batch:>3}: "
                          f"ROC-AUC validazione {media['roc_auc_validazione']:.3f}")

    risultati = pd.DataFrame(righe).round(3)
    risultati["divario_training_validazione"] = (
        risultati["roc_auc_training"] - risultati["roc_auc_validazione"]).round(3)
    print("\nRisultati (media sui fold di validazione):")
    print(risultati.to_string(index=False))

    out = Path(args.results_dir)
    out.mkdir(exist_ok=True)
    risultati.to_csv(out / args.nome_file, index=False)
    print(f"\nTabella salvata in {out / args.nome_file}")


if __name__ == "__main__":
    main()
