"""
Tecniche per bilanciare il TRAINING set (il test set non si tocca mai).

Tutte le funzioni lavorano su variabili già standardizzate e restituiscono
(X, y) con i campioni aggiunti della classe minoritaria (rumour = 1).

    nessuno       -> dati sbilanciati così come sono (baseline)
    oversampling  -> duplica a caso rumour reali
    smote         -> crea rumour interpolando tra un rumour reale e un suo vicino
    llm           -> aggiunge rumour sintetici generati con l'AI generativa
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

METODI = ["nessuno", "oversampling", "smote", "llm"]


def n_mancanti(y: np.ndarray, quota: float = 1.0) -> int:
    """Quanti rumour servono per colmare `quota` (0-1) della differenza tra le classi."""
    differenza = int((y == 0).sum() - (y == 1).sum())
    return max(int(round(differenza * quota)), 0)


def random_oversampling(X, y, n, rng):
    """Duplica n rumour reali scelti a caso (con ripetizione)."""
    idx_rumour = np.where(y == 1)[0]
    scelti = rng.choice(idx_rumour, size=n, replace=True)
    return np.vstack([X, X[scelti]]), np.concatenate([y, np.ones(n, dtype=int)])


def smote(X, y, n, rng, k=5):
    """
    SMOTE (Chawla et al., 2002): per ogni nuovo campione si sceglie un rumour reale,
    uno dei suoi k vicini rumour, e un punto a caso sul segmento che li unisce.
    """
    X_rumour = X[y == 1]
    vicini = NearestNeighbors(n_neighbors=k + 1).fit(X_rumour)
    _, indici = vicini.kneighbors(X_rumour)          # indici[:, 0] è il punto stesso
    nuovi = np.empty((n, X.shape[1]))
    for i in range(n):
        a = rng.integers(len(X_rumour))
        b = indici[a, rng.integers(1, k + 1)]
        nuovi[i] = X_rumour[a] + rng.random() * (X_rumour[b] - X_rumour[a])
    return np.vstack([X, nuovi]), np.concatenate([y, np.ones(n, dtype=int)])


def add_llm_synthetic(X, y, X_sintetici, n, rng):
    """Aggiunge n rumour sintetici (già standardizzati con lo scaler dei dati reali)."""
    if len(X_sintetici) < n:
        print(f"Attenzione: servono {n} rumour sintetici ma ne avete {len(X_sintetici)}; "
              f"uso tutti quelli disponibili.")
        n = len(X_sintetici)
    scelti = rng.choice(len(X_sintetici), size=n, replace=False)
    return np.vstack([X, X_sintetici[scelti]]), np.concatenate([y, np.ones(n, dtype=int)])


def balance(metodo, X, y, rng, quota=1.0, X_sintetici=None):
    """Applica il metodo scelto al training set."""
    n = n_mancanti(y, quota)
    if metodo == "nessuno" or n == 0:
        return X, y
    if metodo == "oversampling":
        return random_oversampling(X, y, n, rng)
    if metodo == "smote":
        return smote(X, y, n, rng)
    if metodo == "llm":
        if X_sintetici is None or len(X_sintetici) == 0:
            raise SystemExit("Nessun dato sintetico: eseguite prima build_synthetic.py")
        return add_llm_synthetic(X, y, X_sintetici, n, rng)
    raise ValueError(f"Metodo sconosciuto: {metodo}")
