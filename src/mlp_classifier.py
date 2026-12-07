"""
Multilayer Perceptron per classificazione binaria (rumour / non-rumour).

Implementato da zero con numpy, con la stessa interfaccia del PerceptronClassifier
del repository del professore (fit, predict, predict_proba, score, save, load).

Architettura: input -> 1 strato nascosto (ReLU) -> 1 neurone di output (sigmoide).
Funzione di perdita: binary cross-entropy. Ottimizzazione: discesa del gradiente
a mini-batch con backpropagation.
"""

import os
import pickle
from typing import Optional

import numpy as np


class MLPClassifier:
    """MLP con uno strato nascosto per classificazione binaria."""

    def __init__(self, n_hidden: int = 16, learning_rate: float = 0.05,
                 max_iterations: int = 300, batch_size: int = 64,
                 random_state: Optional[int] = None):
        """
        Args:
            n_hidden: numero di neuroni nello strato nascosto
            learning_rate: passo dell'aggiornamento dei pesi
            max_iterations: numero di epoche (passaggi completi sul training set)
            batch_size: numero di esempi usati per ogni aggiornamento
            random_state: seme casuale per la riproducibilità
        """
        self.n_hidden = n_hidden
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.batch_size = batch_size
        self.random_state = random_state
        self.W1 = self.b1 = self.W2 = self.b2 = None
        self.loss_history = []       # loss sul training set, una per epoca
        self.val_loss_history = []   # loss sul validation set, se fornito
        self.is_fitted = False

    # ------------------------------------------------------------------
    # Funzioni di attivazione
    # ------------------------------------------------------------------
    @staticmethod
    def _relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0, z)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -500, 500)  # evita overflow in np.exp
        return 1 / (1 + np.exp(-z))

    # ------------------------------------------------------------------
    # Inizializzazione e passaggio in avanti
    # ------------------------------------------------------------------
    def _initialize_weights(self, n_features: int):
        """Pesi piccoli e casuali (inizializzazione di He per la ReLU), bias a zero."""
        rng = np.random.default_rng(self.random_state)
        self.W1 = rng.normal(0, np.sqrt(2 / n_features), (n_features, self.n_hidden))
        self.b1 = np.zeros(self.n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / self.n_hidden), (self.n_hidden, 1))
        self.b2 = np.zeros(1)

    def _forward(self, X: np.ndarray):
        """Calcola l'uscita della rete e restituisce anche i valori intermedi."""
        z1 = X @ self.W1 + self.b1      # combinazione lineare, strato nascosto
        a1 = self._relu(z1)             # attivazione dello strato nascosto
        z2 = a1 @ self.W2 + self.b2     # combinazione lineare, output
        p = self._sigmoid(z2).ravel()   # probabilità che sia un rumour
        return z1, a1, p

    @staticmethod
    def _loss(y: np.ndarray, p: np.ndarray) -> float:
        """Binary cross-entropy media."""
        eps = 1e-12
        return float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))

    # ------------------------------------------------------------------
    # Addestramento
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> "MLPClassifier":
        """
        Addestra la rete con backpropagation.

        Args:
            X: variabili di training (n_esempi, n_variabili), già standardizzate
            y: etichette (n_esempi,) con valori 0 o 1
            X_val, y_val: dati di validazione (facoltativi), usati SOLO per
                registrare la loss a ogni epoca e confrontarla con quella di training
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X e y devono avere lo stesso numero di esempi")

        self._initialize_weights(X.shape[1])
        rng = np.random.default_rng(self.random_state)
        self.loss_history = []
        self.val_loss_history = []

        for epoch in range(self.max_iterations):
            # Mescola gli esempi a ogni epoca
            order = rng.permutation(X.shape[0])
            for start in range(0, X.shape[0], self.batch_size):
                idx = order[start:start + self.batch_size]
                Xb, yb = X[idx], y[idx]
                n = Xb.shape[0]

                # 1) Passaggio in avanti
                z1, a1, p = self._forward(Xb)

                # 2) Backpropagation: gradienti della loss rispetto ai pesi
                dz2 = (p - yb).reshape(-1, 1) / n     # errore sull'output
                dW2 = a1.T @ dz2
                db2 = dz2.sum(axis=0)
                da1 = dz2 @ self.W2.T                 # errore riportato allo strato nascosto
                dz1 = da1 * (z1 > 0)                  # derivata della ReLU
                dW1 = Xb.T @ dz1
                db1 = dz1.sum(axis=0)

                # 3) Aggiornamento dei pesi (discesa del gradiente)
                self.W2 -= self.learning_rate * dW2
                self.b2 -= self.learning_rate * db2
                self.W1 -= self.learning_rate * dW1
                self.b1 -= self.learning_rate * db1

            # Loss sull'intero training set a fine epoca
            _, _, p_all = self._forward(X)
            self.loss_history.append(self._loss(y, p_all))
            if X_val is not None:
                _, _, p_val = self._forward(np.asarray(X_val, dtype=float))
                self.val_loss_history.append(self._loss(np.asarray(y_val, dtype=float), p_val))

        self.is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Previsione e valutazione
    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Restituisce le probabilità (n_esempi, 2): colonna 0 non-rumour, colonna 1 rumour."""
        if not self.is_fitted:
            raise ValueError("Il modello va addestrato prima di fare previsioni")
        _, _, p = self._forward(np.asarray(X, dtype=float))
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Classe prevista: 1 se la probabilità di rumour supera la soglia."""
        return (self.predict_proba(X)[:, 1] > threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Accuratezza."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # ------------------------------------------------------------------
    # Salvataggio
    # ------------------------------------------------------------------
    def save(self, filepath: str):
        if not self.is_fitted:
            raise ValueError("Non si può salvare un modello non addestrato")
        with open(filepath, "wb") as f:
            pickle.dump(self.__dict__, f)

    def load(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File del modello non trovato: {filepath}")
        with open(filepath, "rb") as f:
            self.__dict__.update(pickle.load(f))
