"""
I due modelli del progetto, entrambi di scikit-learn:

  - MLP (Multilayer Perceptron): input -> 1 strato nascosto con ReLU -> 1 neurone
    di output con sigmoide (per la classificazione binaria scikit-learn usa la
    sigmoide in uscita e la binary cross-entropy come loss);
  - regressione logistica: la baseline lineare, cioè un MLP senza strato nascosto.

L'MLP viene addestrato un'epoca alla volta con partial_fit, così a ogni epoca
possiamo registrare la loss sul training e sul validation set e disegnarne le curve.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier


def build_mlp(n_hidden: int = 16, learning_rate: float = 0.01,
              batch_size: int = 64, seed: int = 0) -> MLPClassifier:
    """Crea l'MLP (non ancora addestrato)."""
    return MLPClassifier(
        hidden_layer_sizes=(n_hidden,),   # un solo strato nascosto
        activation="relu",                # attivazione dello strato nascosto
        solver="adam",                    # discesa del gradiente con passo adattivo
        learning_rate_init=learning_rate,
        batch_size=batch_size,            # esempi usati per ogni aggiornamento dei pesi
        random_state=seed,                # pesi iniziali riproducibili
    )


def train_mlp(model: MLPClassifier, X, y, X_val=None, y_val=None, epochs: int = 60,
              registra_loss: bool = True):
    """
    Addestra l'MLP per `epochs` epoche. A ogni epoca partial_fit fa un passaggio
    completo sul training set (passaggio in avanti, backpropagation, aggiornamento
    dei pesi a mini-batch). Se registra_loss è True restituisce anche le loss di
    training e di validazione di ogni epoca (servono per il grafico, ma rallentano).
    """
    if not registra_loss:
        # Stesso addestramento in una sola chiamata (più veloce): esattamente `epochs`
        # epoche, senza arresto anticipato. L'avviso "max_iter reached" è atteso.
        model.set_params(max_iter=epochs, n_iter_no_change=epochs + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            model.fit(X, y)
        return [], []

    classes = np.array([0, 1])
    loss_train, loss_val = [], []
    for _ in range(epochs):
        model.partial_fit(X, y, classes=classes)
        loss_train.append(log_loss(y, model.predict_proba(X)[:, 1], labels=classes))
        if X_val is not None:
            loss_val.append(log_loss(y_val, model.predict_proba(X_val)[:, 1], labels=classes))
    return loss_train, loss_val


def build_logistic(seed: int = 0) -> LogisticRegression:
    """Baseline lineare: un solo neurone con sigmoide, nessuno strato nascosto."""
    return LogisticRegression(max_iter=1000, random_state=seed)
