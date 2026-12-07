"""
Estrazione delle variabili dai thread del dataset PHEME.

Il lavoro è diviso in due passaggi:
  1. extract_record(): legge i file JSON di un thread e produce un "record piatto"
     (testo + pochi dati sull'account e sulle reazioni);
  2. features_from_record(): trasforma il record in variabili numeriche.

I tweet sintetici generati con l'AI generativa hanno lo stesso formato del record
piatto, quindi passano per la STESSA funzione features_from_record(): reali e
sintetici sono misurati esattamente nello stesso modo.

Un thread PHEME è una cartella con:
    source-tweet/ (o source-tweets/)  -> il tweet originale in JSON
    reactions/                        -> le risposte, un file JSON ciascuna
    structure.json                    -> l'albero della conversazione
"""

import json
import re
from datetime import datetime
from pathlib import Path

import nltk
import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer

# Il lessico di VADER va scaricato una volta sola (come stopwords e punkt a lezione)
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon")

# Formato delle date nei JSON di Twitter, es. "Wed Jan 07 11:06:08 +0000 2015"
TWITTER_DATE = "%a %b %d %H:%M:%S %z %Y"

# Finestra (minuti) in cui contare le prime risposte. Il prompt per l'AI generativa
# chiede "replies_first_30_min": se cambiate questo valore, cambiate anche il prompt.
MINUTI_REAZIONI = 30

# Campi del record piatto: sono anche le chiavi che chiediamo all'AI generativa
RECORD_FIELDS = ["text", "followers_count", "friends_count", "verified",
                 "account_age_days", "conversation_depth", "replies_first_30_min"]

# Gruppi di variabili: servono per il confronto richiesto dalla domanda di ricerca
FEATURE_GROUPS = {
    "linguistiche": ["n_caratteri", "n_parole", "n_esclamativi", "n_interrogativi",
                     "quota_maiuscole", "ha_url", "n_hashtag", "sentiment"],
    "fonte": ["log_follower", "verificato", "eta_account_giorni"],
    "conversazione": ["log_rapporto_follower_following", "profondita_conversazione"],
    "reazioni": ["risposte_primi_minuti"],
}
ALL_FEATURES = [name for group in FEATURE_GROUPS.values() for name in group]

_sentiment = SentimentIntensityAnalyzer()


# ----------------------------------------------------------------------
# Funzioni di supporto
# ----------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_files(folder: Path):
    """File .json di una cartella, ignorando i file nascosti (es. '._' creati da macOS)."""
    if not folder.exists():
        return []
    return sorted(p for p in folder.glob("*.json") if not p.name.startswith("."))


def _parse_date(text: str) -> datetime:
    return datetime.strptime(text, TWITTER_DATE)


def _tree_depth(node) -> int:
    """Profondità massima dell'albero in structure.json (dizionari annidati)."""
    if isinstance(node, dict) and node:
        return 1 + max(_tree_depth(child) for child in node.values())
    return 0


# ----------------------------------------------------------------------
# Passaggio 1: dai file JSON al record piatto
# ----------------------------------------------------------------------
def extract_record(thread_dir: Path) -> dict:
    """Legge un thread PHEME e restituisce il suo record piatto."""
    source_dirs = [d for d in thread_dir.glob("source-tweet*") if d.is_dir()]
    if not source_dirs or not _json_files(source_dirs[0]):
        raise FileNotFoundError(f"Tweet originale non trovato in {thread_dir}")
    tweet = _read_json(_json_files(source_dirs[0])[0])
    user = tweet.get("user", {})
    t0 = _parse_date(tweet["created_at"])

    # Risposte arrivate entro MINUTI_REAZIONI dalla pubblicazione
    risposte = 0
    for path in _json_files(thread_dir / "reactions"):
        minuti = (_parse_date(_read_json(path)["created_at"]) - t0).total_seconds() / 60
        if 0 <= minuti <= MINUTI_REAZIONI:
            risposte += 1

    structure_path = thread_dir / "structure.json"
    structure = _read_json(structure_path) if structure_path.exists() else {}

    return {
        "text": tweet.get("text", ""),
        "followers_count": user.get("followers_count", 0),
        "friends_count": user.get("friends_count", 0),
        "verified": bool(user.get("verified", False)),
        "account_age_days": (t0 - _parse_date(user["created_at"])).days,
        "conversation_depth": _tree_depth(structure),
        "replies_first_30_min": risposte,
    }


# ----------------------------------------------------------------------
# Passaggio 2: dal record piatto alle variabili numeriche
# ----------------------------------------------------------------------
def features_from_record(record: dict) -> dict:
    """Calcola le 14 variabili da un record piatto (reale o sintetico)."""
    text = str(record["text"])
    lettere = [c for c in text if c.isalpha()]
    follower = max(int(record["followers_count"]), 0)
    following = max(int(record["friends_count"]), 0)
    return {
        # Linguistiche: calcolate solo dal testo, così valgono anche per i sintetici
        "n_caratteri": len(text),
        "n_parole": len(text.split()),
        "n_esclamativi": text.count("!"),
        "n_interrogativi": text.count("?"),
        "quota_maiuscole": sum(c.isupper() for c in lettere) / max(len(lettere), 1),
        "ha_url": int("http" in text),
        "n_hashtag": len(re.findall(r"#\w+", text)),
        # compound: da -1 (molto negativo) a +1 (molto positivo)
        "sentiment": _sentiment.polarity_scores(text)["compound"],
        # Fonte: log1p comprime i valori molto grandi (milioni di follower)
        "log_follower": np.log1p(follower),
        "verificato": int(bool(record["verified"])),
        "eta_account_giorni": int(record["account_age_days"]),
        # Conversazione
        "log_rapporto_follower_following": np.log1p(follower) - np.log1p(following),
        "profondita_conversazione": int(record["conversation_depth"]),
        # Prime reazioni
        "risposte_primi_minuti": int(record["replies_first_30_min"]),
    }
