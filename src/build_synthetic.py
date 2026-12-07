"""
Controlla e filtra le risposte dell'AI generativa, poi calcola le variabili.

    python src/build_synthetic.py

I filtri, in ordine:
  1. formato:   righe che non sono JSON valido o mancano di qualche campo
  2. plausibilità: valori impossibili (testo oltre 150 caratteri, numeri negativi...)
  3. duplicati: lo stesso testo generato più volte
  4. fedeltà del testo: troppe parole in comune con un rumour reale del training set
     (indice di Jaccard >= --soglia_jaccard) -> l'AI ha quasi copiato un esempio
  5. fedeltà delle variabili: un tweet sintetico più vicino a un rumour reale di quanto
     lo siano di solito due rumour reali tra loro (distanza sotto il quantile
     --quantile_dcr) -> è una quasi-copia nello spazio delle variabili

Alla fine scrive un rapporto sulla qualità dei dati sintetici:
  - varietà: deviazione standard di ogni variabile, sintetici rispetto ai reali
  - test del discriminatore: quanto bene una regressione logistica distingue
    sintetici e reali (ROC-AUC 0.5 = indistinguibili, 1.0 = del tutto diversi)
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from feature_extractor import ALL_FEATURES, RECORD_FIELDS, features_from_record


def parse_risposte(cartella: Path):
    """Legge tutte le righe JSON delle risposte. Restituisce (record, righe_scartate)."""
    record, scartate = [], 0
    for path in sorted(cartella.glob("*")):
        if path.suffix not in {".jsonl", ".txt", ".json"}:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip().rstrip(",")
            if not line or line.startswith("```"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                scartate += 1
                continue
            if isinstance(r, dict):
                r["file"] = path.name
                record.append(r)
            else:
                scartate += 1
    return record, scartate


def is_plausible(r: dict) -> bool:
    """Controlla che il record abbia tutti i campi e valori possibili."""
    try:
        if not all(k in r for k in RECORD_FIELDS):
            return False
        testo = str(r["text"]).strip()
        numeri = [int(r[k]) for k in ["followers_count", "friends_count", "account_age_days",
                                      "conversation_depth", "replies_first_30_min"]]
        return (0 < len(testo) <= 150 and min(numeri) >= 0
                and int(r["account_age_days"]) <= 3300
                and int(r["followers_count"]) <= 100_000_000
                and int(r["conversation_depth"]) <= 50
                and int(r["replies_first_30_min"]) <= 2000
                and str(r["verified"]).lower() in {"true", "false", "0", "1"})
    except (TypeError, ValueError):
        return False


def parole(testo: str) -> set:
    return set(re.findall(r"[a-z0-9']+", testo.lower()))


def jaccard_max(testo: str, insiemi_reali: list) -> float:
    """Massima somiglianza di Jaccard tra un testo e tutti i testi reali."""
    a = parole(testo)
    if not a:
        return 1.0
    return max(len(a & b) / len(a | b) for b in insiemi_reali if b) if insiemi_reali else 0.0


def main():
    parser = argparse.ArgumentParser(description="Filtra i rumour sintetici e calcola le variabili")
    parser.add_argument("--risposte_dir", type=str, default="data/synthetic/risposte")
    parser.add_argument("--features_file", type=str, default="data/features.csv")
    parser.add_argument("--records", type=str, default="data/records.jsonl")
    parser.add_argument("--output", type=str, default="data/synthetic/synthetic_features.csv")
    parser.add_argument("--report", type=str, default="results/qualita_sintetici.txt")
    parser.add_argument("--soglia_jaccard", type=float, default=0.5)
    parser.add_argument("--quantile_dcr", type=float, default=0.05)
    args = parser.parse_args()

    righe_report = []

    def log(msg=""):
        print(msg)
        righe_report.append(msg)

    # --- Dati reali di riferimento: SOLO rumour del training set -----------------
    df = pd.read_csv(args.features_file)
    reali = df[(df["split"] == "train") & (df["label"] == 1)]
    with open(args.records, encoding="utf-8") as f:
        testi_reali = [parole(r["text"]) for r in map(json.loads, f)
                       if r["label"] == 1 and r["split"] == "train"]

    # --- 1-2. Formato e plausibilità ----------------------------------------------
    record, non_json = parse_risposte(Path(args.risposte_dir))
    totale = len(record) + non_json
    plausibili = [r for r in record if is_plausible(r)]
    for r in plausibili:
        r["verified"] = str(r["verified"]).lower() in {"true", "1"}

    # --- 3. Duplicati interni -----------------------------------------------------
    visti, unici = set(), []
    for r in plausibili:
        chiave = " ".join(sorted(parole(r["text"])))
        if chiave not in visti:
            visti.add(chiave)
            unici.append(r)

    # --- 4. Fedeltà del testo -----------------------------------------------------
    for r in unici:
        r["jaccard_max"] = jaccard_max(r["text"], testi_reali)
    non_copiati = [r for r in unici if r["jaccard_max"] < args.soglia_jaccard]

    if not non_copiati:
        raise SystemExit("Nessun tweet sintetico ha superato i filtri: controllate le risposte.")

    # --- 5. Fedeltà delle variabili (distanza dal rumour reale più vicino) --------
    sint = pd.DataFrame([{**features_from_record(r), "file": r["file"],
                          "jaccard_max": r["jaccard_max"]} for r in non_copiati])
    scaler = StandardScaler().fit(df.loc[df["split"] == "train", ALL_FEATURES])
    R = scaler.transform(reali[ALL_FEATURES])
    S = scaler.transform(sint[ALL_FEATURES])

    # Distanza tipica tra due rumour reali: vicino più prossimo escluso sé stesso
    d_reali = NearestNeighbors(n_neighbors=2).fit(R).kneighbors(R)[0][:, 1]
    soglia_dcr = np.quantile(d_reali, args.quantile_dcr)
    sint["dcr"] = NearestNeighbors(n_neighbors=1).fit(R).kneighbors(S)[0][:, 0]
    sint = sint[sint["dcr"] >= soglia_dcr].reset_index(drop=True)
    sint["label"] = 1
    sint["origine"] = "llm"

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sint.to_csv(args.output, index=False)

    # --- Rapporto -----------------------------------------------------------------
    log("RUMOUR SINTETICI: FILTRI")
    log(f"Righe lette:                      {totale}")
    log(f"  scartate, non JSON:             {non_json}")
    log(f"  scartate, campi o valori errati: {len(record) - len(plausibili)}")
    log(f"  scartate, duplicati:            {len(plausibili) - len(unici)}")
    log(f"  scartate, testo troppo simile:  {len(unici) - len(non_copiati)} "
        f"(Jaccard >= {args.soglia_jaccard})")
    log(f"  scartate, variabili troppo vicine a un reale: {len(non_copiati) - len(sint)} "
        f"(distanza < {soglia_dcr:.3f}, quantile {args.quantile_dcr} dei reali)")
    log(f"Rumour sintetici finali:          {len(sint)}")
    log(f"Rumour reali nel training set:    {len(reali)}")

    if len(sint) < 10:
        log("\nTroppo pochi sintetici per il rapporto di qualità.")
    else:
        S = scaler.transform(sint[ALL_FEATURES])
        log("\nVARIETÀ: deviazione standard delle variabili (scala originale)")
        tab = pd.DataFrame({
            "media_reali": reali[ALL_FEATURES].mean(),
            "media_sintetici": sint[ALL_FEATURES].mean(),
            "dev_std_reali": reali[ALL_FEATURES].std(),
            "dev_std_sintetici": sint[ALL_FEATURES].std(),
        })
        tab["rapporto_dev_std"] = tab["dev_std_sintetici"] / tab["dev_std_reali"].replace(0, np.nan)
        log(tab.round(3).to_string())
        log("rapporto_dev_std < 1: i sintetici variano meno dei reali; > 1: variano di più.")

        # Distanza media tra ogni punto e il suo vicino più prossimo nello stesso insieme
        nn_s = NearestNeighbors(n_neighbors=2).fit(S).kneighbors(S)[0][:, 1].mean()
        log(f"\nDistanza media dal vicino più prossimo: reali {d_reali.mean():.3f}, "
            f"sintetici {nn_s:.3f}")
        log(f"Somiglianza testuale media con il reale più simile (Jaccard): "
            f"{sint['jaccard_max'].mean():.3f}")

        # Test del discriminatore, su gruppi della stessa dimensione
        n = min(len(R), len(S))
        rng = np.random.default_rng(42)
        X_disc = np.vstack([R[rng.choice(len(R), n, replace=False)],
                            S[rng.choice(len(S), n, replace=False)]])
        y_disc = np.array([0] * n + [1] * n)
        auc = cross_val_score(LogisticRegression(max_iter=1000), X_disc, y_disc,
                              cv=5, scoring="roc_auc").mean()
        log(f"\nTest del discriminatore (reali vs sintetici), ROC-AUC: {auc:.3f}")
        log("0.5 = indistinguibili; vicino a 1 = l'AI genera dati riconoscibili come diversi.")

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(righe_report), encoding="utf-8")
    print(f"\nSalvati {args.output} e {args.report}")


if __name__ == "__main__":
    main()
