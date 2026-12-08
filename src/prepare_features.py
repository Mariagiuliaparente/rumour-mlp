"""
Legge tutti i thread di PHEME, calcola le variabili e fissa la divisione
training/test una volta per tutte.

Si esegue una sola volta, prima di ogni esperimento:
    python src/prepare_features.py --data_dir data/raw

Produce:
    data/features.csv   -> variabili numeriche + evento + etichetta + split (va su GitHub)
    data/records.jsonl  -> record piatti con il testo dei tweet (NON va su GitHub:
                           serve solo per scegliere gli esempi da mostrare all'AI generativa)
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from feature_extractor import ALL_FEATURES, extract_record, features_from_record

LABEL_FOLDERS = {"rumours": 1, "non-rumours": 0}

# I 5 eventi principali di PHEME, gli stessi usati nella letteratura (5.802 thread).
# La versione estesa ne contiene altri 4 molto piccoli, che per scelta escludiamo.
EVENTI_PRINCIPALI = ["charliehebdo", "ferguson", "germanwings", "ottawashooting", "sydneysiege"]


def find_threads(data_dir: Path):
    """Restituisce (cartella del thread, nome dell'evento, etichetta) per ogni thread."""
    for label_dir in sorted(data_dir.rglob("*")):
        if label_dir.is_dir() and label_dir.name in LABEL_FOLDERS:
            evento = label_dir.parent.name.split("-")[0]   # es. "charliehebdo"
            for thread_dir in sorted(label_dir.iterdir()):
                if thread_dir.is_dir() and not thread_dir.name.startswith("."):
                    yield thread_dir, evento, LABEL_FOLDERS[label_dir.name]


def main():
    parser = argparse.ArgumentParser(description="Estrae le variabili dai thread PHEME")
    parser.add_argument("--data_dir", type=str, default="data/raw",
                        help="Cartella in cui avete estratto l'archivio PHEME")
    parser.add_argument("--output", type=str, default="data/features.csv")
    parser.add_argument("--records", type=str, default="data/records.jsonl")
    parser.add_argument("--eventi", nargs="+", default=EVENTI_PRINCIPALI,
                        help="Eventi da includere (default: i 5 principali); 'tutti' per includerli tutti")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    tutti = args.eventi == ["tutti"]
    rows, records, errori, esclusi = [], [], 0, set()
    for thread_dir, evento, label in find_threads(Path(args.data_dir)):
        if not tutti and evento not in args.eventi:
            esclusi.add(evento)
            continue
        try:
            record = extract_record(thread_dir)
        except (FileNotFoundError, KeyError, ValueError) as e:
            errori += 1
            print(f"Thread saltato: {thread_dir.name} ({e})")
            continue
        info = {"tweet_id": thread_dir.name, "evento": evento, "label": label}
        rows.append({**info, **features_from_record(record)})
        records.append({**info, **record})

    if not rows:
        raise SystemExit(f"Nessun thread trovato in {args.data_dir}: controllate il percorso")

    df = pd.DataFrame(rows, columns=["tweet_id", "evento", "label"] + ALL_FEATURES)

    # Divisione training/test FISSA, stratificata sull'etichetta. Tutti gli esperimenti
    # (sbilanciato, oversampling, SMOTE, AI generativa) usano lo stesso test set reale.
    train_idx, _ = train_test_split(df.index, test_size=args.test_size,
                                    random_state=args.random_state, stratify=df["label"])
    df["split"] = "test"
    df.loc[train_idx, "split"] = "train"

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    split_by_id = dict(zip(df["tweet_id"], df["split"]))
    with open(args.records, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({**r, "split": split_by_id[r["tweet_id"]]}, ensure_ascii=False) + "\n")

    print(f"\nEventi inclusi: {', '.join(sorted(df['evento'].unique()))}")
    if esclusi:
        print(f"Eventi esclusi: {', '.join(sorted(esclusi))}")
    print(f"Thread letti: {len(df)} (saltati: {errori})")
    print("\nDistribuzione delle classi (1 = rumour):")
    print(pd.crosstab(df["split"], df["label"], margins=True).to_string())
    print("\nThread per evento:")
    print(df["evento"].value_counts().to_string())
    print(f"\nFile salvati: {args.output} e {args.records}")


if __name__ == "__main__":
    main()
