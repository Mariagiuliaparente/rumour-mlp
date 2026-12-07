"""
Prepara i prompt per generare rumour sintetici con l'AI generativa.

Ogni prompt mostra all'AI un piccolo gruppo DIVERSO di rumour reali, presi SOLO
dal training set (mai dal test set, altrimenti il test non sarebbe più indipendente).
Cambiare gli esempi a ogni prompt aumenta la varietà dei dati generati.

    python src/make_prompts.py --n_prompt 30 --esempi 10 --per_prompt 50

Poi incollate ogni prompt in un'AI generativa (ChatGPT, Claude, Gemini, Copilot Chat...)
e salvate ogni risposta come data/synthetic/risposte/risposta_XX.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feature_extractor import RECORD_FIELDS


def main():
    parser = argparse.ArgumentParser(description="Crea i prompt per l'AI generativa")
    parser.add_argument("--records", type=str, default="data/records.jsonl")
    parser.add_argument("--template", type=str, default="prompts/prompt_template.txt")
    parser.add_argument("--out_dir", type=str, default="data/synthetic/prompts")
    parser.add_argument("--n_prompt", type=int, default=30)
    parser.add_argument("--esempi", type=int, default=10, help="Esempi reali per prompt")
    parser.add_argument("--per_prompt", type=int, default=50, help="Tweet da generare per prompt")
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    with open(args.records, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    # Solo rumour del training set
    rumour_train = [r for r in records if r["label"] == 1 and r["split"] == "train"]
    print(f"Rumour disponibili nel training set: {len(rumour_train)}")

    rng = np.random.default_rng(args.random_state)
    ordine = rng.permutation(len(rumour_train))
    template = Path(args.template).read_text(encoding="utf-8")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("data/synthetic/risposte").mkdir(parents=True, exist_ok=True)

    usati = []
    for p in range(args.n_prompt):
        # Esempi diversi per ogni prompt: scorriamo l'ordine casuale senza ripetizioni
        # finché è possibile, poi ricominciamo dall'inizio
        posizioni = [(p * args.esempi + i) % len(ordine) for i in range(args.esempi)]
        esempi = [rumour_train[ordine[i]] for i in posizioni]
        righe = "\n".join(json.dumps({k: e[k] for k in RECORD_FIELDS}, ensure_ascii=False)
                          for e in esempi)
        prompt = template.format(n_esempi=args.esempi, n_nuovi=args.per_prompt, esempi=righe)
        (out_dir / f"prompt_{p + 1:02d}.txt").write_text(prompt, encoding="utf-8")
        usati += [{"prompt": p + 1, "tweet_id": e["tweet_id"]} for e in esempi]

    pd.DataFrame(usati).to_csv("data/synthetic/esempi_usati.csv", index=False)
    print(f"Creati {args.n_prompt} prompt in {out_dir}")
    print(f"Tweet sintetici attesi: {args.n_prompt * args.per_prompt} (prima dei filtri)")
    print("Salvate ogni risposta come data/synthetic/risposte/risposta_XX.jsonl "
          "e annotate modello e data in data/synthetic/registro_generazione.md")


if __name__ == "__main__":
    main()
