# Experiment comparison: rank 7 methods by validation Macro-F1.
import json
from pathlib import Path
import pandas as pd
from .dip import METHODS

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = []
    for method in METHODS:
        path = ROOT / "results" / method / "val_metrics.json"
        if path.exists():
            d = json.loads(path.read_text())
            rows.append({k: d[k] for k in (
                "method", "best_epoch", "accuracy", "macro_precision",
                "macro_recall", "macro_f1", "loss"
            )})
    if not rows:
        raise SystemExit("No experiments found; run python -m src.run_all first.")
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    out = ROOT / "results/validation_summary.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSelected by validation Macro-F1: {df.iloc[0]['method']}")
    print("Evaluate ONLY the chosen method on the held-out test set.")


if __name__ == "__main__":
    main()
