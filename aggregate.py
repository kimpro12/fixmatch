import json
import numpy as np
import pandas as pd

seeds = [42, 123, 2026]
methods = ["sup_250", "fm_t095_250", "fm_t090_250", "fm_t085_250", "fm_t080_250"]

print("run | best_acc | final_acc | best_f1 | PLprec | PLcov | nan | split_ok")
for s in seeds:
    ref = None
    for m in methods:
        d = f"outputs/full_s{s}/{m}_s{s}"
        df = pd.read_csv(f"{d}/metrics.csv")
        sp = json.load(open(f"{d}/split.json"))
        if ref is None:
            ref = sp["indices_by_class"]
        row = df.loc[df.test_accuracy.idxmax()]
        last = df.iloc[-1]
        print(
            f"{m}_s{s} | {row.test_accuracy:.4f} | {last.test_accuracy:.4f} | "
            f"{row.macro_f1:.4f} | {last.pl_precision:.4f} | {last.pl_coverage:.4f} | "
            f"nan={int(df.isna().sum().sum())} | split={sp['indices_by_class'] == ref}"
        )

print("--- mean+-std (best acc over 3 seeds) ---")
for m in methods:
    vals = [
        pd.read_csv(f"outputs/full_s{s}/{m}_s{s}/metrics.csv").test_accuracy.max()
        for s in seeds
    ]
    print(f"{m}: {np.mean(vals):.4f} +- {np.std(vals, ddof=1):.4f} {[round(float(v), 4) for v in vals]}")
