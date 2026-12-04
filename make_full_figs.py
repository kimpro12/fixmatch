import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

CN = ["airplane", "automobile", "bird", "cat", "deer",
      "dog", "frog", "horse", "ship", "truck"]
S = 42
runs = {
    "Supervised (250)": f"outputs/full_s{S}/sup_250_s{S}",
    "FixMatch (τ=0.95)": f"outputs/full_s{S}/fm_t095_250_s{S}",
    "FixMatch (τ=0.90)": f"outputs/full_s{S}/fm_t090_250_s{S}",
    "FixMatch (τ=0.85)": f"outputs/full_s{S}/fm_t085_250_s{S}",
    "FixMatch (τ=0.80)": f"outputs/full_s{S}/fm_t080_250_s{S}",
}
OUT = "report/figures_full"
os.makedirs(OUT, exist_ok=True)
os.makedirs("report/results", exist_ok=True)

dfs = {k: pd.read_csv(v + "/metrics.csv") for k, v in runs.items()}

# P1: Test accuracy vs epoch
plt.figure(figsize=(7, 4.5))
for k, df in dfs.items():
    plt.plot(df["epoch"], df["test_accuracy"] * 100, label=k, linewidth=1.8)
plt.xlabel("Epoch")
plt.ylabel("Test Accuracy (%)")
plt.title("Test Accuracy vs Epoch (SimpleCNN, CIFAR-10 250 labels, seed 42)")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT + "/P1_test_accuracy_200ep.png", dpi=150)
plt.close()

# P2: Pseudo-label coverage vs epoch
fm_keys = ["FixMatch (τ=0.95)", "FixMatch (τ=0.90)", "FixMatch (τ=0.85)", "FixMatch (τ=0.80)"]
plt.figure(figsize=(7, 4.5))
for k in fm_keys:
    df = dfs[k]
    plt.plot(df["epoch"], df["pl_coverage"] * 100, label=k, linewidth=1.8)
plt.xlabel("Epoch")
plt.ylabel("Pseudo-Label Coverage (%)")
plt.title("Pseudo-Label Coverage vs Epoch (seed 42)")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT + "/P2_coverage_200ep.png", dpi=150)
plt.close()

# P3: Pseudo-label precision vs epoch
plt.figure(figsize=(7, 4.5))
for k in fm_keys:
    df = dfs[k]
    plt.plot(df["epoch"], df["pl_precision"] * 100, label=k, linewidth=1.8)
plt.xlabel("Epoch")
plt.ylabel("Pseudo-Label Precision (%)")
plt.title("Pseudo-Label Precision vs Epoch (seed 42)")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT + "/P3_precision_200ep.png", dpi=150)
plt.close()

# P4: Per-class acceptance rate (τ=0.95 vs τ=0.85, last epoch)
plt.figure(figsize=(7.5, 4.5))
w = 0.35
for i, k in enumerate(["FixMatch (τ=0.95)", "FixMatch (τ=0.85)"]):
    dfp = pd.read_csv(runs[k] + "/per_class_metrics.csv")
    sub = dfp[dfp.epoch == dfp.epoch.max()].sort_values("class_id")
    plt.bar([x + i * w for x in range(10)], sub["acceptance_rate"].values * 100,
            width=w, label=k)
plt.xticks([x + w / 2 for x in range(10)], CN, rotation=30, ha="right")
plt.xlabel("Class")
plt.ylabel("Acceptance Rate (%)")
plt.title("Per-Class Pseudo-Label Acceptance Rate (Epoch 200, seed 42)")
plt.grid(axis="y", alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT + "/P4_accepted_per_class.png", dpi=150)
plt.close()

# P6: Fixed-threshold trade-off (τ in {0.80, 0.85, 0.90, 0.95})
T, A, P, C = [], [], [], []
for k, t in [
    ("FixMatch (τ=0.80)", 0.80),
    ("FixMatch (τ=0.85)", 0.85),
    ("FixMatch (τ=0.90)", 0.90),
    ("FixMatch (τ=0.95)", 0.95),
]:
    last = dfs[k].iloc[-1]
    T.append(t)
    A.append(last.test_accuracy * 100)
    P.append(last.pl_precision * 100)
    C.append(last.pl_coverage * 100)
fig, ax1 = plt.subplots(figsize=(7, 4.5))
ax1.plot(T, A, "o-", label="Test Accuracy (%)", linewidth=1.8)
ax1.plot(T, P, "s-", label="PL Precision (%)", linewidth=1.8)
ax1.set_xlabel("Confidence Threshold (τ)")
ax1.set_ylabel("Accuracy / Precision (%)")
ax1.grid(alpha=0.3)
ax2 = ax1.twinx()
ax2.plot(T, C, "^-", color="green", label="PL Coverage (%)", linewidth=1.8)
ax2.set_ylabel("PL Coverage (%)")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
plt.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
plt.title("Fixed-Threshold Trade-off (SimpleCNN, 200ep, seed 42)")
plt.tight_layout()
plt.savefig(OUT + "/P6_threshold_tradeoff.png", dpi=150)
plt.close()

# P7: Confusion matrices (Supervised vs FixMatch τ=0.95 & τ=0.85)
for tag, k in [
    ("sup250", "Supervised (250)"),
    ("fm095", "FixMatch (τ=0.95)"),
    ("fm085", "FixMatch (τ=0.85)"),
]:
    cm = np.array(json.load(open(runs[k] + "/confusion_matrix_last.json")))
    _, ax = plt.subplots(figsize=(6.2, 5.2))
    ConfusionMatrixDisplay(cm, display_labels=[c[:4] for c in CN]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    plt.title(f"{k} — Seed 42 (200ep)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/P7_confusion_{tag}.png", dpi=150)
    plt.close()

# Summary CSVs across all 3 seeds
methods = ["sup_250", "fm_t095_250", "fm_t090_250", "fm_t085_250", "fm_t080_250"]
rows = []
for s in [42, 123, 2026]:
    for m in methods:
        df = pd.read_csv(f"outputs/full_s{s}/{m}_s{s}/metrics.csv")
        b = df.loc[df.test_accuracy.idxmax()]
        l = df.iloc[-1]
        rows.append({
            "method": m,
            "seed": s,
            "best_test_accuracy": round(float(b.test_accuracy), 4),
            "final_test_accuracy": round(float(l.test_accuracy), 4),
            "macro_f1": round(float(b.macro_f1), 4),
            "pseudo_label_precision": round(float(l.pl_precision), 4),
            "pseudo_label_coverage": round(float(l.pl_coverage), 4),
        })
pd.DataFrame(rows).to_csv("report/results/full_results.csv", index=False)
agg = (
    pd.DataFrame(rows)
    .groupby("method")[["best_test_accuracy", "final_test_accuracy", "macro_f1",
                        "pseudo_label_precision", "pseudo_label_coverage"]]
    .agg(["mean", "std"])
    .round(4)
)
agg.to_csv("report/results/aggregate_mean_std.csv")
print(agg)
print("FIGURES+CSVs OK")
