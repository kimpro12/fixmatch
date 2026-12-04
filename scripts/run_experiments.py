"""Experiment runner: python scripts/run_experiments.py --suite core|thresholds|smoke|quick [--epochs N] [--seed S] [--outbase outputs]."""
from __future__ import annotations
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.utils.config import load_config
from src.training.trainer import train_one_run

BASE = os.path.join(os.path.dirname(__file__), "..", "configs")


def _is_completed(out_dir: str, target_epochs: int) -> bool:
    if os.path.exists(os.path.join(out_dir, "done.json")) and os.path.exists(os.path.join(out_dir, "metrics.csv")):
        return True
    metrics_path = os.path.join(out_dir, "metrics.csv")
    cm_path = os.path.join(out_dir, "confusion_matrix_last.json")
    if not (os.path.exists(metrics_path) and os.path.exists(cm_path)):
        return False
    try:
        with open(metrics_path) as f:
            lines = [ln for ln in f if ln.strip()]
        return (len(lines) - 1) >= target_epochs
    except Exception:
        return False


def run_cfg(base_yaml: str, out_name: str, patch: dict, outbase: str, skip_existing: bool = False):
    cfg = load_config(os.path.join(BASE, base_yaml))
    for k, v in patch.items():
        parts = k.split(".")
        d = cfg
        for pp in parts[:-1]:
            if pp not in d or not isinstance(d[pp], dict):
                d[pp] = {}
            d = d[pp]
        d[parts[-1]] = v
    out_dir = os.path.join(outbase, out_name)
    if skip_existing and _is_completed(out_dir, cfg["training"]["epochs"]):
        print(f"=== SKIP {out_name} (already completed {cfg['training']['epochs']} epochs) ===", flush=True)
        return None
    print(f"=== RUN {out_name} from {base_yaml} patch={patch} ===", flush=True)
    r = train_one_run(cfg, out_dir)
    print(f"=== DONE {out_name}: {r} ===", flush=True)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="core", choices=["core", "thresholds", "smoke", "quick"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--outbase", default="outputs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    def ep(d):
        if args.epochs is not None:
            d["training.epochs"] = args.epochs
        d["seed"] = args.seed
        return d

    if args.suite == "smoke":
        for method in ("supervised", "fixmatch"):
            patch = {"method": method, "seed": args.seed}
            if args.epochs is not None:
                patch["training.epochs"] = args.epochs
            run_cfg("smoke.yaml", f"smoke_{method}", patch, args.outbase, skip_existing=args.skip_existing)
    elif args.suite == "quick":
        e = args.epochs or 30
        run_cfg("supervised_cifar10.yaml", f"sup_250_s{args.seed}", ep({"training.epochs": e}), args.outbase, args.skip_existing)
        for tag, t in [("095", 0.95), ("090", 0.90), ("085", 0.85), ("080", 0.80)]:
            run_cfg(
                "fixmatch_cifar10.yaml",
                f"fm_t{tag}_250_s{args.seed}",
                ep({"training.epochs": e, "fixmatch.threshold": t}),
                args.outbase,
                args.skip_existing,
            )
    elif args.suite == "core":
        e = args.epochs
        jobs = [
            ("supervised_cifar10.yaml", f"sup_250_s{args.seed}", {"training.epochs": e} if e else {}),
            ("fixmatch_cifar10.yaml", f"fm_t095_250_s{args.seed}", {"fixmatch.threshold": 0.95, **({"training.epochs": e} if e else {})}),
            ("fixmatch_cifar10.yaml", f"fm_t090_250_s{args.seed}", {"fixmatch.threshold": 0.90, **({"training.epochs": e} if e else {})}),
            ("fixmatch_cifar10.yaml", f"fm_t085_250_s{args.seed}", {"fixmatch.threshold": 0.85, **({"training.epochs": e} if e else {})}),
            ("fixmatch_cifar10.yaml", f"fm_t080_250_s{args.seed}", {"fixmatch.threshold": 0.80, **({"training.epochs": e} if e else {})}),
        ]
        for base, name, patch in jobs:
            patch = {k: v for k, v in patch.items() if v is not None}
            patch["seed"] = args.seed
            run_cfg(base, name, patch, args.outbase, skip_existing=args.skip_existing)
    elif args.suite == "thresholds":
        for t in [0.80, 0.85, 0.90, 0.95, 0.99]:
            patch = {"fixmatch.threshold": t, "seed": args.seed}
            if args.epochs is not None:
                patch["training.epochs"] = args.epochs
            tag = f"{t:.2f}".replace(".", "")
            run_cfg("fixmatch_cifar10.yaml", f"fm_t{tag}_250_s{args.seed}", patch, args.outbase, args.skip_existing)


if __name__ == "__main__":
    main()
