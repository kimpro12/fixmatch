"""Main training loop for supervised / fixmatch (/ optional adaptive_fixmatch)."""
from __future__ import annotations
import csv
import json
import os
import subprocess

import torch
import torch.nn.functional as F
import yaml
from torchvision.datasets import CIFAR10

from src.data.cifar10 import build_loaders, CIFAR10_CLASSES
from src.data.splits import make_balanced_split, save_split
from src.models import build_model
from src.ssl.fixmatch import generate_pseudo_labels, fixed_threshold_mask, compute_fixmatch_loss
from src.ssl.adaptive_threshold import AdaptiveThreshold
from src.metrics.classification import evaluate_model
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.utils.seed import set_seed, resolve_device


def _cycle(loader):
    while True:
        for b in loader:
            yield b


def _get_targets(root: str):
    base = CIFAR10(root=root, train=True, download=True, transform=None)
    return list(base.targets)


def train_one_run(cfg: dict, out_dir: str, resume: str | None = None, debug: bool = False) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = resolve_device(cfg.get("device", "cuda"))
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    method = cfg.get("method", "fixmatch")

    # ---- deterministic class-balanced split ----
    root = cfg["data"].get("root", "./data")
    num_labeled = cfg["data"].get("num_labeled", 250)
    include_in_un = cfg["data"].get("include_labeled_in_unlabeled", False)
    targets = _get_targets(root)
    split = make_balanced_split(targets, num_labeled, 10, seed, include_in_un)
    save_split(
        {
            "seed": split["seed"],
            "num_labeled": split["num_labeled"],
            "include_labeled_in_unlabeled": split["include_labeled_in_unlabeled"],
            "indices_by_class": split["indices_by_class"],
        },
        os.path.join(out_dir, "split.json"),
    )

    labeled_loader, unlabeled_loader, test_loader = build_loaders(
        cfg, split["labeled_indices"], split["unlabeled_indices"], pin_memory=is_cuda
    )

    model = build_model(cfg).to(device)
    opt_cfg = cfg["training"]
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=opt_cfg["lr"],
        momentum=opt_cfg.get("momentum", 0.9),
        weight_decay=opt_cfg.get("weight_decay", 5e-4),
        nesterov=opt_cfg.get("nesterov", False),
    )

    epochs = opt_cfg["epochs"]
    steps_per_epoch = opt_cfg.get("steps_per_epoch", None)
    if steps_per_epoch is None:
        # Exact step parity across Supervised and FixMatch: 1 epoch = 1 pass over unlabeled pool.
        steps_per_epoch = max(1, len(unlabeled_loader)) if len(unlabeled_loader) > 0 else max(1, len(labeled_loader))
    total_steps = epochs * steps_per_epoch

    sched_name = opt_cfg.get("scheduler", "cosine")
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
        if sched_name == "cosine"
        else None
    )

    use_amp = bool(opt_cfg.get("amp", False)) and is_cuda
    amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    early_stopping_patience = opt_cfg.get("early_stopping_patience", None)
    early_stopping_min_delta = float(opt_cfg.get("early_stopping_min_delta", 0.0005))
    early_stopping_min_epochs = int(opt_cfg.get("early_stopping_min_epochs", 0))
    no_improve_epochs = 0
    best_es_acc = 0.0
    stopped_early = False

    # Optional adaptive manager (disabled by default)
    adapt_cfg = cfg.get("adaptive", {})
    adaptive = None
    if method == "adaptive_fixmatch" or adapt_cfg.get("enabled", False):
        warmup_fraction = adapt_cfg.get("warmup_fraction", 0.10)
        warmup_steps = int(warmup_fraction * total_steps)
        adaptive = AdaptiveThreshold(
            10,
            beta=adapt_cfg.get("beta", 0.9),
            tau_min=adapt_cfg.get("tau_min", 0.80),
            tau_max=adapt_cfg.get("tau_max", 0.95),
            warmup_steps=warmup_steps,
            device=device,
        )
        method = "adaptive_fixmatch"

    fixed_threshold = cfg.get("fixmatch", {}).get("threshold", 0.95)
    lambda_u = opt_cfg.get("lambda_u", 1.0)
    log_every = cfg.get("logging", {}).get("log_every_steps", 50)
    eval_every = cfg.get("logging", {}).get("eval_every_epochs", 1)
    save_every = cfg.get("logging", {}).get("save_every_epochs", 10)

    # save config + metadata
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    meta = {
        "seed": seed,
        "method": method,
        "model": cfg.get("model", {}),
        "num_params": sum(p.numel() for p in model.parameters()),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "total_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
    }
    try:
        meta["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        meta["git_commit"] = None
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    metrics_path = os.path.join(out_dir, "metrics.csv")
    perclass_path = os.path.join(out_dir, "per_class_metrics.csv")

    start_epoch, global_step, best_acc = 0, 0, 0.0
    if resume:
        ckpt = load_checkpoint(resume, model, optimizer, scheduler, map_location=device)
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        best_acc = ckpt.get("best_metric", 0.0)
        if adaptive is not None and ckpt.get("adaptive_threshold_state") is not None:
            adaptive.load_state_dict(ckpt["adaptive_threshold_state"])

    lab_iter = _cycle(labeled_loader)
    unl_iter = _cycle(unlabeled_loader) if method != "supervised" else None

    fieldnames = [
        "epoch", "global_step", "train_loss_total", "train_loss_supervised",
        "train_loss_unsupervised", "pseudo_label_acceptance_rate",
        "mean_pseudo_label_confidence", "learning_rate", "test_accuracy",
        "macro_f1", "pl_precision", "pl_coverage",
    ]
    if adaptive is not None:
        for c in range(10):
            fieldnames.append(f"tau_class_{c}")
        for c in range(10):
            fieldnames.append(f"ema_conf_class_{c}")

    with open(metrics_path, "a" if resume else "w", newline="") as f:
        if not resume or os.path.getsize(metrics_path) == 0:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    if not resume and method != "supervised":
        with open(perclass_path, "w", newline="") as f:
            csv.DictWriter(
                f,
                fieldnames=[
                    "epoch", "class_id", "class_name", "predicted_count",
                    "accepted_count", "acceptance_rate", "pseudo_label_precision",
                    "test_accuracy", "threshold",
                ],
            ).writeheader()

    for epoch in range(start_epoch, epochs):
        model.train()
        # GPU-resident accumulators -> zero per-step host-device sync stalls
        sum_ls = torch.zeros((), dtype=torch.float64, device=device)
        sum_lu = torch.zeros((), dtype=torch.float64, device=device)
        sum_tot = torch.zeros((), dtype=torch.float64, device=device)
        sum_acc_rate = torch.zeros((), dtype=torch.float64, device=device)
        sum_conf = torch.zeros((), dtype=torch.float64, device=device)
        pred_counts = torch.zeros(10, dtype=torch.long, device=device)
        acc_counts = torch.zeros(10, dtype=torch.long, device=device)
        acc_correct = torch.zeros(10, dtype=torch.long, device=device)
        tot_correct_acc = torch.zeros((), dtype=torch.long, device=device)
        tot_acc = torch.zeros((), dtype=torch.long, device=device)
        tot_all = 0
        n_batches = 0

        for step_in_ep in range(steps_per_epoch):
            x_l, y_l = next(lab_iter)
            x_l = x_l.to(device, non_blocking=is_cuda)
            y_l = y_l.to(device, non_blocking=is_cuda)

            if method == "supervised":
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits_l = model(x_l)
                    loss_s = F.cross_entropy(logits_l, y_l)
                    loss = loss_s
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                global_step += 1
                sum_ls += loss_s.detach()
                sum_tot += loss.detach()
                n_batches += 1
                continue

            x_uw, x_us, y_gt = next(unl_iter)
            x_uw = x_uw.to(device, non_blocking=is_cuda)
            x_us = x_us.to(device, non_blocking=is_cuda)
            y_gt_d = y_gt.to(device, non_blocking=is_cuda)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                with torch.no_grad():
                    logits_uw = model(x_uw)
                    confidence, pseudo_labels = generate_pseudo_labels(logits_uw)

                if method == "adaptive_fixmatch":
                    assert adaptive is not None
                    adaptive.update(confidence, pseudo_labels)
                    sample_th = adaptive.sample_thresholds(pseudo_labels, global_step)
                    mask = confidence.ge(sample_th)
                else:
                    mask = fixed_threshold_mask(confidence, fixed_threshold)

                bs_l = x_l.size(0)
                logits_lus = model(torch.cat([x_l, x_us], dim=0))
                logits_l = logits_lus[:bs_l]
                logits_us = logits_lus[bs_l:]

                loss_s = F.cross_entropy(logits_l, y_l)
                loss_u = compute_fixmatch_loss(logits_us, pseudo_labels, mask)
                loss = loss_s + lambda_u * loss_u

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
            global_step += 1

            # Analysis-only GPU stats (never influence training or gradients)
            with torch.no_grad():
                correct = pseudo_labels.eq(y_gt_d)
                accepted_mask = mask
                accepted_correct_mask = mask & correct

                batch_total = pseudo_labels.numel()
                batch_acc = accepted_mask.sum()
                batch_acc_corr = accepted_correct_mask.sum()

                sum_ls += loss_s.detach()
                sum_lu += loss_u.detach()
                sum_tot += loss.detach()
                sum_acc_rate += batch_acc.to(torch.float64) / max(batch_total, 1)
                sum_conf += confidence.mean().to(torch.float64)
                tot_acc += batch_acc
                tot_correct_acc += batch_acc_corr
                tot_all += batch_total

                pred_counts.scatter_add_(0, pseudo_labels, torch.ones_like(pseudo_labels))
                acc_counts.scatter_add_(0, pseudo_labels, accepted_mask.to(torch.long))
                acc_correct.scatter_add_(0, pseudo_labels, accepted_correct_mask.to(torch.long))
                n_batches += 1

                if debug and (global_step % max(log_every, 1) == 0):
                    print(
                        f"[ep{epoch + 1} st{global_step}] Ls={loss_s.item():.3f} "
                        f"Lu={loss_u.item():.3f} acc_rate={batch_acc.item() / max(batch_total, 1):.3f} "
                        f"meanconf={confidence.mean().item():.3f}",
                        flush=True,
                    )

        # Single host-device sync at epoch end
        denom = max(n_batches, 1)
        avg_ls = (sum_ls / denom).item()
        avg_lu = (sum_lu / denom).item() if method != "supervised" else 0.0
        avg_tot = (sum_tot / denom).item()
        avg_acc = (sum_acc_rate / denom).item() if method != "supervised" else 0.0
        avg_conf = (sum_conf / denom).item() if method != "supervised" else 0.0
        tot_acc_v = int(tot_acc.item())
        tot_corr_v = int(tot_correct_acc.item())
        pl_prec = tot_corr_v / tot_acc_v if tot_acc_v > 0 else 0.0
        pl_cov = tot_acc_v / tot_all if tot_all > 0 else 0.0
        lr_now = optimizer.param_groups[0]["lr"]

        test_acc, macro_f1 = 0.0, 0.0
        per_class_test = [0.0] * 10
        cm = None
        eval_ran = (epoch + 1) % eval_every == 0 or epoch == epochs - 1
        if eval_ran:
            res, _, _ = evaluate_model(model, test_loader, device)
            test_acc, macro_f1 = res["accuracy"], res["macro_f1"]
            per_class_test = res["per_class_accuracy"]
            cm = res["confusion_matrix"]

        row = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss_total": avg_tot,
            "train_loss_supervised": avg_ls,
            "train_loss_unsupervised": avg_lu,
            "pseudo_label_acceptance_rate": avg_acc,
            "mean_pseudo_label_confidence": avg_conf,
            "learning_rate": lr_now,
            "test_accuracy": test_acc,
            "macro_f1": macro_f1,
            "pl_precision": pl_prec if method != "supervised" else 0.0,
            "pl_coverage": pl_cov if method != "supervised" else 0.0,
        }
        if adaptive is not None:
            th_cpu = adaptive.thresholds(global_step).detach().cpu()
            ema_cpu = adaptive.class_ema_confidence.detach().cpu()
            for c in range(10):
                row[f"tau_class_{c}"] = float(th_cpu[c].item())
                row[f"ema_conf_class_{c}"] = float(ema_cpu[c].item())
        with open(metrics_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore").writerow(row)

        if method != "supervised":
            th_cpu = (
                adaptive.thresholds(global_step).detach().cpu()
                if adaptive is not None
                else torch.full((10,), fixed_threshold)
            )
            pc_cpu = pred_counts.cpu().tolist()
            ac_cpu = acc_counts.cpu().tolist()
            acc_corr_cpu = acc_correct.cpu().tolist()
            with open(perclass_path, "a", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "epoch", "class_id", "class_name", "predicted_count",
                        "accepted_count", "acceptance_rate", "pseudo_label_precision",
                        "test_accuracy", "threshold",
                    ],
                )
                for c in range(10):
                    pc, ac = int(pc_cpu[c]), int(ac_cpu[c])
                    w.writerow({
                        "epoch": epoch + 1,
                        "class_id": c,
                        "class_name": CIFAR10_CLASSES[c],
                        "predicted_count": pc,
                        "accepted_count": ac,
                        "acceptance_rate": (ac / pc if pc > 0 else 0.0),
                        "pseudo_label_precision": (float(acc_corr_cpu[c]) / ac if ac > 0 else 0.0),
                        "test_accuracy": per_class_test[c],
                        "threshold": float(th_cpu[c].item()),
                    })

        is_best = eval_ran and (test_acc > best_acc)
        if is_best:
            best_acc = test_acc
        if eval_ran:
            if test_acc > (best_es_acc + early_stopping_min_delta):
                best_es_acc = test_acc
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

        will_stop_early = (
            early_stopping_patience is not None
            and (epoch + 1) >= early_stopping_min_epochs
            and no_improve_epochs >= int(early_stopping_patience)
        )

        adapt_state = adaptive.state_dict() if adaptive is not None else None
        if (epoch + 1) % save_every == 0 or epoch == epochs - 1 or will_stop_early:
            save_checkpoint(
                os.path.join(out_dir, "checkpoint_last.pt"),
                epoch, global_step, model, optimizer, scheduler, adapt_state, best_acc, cfg,
            )
        if is_best:
            save_checkpoint(
                os.path.join(out_dir, "checkpoint_best.pt"),
                epoch, global_step, model, optimizer, scheduler, adapt_state, best_acc, cfg,
            )

        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1 or will_stop_early:
            tag = f"thr={fixed_threshold:.2f}" if method == "fixmatch" else method
            print(
                f"Epoch {epoch + 1}/{epochs} loss={avg_tot:.3f} Ls={avg_ls:.3f} Lu={avg_lu:.3f} "
                f"test_acc={test_acc * 100:.2f}% pl_prec={pl_prec * 100:.2f}% "
                f"pl_cov={pl_cov * 100:.2f}% ({tag})",
                flush=True,
            )

        if will_stop_early:
            stopped_early = True
            print(
                f"[EarlyStopping] Stopped at epoch {epoch + 1} "
                f"(no improvement >= {early_stopping_min_delta} for {no_improve_epochs} epochs, "
                f"best_acc={best_acc * 100:.2f}%)",
                flush=True,
            )
            break

    if cm is not None:
        with open(os.path.join(out_dir, "confusion_matrix_last.json"), "w") as f:
            json.dump(cm, f)
    summary = {
        "best_test_accuracy": best_acc,
        "final_epoch": (epoch + 1) if epochs > start_epoch else start_epoch,
        "stopped_early": stopped_early,
        "output_dir": out_dir,
    }
    with open(os.path.join(out_dir, "done.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary
