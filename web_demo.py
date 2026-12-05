"""FastAPI backend for the FixMatch (SimpleCNN) Technical Walkthrough & Interactive Demo.

Run locally:
    uvicorn web_demo:app --host 0.0.0.0 --port 8501
"""
from __future__ import annotations

import base64
import io
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from torchvision.datasets import CIFAR10

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.cifar10 import CIFAR10_CLASSES
from src.data.splits import make_balanced_split
from src.data.transforms import CIFAR10_MEAN, CIFAR10_STD, eval_transform, strong_transform, weak_transform
from src.models import build_model
from src.ssl.fixmatch import generate_pseudo_labels

SUP_CKPT_PATH = ROOT_DIR / "demo_ckpts" / "sup_250_s42" / "checkpoint_best.pt"
FM_CKPT_PATH = ROOT_DIR / "demo_ckpts" / "fm_t090_250_s42" / "checkpoint_best.pt"
PREDS_NPZ_PATH = ROOT_DIR / "demo_ckpts" / "test_preds_2000.npz"
FETCH_DIR = ROOT_DIR / "fetch" / "full"
CURVES_DIR = FETCH_DIR / "curves_s42"
DATA_ROOT = str(ROOT_DIR / "data")
WEB_DIR = ROOT_DIR / "web"

CLASS_VI = [
    "máy bay", "ô tô", "chim", "mèo", "hươu",
    "chó", "ếch", "ngựa", "tàu thuỷ", "xe tải",
]

app = FastAPI(title="FixMatch SimpleCNN Interactive Walkthrough")

# ===================== STATE INITIALIZATION =====================
STATE: dict[str, Any] = {}


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    img = (t.detach().cpu() * std + mean).clamp(0.0, 1.0)
    arr = (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def _center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def _load_model(path: Path):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = ck.get("config", {"model": {"name": "simple_cnn", "channels": [64, 128, 256], "num_classes": 10}})
    m = build_model(cfg)
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m, ck


def _init_state():
    if STATE.get("ready"):
        return
    sup_m, sup_ck = _load_model(SUP_CKPT_PATH)
    fm_m, fm_ck = _load_model(FM_CKPT_PATH)
    train_raw = CIFAR10(root=DATA_ROOT, train=True, download=True, transform=None)
    test_raw = CIFAR10(root=DATA_ROOT, train=False, download=True, transform=None)
    sp42 = make_balanced_split(train_raw.targets, num_labeled=250, num_classes=10, seed=42, include_labeled_in_unlabeled=False)

    if PREDS_NPZ_PATH.exists():
        d = np.load(str(PREDS_NPZ_PATH))
        ys_2k, sup_probs_2k, fm_probs_2k = d["ys"], d["sup_probs"], d["fm_probs"]
    else:
        tf = eval_transform()
        xs = torch.stack([tf(test_raw[i][0]) for i in range(2000)], dim=0)
        ys_2k = np.array([test_raw[i][1] for i in range(2000)], dtype=np.int64)
        sp, fp = [], []
        with torch.inference_mode():
            for s in range(0, 2000, 256):
                sp.append(torch.softmax(sup_m(xs[s : s + 256]), dim=1).numpy())
                fp.append(torch.softmax(fm_m(xs[s : s + 256]), dim=1).numpy())
        sup_probs_2k = np.concatenate(sp, axis=0)
        fm_probs_2k = np.concatenate(fp, axis=0)

    # Clean SimpleCNN layer breakdown (verified dynamically from model weights)
    layers_info = [
        {"name": "Đầu vào (1 Batch)", "ops": "Gộp 64 ảnh có nhãn + 448 ảnh không nhãn", "shape": "[512, 3, 32, 32]", "params": 0},
        {"name": "Khối Conv 1", "ops": "2 × Conv 3×3 (64 kênh) + MaxPool", "shape": "[512, 64, 16, 16]", "params": sum(p.numel() for p in fm_m.features[0].parameters())},
        {"name": "Khối Conv 2", "ops": "2 × Conv 3×3 (128 kênh) + MaxPool", "shape": "[512, 128, 8, 8]", "params": sum(p.numel() for p in fm_m.features[1].parameters())},
        {"name": "Khối Conv 3", "ops": "2 × Conv 3×3 (256 kênh) + MaxPool", "shape": "[512, 256, 4, 4]", "params": sum(p.numel() for p in fm_m.features[2].parameters())},
        {"name": "Gom đặc trưng", "ops": "Global Average Pooling", "shape": "[512, 256]", "params": 0},
        {"name": "Lớp phân loại", "ops": "Linear (256 → 10 lớp), tách 64 & 448 đầu ra", "shape": "[512, 10] → 64 & 448", "params": sum(p.numel() for p in fm_m.classifier.parameters())},
    ]

    STATE.update({
        "ready": True,
        "sup_m": sup_m,
        "sup_ck": sup_ck,
        "fm_m": fm_m,
        "fm_ck": fm_ck,
        "train_raw": train_raw,
        "test_raw": test_raw,
        "split42": sp42,
        "ys_2k": ys_2k,
        "sup_probs_2k": sup_probs_2k,
        "fm_probs_2k": fm_probs_2k,
        "layers_info": layers_info,
        "total_params": sum(p.numel() for p in fm_m.parameters()),
    })


@lru_cache(maxsize=6)
def _compute_real_batch(seed: int) -> dict[str, Any]:
    """Run a GENUINE FixMatch step: B=64 labeled (from 250 pool) + μB=448 unlabeled (unseen images).

    Computes real weak_transform -> SimpleCNN (no_grad) -> pseudo-labels,
    and real fused cat([x_l (64), x_us (448)]) -> [512, 3, 32, 32] -> SimpleCNN -> logits_l, logits_us.
    """
    _init_state()
    fm_m = STATE["fm_m"]
    train_raw = STATE["train_raw"]
    test_raw = STATE["test_raw"]
    labeled_pool = STATE["split42"]["labeled_indices"]

    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)

    w_tf = weak_transform()
    s_tf = strong_transform()

    # 1) B = 64 labeled images from the 250-image labeled pool
    l_indices = rng.choice(labeled_pool, size=64, replace=False).tolist()
    xl_list, yl_list, l_orig_pils, l_weak_pils = [], [], [], []
    for idx in l_indices:
        img, y = train_raw[idx]
        xw = w_tf(img)
        xl_list.append(xw)
        yl_list.append(int(y))
        l_orig_pils.append(img)
        l_weak_pils.append(_tensor_to_pil(xw))
    x_l = torch.stack(xl_list, dim=0)  # [64, 3, 32, 32]
    y_l = torch.tensor(yl_list, dtype=torch.long)  # [64]

    # 2) μB = 7 * 64 = 448 unlabeled images (from unseen pool to show realistic confidence spread)
    u_indices = rng.choice(len(test_raw), size=448, replace=False).tolist()
    xuw_list, xus_list, ygt_list = [], [], []
    u_orig_pils, u_weak_pils, u_strong_pils = [], [], []
    for idx in u_indices:
        img, y_gt = test_raw[idx]
        xw = w_tf(img)
        xs = s_tf(img)
        xuw_list.append(xw)
        xus_list.append(xs)
        ygt_list.append(int(y_gt))
        u_orig_pils.append(img)
        u_weak_pils.append(_tensor_to_pil(xw))
        u_strong_pils.append(_tensor_to_pil(xs))

    x_uw = torch.stack(xuw_list, dim=0)  # [448, 3, 32, 32]
    x_us = torch.stack(xus_list, dim=0)  # [448, 3, 32, 32]
    y_gt_t = torch.tensor(ygt_list, dtype=torch.long)  # [448]

    # 3) Weak forward under torch.no_grad() + Fused forward cat([x_l, x_us]) -> [512, 3, 32, 32]
    with torch.inference_mode():
        logits_uw = fm_m(x_uw)  # [448, 10]
        probs_uw = torch.softmax(logits_uw, dim=1)  # [448, 10]
        conf, pseudo_labels = generate_pseudo_labels(logits_uw)  # [448], [448]

        x_fused = torch.cat([x_l, x_us], dim=0)  # [512, 3, 32, 32]
        logits_fused = fm_m(x_fused)  # [512, 10]
        logits_l = logits_fused[:64]  # [64, 10]
        logits_us = logits_fused[64:]  # [448, 10]
        probs_us = torch.softmax(logits_us, dim=1)

        loss_s = float(F.cross_entropy(logits_l, y_l).item())
        l_acc = float((logits_l.argmax(dim=1) == y_l).float().mean().item())
        ce_strong = F.cross_entropy(logits_us, pseudo_labels, reduction="none")  # [448]

    # Compact per-sample metadata for all 448 unlabeled images (allows 60fps JS threshold recalculation!)
    samples_meta = []
    for j in range(448):
        samples_meta.append({
            "slot": j,
            "idx": int(u_indices[j]),
            "conf": round(float(conf[j].item()), 5),
            "y_hat": int(pseudo_labels[j].item()),
            "y_gt": int(ygt_list[j]),
            "correct": bool(int(pseudo_labels[j].item()) == int(ygt_list[j])),
            "ce_s": round(float(ce_strong[j].item()), 5),
        })

    # Preview 8 labeled & 8 unlabeled samples for Step 1 visual trays
    labeled_preview = []
    l_preds = logits_l.argmax(dim=1).tolist()
    for i in range(8):
        labeled_preview.append({
            "idx": int(l_indices[i]),
            "y": int(yl_list[i]),
            "pred": int(l_preds[i]),
            "img": _pil_to_b64(l_orig_pils[i]),
        })

    unlabeled_preview = []
    for j in range(8):
        unlabeled_preview.append({
            "slot": j,
            "img": _pil_to_b64(u_orig_pils[j]),
        })

    return {
        "seed": seed,
        "B": 64,
        "mu": 7,
        "mu_B": 448,
        "fused_B": 512,
        "loss_s": round(loss_s, 5),
        "labeled_acc": round(l_acc, 4),
        "labeled_preview": labeled_preview,
        "unlabeled_preview": unlabeled_preview,
        "unlabeled": samples_meta,
        # Kept in server RAM for instant <1ms sample inspection
        "_raw": {
            "u_orig": u_orig_pils,
            "u_weak": u_weak_pils,
            "u_strong": u_strong_pils,
            "probs_uw": probs_uw.numpy(),
            "probs_us": probs_us.numpy(),
        },
    }


@app.on_event("startup")
def _startup():
    _init_state()
    _compute_real_batch(42)  # Warm default batch so first browser open is instant!


# ===================== API ROUTES =====================
@app.get("/", response_class=HTMLResponse)
def index():
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="web/index.html missing")
    return FileResponse(str(html_path), media_type="text/html; charset=utf-8")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def get_meta():
    _init_state()
    return {
        "classes": CIFAR10_CLASSES,
        "classes_vi": CLASS_VI,
        "total_params": STATE["total_params"],
        "layers": STATE["layers_info"],
        "sup_ckpt_acc": round(float(STATE["sup_ck"]["best_metric"]), 4),
        "fm_ckpt_acc": round(float(STATE["fm_ck"]["best_metric"]), 4),
        "split": {
            "total_train": 50000,
            "labeled": 250,
            "per_class": 25,
            "unlabeled": 49750,
            "test": 10000,
            "B": 64,
            "mu": 7,
            "mu_B": 448,
            "fused_B": 512,
            "steps_per_epoch": 111,
            "epochs": 200,
            "total_steps": 22200,
            "labeled_batches_per_cycle": 3,
            "labeled_cycles_per_epoch": 37,
        },
    }


@app.get("/api/batch")
def get_batch(seed: int = Query(42, ge=0, le=99999)):
    b = _compute_real_batch(seed)
    return {k: v for k, v in b.items() if k != "_raw"}


@app.get("/api/batch/{seed}/sample/{slot}")
def get_batch_sample(seed: int, slot: int):
    if slot < 0 or slot >= 448:
        raise HTTPException(status_code=400, detail="slot must be in [0, 447]")
    b = _compute_real_batch(seed)
    raw = b["_raw"]
    meta = b["unlabeled"][slot]
    return {
        **meta,
        "orig_img": _pil_to_b64(raw["u_orig"][slot]),
        "weak_img": _pil_to_b64(raw["u_weak"][slot]),
        "strong_img": _pil_to_b64(raw["u_strong"][slot]),
        "probs_weak": [round(float(x), 5) for x in raw["probs_uw"][slot]],
        "probs_strong": [round(float(x), 5) for x in raw["probs_us"][slot]],
    }


@app.get("/api/batch/{seed}/thumbs")
def get_batch_thumbs(seed: int, slots: str = Query(...)):
    """Return compact orig_img base64 thumbnails for a comma-separated list of up to 36 slots."""
    b = _compute_real_batch(seed)
    raw = b["_raw"]
    out = {}
    for s in slots.split(",")[:36]:
        s = s.strip()
        if not s:
            continue
        idx = int(s)
        if 0 <= idx < 448:
            out[str(idx)] = _pil_to_b64(raw["u_orig"][idx])
    return out


@app.get("/api/batch/{seed}/thumbs_all")
def get_batch_thumbs_all(seed: int):
    """Return all 448 32x32 PNG thumbnails in a single cached payload for true 0-fetch 60fps UI."""
    b = _compute_real_batch(seed)
    raw = b["_raw"]
    return [_pil_to_b64(img) for img in raw["u_orig"]]


@app.get("/api/results")
def get_results():
    _init_state()
    curves = {}
    mapping = {
        "sup_250": "sup_250.csv",
        "fm_t095_250": "fm_t095_250.csv",
        "fm_t090_250": "fm_t090_250.csv",
        "fm_t085_250": "fm_t085_250.csv",
        "fm_t080_250": "fm_t080_250.csv",
    }
    for key, fname in mapping.items():
        p = CURVES_DIR / fname
        if p.exists():
            df = pd.read_csv(p)
            curves[key] = {
                "epoch": df["epoch"].astype(int).tolist(),
                "test_acc": [round(float(x) * 100, 2) for x in df["test_accuracy"]],
                "pl_cov": [round(float(x) * 100, 2) for x in df["pl_coverage"]],
                "pl_prec": [round(float(x) * 100, 2) for x in df["pl_precision"]],
                "lr": [round(float(x), 6) for x in df["learning_rate"]],
                "loss_s": [round(float(x), 4) for x in df["train_loss_supervised"]],
                "loss_u": [round(float(x), 4) for x in df["train_loss_unsupervised"]],
            }

    # 3-seed summary
    res_df = pd.read_csv(FETCH_DIR / "full_results.csv")
    summary_3seeds = []
    for m, label in [
        ("sup_250", "Supervised (250 nhãn)"),
        ("fm_t095_250", "FixMatch (τ = 0.95)"),
        ("fm_t090_250", "FixMatch (τ = 0.90)"),
        ("fm_t085_250", "FixMatch (τ = 0.85)"),
        ("fm_t080_250", "FixMatch (τ = 0.80)"),
    ]:
        s = res_df[res_df["method"] == m]
        summary_3seeds.append({
            "method": m,
            "label": label,
            "s42": round(float(s[s["seed"] == 42]["best_test_accuracy"].iloc[0]) * 100, 2),
            "s123": round(float(s[s["seed"] == 123]["best_test_accuracy"].iloc[0]) * 100, 2),
            "s2026": round(float(s[s["seed"] == 2026]["best_test_accuracy"].iloc[0]) * 100, 2),
            "mean": round(float(s["best_test_accuracy"].mean()) * 100, 2),
            "std": round(float(s["best_test_accuracy"].std()) * 100, 2),
            "final_mean": round(float(s["final_test_accuracy"].mean()) * 100, 2),
            "macro_f1": round(float(s["macro_f1"].mean()) * 100, 2),
            "pl_prec": round(float(s["pseudo_label_precision"].mean()) * 100, 2) if m != "sup_250" else None,
            "pl_cov": round(float(s["pseudo_label_coverage"].mean()) * 100, 2) if m != "sup_250" else None,
        })

    # Per-class (Seed 42)
    with open(FETCH_DIR / "cm_sup250_s42.json") as f:
        cm_sup = np.array(json.load(f))
    with open(FETCH_DIR / "cm_fm085_s42.json") as f:
        cm_fm85 = np.array(json.load(f))
    sup_pc = cm_sup.diagonal() / cm_sup.sum(axis=1).clip(min=1)
    d85 = pd.read_csv(FETCH_DIR / "per_class_fm085_s42.csv")
    d85 = d85[d85["epoch"] == d85["epoch"].max()].sort_values("class_id")
    d95 = pd.read_csv(FETCH_DIR / "per_class_fm095_s42.csv")
    d95 = d95[d95["epoch"] == d95["epoch"].max()].sort_values("class_id")

    per_class = []
    for i in range(10):
        a85 = round(float(d85.iloc[i]["test_accuracy"]) * 100, 1)
        a95 = round(float(d95.iloc[i]["test_accuracy"]) * 100, 1)
        asup = round(float(sup_pc[i]) * 100, 1)
        per_class.append({
            "id": i,
            "name": CIFAR10_CLASSES[i],
            "name_vi": CLASS_VI[i],
            "sup_acc": asup,
            "fm95_acc": a95,
            "fm85_acc": a85,
            "gain": round(a85 - asup, 1),
            "cov95": round(float(d95.iloc[i]["acceptance_rate"]) * 100, 1),
            "cov85": round(float(d85.iloc[i]["acceptance_rate"]) * 100, 1),
            "prec85": round(float(d85.iloc[i]["pseudo_label_precision"]) * 100, 1),
        })

    pairs = []
    for i in range(10):
        for j in range(10):
            if i != j:
                pairs.append({"true": CIFAR10_CLASSES[i], "pred": CIFAR10_CLASSES[j], "count": int(cm_fm85[i, j])})
    top_confusions = sorted(pairs, key=lambda x: x["count"], reverse=True)[:6]

    return {
        "curves": curves,
        "summary_3seeds": summary_3seeds,
        "per_class": per_class,
        "cm_sup": cm_sup.tolist(),
        "cm_fm85": cm_fm85.tolist(),
        "top_confusions": top_confusions,
    }


@app.get("/api/battle")
def get_battle(
    mode: str = Query("fm_win"),
    cls: int = Query(-1, ge=-1, le=9),
    ptr: int = Query(0, ge=0),
):
    _init_state()
    ys = STATE["ys_2k"]
    sp = STATE["sup_probs_2k"]
    fp = STATE["fm_probs_2k"]
    s_pred = sp.argmax(axis=1)
    f_pred = fp.argmax(axis=1)

    cond = np.ones(len(ys), dtype=bool)
    if mode == "fm_win":
        cond &= (f_pred == ys) & (s_pred != ys)
    elif mode == "sup_win":
        cond &= (s_pred == ys) & (f_pred != ys)
    elif mode == "both_ok":
        cond &= (f_pred == ys) & (s_pred == ys)
    elif mode == "both_wrong":
        cond &= (f_pred != ys) & (s_pred != ys)

    if cls >= 0:
        cond &= ys == cls

    valid = np.where(cond)[0]
    total_fm_win = int(((f_pred == ys) & (s_pred != ys)).sum())
    total_sup_win = int(((s_pred == ys) & (f_pred != ys)).sum())
    stats = {
        "n_eval": int(len(ys)),
        "sup_acc": round(float((s_pred == ys).mean()) * 100, 2),
        "fm_acc": round(float((f_pred == ys).mean()) * 100, 2),
        "fm_wins": total_fm_win,
        "sup_wins": total_sup_win,
        "win_ratio": round(total_fm_win / max(total_sup_win, 1), 1),
    }

    if len(valid) == 0:
        return {"count": 0, "stats": stats, "sample": None}

    idx = int(valid[ptr % len(valid)])
    pil_img, y_true = STATE["test_raw"][idx]
    return {
        "count": int(len(valid)),
        "ptr": int(ptr % len(valid)),
        "stats": stats,
        "sample": {
            "test_id": idx,
            "y_true": int(y_true),
            "img": _pil_to_b64(pil_img),
            "sup_probs": [round(float(x), 5) for x in sp[idx]],
            "fm_probs": [round(float(x), 5) for x in fp[idx]],
            "sup_pred": int(s_pred[idx]),
            "fm_pred": int(f_pred[idx]),
        },
    }


@app.post("/api/upload")
async def predict_upload(file: UploadFile = File(...)):
    _init_state()
    raw_bytes = await file.read()
    try:
        raw_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Ảnh không hợp lệ: {exc}")

    sq = _center_crop_square(raw_img)
    sq_preview = sq.resize((160, 160), Image.BILINEAR)
    img32 = sq.resize((32, 32), Image.BILINEAR)
    x = eval_transform()(img32).unsqueeze(0)

    with torch.inference_mode():
        p_sup = torch.softmax(STATE["sup_m"](x), dim=1)[0].numpy()
        p_fm = torch.softmax(STATE["fm_m"](x), dim=1)[0].numpy()

    return {
        "crop_img": _pil_to_b64(sq_preview),
        "input32_img": _pil_to_b64(img32),
        "sup_probs": [round(float(v), 5) for v in p_sup],
        "fm_probs": [round(float(v), 5) for v in p_fm],
        "sup_pred": int(p_sup.argmax()),
        "fm_pred": int(p_fm.argmax()),
    }
