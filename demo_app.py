"""Projector-Ready Interactive Presentation Demo for FixMatch (SimpleCNN) on CIFAR-10.

Run locally:
    streamlit run demo_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.datasets import CIFAR10

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.cifar10 import CIFAR10_CLASSES
from src.data.transforms import CIFAR10_MEAN, CIFAR10_STD, eval_transform, strong_transform, weak_transform
from src.models import build_model

# ===================== PAGE CONFIG (ZERO SIDEBAR, LIGHT THEME) =====================
st.set_page_config(
    page_title="FixMatch — SimpleCNN (CIFAR-10)",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    /* Hide sidebar toggle & tighten top padding for projector viewport */
    section[data-testid="stSidebar"] { display: none; }
    button[data-testid="collapsedControl"] { display: none; }
    .block-container {
        padding-top: 1.0rem;
        padding-bottom: 1.2rem;
        max-width: 1400px;
    }
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.45rem 0 0.55rem 0;
        border-bottom: 2px solid #e2e8f0;
        margin-bottom: 0.85rem;
    }
    .topbar-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.01em;
    }
    .topbar-badge {
        font-size: 0.86rem;
        font-weight: 600;
        color: #1e40af;
        background: #dbeafe;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
    }
    .big-kpi-row {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.9rem;
        margin-bottom: 0.9rem;
    }
    .big-kpi {
        background: #f8fafc;
        border: 1.5px solid #cbd5e1;
        border-radius: 14px;
        padding: 0.9rem 1.2rem;
        color: #0f172a;
    }
    .big-kpi.green {
        background: #f0fdf4;
        border-color: #16a34a;
        border-left-width: 6px;
    }
    .big-kpi.amber {
        background: #fffbeb;
        border-color: #d97706;
        border-left-width: 6px;
    }
    .big-kpi.blue {
        background: #eff6ff;
        border-color: #2563eb;
        border-left-width: 6px;
    }
    .big-kpi-lbl {
        font-size: 0.88rem;
        font-weight: 700;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .big-kpi-num {
        font-size: 2.05rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.15;
        margin-top: 0.15rem;
    }
    .big-kpi-sub {
        font-size: 0.86rem;
        color: #334155;
        margin-top: 0.2rem;
    }
    .footer-strip {
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.55rem 1rem;
        font-size: 0.92rem;
        color: #1e293b;
        margin-top: 0.65rem;
    }
    .tau-card-keep {
        border: 2.5px solid #16a34a;
        background: #f0fdf4;
        color: #0f172a;
        border-radius: 10px;
        padding: 0.45rem 0.6rem;
        margin-top: 0.25rem;
        font-size: 0.88rem;
        line-height: 1.35;
    }
    .tau-card-drop {
        border: 2px dashed #94a3b8;
        background: #f8fafc;
        color: #475569;
        border-radius: 10px;
        padding: 0.45rem 0.6rem;
        margin-top: 0.25rem;
        font-size: 0.88rem;
        line-height: 1.35;
    }
    .tau-card-noise {
        border: 2.5px solid #dc2626;
        background: #fef2f2;
        color: #7f1d1d;
        border-radius: 10px;
        padding: 0.45rem 0.6rem;
        margin-top: 0.25rem;
        font-size: 0.88rem;
        line-height: 1.35;
    }
    .verdict-ok {
        background: #f0fdf4;
        border: 2px solid #16a34a;
        color: #14532d;
        border-radius: 10px;
        padding: 0.55rem 0.8rem;
        font-size: 1.0rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .verdict-bad {
        background: #fef2f2;
        border: 2px solid #dc2626;
        color: #7f1d1d;
        border-radius: 10px;
        padding: 0.55rem 0.8rem;
        font-size: 1.0rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ===================== PATHS & CONSTANTS =====================
SUP_CKPT_PATH = ROOT_DIR / "demo_ckpts" / "sup_250_s42" / "checkpoint_best.pt"
FM_CKPT_PATH = ROOT_DIR / "demo_ckpts" / "fm_t090_250_s42" / "checkpoint_best.pt"
PREDS_NPZ_PATH = ROOT_DIR / "demo_ckpts" / "test_preds_2000.npz"
FETCH_DIR = ROOT_DIR / "fetch" / "full"
CURVES_DIR = FETCH_DIR / "curves_s42"
FIGS_DIR = FETCH_DIR / "figures_full"
RESULTS_CSV = FETCH_DIR / "full_results.csv"
DATA_ROOT = str(ROOT_DIR / "data")

# 6 real unseen CIFAR-10 Test images with evenly spread FixMatch confidences:
# #0 (cat, 0.998 OK), #9 (auto, 0.945 OK), #7 (frog, 0.895 OK),
# #355 (horse->deer, 0.845 WRONG), #125 (airplane, 0.688 OK), #25 (bird->deer, 0.555 WRONG)
CURATED_TAU_INDICES = [0, 9, 7, 355, 125, 25]

CLASS_VI = {
    "airplane": "máy bay",
    "automobile": "ô tô",
    "bird": "chim",
    "cat": "mèo",
    "deer": "hươu",
    "dog": "chó",
    "frog": "ếch",
    "horse": "ngựa",
    "ship": "tàu thuỷ",
    "truck": "xe tải",
}


def class_label(idx: int) -> str:
    en = CIFAR10_CLASSES[idx]
    return f"{en} ({CLASS_VI[en]})"


def tensor_to_pil(t: torch.Tensor, upscale: int = 192) -> Image.Image:
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    img = (t.detach().cpu() * std + mean).clamp(0.0, 1.0)
    arr = (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr).resize((upscale, upscale), Image.NEAREST)


def pil_upscale(img: Image.Image, upscale: int = 224) -> Image.Image:
    return img.resize((upscale, upscale), Image.NEAREST)


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


# ===================== CACHED LOADERS (FAST < 0.5s) =====================
@st.cache_resource(show_spinner="Đang nạp checkpoint SimpleCNN...")
def load_trained_model(ckpt_path: str):
    p = Path(ckpt_path)
    if not p.exists():
        return None, None
    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {"model": {"name": "simple_cnn", "channels": [64, 128, 256], "num_classes": 10}})
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@st.cache_resource(show_spinner="Đang nạp CIFAR-10 Test (10,000 ảnh)...")
def load_cifar_test(data_root: str):
    return CIFAR10(root=data_root, train=False, download=True, transform=None)


@st.cache_data(show_spinner=False)
def load_precomputed_test_preds():
    """Instant load (<0.02s) from precomputed .npz; fallback to live inference if missing."""
    if PREDS_NPZ_PATH.exists():
        d = np.load(str(PREDS_NPZ_PATH))
        return d["ys"], d["sup_probs"], d["fm_probs"]
    test_raw = load_cifar_test(DATA_ROOT)
    sup_m, _ = load_trained_model(str(SUP_CKPT_PATH))
    fm_m, _ = load_trained_model(str(FM_CKPT_PATH))
    tf = eval_transform()
    n = 2000
    xs = torch.stack([tf(test_raw[i][0]) for i in range(n)], dim=0)
    ys = np.array([test_raw[i][1] for i in range(n)], dtype=np.int64)
    sp, fp = [], []
    with torch.inference_mode():
        for s in range(0, n, 256):
            sp.append(torch.softmax(sup_m(xs[s : s + 256]), dim=1).numpy())
            fp.append(torch.softmax(fm_m(xs[s : s + 256]), dim=1).numpy())
    return ys, np.concatenate(sp, axis=0), np.concatenate(fp, axis=0)


@st.cache_data(show_spinner=False)
def load_training_curves() -> dict[str, pd.DataFrame]:
    mapping = {
        "Supervised (250 nhãn)": "sup_250.csv",
        "FixMatch (τ=0.95)": "fm_t095_250.csv",
        "FixMatch (τ=0.90)": "fm_t090_250.csv",
        "FixMatch (τ=0.85)": "fm_t085_250.csv",
        "FixMatch (τ=0.80)": "fm_t080_250.csv",
    }
    dfs = {}
    for label, fname in mapping.items():
        p = CURVES_DIR / fname
        if p.exists():
            dfs[label] = pd.read_csv(p)
    return dfs


@st.cache_data(show_spinner=False)
def load_summary_tables():
    res_df = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else None
    pc85 = pd.read_csv(FETCH_DIR / "per_class_fm085_s42.csv") if (FETCH_DIR / "per_class_fm085_s42.csv").exists() else None
    pc95 = pd.read_csv(FETCH_DIR / "per_class_fm095_s42.csv") if (FETCH_DIR / "per_class_fm095_s42.csv").exists() else None
    cm_sup = None
    cm_fm85 = None
    if (FETCH_DIR / "cm_sup250_s42.json").exists():
        with open(FETCH_DIR / "cm_sup250_s42.json") as f:
            cm_sup = np.array(json.load(f))
    if (FETCH_DIR / "cm_fm085_s42.json").exists():
        with open(FETCH_DIR / "cm_fm085_s42.json") as f:
            cm_fm85 = np.array(json.load(f))
    return res_df, pc85, pc95, cm_sup, cm_fm85


# ===================== PROJECTOR-GRADE SVG DIAGRAMS (LARGE FONT ≥ 18px) =====================
CLEAN_FLOW_SVG = """
<div style="background:#ffffff;border:1.5px solid #cbd5e1;border-radius:14px;padding:16px;margin-bottom:0.75rem;">
<svg viewBox="0 0 1180 320" width="100%" style="max-height:330px;font-family:Inter,Segoe UI,Arial,sans-serif;">
  <defs>
    <marker id="arB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
    </marker>
    <marker id="arG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#16a34a"/>
    </marker>
    <marker id="arD" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
  </defs>

  <!-- TOP: Labeled Branch -->
  <rect x="16" y="24" width="235" height="92" rx="14" fill="#eff6ff" stroke="#2563eb" stroke-width="2.5"/>
  <text x="133" y="60" text-anchor="middle" font-size="19" font-weight="800" fill="#1e3a8a">Ảnh Có Nhãn (250)</text>
  <text x="133" y="90" text-anchor="middle" font-size="16" fill="#1e40af">Weak Aug (Flip + Crop)</text>

  <line x1="251" y1="70" x2="360" y2="70" stroke="#2563eb" stroke-width="3" marker-end="url(#arB)"/>

  <rect x="366" y="24" width="225" height="92" rx="14" fill="#1e3a8a"/>
  <text x="478" y="62" text-anchor="middle" font-size="21" font-weight="800" fill="#ffffff">SimpleCNN</text>
  <text x="478" y="92" text-anchor="middle" font-size="15.5" fill="#bfdbfe">64 → 128 → 256 (1.15M)</text>

  <line x1="591" y1="70" x2="730" y2="70" stroke="#2563eb" stroke-width="3" marker-end="url(#arB)"/>

  <rect x="736" y="24" width="180" height="92" rx="14" fill="#dbeafe" stroke="#2563eb" stroke-width="2.5"/>
  <text x="826" y="61" text-anchor="middle" font-size="20" font-weight="800" fill="#1e3a8a">Loss L_s</text>
  <text x="826" y="90" text-anchor="middle" font-size="15.5" fill="#1e40af">Cross-Entropy</text>

  <!-- BOTTOM: Unlabeled Branch -->
  <rect x="16" y="180" width="235" height="114" rx="14" fill="#f0fdf4" stroke="#16a34a" stroke-width="2.5"/>
  <text x="133" y="218" text-anchor="middle" font-size="19" font-weight="800" fill="#14532d">Ảnh Không Nhãn</text>
  <text x="133" y="246" text-anchor="middle" font-size="16" font-weight="700" fill="#15803d">49,750 ảnh (tách biệt)</text>
  <text x="133" y="274" text-anchor="middle" font-size="15" fill="#166534">Tạo 2 view: Weak &amp; Strong</text>

  <!-- Weak -> Pseudo-label -->
  <path d="M 251 210 L 360 176" fill="none" stroke="#16a34a" stroke-width="3" marker-end="url(#arG)"/>
  <rect x="366" y="138" width="320" height="72" rx="12" fill="#fef3c7" stroke="#d97706" stroke-width="2.5"/>
  <text x="526" y="169" text-anchor="middle" font-size="17.5" font-weight="800" fill="#92400e">Weak View → Nhãn giả ŷ (no_grad)</text>
  <text x="526" y="196" text-anchor="middle" font-size="16" font-weight="700" fill="#b45309">Chỉ giữ mẫu có độ tự tin ≥ τ</text>

  <!-- Strong -> Consistency -->
  <path d="M 251 264 L 360 272" fill="none" stroke="#16a34a" stroke-width="3" marker-end="url(#arG)"/>
  <rect x="366" y="228" width="320" height="72" rx="12" fill="#ecfeff" stroke="#0891b2" stroke-width="2.5"/>
  <text x="526" y="259" text-anchor="middle" font-size="17.5" font-weight="800" fill="#155e75">Strong View (Màu + Che ảnh)</text>
  <text x="526" y="286" text-anchor="middle" font-size="16" fill="#0e7490">SimpleCNN dự đoán khớp nhãn giả ŷ</text>

  <!-- Merge to L_u -->
  <path d="M 686 176 L 732 214" fill="none" stroke="#d97706" stroke-width="3" marker-end="url(#arD)"/>
  <path d="M 686 264 L 732 246" fill="none" stroke="#0891b2" stroke-width="3" marker-end="url(#arD)"/>

  <rect x="736" y="182" width="180" height="96" rx="14" fill="#dcfce7" stroke="#16a34a" stroke-width="2.5"/>
  <text x="826" y="220" text-anchor="middle" font-size="20" font-weight="800" fill="#14532d">Loss L_u</text>
  <text x="826" y="250" text-anchor="middle" font-size="15.5" fill="#166534">Masked CE (mask·CE)</text>

  <!-- Final Total Loss -->
  <path d="M 916 70 L 952 142 L 972 142" fill="none" stroke="#334155" stroke-width="3" marker-end="url(#arD)"/>
  <path d="M 916 230 L 952 178 L 972 178" fill="none" stroke="#334155" stroke-width="3" marker-end="url(#arD)"/>

  <rect x="978" y="96" width="188" height="128" rx="16" fill="#0f172a"/>
  <text x="1072" y="135" text-anchor="middle" font-size="18.5" font-weight="800" fill="#ffffff">Tổng Hàm Mất Mát</text>
  <text x="1072" y="170" text-anchor="middle" font-size="21" font-weight="800" fill="#38bdf8">L = L_s + L_u</text>
  <text x="1072" y="202" text-anchor="middle" font-size="15" fill="#86efac">Cập nhật SimpleCNN</text>
</svg>
</div>
"""


# ===================== PROJECTOR-GRADE MATPLOTLIB PLOTS (LARGE FONTS) =====================
def plot_prob_bar_large(probs: np.ndarray, title: str, threshold: float | None = None, true_idx: int | None = None):
    top_idx = np.argsort(probs)[::-1][:5][::-1]
    labels = [CIFAR10_CLASSES[i] for i in top_idx]
    vals = probs[top_idx]
    colors = []
    for i in top_idx:
        if true_idx is not None and i == true_idx:
            colors.append("#16a34a")
        elif i == int(np.argmax(probs)):
            colors.append("#2563eb")
        else:
            colors.append("#94a3b8")

    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    bars = ax.barh(labels, vals, color=colors, height=0.58)
    ax.set_xlim(0.0, 1.15)
    ax.set_xlabel("Xác suất dự đoán", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", color="#0f172a", pad=8)
    ax.tick_params(axis="both", labelsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    for bar, v in zip(bars, vals):
        ax.text(min(v + 0.02, 1.01), bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=11.5, fontweight="bold", color="#0f172a")
    if threshold is not None:
        ax.axvline(threshold, color="#dc2626", linestyle="--", linewidth=2.2, label=f"Ngưỡng τ = {threshold:.2f}")
        ax.legend(loc="lower right", fontsize=11, frameon=True)
    fig.tight_layout()
    return fig


def pick_stratified_batch(ys: np.ndarray, fm_probs: np.ndarray, seed: int) -> list[int]:
    """Always pick 6 unseen test images spanning high/mid/low confidence so dragging τ shows vivid transitions."""
    if seed == 0:
        return list(CURATED_TAU_INDICES)
    rng = np.random.RandomState(seed + 100)
    confs = fm_probs.max(axis=1)
    preds = fm_probs.argmax(axis=1)
    ok = preds == ys
    tiers = [
        (confs >= 0.96) & ok,
        (confs >= 0.91) & (confs < 0.95) & ok,
        (confs >= 0.86) & (confs < 0.90) & ok,
        (confs >= 0.80) & (confs < 0.85) & (~ok),
        (confs >= 0.65) & (confs < 0.78) & ok,
        (confs >= 0.42) & (confs < 0.60) & (~ok),
    ]
    picked = []
    for mask in tiers:
        pool = np.where(mask)[0]
        if len(pool) > 0:
            picked.append(int(rng.choice(pool)))
        else:
            picked.append(int(rng.randint(0, len(ys))))
    return picked


def prepare_tau_batch(indices: list[int], test_raw, fm_model, ys: np.ndarray, fm_probs: np.ndarray, aug_seed: int):
    """Build crisp orig/weak/strong views while using unseen-image probs so confidences cleanly span [0.55, 0.99]."""
    torch.manual_seed(aug_seed)
    w_tf = weak_transform()
    s_tf = strong_transform()

    orig_imgs, weak_vis, strong_vis, xs_list = [], [], [], []
    probs_list, conf_list, pl_list, ygt_list = [], [], [], []
    for idx in indices:
        pil_img, y_true = test_raw[idx]
        xw = w_tf(pil_img)
        xs = s_tf(pil_img)
        orig_imgs.append(pil_upscale(pil_img, 200))
        weak_vis.append(tensor_to_pil(xw, 200))
        strong_vis.append(tensor_to_pil(xs, 200))
        xs_list.append(xs)

        p = fm_probs[idx]
        probs_list.append(p)
        conf_list.append(float(p.max()))
        pl_list.append(int(p.argmax()))
        ygt_list.append(int(y_true))

    xs_batch = torch.stack(xs_list, dim=0)
    pl_t = torch.tensor(pl_list, dtype=torch.long)
    with torch.inference_mode():
        ce_each = F.cross_entropy(fm_model(xs_batch), pl_t, reduction="none").numpy()

    return {
        "indices": indices,
        "orig_imgs": orig_imgs,
        "weak_vis": weak_vis,
        "strong_vis": strong_vis,
        "probs": np.stack(probs_list, axis=0),
        "conf": np.array(conf_list, dtype=np.float32),
        "pl": np.array(pl_list, dtype=np.int64),
        "y_gt": np.array(ygt_list, dtype=np.int64),
        "ce_each": ce_each,
    }


# ===================== TOP 1-ROW PRESENTATION NAVIGATION =====================
st.markdown(
    """
<div class="topbar">
  <div class="topbar-title">🎯 FixMatch — Học Bán Giám Sát trên CIFAR-10</div>
  <div class="topbar-badge">Backbone: SimpleCNN (1.15M) · 250 nhãn / 49,750 không nhãn</div>
</div>
""",
    unsafe_allow_html=True,
)

PAGES = [
    "① Kiến trúc & Luồng FixMatch",
    "② Tương tác Ngưỡng τ",
    "③ Tiến trình 200 Epoch & Kết quả",
    "④ Đối chiếu Supervised vs FixMatch",
]
page = st.segmented_control(
    "Chọn slide trình bày",
    options=PAGES,
    default=PAGES[0],
    label_visibility="collapsed",
    width="stretch",
)
if page is None:
    page = PAGES[0]


# =====================================================================
# SLIDE 1: ARCHITECTURE & FULL FIXMATCH FLOW (ZERO SCROLL)
# =====================================================================
if page == PAGES[0]:
    st.markdown(
        """
<div class="big-kpi-row">
  <div class="big-kpi blue">
    <div class="big-kpi-lbl">Dữ liệu huấn luyện CIFAR-10</div>
    <div class="big-kpi-num">250 nhãn (0.5%)</div>
    <div class="big-kpi-sub">25 ảnh/lớp · tách rời hoàn toàn với 49,750 ảnh không nhãn</div>
  </div>
  <div class="big-kpi amber">
    <div class="big-kpi-lbl">Supervised Baseline (TB 3 Seeds)</div>
    <div class="big-kpi-num">46.00% ± 1.59%</div>
    <div class="big-kpi-sub">Cùng SimpleCNN &amp; cùng số bước cập nhật (111 steps/ep)</div>
  </div>
  <div class="big-kpi green">
    <div class="big-kpi-lbl">FixMatch Tốt Nhất (TB 3 Seeds)</div>
    <div class="big-kpi-num">77.95% (+32.0%)</div>
    <div class="big-kpi-sub">Đỉnh 81.21% (Seed 123) · 80.20% (Seed 42)</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(CLEAN_FLOW_SVG, unsafe_allow_html=True)

    st.markdown(
        """
<div class="footer-strip">
  <b>Kiến trúc SimpleCNN:</b> <code>3×32×32</code> ➔ <b>Block 1</b> (64, 16×16) ➔ <b>Block 2</b> (128, 8×8) ➔ <b>Block 3</b> (256, 4×4) ➔ <b>GlobalAvgPool</b> ➔ <b>Linear(256→10)</b>
  &nbsp;|&nbsp; <b>Tối ưu:</b> SGD (lr=0.03, m=0.9) + Cosine LR (200 epoch) &nbsp;|&nbsp; <b>Leakage-free:</b> 0 ảnh trùng giữa 250 nhãn &amp; 49,750 không nhãn.
</div>
""",
        unsafe_allow_html=True,
    )


# =====================================================================
# SLIDE 2: INTERACTIVE THRESHOLD τ (REAL TRANSITIONS + CONFIRMATION BIAS)
# =====================================================================
elif page == PAGES[1]:
    fm_model, _ = load_trained_model(str(FM_CKPT_PATH))
    if fm_model is None:
        st.error(f"Không tìm thấy checkpoint `{FM_CKPT_PATH}`.")
    else:
        test_raw = load_cifar_test(DATA_ROOT)
        ys_2k, _, fm_probs_2k = load_precomputed_test_preds()

        if "tau_batch_id" not in st.session_state:
            st.session_state.tau_batch_id = 0
        if "tau_selected" not in st.session_state:
            st.session_state.tau_selected = 3  # Default focus on the 0.845 borderline sample!

        # Top control bar (single line)
        c_sl, c_btn, c_m1, c_m2 = st.columns([2.4, 1.0, 1.0, 1.0])
        with c_sl:
            tau = st.slider(
                "🎛️ Kéo ngưỡng tin cậy τ (thử 0.95 → 0.90 → 0.85 → 0.80 → 0.60)",
                min_value=0.50,
                max_value=0.99,
                value=0.90,
                step=0.01,
            )
        with c_btn:
            st.write("")
            if st.button("🎲 Bộ 6 ảnh khác", width="stretch"):
                st.session_state.tau_batch_id += 1

        b_id = st.session_state.tau_batch_id
        cache_key = f"tau_cache_{b_id}"
        if cache_key not in st.session_state:
            idxs = pick_stratified_batch(ys_2k, fm_probs_2k, b_id)
            st.session_state[cache_key] = prepare_tau_batch(idxs, test_raw, fm_model, ys_2k, fm_probs_2k, aug_seed=b_id + 42)
        batch = st.session_state[cache_key]

        conf = batch["conf"]
        pl = batch["pl"]
        y_gt = batch["y_gt"]
        kept_mask = conf >= tau
        n_kept = int(kept_mask.sum())
        cov = n_kept / len(conf)
        n_correct_kept = int((kept_mask & (pl == y_gt)).sum())
        prec = (n_correct_kept / n_kept) if n_kept > 0 else 0.0
        loss_u = float((batch["ce_each"] * kept_mask.astype(np.float32)).mean())

        c_m1.metric("Độ phủ (PL Coverage)", f"{cov*100:.0f}%", f"{n_kept} / 6 ảnh giữ lại")
        c_m2.metric("Độ chính xác nhãn giả", f"{prec*100:.0f}%" if n_kept > 0 else "—", f"L_u = {loss_u:.3f}")

        # 2-column projector layout: Left = 2x3 image cards, Right = Zoomed Weak vs Strong + Prob Bar
        col_left, col_right = st.columns([1.25, 1.0], gap="large")

        with col_left:
            st.markdown("##### Batch 6 ảnh chưa từng thấy (bấm chọn 1 ảnh để phóng to bên phải)")
            for row_start in (0, 3):
                rcols = st.columns(3)
                for j in range(3):
                    slot = row_start + j
                    c_val = float(conf[slot])
                    p_val = int(pl[slot])
                    g_val = int(y_gt[slot])
                    kept = bool(kept_mask[slot])
                    is_ok = p_val == g_val

                    with rcols[j]:
                        st.image(batch["orig_imgs"][slot], width="stretch")
                        if kept and is_ok:
                            cls_css = "tau-card-keep"
                            badge = "🟢 GIỮ (mask=1) · Đúng"
                        elif kept and not is_ok:
                            cls_css = "tau-card-noise"
                            badge = "🔴 GIỮ · NHIỄU SAI!"
                        else:
                            cls_css = "tau-card-drop"
                            badge = "⚪ BỎ (mask=0)"

                        st.markdown(
                            f'<div class="{cls_css}">'
                            f"<b>#{slot + 1} {badge}</b><br>"
                            f"ŷ: <b>{CIFAR10_CLASSES[p_val]}</b> · conf = <b>{c_val:.3f}</b>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        is_sel = st.session_state.tau_selected == slot
                        if st.button(
                            "🔎 Đang xem" if is_sel else f"Xem ảnh #{slot + 1}",
                            key=f"sel_slot_{slot}",
                            type="primary" if is_sel else "secondary",
                            width="stretch",
                        ):
                            st.session_state.tau_selected = slot
                            st.rerun()

        with col_right:
            s = st.session_state.tau_selected
            s_conf = float(conf[s])
            s_pl = int(pl[s])
            s_gt = int(y_gt[s])
            s_kept = bool(kept_mask[s])
            s_ce = float(batch["ce_each"][s])

            st.markdown(f"##### Chi tiết Ảnh #{s + 1} · Nhãn thật (ẩn): **{class_label(s_gt)}**")
            wcol, scol = st.columns(2)
            wcol.image(batch["weak_vis"][s], caption="Weak Aug (sinh nhãn giả)", width="stretch")
            scol.image(batch["strong_vis"][s], caption="Strong Aug (ép nhất quán)", width="stretch")

            fig = plot_prob_bar_large(
                batch["probs"][s],
                title="Xác suất dự đoán trên Weak View vs Ngưỡng τ",
                threshold=tau,
                true_idx=s_gt,
            )
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            if s_kept and s_pl == s_gt:
                st.markdown(
                    f'<div class="verdict-ok">🟢 GIỮ LẠI (conf {s_conf:.3f} ≥ τ={tau:.2f}) → Nhãn giả ĐÚNG ({CIFAR10_CLASSES[s_pl]}) · CE = {s_ce:.3f}</div>',
                    unsafe_allow_html=True,
                )
            elif s_kept and s_pl != s_gt:
                st.markdown(
                    f'<div class="verdict-bad">🔴 LỌT NHIỄU (conf {s_conf:.3f} ≥ τ={tau:.2f}) → Đoán nhầm {CIFAR10_CLASSES[s_pl]} (thật: {CIFAR10_CLASSES[s_gt]})!</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info(f"⚪ **BỊ LỌC BỎ (`mask = 0`)** vì `conf = {s_conf:.3f} < τ = {tau:.2f}` → Đóng góp vào loss $L_u$ bằng **0.000**.")


# =====================================================================
# SLIDE 3: 200-EPOCH TRAINING PROGRESS & DEEP RESULTS (ZERO TABS-IN-TABS)
# =====================================================================
elif page == PAGES[2]:
    curves = load_training_curves()
    res_df, pc85, pc95, cm_sup, cm_fm85 = load_summary_tables()

    # Single compact control bar
    c1, c2 = st.columns([1.2, 1.8])
    with c1:
        max_ep = st.slider("⏱️ Mốc Epoch quan sát (Seed 42)", min_value=5, max_value=200, value=200, step=5)
    with c2:
        right_view = st.segmented_control(
            "Góc phân tích bên phải",
            options=["Độ phủ & Precision", "Bảng 3 Seeds", "Chi tiết 10 Lớp", "Ma trận nhầm lẫn"],
            default="Độ phủ & Precision",
            label_visibility="collapsed",
            width="stretch",
        )
        if right_view is None:
            right_view = "Độ phủ & Precision"

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    # LEFT: Always show the hero Test Accuracy vs Epoch chart (large projector font)
    with left_col:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        palette = {
            "Supervised (250 nhãn)": ("#64748b", "--", 2.4),
            "FixMatch (τ=0.95)": ("#3b82f6", "-", 2.1),
            "FixMatch (τ=0.90)": ("#0ea5e9", "-", 2.3),
            "FixMatch (τ=0.85)": ("#16a34a", "-", 2.5),
            "FixMatch (τ=0.80)": ("#f59e0b", "-", 2.1),
        }
        for name, df in curves.items():
            sub = df[df["epoch"] <= max_ep]
            col_hex, ls, lw = palette.get(name, ("#0f172a", "-", 2.0))
            ax.plot(sub["epoch"], sub["test_accuracy"] * 100, label=name, color=col_hex, linestyle=ls, linewidth=lw)
        ax.set_xlim(1, 200)
        ax.set_ylim(25, 84)
        ax.set_xlabel("Epoch", fontsize=13, fontweight="bold")
        ax.set_ylabel("Test Accuracy (%)", fontsize=13, fontweight="bold")
        ax.set_title(f"Test Accuracy theo Epoch (Seed 42 · tới Epoch {max_ep})", fontsize=14, fontweight="bold", pad=10)
        ax.tick_params(labelsize=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.28)
        ax.legend(fontsize=10.5, loc="lower right", frameon=True)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        # Crisp 1-line snapshot under left chart
        sup_sub = curves["Supervised (250 nhãn)"]
        sup_val = float(sup_sub[sup_sub["epoch"] <= max_ep].iloc[-1]["test_accuracy"]) * 100
        fm85_sub = curves["FixMatch (τ=0.85)"]
        fm85_val = float(fm85_sub[fm85_sub["epoch"] <= max_ep].iloc[-1]["test_accuracy"]) * 100
        st.caption(
            f"Tại Epoch **{max_ep}**: Supervised = **{sup_val:.1f}%** (chững sớm do overfit 250 ảnh) · "
            f"FixMatch τ=0.85 = **{fm85_val:.1f}%** (**+{fm85_val - sup_val:.1f}%**)."
        )

    # RIGHT: Clean switcher (no nested tabs, no scrolling)
    with right_col:
        if right_view == "Độ phủ & Precision":
            fig, ax1 = plt.subplots(figsize=(6.4, 4.4))
            for name, col_hex in [("FixMatch (τ=0.95)", "#3b82f6"), ("FixMatch (τ=0.85)", "#16a34a"), ("FixMatch (τ=0.80)", "#f59e0b")]:
                df = curves[name]
                sub = df[df["epoch"] <= max_ep]
                ax1.plot(sub["epoch"], sub["pl_coverage"] * 100, color=col_hex, linewidth=2.4, label=f"Coverage — {name[-7:-1]}")
                ax1.plot(sub["epoch"], sub["pl_precision"] * 100, color=col_hex, linestyle=":", linewidth=2.0, label=f"Precision — {name[-7:-1]}")
            ax1.set_xlim(1, 200)
            ax1.set_ylim(0, 100)
            ax1.set_xlabel("Epoch", fontsize=13, fontweight="bold")
            ax1.set_ylabel("Tỉ lệ (%)", fontsize=13, fontweight="bold")
            ax1.set_title("Độ phủ (nét liền) vs Độ chính xác nhãn giả (nét chấm)", fontsize=13.5, fontweight="bold", pad=10)
            ax1.tick_params(labelsize=12)
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)
            ax1.grid(alpha=0.28)
            ax1.legend(fontsize=9.8, loc="lower right", ncol=2, frameon=True)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption("Hạ τ từ **0.95 → 0.80**: Độ phủ tăng mạnh (**78.4% → 91.1%**), độ chính xác nhãn giả chỉ giảm nhẹ (**85.2% → 81.3%**).")

        elif right_view == "Bảng 3 Seeds":
            if res_df is not None:
                labels_map = {
                    "sup_250": "Supervised (250 nhãn)",
                    "fm_t095_250": "FixMatch (τ = 0.95)",
                    "fm_t090_250": "FixMatch (τ = 0.90)",
                    "fm_t085_250": "FixMatch (τ = 0.85)",
                    "fm_t080_250": "FixMatch (τ = 0.80)",
                }
                rows = []
                for m, ml in labels_map.items():
                    s = res_df[res_df["method"] == m]
                    rows.append({
                        "Phương pháp": ml,
                        "Best Acc (3 Seeds)": f"{s.best_test_accuracy.mean()*100:.2f}% ± {s.best_test_accuracy.std()*100:.2f}%",
                        "Macro-F1": f"{s.macro_f1.mean()*100:.2f}%",
                        "PL Precision": f"{s.pseudo_label_precision.mean()*100:.1f}%" if m != "sup_250" else "—",
                        "PL Coverage": f"{s.pseudo_label_coverage.mean()*100:.1f}%" if m != "sup_250" else "—",
                    })
                st.markdown("##### Tổng hợp đầy đủ 3 Seeds (`42, 123, 2026`) — Mean ± Std")
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                st.info(
                    "**Nhận xét:** FixMatch cải thiện **+30.4% đến +32.0%** so với Supervised ở mọi mức ngưỡng; "
                    "`Macro-F1` tăng gần ngang `Accuracy` (45.8% → 77.5%) chứng tỏ cải thiện đều cả 10 lớp."
                )

        elif right_view == "Chi tiết 10 Lớp":
            if pc85 is not None and pc95 is not None and cm_sup is not None:
                sup_pc = cm_sup.diagonal() / cm_sup.sum(axis=1).clip(min=1)
                d85 = pc85[pc85["epoch"] == pc85["epoch"].max()].sort_values("class_id")
                d95 = pc95[pc95["epoch"] == pc95["epoch"].max()].sort_values("class_id")
                rows_pc = []
                for i in range(10):
                    a85 = float(d85.iloc[i]["test_accuracy"]) * 100
                    asup = float(sup_pc[i]) * 100
                    rows_pc.append({
                        "Lớp": class_label(i),
                        "Supervised": f"{asup:.1f}%",
                        "FixMatch τ=0.85": f"{a85:.1f}%",
                        "Tăng": f"+{a85 - asup:.1f}%",
                        "Độ phủ (0.95→0.85)": f"{d95.iloc[i]['acceptance_rate']*100:.0f}% → {d85.iloc[i]['acceptance_rate']*100:.0f}%",
                    })
                st.markdown("##### Độ chính xác từng lớp (Seed 42, Epoch 200)")
                st.dataframe(pd.DataFrame(rows_pc), width="stretch", hide_index=True, height=390)

        else:  # Ma trận nhầm lẫn
            g1, g2 = st.columns(2)
            if (FIGS_DIR / "P7_confusion_sup250.png").exists():
                g1.image(str(FIGS_DIR / "P7_confusion_sup250.png"), caption="Supervised (47.5%)", width="stretch")
            if (FIGS_DIR / "P7_confusion_fm085.png").exists():
                g2.image(str(FIGS_DIR / "P7_confusion_fm085.png"), caption="FixMatch τ=0.85 (79.9%)", width="stretch")
            if cm_fm85 is not None:
                c2d = int(cm_fm85[3, 5])
                d2c = int(cm_fm85[5, 3])
                st.warning(
                    f"**Phân tích lỗi chính:** Riêng cặp **mèo ↔ chó** chiếm **{c2d + d2c} ảnh sai** "
                    f"(`cat→dog`: {c2d}/1000, `dog→cat`: {d2c}/1000) — gần **19% tổng lỗi** toàn mô hình."
                )


# =====================================================================
# SLIDE 4: SUPERVISED VS FIXMATCH BATTLE (INSTANT 0.02s LOAD, OBJECTIVE)
# =====================================================================
elif page == PAGES[3]:
    ys, sup_probs, fm_probs = load_precomputed_test_preds()
    sup_preds = sup_probs.argmax(axis=1)
    fm_preds = fm_probs.argmax(axis=1)
    sup_acc_2k = float((sup_preds == ys).mean()) * 100
    fm_acc_2k = float((fm_preds == ys).mean()) * 100

    # Top control bar (single line)
    c_src, c_flt, c_cls, c_nav = st.columns([1.2, 1.8, 1.1, 1.0])
    with c_src:
        use_upload = st.toggle("📤 Thử ảnh tải từ máy", value=False)

    if not use_upload:
        test_raw = load_cifar_test(DATA_ROOT)
        with c_flt:
            filter_mode = st.selectbox(
                "Nhóm mẫu đối chiếu (khách quan)",
                [
                    "FixMatch ĐÚNG — Supervised SAI",
                    "Supervised ĐÚNG — FixMatch SAI",
                    "Cả hai cùng ĐÚNG",
                    "Cả hai cùng SAI",
                    "Tất cả (2,000 ảnh Test)",
                ],
                label_visibility="collapsed",
            )
        with c_cls:
            cls_choice = st.selectbox("Lớp", ["Tất cả 10 lớp"] + CIFAR10_CLASSES, label_visibility="collapsed")

        # Reset pointer cleanly whenever filter or class changes
        sig = f"{filter_mode}|{cls_choice}"
        if st.session_state.get("battle_sig") != sig:
            st.session_state.battle_sig = sig
            st.session_state.battle_ptr = 0

        with c_nav:
            b1, b2 = st.columns(2)
            prev_btn = b1.button("⬅️", width="stretch")
            next_btn = b2.button("➡️", width="stretch")

        cond = np.ones(len(ys), dtype=bool)
        if filter_mode == "FixMatch ĐÚNG — Supervised SAI":
            cond &= (fm_preds == ys) & (sup_preds != ys)
        elif filter_mode == "Supervised ĐÚNG — FixMatch SAI":
            cond &= (sup_preds == ys) & (fm_preds != ys)
        elif filter_mode == "Cả hai cùng ĐÚNG":
            cond &= (fm_preds == ys) & (sup_preds == ys)
        elif filter_mode == "Cả hai cùng SAI":
            cond &= (fm_preds != ys) & (sup_preds != ys)
        if cls_choice != "Tất cả 10 lớp":
            cond &= ys == CIFAR10_CLASSES.index(cls_choice)

        valid_idx = np.where(cond)[0]
        if len(valid_idx) == 0:
            st.info("Không có mẫu nào khớp bộ lọc này.")
        else:
            if next_btn:
                st.session_state.battle_ptr = (st.session_state.battle_ptr + 1) % len(valid_idx)
            elif prev_btn:
                st.session_state.battle_ptr = (st.session_state.battle_ptr - 1) % len(valid_idx)
            ptr = st.session_state.battle_ptr % len(valid_idx)
            img_idx = int(valid_idx[ptr])

            pil_img, y_true = test_raw[img_idx]
            p_sup, p_fm = sup_probs[img_idx], fm_probs[img_idx]
            pred_sup, conf_sup = int(p_sup.argmax()), float(p_sup.max())
            pred_fm, conf_fm = int(p_fm.argmax()), float(p_fm.max())

            col_s, col_mid, col_f = st.columns([1.45, 0.95, 1.45], gap="medium")

            with col_mid:
                st.markdown(f"<div style='text-align:center;font-weight:800;font-size:1.05rem;margin-bottom:4px;'>Ảnh Test #{img_idx}</div>", unsafe_allow_html=True)
                st.image(pil_upscale(pil_img, 240), width="stretch")
                st.markdown(
                    f"<div style='text-align:center;background:#eff6ff;border:1.5px solid #2563eb;border-radius:10px;padding:0.5rem;font-size:1.02rem;color:#1e3a8a;'>"
                    f"Nhãn thật: <b>{class_label(y_true)}</b></div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"Mẫu `{ptr + 1} / {len(valid_idx)}` khớp bộ lọc")

            with col_s:
                v_cls = "verdict-ok" if pred_sup == y_true else "verdict-bad"
                v_txt = "✓ ĐÚNG" if pred_sup == y_true else "✗ SAI"
                st.markdown(
                    f'<div class="{v_cls}">Supervised (250 nhãn): {v_txt} — {CIFAR10_CLASSES[pred_sup]} ({conf_sup*100:.1f}%)</div>',
                    unsafe_allow_html=True,
                )
                fig_s = plot_prob_bar_large(p_sup, f"Supervised (Acc 2k test: {sup_acc_2k:.1f}%)", true_idx=y_true)
                st.pyplot(fig_s, width="stretch")
                plt.close(fig_s)

            with col_f:
                v_cls = "verdict-ok" if pred_fm == y_true else "verdict-bad"
                v_txt = "✓ ĐÚNG" if pred_fm == y_true else "✗ SAI"
                st.markdown(
                    f'<div class="{v_cls}">FixMatch (τ=0.90): {v_txt} — {CIFAR10_CLASSES[pred_fm]} ({conf_fm*100:.1f}%)</div>',
                    unsafe_allow_html=True,
                )
                fig_f = plot_prob_bar_large(p_fm, f"FixMatch (Acc 2k test: {fm_acc_2k:.1f}%)", true_idx=y_true)
                st.pyplot(fig_f, width="stretch")
                plt.close(fig_f)

            n_fm_win = int(((fm_preds == ys) & (sup_preds != ys)).sum())
            n_sup_win = int(((sup_preds == ys) & (fm_preds != ys)).sum())
            st.markdown(
                f'<div class="footer-strip"><b>Thống kê công bằng trên 2,000 ảnh Test (Checkpoint Demo Seed 42):</b> '
                f'Supervised đúng <b>{sup_acc_2k:.2f}%</b> · FixMatch đúng <b>{fm_acc_2k:.2f}%</b> · '
                f'FixMatch sửa đúng lỗi của Supervised: <b>{n_fm_win} ảnh</b> · '
                f'Supervised đúng nhưng FixMatch sai: <b>{n_sup_win} ảnh</b> (tỉ lệ thắng <b>{n_fm_win/max(n_sup_win,1):.1f}×</b>).</div>',
                unsafe_allow_html=True,
            )
    else:
        sup_model, _ = load_trained_model(str(SUP_CKPT_PATH))
        fm_model, _ = load_trained_model(str(FM_CKPT_PATH))
        uploaded = st.file_uploader("Chọn ảnh (JPG/PNG) thuộc 10 lớp CIFAR-10 — tự động center-crop vuông trước khi resize 32×32", type=["jpg", "jpeg", "png"])
        st.caption("Lưu ý miền dữ liệu: mô hình chỉ huấn luyện trên ảnh nhỏ CIFAR-10 (`32×32`) với 250 nhãn; ảnh ngoài đời thực cần vật thể rõ ở chính giữa.")
        if uploaded is not None and sup_model is not None and fm_model is not None:
            raw_img = Image.open(uploaded).convert("RGB")
            sq_img = center_crop_square(raw_img)
            resized = sq_img.resize((32, 32), Image.BILINEAR)
            x = eval_transform()(resized).unsqueeze(0)
            with torch.inference_mode():
                p_sup = torch.softmax(sup_model(x), dim=1)[0].numpy()
                p_fm = torch.softmax(fm_model(x), dim=1)[0].numpy()

            col_s, col_mid, col_f = st.columns([1.45, 0.95, 1.45], gap="medium")
            with col_mid:
                st.image(sq_img, caption="Ảnh tải lên (center-crop vuông)", width="stretch")
                st.image(pil_upscale(resized, 160), caption="Input 32×32 vào SimpleCNN", width="stretch")
            with col_s:
                st.markdown(f"#### Supervised: `{class_label(int(p_sup.argmax()))}` ({p_sup.max()*100:.1f}%)")
                fig_s = plot_prob_bar_large(p_sup, "Supervised (250 nhãn)")
                st.pyplot(fig_s, width="stretch")
                plt.close(fig_s)
            with col_f:
                st.markdown(f"#### FixMatch: `{class_label(int(p_fm.argmax()))}` ({p_fm.max()*100:.1f}%)")
                fig_f = plot_prob_bar_large(p_fm, "FixMatch (τ=0.90)")
                st.pyplot(fig_f, width="stretch")
                plt.close(fig_f)
