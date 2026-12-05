"""Interactive Full-Flow Streamlit Web Demo for FixMatch (SimpleCNN) on CIFAR-10.

Run locally:
    streamlit run demo_app.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.cifar10 import CIFAR10_CLASSES, UnlabeledWrapper
from src.data.splits import make_balanced_split, save_split
from src.data.transforms import CIFAR10_MEAN, CIFAR10_STD, eval_transform, strong_transform, weak_transform
from src.metrics.classification import evaluate_model
from src.models import SimpleCNN, build_model
from src.ssl.fixmatch import compute_fixmatch_loss, fixed_threshold_mask, generate_pseudo_labels
from src.training.checkpoint import save_checkpoint
from src.utils.seed import set_seed

# ===================== PAGE CONFIG & CUSTOM CSS =====================
st.set_page_config(
    page_title="FixMatch Full-Flow Demo — CIFAR-10 (SimpleCNN)",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0ea5e9 100%);
        color: #ffffff;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        color: #ffffff;
        font-size: 1.75rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .hero-banner p {
        color: #e2e8f0;
        margin: 0;
        font-size: 0.96rem;
        line-height: 1.45;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.6rem 0 1.0rem 0;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-card.highlight {
        border-left: 4px solid #10b981;
        background: #f0fdf4;
    }
    .kpi-card.blue {
        border-left: 4px solid #2563eb;
    }
    .kpi-card.amber {
        border-left: 4px solid #f59e0b;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-val {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.15rem;
    }
    .step-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
        margin: 0.5rem 0 1rem 0;
    }
    .step-pill {
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        color: #334155;
        border-radius: 999px;
        padding: 0.35rem 0.85rem;
        font-size: 0.84rem;
        font-weight: 600;
    }
    .step-pill.active {
        background: #dbeafe;
        border-color: #2563eb;
        color: #1d4ed8;
    }
    .step-pill.done {
        background: #dcfce7;
        border-color: #16a34a;
        color: #15803d;
    }
    .sample-card-keep {
        border: 2px solid #16a34a;
        background: #f0fdf4;
        border-radius: 10px;
        padding: 0.5rem 0.65rem;
        margin-top: 0.3rem;
        font-size: 0.83rem;
    }
    .sample-card-drop {
        border: 1.5px dashed #94a3b8;
        background: #f8fafc;
        border-radius: 10px;
        padding: 0.5rem 0.65rem;
        margin-top: 0.3rem;
        font-size: 0.83rem;
        color: #475569;
    }
    .info-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.8rem;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        font-size: 0.95rem;
        font-weight: 600;
        padding: 0.55rem 1.05rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ===================== PATHS & CONSTANTS =====================
SUP_CKPT_PATH = ROOT_DIR / "demo_ckpts" / "sup_250_s42" / "checkpoint_best.pt"
FM_CKPT_PATH = ROOT_DIR / "demo_ckpts" / "fm_t090_250_s42" / "checkpoint_best.pt"
FETCH_DIR = ROOT_DIR / "fetch" / "full"
CURVES_DIR = FETCH_DIR / "curves_s42"
FIGS_DIR = FETCH_DIR / "figures_full"
RESULTS_CSV = FETCH_DIR / "full_results.csv"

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


def pil_upscale(img: Image.Image, upscale: int = 192) -> Image.Image:
    return img.resize((upscale, upscale), Image.NEAREST)


# ===================== CACHED LOADERS =====================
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


@st.cache_resource(show_spinner="Đang tải / nạp tập dữ liệu CIFAR-10...")
def load_cifar_datasets(data_root: str):
    train_raw = CIFAR10(root=data_root, train=True, download=True, transform=None)
    test_raw = CIFAR10(root=data_root, train=False, download=True, transform=None)
    return train_raw, test_raw


@st.cache_data(show_spinner="Đang đối chiếu dự đoán trên 2,000 ảnh tập Test...")
def precompute_test_predictions(_sup_model, _fm_model, _test_raw, n_samples: int = 2000):
    tf = eval_transform()
    xs = torch.stack([tf(_test_raw[i][0]) for i in range(n_samples)], dim=0)
    ys = np.array([_test_raw[i][1] for i in range(n_samples)], dtype=np.int64)

    sup_probs_list, fm_probs_list = [], []
    bs = 256
    with torch.inference_mode():
        for start in range(0, n_samples, bs):
            xb = xs[start : start + bs]
            sup_probs_list.append(torch.softmax(_sup_model(xb), dim=1).numpy())
            fm_probs_list.append(torch.softmax(_fm_model(xb), dim=1).numpy())

    return ys, np.concatenate(sup_probs_list, axis=0), np.concatenate(fm_probs_list, axis=0)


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
        else:
            alt = ROOT_DIR / "outputs" / "full_s42" / (fname.replace(".csv", "") + "_s42") / "metrics.csv"
            if alt.exists():
                dfs[label] = pd.read_csv(alt)
    return dfs


# ===================== VISUAL DIAGRAMS (SVG) =====================
FIXMATCH_FLOW_SVG = """
<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:14px;padding:14px;overflow-x:auto;box-shadow:0 2px 10px rgba(15,23,42,0.04);">
<svg viewBox="0 0 1120 340" width="100%" style="max-height:340px;font-family:Inter,Segoe UI,Arial,sans-serif;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#16a34a"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
    </marker>
  </defs>

  <!-- Dataset -->
  <rect x="14" y="122" width="132" height="90" rx="12" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>
  <text x="80" y="152" text-anchor="middle" font-size="13" font-weight="700" fill="#1e3a8a">CIFAR-10 Train</text>
  <text x="80" y="172" text-anchor="middle" font-size="11.5" fill="#334155">50,000 ảnh (32×32)</text>
  <text x="80" y="192" text-anchor="middle" font-size="11" fill="#1d4ed8">Chia tách biệt (Seed)</text>

  <!-- Split arrows -->
  <path d="M 146 145 L 185 75 L 210 75" fill="none" stroke="#2563eb" stroke-width="2" marker-end="url(#arr-blue)"/>
  <path d="M 146 188 L 185 245 L 210 245" fill="none" stroke="#16a34a" stroke-width="2" marker-end="url(#arr-green)"/>

  <!-- TOP BRANCH: Labeled -->
  <rect x="215" y="34" width="165" height="82" rx="10" fill="#dbeafe" stroke="#2563eb" stroke-width="1.8"/>
  <text x="297" y="58" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e3a8a">Nhánh Có Nhãn (B=64)</text>
  <text x="297" y="77" text-anchor="middle" font-size="11" fill="#334155">250 ảnh (25 ảnh/lớp)</text>
  <text x="297" y="96" text-anchor="middle" font-size="11" fill="#1d4ed8">Weak Aug: Flip + Crop</text>

  <line x1="380" y1="75" x2="438" y2="75" stroke="#2563eb" stroke-width="2" marker-end="url(#arr-blue)"/>

  <rect x="442" y="42" width="150" height="66" rx="10" fill="#1e3a8a"/>
  <text x="517" y="70" text-anchor="middle" font-size="13" font-weight="700" fill="#ffffff">SimpleCNN</text>
  <text x="517" y="90" text-anchor="middle" font-size="11" fill="#bfdbfe">Forward có gradient</text>

  <line x1="592" y1="75" x2="735" y2="75" stroke="#2563eb" stroke-width="2" marker-end="url(#arr-blue)"/>

  <rect x="740" y="42" width="150" height="66" rx="10" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>
  <text x="815" y="69" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e3a8a">Supervised Loss L_s</text>
  <text x="815" y="90" text-anchor="middle" font-size="11" fill="#334155">CE(logits_l, y_l)</text>

  <!-- BOTTOM BRANCH: Unlabeled -->
  <rect x="215" y="198" width="165" height="94" rx="10" fill="#dcfce7" stroke="#16a34a" stroke-width="1.8"/>
  <text x="297" y="222" text-anchor="middle" font-size="12.5" font-weight="700" fill="#166534">Nhánh Không Nhãn</text>
  <text x="297" y="241" text-anchor="middle" font-size="11" fill="#334155">49,750 ảnh (μB = 448)</text>
  <text x="297" y="261" text-anchor="middle" font-size="11" fill="#15803d">Tạo 2 view song song:</text>
  <text x="297" y="279" text-anchor="middle" font-size="11" font-weight="600" fill="#15803d">Weak (x_w) &amp; Strong (x_s)</text>

  <!-- Weak sub-branch -->
  <path d="M 380 222 L 438 175" fill="none" stroke="#16a34a" stroke-width="2" marker-end="url(#arr-green)"/>
  <rect x="442" y="140" width="150" height="68" rx="10" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.8"/>
  <text x="517" y="164" text-anchor="middle" font-size="12" font-weight="700" fill="#166534">Weak View (x_w)</text>
  <text x="517" y="182" text-anchor="middle" font-size="10.8" fill="#334155">SimpleCNN (no_grad)</text>
  <text x="517" y="198" text-anchor="middle" font-size="10.5" fill="#15803d">→ Nhãn giả ŷ &amp; conf</text>

  <line x1="592" y1="174" x2="626" y2="174" stroke="#16a34a" stroke-width="2" marker-end="url(#arr-green)"/>

  <rect x="630" y="140" width="96" height="68" rx="10" fill="#fef3c7" stroke="#d97706" stroke-width="1.8"/>
  <text x="678" y="165" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">Lọc ngưỡng</text>
  <text x="678" y="184" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b45309">conf ≥ τ</text>
  <text x="678" y="200" text-anchor="middle" font-size="10.5" fill="#78350f">mask ∈ {0, 1}</text>

  <!-- Strong sub-branch -->
  <path d="M 380 268 L 438 282" fill="none" stroke="#16a34a" stroke-width="2" marker-end="url(#arr-green)"/>
  <rect x="442" y="246" width="284" height="68" rx="10" fill="#ecfeff" stroke="#0891b2" stroke-width="1.8"/>
  <text x="584" y="269" text-anchor="middle" font-size="12" font-weight="700" fill="#155e75">Strong View (x_s): ColorJitter + Grayscale + Erasing</text>
  <text x="584" y="289" text-anchor="middle" font-size="11" fill="#334155">SimpleCNN (có gradient) → logits_s</text>
  <text x="584" y="305" text-anchor="middle" font-size="10.5" fill="#0e7490">Ép dự đoán ảnh biến đổi mạnh khớp nhãn giả ŷ</text>

  <!-- Combine into L_u -->
  <path d="M 726 174 L 760 220" fill="none" stroke="#d97706" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="726" y1="280" x2="740" y2="262" stroke="#0891b2" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="740" y="216" width="150" height="72" rx="10" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.8"/>
  <text x="815" y="242" text-anchor="middle" font-size="12.5" font-weight="700" fill="#166534">Unsupervised L_u</text>
  <text x="815" y="262" text-anchor="middle" font-size="11" fill="#334155">mean(CE(x_s, ŷ)·mask)</text>
  <text x="815" y="279" text-anchor="middle" font-size="10.2" fill="#15803d">Mẫu conf &lt; τ bị nhân 0</text>

  <!-- Total loss & Update -->
  <path d="M 890 75 L 925 148 L 946 148" fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>
  <path d="M 890 252 L 925 182 L 946 182" fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>

  <rect x="950" y="112" width="156" height="106" rx="12" fill="#0f172a"/>
  <text x="1028" y="139" text-anchor="middle" font-size="13" font-weight="700" fill="#ffffff">Tổng Loss &amp; Update</text>
  <text x="1028" y="162" text-anchor="middle" font-size="12" font-weight="700" fill="#38bdf8">L = L_s + λ_u · L_u</text>
  <text x="1028" y="184" text-anchor="middle" font-size="11" fill="#cbd5e1">SGD (lr=0.03, m=0.9)</text>
  <text x="1028" y="203" text-anchor="middle" font-size="11" fill="#86efac">Cosine LR · 200 epoch</text>
</svg>
</div>
"""

SIMPLE_CNN_SVG = """
<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:14px;padding:12px;overflow-x:auto;">
<svg viewBox="0 0 1060 130" width="100%" style="max-height:130px;font-family:Inter,Segoe UI,Arial,sans-serif;">
  <defs>
    <marker id="a2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
  </defs>
  <rect x="10" y="25" width="125" height="78" rx="10" fill="#f1f5f9" stroke="#64748b" stroke-width="1.6"/>
  <text x="72" y="55" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">Input RGB</text>
  <text x="72" y="76" text-anchor="middle" font-size="11.5" fill="#475569">3 × 32 × 32</text>

  <line x1="135" y1="64" x2="165" y2="64" stroke="#475569" stroke-width="2" marker-end="url(#a2)"/>

  <rect x="170" y="20" width="165" height="88" rx="10" fill="#dbeafe" stroke="#2563eb" stroke-width="1.8"/>
  <text x="252" y="45" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e3a8a">ConvBlock 1 (64)</text>
  <text x="252" y="65" text-anchor="middle" font-size="10.8" fill="#334155">2× [Conv3×3→BN→ReLU]</text>
  <text x="252" y="83" text-anchor="middle" font-size="10.8" fill="#1d4ed8">+ MaxPool(2) → 64×16×16</text>

  <line x1="335" y1="64" x2="365" y2="64" stroke="#475569" stroke-width="2" marker-end="url(#a2)"/>

  <rect x="370" y="20" width="165" height="88" rx="10" fill="#e0e7ff" stroke="#4f46e5" stroke-width="1.8"/>
  <text x="452" y="45" text-anchor="middle" font-size="12.5" font-weight="700" fill="#312e81">ConvBlock 2 (128)</text>
  <text x="452" y="65" text-anchor="middle" font-size="10.8" fill="#334155">2× [Conv3×3→BN→ReLU]</text>
  <text x="452" y="83" text-anchor="middle" font-size="10.8" fill="#4338ca">+ MaxPool(2) → 128×8×8</text>

  <line x1="535" y1="64" x2="565" y2="64" stroke="#475569" stroke-width="2" marker-end="url(#a2)"/>

  <rect x="570" y="20" width="165" height="88" rx="10" fill="#dcfce7" stroke="#16a34a" stroke-width="1.8"/>
  <text x="652" y="45" text-anchor="middle" font-size="12.5" font-weight="700" fill="#166534">ConvBlock 3 (256)</text>
  <text x="652" y="65" text-anchor="middle" font-size="10.8" fill="#334155">2× [Conv3×3→BN→ReLU]</text>
  <text x="652" y="83" text-anchor="middle" font-size="10.8" fill="#15803d">+ MaxPool(2) → 256×4×4</text>

  <line x1="735" y1="64" x2="765" y2="64" stroke="#475569" stroke-width="2" marker-end="url(#a2)"/>

  <rect x="770" y="25" width="125" height="78" rx="10" fill="#fef3c7" stroke="#d97706" stroke-width="1.8"/>
  <text x="832" y="55" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">GlobalAvgPool</text>
  <text x="832" y="76" text-anchor="middle" font-size="11" fill="#78350f">256 × 1 × 1</text>

  <line x1="895" y1="64" x2="922" y2="64" stroke="#475569" stroke-width="2" marker-end="url(#a2)"/>

  <rect x="926" y="25" width="124" height="78" rx="10" fill="#0f172a"/>
  <text x="988" y="55" text-anchor="middle" font-size="12.5" font-weight="700" fill="#ffffff">Linear Head</text>
  <text x="988" y="76" text-anchor="middle" font-size="11.5" fill="#38bdf8">256 → 10 lớp</text>
</svg>
</div>
"""


# ===================== PLOTTING HELPERS =====================
def plot_prob_bar(probs: np.ndarray, title: str, threshold: float | None = None, true_idx: int | None = None):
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

    fig, ax = plt.subplots(figsize=(4.4, 2.55))
    bars = ax.barh(labels, vals, color=colors, height=0.58)
    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("Xác suất", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", color="#0f172a")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    for bar, v in zip(bars, vals):
        ax.text(min(v + 0.02, 1.0), bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold")
    if threshold is not None:
        ax.axvline(threshold, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Ngưỡng τ = {threshold:.2f}")
        ax.legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


def build_fixmatch_step_batch(train_raw, fm_model, batch_seed: int, n_labeled: int = 4, n_unlabeled: int = 8):
    """Build both a mini labeled batch (for L_s) and mini unlabeled batch (for L_u)."""
    rng = np.random.RandomState(batch_seed)
    torch.manual_seed(batch_seed)
    chosen = rng.choice(len(train_raw), size=n_labeled + n_unlabeled, replace=False).tolist()
    l_indices = chosen[:n_labeled]
    u_indices = chosen[n_labeled:]

    w_tf = weak_transform()
    s_tf = strong_transform()

    # Labeled branch
    xl_list, yl_list, l_imgs = [], [], []
    for idx in l_indices:
        pil_img, y = train_raw[idx]
        xl = w_tf(pil_img)
        l_imgs.append(tensor_to_pil(xl, 128))
        xl_list.append(xl)
        yl_list.append(y)
    xl_batch = torch.stack(xl_list, dim=0)
    yl_batch = torch.tensor(yl_list, dtype=torch.long)

    # Unlabeled branch
    orig_imgs, weak_vis, strong_vis = [], [], []
    xw_list, xs_list, ygt_list = [], [], []
    for idx in u_indices:
        pil_img, y_gt = train_raw[idx]
        xw = w_tf(pil_img)
        xs = s_tf(pil_img)
        orig_imgs.append(pil_upscale(pil_img, 192))
        weak_vis.append(tensor_to_pil(xw, 192))
        strong_vis.append(tensor_to_pil(xs, 192))
        xw_list.append(xw)
        xs_list.append(xs)
        ygt_list.append(y_gt)

    xw_batch = torch.stack(xw_list, dim=0)
    xs_batch = torch.stack(xs_list, dim=0)
    ygt_batch = torch.tensor(ygt_list, dtype=torch.long)

    with torch.inference_mode():
        logits_l = fm_model(xl_batch)
        loss_s = F.cross_entropy(logits_l, yl_batch).item()
        pred_l = logits_l.argmax(dim=1)

        logits_w = fm_model(xw_batch)
        probs_w = torch.softmax(logits_w, dim=1)
        conf, pseudo_labels = generate_pseudo_labels(logits_w)
        logits_s = fm_model(xs_batch)
        ce_each = F.cross_entropy(logits_s, pseudo_labels, reduction="none")

    return {
        "seed": batch_seed,
        "l_indices": l_indices,
        "l_imgs": l_imgs,
        "yl": yl_batch,
        "pred_l": pred_l,
        "loss_s": loss_s,
        "u_indices": u_indices,
        "orig_imgs": orig_imgs,
        "weak_vis": weak_vis,
        "strong_vis": strong_vis,
        "probs_w": probs_w.numpy(),
        "conf": conf,
        "pseudo_labels": pseudo_labels,
        "logits_s": logits_s,
        "ce_each": ce_each,
        "y_gt": ygt_batch,
    }


def render_pipeline_steps(active_idx: int):
    steps = [
        "1. Chia tập 250 / 49,750",
        "2. Weak & Strong Aug",
        "3. Pseudo-Label & Mask τ",
        "4. L_s + λ_u·L_u & SGD",
        "5. Đánh giá Test & Lưu .pt",
    ]
    pills = []
    for i, label in enumerate(steps):
        if i < active_idx:
            cls = "step-pill done"
            prefix = "✓ "
        elif i == active_idx:
            cls = "step-pill active"
            prefix = "▶ "
        else:
            cls = "step-pill"
            prefix = ""
        pills.append(f'<span class="{cls}">{prefix}{label}</span>')
    return '<div class="step-strip">' + " ➔ ".join(pills) + "</div>"


# ===================== SIDEBAR =====================
with st.sidebar:
    st.markdown("### 🎯 FixMatch — SimpleCNN")
    st.caption("Web Demo Trình Chiếu Full Flow (Chạy 100% Offline trên CPU)")
    st.divider()

    default_data_root = str(ROOT_DIR / "data")
    if not (ROOT_DIR / "data" / "cifar-10-batches-py").exists() and Path("/root/icml/data/cifar-10-batches-py").exists():
        default_data_root = "/root/icml/data"
    data_root = st.text_input("📂 Thư mục dữ liệu CIFAR-10", value=default_data_root)

    sup_model, sup_ckpt = load_trained_model(str(SUP_CKPT_PATH))
    fm_model, fm_ckpt = load_trained_model(str(FM_CKPT_PATH))

    st.markdown("**📦 Trạng thái Model (Seed 42):**")
    if sup_model is not None:
        st.success(f"Supervised (250 nhãn): **{sup_ckpt['best_metric']*100:.2f}%**")
    else:
        st.error(f"Thiếu `{SUP_CKPT_PATH}`")
    if fm_model is not None:
        st.success(f"FixMatch (τ=0.90): **{fm_ckpt['best_metric']*100:.2f}%**")
    else:
        st.error(f"Thiếu `{FM_CKPT_PATH}`")

    st.divider()
    st.markdown(
        """
**🧭 Gợi ý kịch bản demo (2–3 phút):**
1. **Tab 1:** Chỉ sơ đồ Full Flow & kiểm chứng `0 ảnh trùng`.
2. **Tab 2:** Kéo thanh **τ (`0.95 → 0.80`)** xem ảnh đổi `GIỮ/BỎ` & độ phủ tăng trực tiếp.
3. **Tab 3:** Bấm **Huấn luyện Live (~10s)** hoặc tua **Playback 200 Epoch**.
4. **Tab 4:** Lọc **"FixMatch ĐÚNG — Supervised SAI"** hoặc upload ảnh thật test live.
"""
    )


# ===================== HERO BANNER & KPI STRIP =====================
st.markdown(
    """
<div class="hero-banner">
  <h1>🎯 FixMatch trên CIFAR-10 — Demo Toàn Quy Trình (SimpleCNN)</h1>
  <p>Học bán giám sát chỉ với <b>250 ảnh có nhãn</b> (25 ảnh/lớp) kết hợp <b>49,750 ảnh không nhãn tách biệt</b>
  bằng Pseudo-Labeling &amp; Consistency Regularization — không dùng skip-connection, không rò rỉ nhãn.</p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="kpi-grid">
  <div class="kpi-card blue">
    <div class="kpi-label">Tỉ lệ dữ liệu có nhãn</div>
    <div class="kpi-val">0.5% (250 / 50k)</div>
    <div class="kpi-sub">25 ảnh/lớp · 49,750 ảnh không nhãn</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Backbone Feature Extractor</div>
    <div class="kpi-val">SimpleCNN</div>
    <div class="kpi-sub">3 ConvBlock (64→128→256) · 1.15M params</div>
  </div>
  <div class="kpi-card amber">
    <div class="kpi-label">Supervised Baseline (3 seeds)</div>
    <div class="kpi-val">46.00% ± 1.59%</div>
    <div class="kpi-sub">Cùng ngân sách bước cập nhật (111 steps/ep)</div>
  </div>
  <div class="kpi-card highlight">
    <div class="kpi-label">FixMatch Tốt Nhất (3 seeds)</div>
    <div class="kpi-val">77.95% (+32.0%)</div>
    <div class="kpi-sub">Đỉnh 81.21% (seed 123) · 80.20% (seed 42)</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ===================== MAIN 4 TABS =====================
tab_flow, tab_step, tab_train, tab_battle = st.tabs([
    "🗺️ 1. Kiến trúc & Full Flow",
    "🔬 2. Mô phỏng 1 Bước FixMatch",
    "🚀 3. Huấn luyện Live & 200 Epoch",
    "⚔️ 4. So kè Supervised vs FixMatch",
])


# =====================================================================
# TAB 1: FULL TRAINING FLOW OVERVIEW & ARCHITECTURE + SPLIT VERIFICATION
# =====================================================================
with tab_flow:
    st.subheader("Sơ đồ toàn quy trình huấn luyện FixMatch (Full Training Flow)")
    st.markdown(FIXMATCH_FLOW_SVG, unsafe_allow_html=True)

    st.markdown("#### Kiến trúc mạng `SimpleCNN` (gọn nhẹ, không skip-connection — ~1.15M tham số)")
    st.markdown(SIMPLE_CNN_SVG, unsafe_allow_html=True)

    st.divider()
    st.subheader("🔍 Kiểm chứng chia dữ liệu không rò rỉ (Deterministic Disjoint Split)")
    c_sp1, c_sp2 = st.columns([1.2, 2.2])
    with c_sp1:
        st.markdown(
            """
<div class="info-box">
<b>Nguyên tắc chia dữ liệu chuẩn:</b><br>
• Lấy ngẫu nhiên có kiểm soát (<code>RandomState(seed)</code>) đúng <b>25 ảnh/lớp</b> → <b>250 ảnh có nhãn</b>.<br>
• Toàn bộ <b>49,750 ảnh còn lại</b> làm tập không nhãn — <b>tách rời 100%</b> (không trùng lặp).<br>
• Tập Test <b>10,000 ảnh</b> tách biệt hoàn toàn để đánh giá cuối mỗi epoch.
</div>
""",
            unsafe_allow_html=True,
        )
        verify_seed = st.selectbox("Chọn Seed để kiểm chứng chia dữ liệu thật", options=[42, 123, 2026], index=0)
        train_raw, _ = load_cifar_datasets(data_root)
        sp = make_balanced_split(train_raw.targets, num_labeled=250, num_classes=10, seed=verify_seed, include_labeled_in_unlabeled=False)
        overlap = len(set(sp["labeled_indices"]).intersection(set(sp["unlabeled_indices"])))

        k1, k2, k3 = st.columns(3)
        k1.metric("Có nhãn", f"{len(sp['labeled_indices'])}")
        k2.metric("Không nhãn", f"{len(sp['unlabeled_indices']):,}")
        k3.metric("Ảnh trùng lặp", f"{overlap}", delta="Leakage-free ✓", delta_color="normal")

    with c_sp2:
        counts = [len(sp["indices_by_class"][str(c)]) for c in range(10)]
        fig, ax = plt.subplots(figsize=(6.5, 2.9))
        bars = ax.bar(CIFAR10_CLASSES, counts, color="#2563eb", width=0.58)
        ax.set_ylim(0, 32)
        ax.set_ylabel("Số ảnh có nhãn")
        ax.set_title(f"Phân bố tập có nhãn theo 10 lớp CIFAR-10 (Seed {verify_seed} — 25 ảnh/lớp)", fontsize=10, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        plt.xticks(rotation=25, ha="right", fontsize=8.5)
        for b, v in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, str(v), ha="center", fontsize=8.5, fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# =====================================================================
# TAB 2: INTERACTIVE 1-STEP FIXMATCH (BOTH LABELED L_s & UNLABELED L_u)
# =====================================================================
with tab_step:
    st.subheader("Mô phỏng trọn vẹn 1 Bước cập nhật FixMatch (Nhánh Có Nhãn L_s + Nhánh Không Nhãn L_u)")

    if fm_model is None:
        st.warning("Cần có file `demo_ckpts/fm_t090_250_s42/checkpoint_best.pt` để chạy mô phỏng này.")
    else:
        train_raw, _ = load_cifar_datasets(data_root)

        if "fm_batch_seed" not in st.session_state:
            st.session_state.fm_batch_seed = 42
        if "fm_step_cache" not in st.session_state or st.session_state.fm_step_cache["seed"] != st.session_state.fm_batch_seed:
            st.session_state.fm_step_cache = build_fixmatch_step_batch(train_raw, fm_model, st.session_state.fm_batch_seed)

        c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns([2.2, 1.0, 1.1, 1.1])
        with c_ctrl1:
            tau = st.slider(
                "🎛️ Kéo ngưỡng tin cậy τ (mask = conf ≥ τ)",
                min_value=0.50,
                max_value=0.99,
                value=0.90,
                step=0.01,
            )
        with c_ctrl2:
            lambda_u = st.slider("Trọng số λ_u", min_value=0.5, max_value=2.0, value=1.0, step=0.25)
        with c_ctrl3:
            st.write("")
            if st.button("🎲 Đổi batch mới", use_container_width=True):
                st.session_state.fm_batch_seed += 1
                st.session_state.fm_step_cache = build_fixmatch_step_batch(train_raw, fm_model, st.session_state.fm_batch_seed)
        with c_ctrl4:
            sample_slot = st.selectbox("🔎 Phóng to ảnh #", options=list(range(1, 9)), index=0) - 1

        batch = st.session_state.fm_step_cache
        conf = batch["conf"]
        pl = batch["pseudo_labels"]
        y_gt = batch["y_gt"]
        ce_each = batch["ce_each"]
        mask = fixed_threshold_mask(conf, tau)

        loss_s = batch["loss_s"]
        loss_u = compute_fixmatch_loss(batch["logits_s"], pl, mask).item()
        loss_total = loss_s + lambda_u * loss_u

        n_total = len(conf)
        n_acc = int(mask.sum().item())
        cov = n_acc / n_total
        acc_corr = int((mask & pl.eq(y_gt)).sum().item())
        prec = (acc_corr / n_acc) if n_acc > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ảnh không nhãn giữ lại", f"{n_acc} / {n_total}", f"Độ phủ: {cov*100:.1f}%")
        m2.metric("Độ chính xác nhãn giả (Hậu kiểm)", f"{prec*100:.1f}%" if n_acc > 0 else "N/A", "Chỉ phân tích, không dùng train")
        m3.metric("Supervised Loss (L_s)", f"{loss_s:.4f}", "Từ 4 ảnh có nhãn (Weak Aug)")
        m4.metric("Tổng Loss (L_s + λ_u·L_u)", f"{loss_total:.4f}", f"L_u = {loss_u:.4f}")

        # Quick glimpse of labeled branch
        with st.expander("📌 Xem Nhánh Có Nhãn (tính Supervised Loss L_s = CE(model(x_l), y_l))"):
            lcols = st.columns(4)
            for i in range(4):
                yt = int(batch["yl"][i].item())
                yp = int(batch["pred_l"][i].item())
                with lcols[i]:
                    st.image(batch["l_imgs"][i], use_container_width=True)
                    ok = "✅" if yt == yp else "❌"
                    st.caption(f"Nhãn thật: **{CIFAR10_CLASSES[yt]}** | Dự đoán: `{CIFAR10_CLASSES[yp]}` {ok}")

        st.divider()
        st.markdown(f"#### 🔎 Phóng to 4 bước xử lý — Ảnh không nhãn #{sample_slot + 1} (CIFAR-10 ID `{batch['u_indices'][sample_slot]}`)")

        col_a, col_b, col_c, col_d = st.columns([1, 1, 1, 1.85])
        with col_a:
            st.image(batch["orig_imgs"][sample_slot], caption="① Ảnh gốc (x_u)", use_container_width=True)
            st.caption(f"Nhãn ẩn (hậu kiểm): **{class_label(int(y_gt[sample_slot]))}**")
        with col_b:
            st.image(batch["weak_vis"][sample_slot], caption="② Weak Aug (x_w)", use_container_width=True)
            st.caption("Flip + Crop → sinh nhãn giả (`no_grad`)")
        with col_c:
            st.image(batch["strong_vis"][sample_slot], caption="③ Strong Aug (x_s)", use_container_width=True)
            st.caption("ColorJitter + Grayscale + RandomErasing")
        with col_d:
            fig = plot_prob_bar(
                batch["probs_w"][sample_slot],
                title="④ Xác suất softmax(SimpleCNN(x_w))",
                threshold=tau,
                true_idx=int(y_gt[sample_slot]),
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        s_conf = float(conf[sample_slot].item())
        s_pl = int(pl[sample_slot].item())
        s_gt = int(y_gt[sample_slot].item())
        s_keep = bool(mask[sample_slot].item())
        s_ce = float(ce_each[sample_slot].item())
        if s_keep:
            ok_txt = "✅ Khớp nhãn ẩn" if s_pl == s_gt else "❌ Sai nhãn ẩn (nhiễu)"
            st.success(
                f"**GIỮ LẠI (`mask = 1`)** vì độ tự tin `{s_conf:.3f} ≥ τ ({tau:.2f})` → "
                f"Gán nhãn giả **ŷ = {class_label(s_pl)}** ({ok_txt}) | "
                f"Loss trên Strong view `CE(x_s, ŷ) = {s_ce:.4f}` được đưa vào `L_u`."
            )
        else:
            st.warning(
                f"**LOẠI BỎ (`mask = 0`)** vì độ tự tin `{s_conf:.3f} < τ ({tau:.2f})` → "
                f"Dự đoán `{class_label(s_pl)}` chưa đủ tự tin nên bị nhân `0`, đóng góp loss = `0.0000`."
            )

        st.markdown("#### 🧩 Cả batch 8 ảnh không nhãn (kéo thanh τ để xem trạng thái đổi trực tiếp)")
        for row_start in (0, 4):
            cols = st.columns(4)
            for j in range(4):
                idx_slot = row_start + j
                c_val = float(conf[idx_slot].item())
                p_val = int(pl[idx_slot].item())
                g_val = int(y_gt[idx_slot].item())
                kept = bool(mask[idx_slot].item())
                ce_val = float(ce_each[idx_slot].item()) if kept else 0.0
                card_cls = "sample-card-keep" if kept else "sample-card-drop"
                badge = "🟢 GIỮ (mask=1)" if kept else "⚪ BỎ (mask=0)"
                match_icon = "✅" if p_val == g_val else "❌"
                with cols[j]:
                    st.image(batch["strong_vis"][idx_slot], use_container_width=True)
                    st.markdown(
                        f'<div class="{card_cls}">'
                        f"<b>#{idx_slot + 1} · {badge}</b><br>"
                        f"ŷ: <code>{CIFAR10_CLASSES[p_val]}</code> ({c_val:.2f}) {match_icon}<br>"
                        f"Loss đóng góp: <b>{ce_val:.3f}</b>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )


# =====================================================================
# TAB 3: LIVE VISUAL TRAINING & FULL 200-EPOCH PLAYBACK + RESULTS
# =====================================================================
with tab_train:
    st.subheader("⚡ A. Chạy Huấn Luyện FixMatch Trực Tiếp Ngay Trên Màn Hình (CPU Live Trainer)")
    st.caption(
        "Chạy thật toàn bộ vòng lặp FixMatch (`chia 250/49,750 → tạo Weak/Strong → tính L_s + L_u → SGD + Cosine → Eval Test → Lưu .pt`) "
        "trên bản `SimpleCNN` mini để thầy quan sát trực tiếp loss giảm và accuracy tăng từng epoch (~10–15 giây trên CPU)."
    )

    lc1, lc2, lc3, lc4 = st.columns([1, 1, 1, 1.3])
    with lc1:
        live_epochs = st.slider("Số Epoch chạy Live", min_value=2, max_value=6, value=4, step=1)
    with lc2:
        live_steps = st.slider("Steps / Epoch", min_value=6, max_value=15, value=10, step=1)
    with lc3:
        live_tau = st.selectbox("Ngưỡng τ (Live)", options=[0.80, 0.85, 0.90, 0.95], index=1)
    with lc4:
        st.write("")
        run_live = st.button("▶️ Bắt đầu Huấn luyện Live (CPU)", type="primary", use_container_width=True)

    if run_live:
        train_raw, test_raw = load_cifar_datasets(data_root)
        stage_box = st.empty()
        prog_bar = st.progress(0)
        kpi_box = st.empty()
        chart_box = st.empty()
        table_box = st.empty()

        # Stage 1: Disjoint Split
        stage_box.markdown(render_pipeline_steps(0), unsafe_allow_html=True)
        set_seed(42)
        sp = make_balanced_split(train_raw.targets, num_labeled=250, num_classes=10, seed=42, include_labeled_in_unlabeled=False)

        # Stage 2: Loaders (fast subset on CPU)
        stage_box.markdown(render_pipeline_steps(1), unsafe_allow_html=True)
        w_tf, s_tf, e_tf = weak_transform(), strong_transform(), eval_transform()
        labeled_base = CIFAR10(root=data_root, train=True, download=False, transform=w_tf)
        test_base = CIFAR10(root=data_root, train=False, download=False, transform=e_tf)

        lab_ds = Subset(labeled_base, sp["labeled_indices"])
        unl_ds = UnlabeledWrapper(train_raw, sp["unlabeled_indices"][:2000], w_tf, s_tf)
        val_ds = Subset(test_base, list(range(500)))

        lab_loader = DataLoader(lab_ds, batch_size=16, shuffle=True, drop_last=True, num_workers=0)
        unl_loader = DataLoader(unl_ds, batch_size=32, shuffle=True, drop_last=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

        def _cycle(loader):
            while True:
                for b in loader:
                    yield b

        lab_it, unl_it = _cycle(lab_loader), _cycle(unl_loader)

        device = torch.device("cpu")
        mini_model = SimpleCNN(channels=(16, 32, 64), num_classes=10).to(device)
        optimizer = torch.optim.SGD(mini_model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
        total_steps = live_epochs * live_steps
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

        history = []
        best_acc = 0.0
        t0 = time.time()

        with tempfile.TemporaryDirectory() as tmpdir:
            save_split({k: sp[k] for k in ("seed", "num_labeled", "indices_by_class")}, os.path.join(tmpdir, "split.json"))
            step_done = 0
            for ep in range(1, live_epochs + 1):
                mini_model.train()
                sum_ls = sum_lu = sum_tot = 0.0
                acc_cnt = tot_cnt = corr_cnt = 0

                for st_i in range(live_steps):
                    x_l, y_l = next(lab_it)
                    x_uw, x_us, y_gt = next(unl_it)

                    stage_box.markdown(render_pipeline_steps(2 if st_i == 0 else 3), unsafe_allow_html=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        conf, pl = generate_pseudo_labels(mini_model(x_uw))
                    mask = fixed_threshold_mask(conf, live_tau)

                    out = mini_model(torch.cat([x_l, x_us], dim=0))
                    bs_l = x_l.size(0)
                    ls = F.cross_entropy(out[:bs_l], y_l)
                    lu = compute_fixmatch_loss(out[bs_l:], pl, mask)
                    loss = ls + lu
                    loss.backward()
                    optimizer.step()
                    scheduler.step()

                    sum_ls += ls.item()
                    sum_lu += lu.item()
                    sum_tot += loss.item()
                    acc_cnt += int(mask.sum().item())
                    corr_cnt += int((mask & pl.eq(y_gt)).sum().item())
                    tot_cnt += pl.numel()
                    step_done += 1
                    prog_bar.progress(step_done / total_steps)

                # Stage 5: Evaluate on test subset
                stage_box.markdown(render_pipeline_steps(4), unsafe_allow_html=True)
                res, _, _ = evaluate_model(mini_model, val_loader, device)
                t_acc = res["accuracy"]
                if t_acc > best_acc:
                    best_acc = t_acc
                    save_checkpoint(
                        os.path.join(tmpdir, "checkpoint_best.pt"),
                        ep - 1, step_done, mini_model, optimizer, scheduler, None, best_acc,
                        {"model": {"name": "simple_cnn", "channels": [16, 32, 64]}},
                    )

                cov_ep = acc_cnt / max(tot_cnt, 1)
                prec_ep = (corr_cnt / acc_cnt) if acc_cnt > 0 else 0.0
                history.append({
                    "Epoch": ep,
                    "Step": step_done,
                    "L_sup": round(sum_ls / live_steps, 4),
                    "L_unsup": round(sum_lu / live_steps, 4),
                    "L_total": round(sum_tot / live_steps, 4),
                    "Test Acc (%)": round(t_acc * 100, 2),
                    "PL Coverage (%)": round(cov_ep * 100, 1),
                    "PL Precision (%)": round(prec_ep * 100, 1),
                })
                hdf = pd.DataFrame(history)

                with kpi_box.container():
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Epoch / Step", f"{ep}/{live_epochs} (st {step_done})")
                    k2.metric("Tổng Loss (L_total)", f"{hdf.iloc[-1]['L_total']:.4f}", f"L_s={hdf.iloc[-1]['L_sup']:.3f}")
                    k3.metric("Test Acc (500 ảnh)", f"{t_acc*100:.2f}%", f"Best: {best_acc*100:.2f}%")
                    k4.metric("PL Coverage", f"{cov_ep*100:.1f}%", f"Thời gian: {time.time()-t0:.1f}s")

                with chart_box.container():
                    ch1, ch2 = st.columns(2)
                    with ch1:
                        fig, ax = plt.subplots(figsize=(5.0, 2.7))
                        ax.plot(hdf["Epoch"], hdf["L_total"], "o-", label="L_total", color="#0f172a", linewidth=2)
                        ax.plot(hdf["Epoch"], hdf["L_sup"], "s--", label="L_sup", color="#2563eb", linewidth=1.6)
                        ax.plot(hdf["Epoch"], hdf["L_unsup"], "^--", label="L_unsup", color="#16a34a", linewidth=1.6)
                        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Diễn biến Loss trực tiếp", fontsize=10, fontweight="bold")
                        ax.grid(alpha=0.25); ax.legend(fontsize=8); fig.tight_layout()
                        st.pyplot(fig, use_container_width=True); plt.close(fig)
                    with ch2:
                        fig, ax = plt.subplots(figsize=(5.0, 2.7))
                        ax.plot(hdf["Epoch"], hdf["Test Acc (%)"], "o-", color="#16a34a", linewidth=2.2, label="Test Acc (%)")
                        ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)"); ax.set_title("Test Accuracy tăng theo Epoch", fontsize=10, fontweight="bold")
                        ax.grid(alpha=0.25); ax.legend(fontsize=8); fig.tight_layout()
                        st.pyplot(fig, use_container_width=True); plt.close(fig)

                table_box.dataframe(hdf, use_container_width=True, hide_index=True)

            stage_box.markdown(render_pipeline_steps(5), unsafe_allow_html=True)
            saved_files = [f"{fn} ({os.path.getsize(os.path.join(tmpdir, fn))/1024:.1f} KB)" for fn in sorted(os.listdir(tmpdir))]
            st.success(
                f"Hoàn tất huấn luyện Live trong **{time.time()-t0:.1f} giây**! "
                f"Đã xuất đầy đủ artifacts: `{', '.join(saved_files)}`."
            )

    st.divider()
    st.subheader("📈 B. Playback Quá Trình Huấn Luyện Đầy Đủ 200 Epoch (Kết quả thực nghiệm thật)")

    curves = load_training_curves()
    if not curves:
        st.warning("Chưa tìm thấy file CSV quá trình huấn luyện trong `fetch/full/curves_s42/`.")
    else:
        pb1, pb2, pb3 = st.columns([1.4, 2.0, 1.0])
        with pb1:
            max_ep = st.slider("Kéo thanh Epoch (1 → 200)", min_value=1, max_value=200, value=200, step=1)
        with pb2:
            selected_runs = st.multiselect(
                "Chọn mô hình hiển thị",
                options=list(curves.keys()),
                default=list(curves.keys()),
            )
        with pb3:
            st.write("")
            animate_btn = st.button("🎬 Tua nhanh 1→200", use_container_width=True)

        plots_placeholder = st.empty()
        snap_placeholder = st.empty()

        def _render_playback(ep_limit: int):
            with plots_placeholder.container():
                p1_col, p2_col, p3_col = st.columns(3)
                with p1_col:
                    fig, ax = plt.subplots(figsize=(5.0, 3.3))
                    for name in selected_runs:
                        df = curves[name]
                        sub = df[df["epoch"] <= ep_limit]
                        ax.plot(sub["epoch"], sub["test_accuracy"] * 100, label=name, linewidth=1.9)
                    ax.set_xlim(1, 200); ax.set_ylim(25, 84)
                    ax.set_xlabel("Epoch"); ax.set_ylabel("Test Accuracy (%)")
                    ax.set_title("P1: Test Accuracy theo Epoch", fontsize=10, fontweight="bold")
                    ax.grid(alpha=0.25); ax.legend(fontsize=7.2, loc="lower right"); fig.tight_layout()
                    st.pyplot(fig, use_container_width=True); plt.close(fig)

                with p2_col:
                    fig, ax = plt.subplots(figsize=(5.0, 3.3))
                    for name in selected_runs:
                        if name.startswith("Supervised"):
                            continue
                        df = curves[name]
                        sub = df[df["epoch"] <= ep_limit]
                        ax.plot(sub["epoch"], sub["pl_coverage"] * 100, label=name, linewidth=1.9)
                    ax.set_xlim(1, 200); ax.set_ylim(0, 100)
                    ax.set_xlabel("Epoch"); ax.set_ylabel("Độ phủ nhãn giả (%)")
                    ax.set_title("P2: Độ phủ nhãn giả (PL Coverage)", fontsize=10, fontweight="bold")
                    ax.grid(alpha=0.25); ax.legend(fontsize=7.2, loc="lower right"); fig.tight_layout()
                    st.pyplot(fig, use_container_width=True); plt.close(fig)

                with p3_col:
                    fig, ax = plt.subplots(figsize=(5.0, 3.3))
                    for name in selected_runs:
                        if name.startswith("Supervised"):
                            continue
                        df = curves[name]
                        sub = df[df["epoch"] <= ep_limit]
                        ax.plot(sub["epoch"], sub["pl_precision"] * 100, label=name, linewidth=1.9)
                    ax.set_xlim(1, 200); ax.set_ylim(48, 92)
                    ax.set_xlabel("Epoch"); ax.set_ylabel("Độ chính xác nhãn giả (%)")
                    ax.set_title("P3: Độ chính xác nhãn giả (PL Precision)", fontsize=10, fontweight="bold")
                    ax.grid(alpha=0.25); ax.legend(fontsize=7.2, loc="lower right"); fig.tight_layout()
                    st.pyplot(fig, use_container_width=True); plt.close(fig)

            snap_rows = []
            for name in selected_runs:
                df = curves[name]
                sub = df[df["epoch"] <= ep_limit]
                if len(sub) > 0:
                    last = sub.iloc[-1]
                    snap_rows.append({
                        "Mô hình": name,
                        "Epoch": int(last["epoch"]),
                        "Test Acc (%)": round(float(last["test_accuracy"]) * 100, 2),
                        "Độ phủ nhãn giả (%)": round(float(last["pl_coverage"]) * 100, 2),
                        "Độ chính xác nhãn giả (%)": round(float(last["pl_precision"]) * 100, 2),
                    })
            if snap_rows:
                snap_placeholder.dataframe(pd.DataFrame(snap_rows), use_container_width=True, hide_index=True)

        if animate_btn:
            for ep_step in list(range(10, 201, 20)) + [200]:
                _render_playback(ep_step)
                time.sleep(0.18)
        else:
            _render_playback(max_ep)

    st.markdown("#### 📊 Bảng phân tích sâu (3 Seeds · 10 Lớp · Phân tích lỗi)")
    rt1, rt2, rt3 = st.tabs(["Tổng hợp 3 Seeds (Mean ± Std)", "Chi tiết 10 Lớp (Per-Class)", "Ma trận nhầm lẫn & Lỗi chính"])

    with rt1:
        if RESULTS_CSV.exists():
            res_df = pd.read_csv(RESULTS_CSV)
            agg_rows = []
            labels_map = {
                "sup_250": "Supervised (250 nhãn)",
                "fm_t095_250": "FixMatch (τ = 0.95)",
                "fm_t090_250": "FixMatch (τ = 0.90)",
                "fm_t085_250": "FixMatch (τ = 0.85)",
                "fm_t080_250": "FixMatch (τ = 0.80)",
            }
            for m, m_label in labels_map.items():
                s = res_df[res_df["method"] == m]
                if len(s) == 0:
                    continue
                agg_rows.append({
                    "Phương pháp": m_label,
                    "Best Acc (Mean ± Std)": f"{s.best_test_accuracy.mean()*100:.2f}% ± {s.best_test_accuracy.std()*100:.2f}%",
                    "Final Acc": f"{s.final_test_accuracy.mean()*100:.2f}%",
                    "Macro-F1": f"{s.macro_f1.mean()*100:.2f}%",
                    "PL Precision": f"{s.pseudo_label_precision.mean()*100:.2f}%" if m != "sup_250" else "—",
                    "Độ phủ PL Coverage": f"{s.pseudo_label_coverage.mean()*100:.2f}%" if m != "sup_250" else "—",
                })
            st.dataframe(pd.DataFrame(agg_rows), use_container_width=True, hide_index=True)
            if (FIGS_DIR / "P6_threshold_tradeoff.png").exists():
                _, mid_col, _ = st.columns([0.5, 2, 0.5])
                mid_col.image(str(FIGS_DIR / "P6_threshold_tradeoff.png"), caption="P6: Đánh đổi Test Acc, PL Precision và PL Coverage theo ngưỡng τ", use_container_width=True)

    with rt2:
        pc85 = FETCH_DIR / "per_class_fm085_s42.csv"
        pc95 = FETCH_DIR / "per_class_fm095_s42.csv"
        cm_sup_p = FETCH_DIR / "cm_sup250_s42.json"
        if pc85.exists() and pc95.exists() and cm_sup_p.exists():
            cm_sup = np.array(json.load(open(cm_sup_p)))
            sup_acc = cm_sup.diagonal() / cm_sup.sum(axis=1).clip(min=1)
            d85 = pd.read_csv(pc85); d85 = d85[d85.epoch == d85.epoch.max()].sort_values("class_id")
            d95 = pd.read_csv(pc95); d95 = d95[d95.epoch == d95.epoch.max()].sort_values("class_id")
            rows_pc = []
            for i, cname in enumerate(CIFAR10_CLASSES):
                a85 = float(d85.iloc[i].test_accuracy) * 100
                a95 = float(d95.iloc[i].test_accuracy) * 100
                asup = float(sup_acc[i]) * 100
                rows_pc.append({
                    "Lớp": class_label(i),
                    "Supervised (%)": round(asup, 1),
                    "FixMatch τ=0.95 (%)": round(a95, 1),
                    "FixMatch τ=0.85 (%)": round(a85, 1),
                    "Cải thiện (τ=0.85 vs Sup)": f"+{a85 - asup:.1f}%",
                    "Độ phủ τ=0.95 → 0.85": f"{d95.iloc[i].acceptance_rate*100:.1f}% → {d85.iloc[i].acceptance_rate*100:.1f}%",
                })
            st.dataframe(pd.DataFrame(rows_pc), use_container_width=True, hide_index=True)

    with rt3:
        g1, g2 = st.columns(2)
        if (FIGS_DIR / "P7_confusion_sup250.png").exists():
            g1.image(str(FIGS_DIR / "P7_confusion_sup250.png"), caption="Supervised (250 nhãn) — Nhầm lẫn phân tán", use_container_width=True)
        if (FIGS_DIR / "P7_confusion_fm085.png").exists():
            g2.image(str(FIGS_DIR / "P7_confusion_fm085.png"), caption="FixMatch (τ=0.85) — Tập trung mạnh vào đường chéo chính", use_container_width=True)
        cm85_p = FETCH_DIR / "cm_fm085_s42.json"
        if cm85_p.exists():
            cm85 = np.array(json.load(open(cm85_p)))
            pairs = []
            for i in range(10):
                for j in range(10):
                    if i != j:
                        pairs.append((int(cm85[i, j]), class_label(i), class_label(j)))
            top_p = sorted(pairs, reverse=True)[:5]
            st.markdown("**Top 5 cặp nhầm lẫn lớn nhất (FixMatch τ=0.85, Seed 42 — mỗi lớp 1,000 ảnh test):**")
            st.dataframe(
                pd.DataFrame([{"Nhãn thật": a, "Dự đoán nhầm thành": b, "Số ảnh sai / 1,000": cnt} for cnt, a, b in top_p]),
                use_container_width=True,
                hide_index=True,
            )


# =====================================================================
# TAB 4: SUPERVISED VS FIXMATCH INFERENCE BATTLE
# =====================================================================
with tab_battle:
    st.subheader("⚔️ Đối chiếu trực tiếp Supervised (47.33%) vs FixMatch (79.81%)")

    if sup_model is None or fm_model is None:
        st.warning("Cần đủ 2 checkpoint trong `demo_ckpts/` để chạy Tab đối chiếu.")
    else:
        _, test_raw = load_cifar_datasets(data_root)
        mode = st.radio(
            "Chọn nguồn ảnh kiểm thử",
            ["📚 Từ tập Test CIFAR-10 (10,000 ảnh)", "📤 Upload ảnh thật từ máy tính (JPG / PNG)"],
            horizontal=True,
        )

        if mode.startswith("📚"):
            ys, sup_probs, fm_probs = precompute_test_predictions(sup_model, fm_model, test_raw, n_samples=2000)
            sup_preds = sup_probs.argmax(axis=1)
            fm_preds = fm_probs.argmax(axis=1)

            f1, f2, f3, f4 = st.columns([2.2, 1.3, 0.9, 0.9])
            with f1:
                filter_mode = st.selectbox(
                    "Bộ lọc mẫu thông minh",
                    [
                        "FixMatch ĐÚNG — Supervised SAI (ấn tượng nhất)",
                        "Tất cả ảnh tập Test",
                        "Cả hai cùng ĐÚNG",
                        "Cả hai cùng SAI",
                    ],
                )
            with f2:
                cls_choice = st.selectbox("Lọc theo lớp", ["Tất cả"] + CIFAR10_CLASSES)
            with f3:
                st.write("")
                prev_btn = st.button("⬅️ Trước", use_container_width=True)
            with f4:
                st.write("")
                next_btn = st.button("Tiếp ➡️", use_container_width=True)

            cond = np.ones(len(ys), dtype=bool)
            if filter_mode.startswith("FixMatch ĐÚNG"):
                cond &= (fm_preds == ys) & (sup_preds != ys)
            elif filter_mode.startswith("Cả hai cùng ĐÚNG"):
                cond &= (fm_preds == ys) & (sup_preds == ys)
            elif filter_mode.startswith("Cả hai cùng SAI"):
                cond &= (fm_preds != ys) & (sup_preds != ys)
            if cls_choice != "Tất cả":
                cond &= ys == CIFAR10_CLASSES.index(cls_choice)

            valid_idx = np.where(cond)[0]
            if len(valid_idx) == 0:
                st.info("Không có mẫu nào khớp bộ lọc hiện tại.")
            else:
                if "battle_ptr" not in st.session_state:
                    st.session_state.battle_ptr = 0
                if next_btn:
                    st.session_state.battle_ptr = (st.session_state.battle_ptr + 1) % len(valid_idx)
                elif prev_btn:
                    st.session_state.battle_ptr = (st.session_state.battle_ptr - 1) % len(valid_idx)
                ptr = st.session_state.battle_ptr % len(valid_idx)
                img_idx = int(valid_idx[ptr])

                st.caption(
                    f"Tìm thấy **{len(valid_idx)}** mẫu khớp bộ lọc (trong 2,000 ảnh test đầu) · "
                    f"Đang xem mẫu `{ptr + 1}/{len(valid_idx)}` (CIFAR-10 Test ID `#{img_idx}`)"
                )

                pil_img, y_true = test_raw[img_idx]
                p_sup, p_fm = sup_probs[img_idx], fm_probs[img_idx]
                pred_sup, conf_sup = int(p_sup.argmax()), float(p_sup.max())
                pred_fm, conf_fm = int(p_fm.argmax()), float(p_fm.max())

                c_img, c_sup, c_fm = st.columns([1, 1.5, 1.5])
                with c_img:
                    st.image(pil_upscale(pil_img, 224), caption=f"Ảnh Test #{img_idx}", use_container_width=True)
                    st.info(f"**Nhãn thật:** {class_label(y_true)}")
                with c_sup:
                    if pred_sup == y_true:
                        st.success(f"**Supervised (250 nhãn): ĐÚNG** — `{CIFAR10_CLASSES[pred_sup]}` ({conf_sup*100:.1f}%)")
                    else:
                        st.error(f"**Supervised (250 nhãn): SAI** — đoán `{CIFAR10_CLASSES[pred_sup]}` ({conf_sup*100:.1f}%)")
                    fig_s = plot_prob_bar(p_sup, "Supervised — Top-5 xác suất", true_idx=y_true)
                    st.pyplot(fig_s, use_container_width=True)
                    plt.close(fig_s)
                with c_fm:
                    if pred_fm == y_true:
                        st.success(f"**FixMatch (τ=0.90): ĐÚNG** — `{CIFAR10_CLASSES[pred_fm]}` ({conf_fm*100:.1f}%)")
                    else:
                        st.error(f"**FixMatch (τ=0.90): SAI** — đoán `{CIFAR10_CLASSES[pred_fm]}` ({conf_fm*100:.1f}%)")
                    fig_f = plot_prob_bar(p_fm, "FixMatch — Top-5 xác suất", true_idx=y_true)
                    st.pyplot(fig_f, use_container_width=True)
                    plt.close(fig_f)

            st.divider()
            st.caption(
                f"Thống kê trên 2,000 ảnh Test đầu: Supervised đúng **{(sup_preds == ys).mean()*100:.2f}%** | "
                f"FixMatch đúng **{(fm_preds == ys).mean()*100:.2f}%** | "
                f"Số ảnh FixMatch sửa đúng lỗi của Supervised: **{int(((fm_preds == ys) & (sup_preds != ys)).sum())}** ảnh."
            )
        else:
            uploaded = st.file_uploader("Chọn ảnh (JPG/PNG) thuộc 1 trong 10 lớp CIFAR-10", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                raw_img = Image.open(uploaded).convert("RGB")
                resized = raw_img.resize((32, 32), Image.BILINEAR)
                x = eval_transform()(resized).unsqueeze(0)
                with torch.inference_mode():
                    p_sup = torch.softmax(sup_model(x), dim=1)[0].numpy()
                    p_fm = torch.softmax(fm_model(x), dim=1)[0].numpy()

                c1, c2, c3 = st.columns([1, 1.5, 1.5])
                with c1:
                    st.image(raw_img, caption="Ảnh gốc tải lên", use_container_width=True)
                    st.image(pil_upscale(resized, 160), caption="Input 32×32 vào SimpleCNN")
                with c2:
                    st.markdown(f"#### Supervised: `{class_label(int(p_sup.argmax()))}` ({p_sup.max()*100:.1f}%)")
                    fig_s = plot_prob_bar(p_sup, "Supervised (250 nhãn)")
                    st.pyplot(fig_s, use_container_width=True)
                    plt.close(fig_s)
                with c3:
                    st.markdown(f"#### FixMatch: `{class_label(int(p_fm.argmax()))}` ({p_fm.max()*100:.1f}%)")
                    fig_f = plot_prob_bar(p_fm, "FixMatch (τ=0.90)")
                    st.pyplot(fig_f, use_container_width=True)
                    plt.close(fig_f)
