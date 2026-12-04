"""Interactive Streamlit Demo for FixMatch (SimpleCNN) on CIFAR-10.

Run locally:
    streamlit run demo_app.py
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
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
from src.ssl.fixmatch import compute_fixmatch_loss, fixed_threshold_mask, generate_pseudo_labels
from src.training.trainer import train_one_run
from src.utils.config import load_config

st.set_page_config(
    page_title="FixMatch Demo — CIFAR-10 (SimpleCNN)",
    page_icon="🎯",
    layout="wide",
)

SUP_CKPT_PATH = ROOT_DIR / "demo_ckpts" / "sup_250_s42" / "checkpoint_best.pt"
FM_CKPT_PATH = ROOT_DIR / "demo_ckpts" / "fm_t090_250_s42" / "checkpoint_best.pt"
CURVES_DIR = ROOT_DIR / "fetch" / "full" / "curves_s42"
FIGS_DIR = ROOT_DIR / "fetch" / "full" / "figures_full"
RESULTS_CSV = ROOT_DIR / "fetch" / "full" / "full_results.csv"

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


@st.cache_resource(show_spinner="Đang chuẩn bị tập dữ liệu CIFAR-10...")
def load_cifar_datasets(data_root: str):
    train_raw = CIFAR10(root=data_root, train=True, download=True, transform=None)
    test_raw = CIFAR10(root=data_root, train=False, download=True, transform=None)
    return train_raw, test_raw


@st.cache_data(show_spinner="Đang quét tập Test để đối chiếu Supervised vs FixMatch...")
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

    sup_probs = np.concatenate(sup_probs_list, axis=0)
    fm_probs = np.concatenate(fm_probs_list, axis=0)
    return ys, sup_probs, fm_probs


def plot_prob_bar(probs: np.ndarray, title: str, threshold: float | None = None, true_idx: int | None = None):
    top_idx = np.argsort(probs)[::-1][:5][::-1]
    labels = [CIFAR10_CLASSES[i] for i in top_idx]
    vals = probs[top_idx]
    colors = []
    for i in top_idx:
        if true_idx is not None and i == true_idx:
            colors.append("#16a34a")  # green for ground truth
        elif i == int(np.argmax(probs)):
            colors.append("#2563eb")  # blue for top prediction
        else:
            colors.append("#94a3b8")  # slate gray

    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    bars = ax.barh(labels, vals, color=colors, height=0.6)
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Xác suất")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    for bar, v in zip(bars, vals):
        ax.text(min(v + 0.02, 0.98), bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=8.5)
    if threshold is not None:
        ax.axvline(threshold, color="#dc2626", linestyle="--", linewidth=1.6, label=f"τ = {threshold:.2f}")
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def build_fixmatch_batch(train_raw, fm_model, batch_seed: int, batch_size: int = 8):
    rng = np.random.RandomState(batch_seed)
    torch.manual_seed(batch_seed)
    indices = rng.choice(len(train_raw), size=batch_size, replace=False).tolist()

    w_tf = weak_transform()
    s_tf = strong_transform()

    orig_imgs, weak_vis, strong_vis = [], [], []
    xw_list, xs_list, ygt_list = [], [], []
    for idx in indices:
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
        logits_w = fm_model(xw_batch)
        probs_w = torch.softmax(logits_w, dim=1)
        conf, pseudo_labels = generate_pseudo_labels(logits_w)
        logits_s = fm_model(xs_batch)
        ce_each = F.cross_entropy(logits_s, pseudo_labels, reduction="none")

    return {
        "seed": batch_seed,
        "indices": indices,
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


# ===================== SIDEBAR =====================
with st.sidebar:
    st.title("🎯 FixMatch Demo")
    st.caption("Học bán giám sát trên CIFAR-10 với SimpleCNN")
    st.divider()

    st.markdown(
        """
**Thiết lập thực nghiệm:**
- **Dataset:** CIFAR-10 (`32×32`, 10 lớp)
- **Tập có nhãn:** `250` ảnh (`25` ảnh/lớp)
- **Tập không nhãn:** `49,750` ảnh (tách biệt)
- **Backbone:** `SimpleCNN` (`64→128→256`, 1.15M params)
- **Weak Aug:** Flip + Crop
- **Strong Aug:** Flip + Crop + ColorJitter + Grayscale + RandomErasing
"""
    )
    st.divider()
    default_data_root = str(ROOT_DIR / "data")
    if not (ROOT_DIR / "data" / "cifar-10-batches-py").exists() and Path("/root/icml/data/cifar-10-batches-py").exists():
        default_data_root = "/root/icml/data"
    data_root = st.text_input("Thư mục dữ liệu CIFAR-10", value=default_data_root)

    sup_model, sup_ckpt = load_trained_model(str(SUP_CKPT_PATH))
    fm_model, fm_ckpt = load_trained_model(str(FM_CKPT_PATH))

    st.markdown("**Trạng thái Checkpoint (Seed 42):**")
    if sup_model is not None:
        st.success(f"Supervised: {sup_ckpt['best_metric']*100:.2f}% (ep {sup_ckpt['epoch']+1})")
    else:
        st.error(f"Thiếu `{SUP_CKPT_PATH.name}`")
    if fm_model is not None:
        st.success(f"FixMatch τ=0.90: {fm_ckpt['best_metric']*100:.2f}% (ep {fm_ckpt['epoch']+1})")
    else:
        st.error(f"Thiếu `{FM_CKPT_PATH.name}`")


# ===================== HEADER =====================
st.title("🎯 Demo Toàn Quy Trình FixMatch (SimpleCNN — CIFAR-10)")
st.markdown(
    "Minh hoạ trực quan cơ chế **Pseudo-Labeling + Consistency Regularization**, đối chiếu trực tiếp "
    "**Supervised (250 nhãn)** vs **FixMatch (250 nhãn + 49,750 ảnh không nhãn)**, và theo dõi quá trình huấn luyện."
)

tab1, tab2, tab3 = st.tabs([
    "🔬 1. Cơ chế FixMatch (Từng bước)",
    "⚔️ 2. So kè Supervised vs FixMatch",
    "📈 3. Quá trình Huấn luyện & Smoke Run",
])


# ===================== TAB 1: STEP-BY-STEP FIXMATCH =====================
with tab1:
    st.subheader("Mô phỏng 1 bước cập nhật FixMatch trên ảnh không nhãn")
    st.latex(
        r"p = \mathrm{softmax}(f_\theta(x_w)),\quad \hat{y} = \arg\max p,\quad "
        r"m = \mathbb{1}[\max(p) \ge \tau],\quad "
        r"\mathcal{L}_u = \frac{1}{\mu B}\sum_{i} m_i \cdot \mathrm{CE}\!\left(f_\theta(x_{s,i}),\,\hat{y}_i\right)"
    )

    if fm_model is None:
        st.warning("Cần có file `demo_ckpts/fm_t090_250_s42/checkpoint_best.pt` để chạy Tab này.")
    else:
        train_raw, _ = load_cifar_datasets(data_root)

        if "fm_batch_seed" not in st.session_state:
            st.session_state.fm_batch_seed = 42
        if "fm_batch_cache" not in st.session_state or st.session_state.fm_batch_cache["seed"] != st.session_state.fm_batch_seed:
            st.session_state.fm_batch_cache = build_fixmatch_batch(train_raw, fm_model, st.session_state.fm_batch_seed, batch_size=8)

        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2.2, 1.2, 1.2])
        with c_ctrl1:
            tau = st.slider(
                "Kéo thanh ngưỡng tin cậy τ (cập nhật trực tiếp mask, độ phủ & loss)",
                min_value=0.50,
                max_value=0.99,
                value=0.90,
                step=0.01,
            )
        with c_ctrl2:
            st.write("")
            if st.button("🎲 Đổi batch 8 ảnh mới", use_container_width=True):
                st.session_state.fm_batch_seed += 1
                st.session_state.fm_batch_cache = build_fixmatch_batch(
                    train_raw, fm_model, st.session_state.fm_batch_seed, batch_size=8
                )
        with c_ctrl3:
            sample_slot = st.selectbox("Phóng to ảnh số", options=list(range(1, 9)), index=0) - 1

        batch = st.session_state.fm_batch_cache
        conf = batch["conf"]
        pl = batch["pseudo_labels"]
        y_gt = batch["y_gt"]
        ce_each = batch["ce_each"]
        mask = fixed_threshold_mask(conf, tau)
        loss_u = compute_fixmatch_loss(batch["logits_s"], pl, mask).item()

        n_total = len(conf)
        n_acc = int(mask.sum().item())
        cov = n_acc / n_total
        acc_corr = int((mask & pl.eq(y_gt)).sum().item())
        prec = (acc_corr / n_acc) if n_acc > 0 else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ảnh giữ lại (mask = 1)", f"{n_acc} / {n_total}")
        m2.metric("Độ phủ nhãn giả (PL Coverage)", f"{cov * 100:.1f}%")
        m3.metric("Độ chính xác nhãn giả (Hậu kiểm)", f"{prec * 100:.1f}%" if n_acc > 0 else "N/A")
        m4.metric("Unsupervised Loss (L_u)", f"{loss_u:.4f}")

        st.divider()
        st.markdown(f"#### Chi tiết luồng xử lý — Ảnh #{sample_slot + 1} (index `{batch['indices'][sample_slot]}`)")

        col_a, col_b, col_c, col_d = st.columns([1, 1, 1, 1.8])
        with col_a:
            st.image(batch["orig_imgs"][sample_slot], caption="1. Ảnh gốc (x_u)", use_container_width=True)
            st.caption(f"Nhãn ẩn (chỉ hậu kiểm): **{class_label(int(y_gt[sample_slot]))}**")
        with col_b:
            st.image(batch["weak_vis"][sample_slot], caption="2. Weak Aug (x_w)", use_container_width=True)
            st.caption("Flip + Crop → sinh nhãn giả (no_grad)")
        with col_c:
            st.image(batch["strong_vis"][sample_slot], caption="3. Strong Aug (x_s)", use_container_width=True)
            st.caption("ColorJitter + Grayscale + RandomErasing")
        with col_d:
            fig = plot_prob_bar(
                batch["probs_w"][sample_slot],
                title="4. Xác suất softmax(SimpleCNN(x_w))",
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
            ok_txt = "ĐÚNG nhãn ẩn" if s_pl == s_gt else "SAI nhãn ẩn (nhiễu)"
            st.success(
                f"**GIỮ LẠI (`mask = 1`)** vì độ tự tin `{s_conf:.3f} ≥ τ ({tau:.2f})` → "
                f"Nhãn giả **ŷ = {class_label(s_pl)}** ({ok_txt}) | "
                f"CE trên Strong view = `{s_ce:.4f}` (được dùng để lan truyền ngược)."
            )
        else:
            st.warning(
                f"**LOẠI BỎ (`mask = 0`)** vì độ tự tin `{s_conf:.3f} < τ ({tau:.2f})` → "
                f"Nhãn giả dự đoán là `{class_label(s_pl)}` nhưng bị lọc bỏ, đóng góp loss = `0.0000`."
            )

        st.markdown("#### Tổng quan cả batch 8 ảnh không nhãn (kéo thanh τ để xem trạng thái đổi tức thì)")
        for row_start in (0, 4):
            cols = st.columns(4)
            for j in range(4):
                idx_slot = row_start + j
                c_val = float(conf[idx_slot].item())
                p_val = int(pl[idx_slot].item())
                g_val = int(y_gt[idx_slot].item())
                kept = bool(mask[idx_slot].item())
                ce_val = float(ce_each[idx_slot].item()) if kept else 0.0
                with cols[j]:
                    st.image(batch["strong_vis"][idx_slot], use_container_width=True)
                    badge = "🟢 GIỮ (mask=1)" if kept else "⚪ BỎ (mask=0)"
                    match_icon = "✅" if p_val == g_val else "❌"
                    st.markdown(
                        f"**#{idx_slot + 1} · {badge}**  \n"
                        f"ŷ: `{CIFAR10_CLASSES[p_val]}` ({c_val:.2f}) {match_icon}  \n"
                        f"Loss đóng góp: `{ce_val:.3f}`"
                    )


# ===================== TAB 2: SUPERVISED VS FIXMATCH =====================
with tab2:
    st.subheader("Đối chiếu trực tiếp Supervised (250 nhãn) vs FixMatch (250 nhãn + 49,750 không nhãn)")

    if sup_model is None or fm_model is None:
        st.warning("Cần đủ 2 checkpoint trong `demo_ckpts/` để chạy Tab so sánh.")
    else:
        _, test_raw = load_cifar_datasets(data_root)
        mode = st.radio(
            "Nguồn ảnh kiểm thử",
            ["Từ tập Test CIFAR-10 (10,000 ảnh)", "Upload ảnh từ máy (JPG / PNG)"],
            horizontal=True,
        )

        if mode.startswith("Từ tập Test"):
            ys, sup_probs, fm_probs = precompute_test_predictions(sup_model, fm_model, test_raw, n_samples=2000)
            sup_preds = sup_probs.argmax(axis=1)
            fm_preds = fm_probs.argmax(axis=1)

            f1, f2, f3 = st.columns([2, 1.3, 1.2])
            with f1:
                filter_mode = st.selectbox(
                    "Bộ lọc mẫu",
                    [
                        "FixMatch ĐÚNG — Supervised SAI (minh hoạ rõ nhất)",
                        "Tất cả ảnh tập Test",
                        "Cả hai cùng ĐÚNG",
                        "Cả hai cùng SAI",
                    ],
                )
            with f2:
                cls_choice = st.selectbox("Lọc theo lớp", ["Tất cả"] + CIFAR10_CLASSES)
            with f3:
                st.write("")
                next_btn = st.button("🔀 Ảnh tiếp theo", use_container_width=True)

            cond = np.ones(len(ys), dtype=bool)
            if filter_mode.startswith("FixMatch ĐÚNG"):
                cond &= (fm_preds == ys) & (sup_preds != ys)
            elif filter_mode.startswith("Cả hai cùng ĐÚNG"):
                cond &= (fm_preds == ys) & (sup_preds == ys)
            elif filter_mode.startswith("Cả hai cùng SAI"):
                cond &= (fm_preds != ys) & (sup_preds != ys)

            if cls_choice != "Tất cả":
                cls_id = CIFAR10_CLASSES.index(cls_choice)
                cond &= ys == cls_id

            valid_idx = np.where(cond)[0]
            if len(valid_idx) == 0:
                st.info("Không có mẫu nào khớp bộ lọc hiện tại.")
            else:
                if "battle_ptr" not in st.session_state:
                    st.session_state.battle_ptr = 0
                if next_btn:
                    st.session_state.battle_ptr = (st.session_state.battle_ptr + 1) % len(valid_idx)
                ptr = st.session_state.battle_ptr % len(valid_idx)
                img_idx = int(valid_idx[ptr])

                st.caption(
                    f"Tìm thấy **{len(valid_idx)}** mẫu khớp bộ lọc (trong 2,000 ảnh test đầu) — "
                    f"Đang xem mẫu `{ptr + 1}/{len(valid_idx)}` (CIFAR-10 Test ID `#{img_idx}`)"
                )

                pil_img, y_true = test_raw[img_idx]
                p_sup = sup_probs[img_idx]
                p_fm = fm_probs[img_idx]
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
                f"Thống kê nhanh trên 2,000 ảnh Test đầu: "
                f"Supervised đúng **{(sup_preds == ys).mean()*100:.2f}%** | "
                f"FixMatch đúng **{(fm_preds == ys).mean()*100:.2f}%** | "
                f"Số ảnh FixMatch sửa đúng lỗi của Supervised: **{int(((fm_preds == ys) & (sup_preds != ys)).sum())}** ảnh."
            )
        else:
            uploaded = st.file_uploader("Chọn ảnh (JPG/PNG) để phân loại vào 10 lớp CIFAR-10", type=["jpg", "jpeg", "png"])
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
                    st.image(pil_upscale(resized, 160), caption="Sau khi resize 32×32 (input CNN)")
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


# ===================== TAB 3: TRAINING PLAYBACK & SMOKE RUN =====================
with tab3:
    st.subheader("Theo dõi quá trình huấn luyện 200 Epoch (Seed 42) & Chạy thử Pipeline Live")

    curves = load_training_curves()
    if not curves:
        st.warning("Chưa tìm thấy file CSV quá trình huấn luyện trong `fetch/full/curves_s42/`.")
    else:
        col_ep, col_sel = st.columns([1.4, 2.2])
        with col_ep:
            max_ep = st.slider("Kéo thanh Epoch để xem diễn biến học", min_value=1, max_value=200, value=200, step=1)
        with col_sel:
            selected_runs = st.multiselect(
                "Chọn mô hình hiển thị",
                options=list(curves.keys()),
                default=list(curves.keys()),
            )

        p1_col, p2_col, p3_col = st.columns(3)
        with p1_col:
            fig, ax = plt.subplots(figsize=(5.0, 3.4))
            for name in selected_runs:
                df = curves[name]
                sub = df[df["epoch"] <= max_ep]
                ax.plot(sub["epoch"], sub["test_accuracy"] * 100, label=name, linewidth=1.8)
            ax.set_xlim(1, 200)
            ax.set_ylim(20, 85)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Test Accuracy (%)")
            ax.set_title("Test Accuracy theo Epoch")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, loc="lower right")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with p2_col:
            fig, ax = plt.subplots(figsize=(5.0, 3.4))
            for name in selected_runs:
                if name.startswith("Supervised"):
                    continue
                df = curves[name]
                sub = df[df["epoch"] <= max_ep]
                ax.plot(sub["epoch"], sub["pl_coverage"] * 100, label=name, linewidth=1.8)
            ax.set_xlim(1, 200)
            ax.set_ylim(0, 100)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("PL Coverage (%)")
            ax.set_title("Độ phủ nhãn giả (PL Coverage)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, loc="lower right")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with p3_col:
            fig, ax = plt.subplots(figsize=(5.0, 3.4))
            for name in selected_runs:
                if name.startswith("Supervised"):
                    continue
                df = curves[name]
                sub = df[df["epoch"] <= max_ep]
                ax.plot(sub["epoch"], sub["pl_precision"] * 100, label=name, linewidth=1.8)
            ax.set_xlim(1, 200)
            ax.set_ylim(45, 95)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("PL Precision (%)")
            ax.set_title("Độ chính xác nhãn giả (PL Precision)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, loc="lower right")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # Snapshot table at current max_ep
        snap_rows = []
        for name in selected_runs:
            df = curves[name]
            sub = df[df["epoch"] <= max_ep]
            if len(sub) > 0:
                last = sub.iloc[-1]
                snap_rows.append({
                    "Mô hình": name,
                    "Epoch hiện tại": int(last["epoch"]),
                    "Test Accuracy (%)": round(float(last["test_accuracy"]) * 100, 2),
                    "Độ phủ nhãn giả (%)": round(float(last["pl_coverage"]) * 100, 2),
                    "Độ chính xác nhãn giả (%)": round(float(last["pl_precision"]) * 100, 2),
                })
        if snap_rows:
            st.dataframe(pd.DataFrame(snap_rows), use_container_width=True, hide_index=True)

    with st.expander("📊 Xem bảng tổng hợp 3 Seeds & biểu đồ Trade-off / Confusion Matrix (P4, P6, P7)"):
        if RESULTS_CSV.exists():
            res_df = pd.read_csv(RESULTS_CSV)
            st.dataframe(res_df, use_container_width=True, hide_index=True)
        g1, g2, g3 = st.columns(3)
        for col, fname, cap in [
            (g1, "P6_threshold_tradeoff.png", "P6: Đánh đổi ngưỡng cố định τ"),
            (g2, "P7_confusion_sup250.png", "P7: Confusion Matrix — Supervised"),
            (g3, "P7_confusion_fm085.png", "P7: Confusion Matrix — FixMatch τ=0.85"),
        ]:
            fp = FIGS_DIR / fname
            if fp.exists():
                col.image(str(fp), caption=cap, use_container_width=True)

    st.divider()
    st.markdown("#### ⚡ Chạy thử Pipeline huấn luyện thật trên CPU (Smoke Run ~3–5 giây)")
    st.caption(
        "Chạy trực tiếp hàm `train_one_run()` với `SimpleCNN([16, 32, 64])`, 1 epoch, 5 bước cập nhật trên tập con "
        "để chứng minh toàn bộ quy trình chia dữ liệu → tạo view yếu/mạnh → tính loss FixMatch → lưu checkpoint hoạt động thật."
    )
    if st.button("▶️ Chạy thử 1 epoch FixMatch trực tiếp (CPU)"):
        cfg = load_config(str(ROOT_DIR / "configs" / "smoke.yaml"))
        cfg["data"]["root"] = data_root
        cfg["device"] = "cpu"
        buf = io.StringIO()
        with st.spinner("Đang chạy pipeline huấn luyện thật trên CPU..."):
            with tempfile.TemporaryDirectory() as tmpdir:
                with contextlib.redirect_stdout(buf):
                    summary = train_one_run(cfg, tmpdir, debug=True)
                files_created = sorted(os.listdir(tmpdir))
        st.success(
            f"Hoàn tất Smoke Run! Best Test Acc (1 epoch, 5 steps) = **{summary['best_test_accuracy']*100:.2f}%** | "
            f"Đã sinh đủ file output: `{', '.join(files_created)}`"
        )
        st.code(buf.getvalue(), language="text")
