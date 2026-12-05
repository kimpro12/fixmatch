# FixMatch trên CIFAR-10 với SimpleCNN (250 ảnh có nhãn)

Triển khai sạch, không rò rỉ nhãn (**leakage-free**) cho bài toán học bán giám sát **FixMatch** trên tập dữ liệu **CIFAR-10** ở chế độ ít nhãn (250 ảnh có nhãn = 25 ảnh/lớp), sử dụng kiến trúc **SimpleCNN** gọn nhẹ làm feature extractor để tập trung đánh giá cơ chế consistency regularization và ảnh hưởng của ngưỡng tin cậy $\tau$.

---

## 1. Tổng quan phương pháp

Repo so sánh hai hướng tiếp cận trên cùng một backbone và cùng ngân sách bước cập nhật:

- **Supervised baseline (`sup_250`)**: huấn luyện thuần có giám sát chỉ trên 250 ảnh CIFAR-10 có nhãn.
- **FixMatch (`fm_t095`, `fm_t090`, `fm_t085`, `fm_t080`)**: kết hợp loss có giám sát trên ảnh có nhãn và loss nhất quán (consistency regularization) giữa view biến đổi yếu (*weak*) và view biến đổi mạnh (*strong*) trên 49,750 ảnh không nhãn, lọc nhãn giả bằng ngưỡng tin cậy cố định $\tau \in \{0.95, 0.90, 0.85, 0.80\}$.

### Công thức FixMatch

Với mỗi ảnh không nhãn $x_u$, tạo hai phiên bản tăng cường dữ liệu: view yếu $x_w = \alpha(x_u)$ và view mạnh $x_s = \mathcal{A}(x_u)$:

```text
p = softmax(model(x_w))             # torch.no_grad(), không lan truyền gradient
conf, y_hat = max(p, dim=1)         # độ tin cậy và nhãn giả (pseudo-label)
mask = (conf >= tau)                # chỉ giữ các mẫu vượt ngưỡng tin cậy τ
L_u = mean( CE(model(x_s), y_hat) * mask )
L   = L_sup + lambda_u * L_u
```

### Kiến trúc mạng (`SimpleCNN`)

Mạng CNN 3 tầng chuẩn (~1.15M tham số), không dùng skip-connection:

```text
Input (3 × 32 × 32)
 → Block 1: 2 × [Conv 3×3 (64) → BatchNorm → ReLU] → MaxPool(2)    # 64 × 16 × 16
 → Block 2: 2 × [Conv 3×3 (128) → BatchNorm → ReLU] → MaxPool(2)   # 128 × 8 × 8
 → Block 3: 2 × [Conv 3×3 (256) → BatchNorm → ReLU] → MaxPool(2)   # 256 × 4 × 4
 → AdaptiveAvgPool2d(1) → Flatten → Linear(256 → 10)
```

### Cấu hình mặc định

| Hạng mục | Giá trị |
|---|---|
| Dataset | CIFAR-10 (50,000 train / 10,000 test) |
| Tập có nhãn | 250 ảnh (25 ảnh/lớp, chia cân bằng, deterministic theo `seed`) |
| Tập không nhãn | 49,750 ảnh còn lại (tách biệt hoàn toàn với 250 ảnh có nhãn) |
| Backbone | `SimpleCNN` (`channels = [64, 128, 256]`, ~1.15M params) |
| Weak Augmentation | `RandomHorizontalFlip` + `RandomCrop(32, padding=4)` |
| Strong Augmentation | `Flip` + `Crop` + `ColorJitter` + `RandomGrayscale(0.2)` + `RandomErasing(0.5)` |
| Optimizer & LR | `SGD(lr=0.03, momentum=0.9, weight_decay=5e-4)` + `CosineAnnealingLR` theo step |
| Batch size | 64 có nhãn + 448 không nhãn ($\mu = 7$) |
| Số epoch tối đa | 200 (111 steps/epoch, tổng 22,200 steps; có Early Stopping) |
| Trọng số loss | `L = L_sup + λ_u * L_u` với $\lambda_u = 1.0$ |

> **Cam kết không rò rỉ nhãn:** Nhãn thật `y_gt` của tập không nhãn chỉ được dùng trong khối `torch.no_grad()` **sau khi cập nhật trọng số** để tính các chỉ số phân tích (`pl_precision`, `pl_coverage`), tuyệt đối không tham gia vào hàm mất mát hay lan truyền ngược.

---

## 2. Cấu trúc thư mục

```text
.
├── configs/
│   ├── supervised_cifar10.yaml     # Baseline supervised (250 nhãn, SimpleCNN)
│   ├── fixmatch_cifar10.yaml       # FixMatch (SimpleCNN, mặc định τ=0.95)
│   └── smoke.yaml                  # Smoke test nhanh trên CPU (1 epoch, 5 steps)
├── src/
│   ├── data/
│   │   ├── cifar10.py              # build_loaders(), UnlabeledWrapper -> (weak, strong, y_gt)
│   │   ├── splits.py               # make_balanced_split() tách rời 250 / 49,750, save_split()
│   │   └── transforms.py           # weak_transform(), strong_transform(), eval_transform()
│   ├── models/
│   │   └── simple_cnn.py           # SimpleCNN, ConvBlock, build_model(cfg)
│   ├── ssl/
│   │   └── fixmatch.py             # generate_pseudo_labels(), fixed_threshold_mask(), compute_fixmatch_loss()
│   ├── training/
│   │   ├── trainer.py              # train_one_run(): vòng lặp huấn luyện, cosine LR, early stopping, CSV, checkpoint
│   │   └── checkpoint.py           # save_checkpoint(), load_checkpoint()
│   ├── metrics/
│   │   ├── classification.py       # accuracy, macro-F1, per-class accuracy, confusion matrix
│   │   └── ssl_metrics.py          # pseudo_label_stats(): precision, coverage, mean confidence
│   └── utils/
│       ├── config.py               # Đọc YAML + override tham số dạng chấm qua CLI
│       └── seed.py                 # set_seed(), resolve_device()
├── scripts/
│   ├── train.py                    # Chạy 1 thực nghiệm đơn lẻ
│   ├── run_experiments.py          # Chạy theo suite: smoke | quick | core | thresholds
│   ├── evaluate.py                 # Đánh giá 1 checkpoint trên tập test CIFAR-10
│   └── make_plots.py               # Vẽ biểu đồ từ thư mục outputs
├── tests/
│   ├── test_simple_cnn.py          # Kiểm tra forward/backward của SimpleCNN
│   ├── test_split.py               # Kiểm tra chia 250 / 49,750 cân bằng, không trùng lặp
│   ├── test_fixmatch_mask.py       # Kiểm tra ngưỡng mask, stop-gradient, masked CE
│   ├── test_losses.py              # Kiểm tra tính hữu hạn của hàm loss
│   └── test_smoke_train.py         # Kiểm tra end-to-end 1 epoch cho Supervised và FixMatch
├── run_full.sh                     # Chạy toàn bộ 15 runs (3 seeds × 5 cấu hình, chạy song song trên GPU)
├── aggregate.py                    # Tổng hợp kết quả best/final/mean±std từ outputs/full_s*
├── make_full_figs.py               # Sinh bộ biểu đồ P1–P7 và CSV tổng hợp
├── fetch/full/                     # Kết quả CSV và biểu đồ đã đóng băng của chiến dịch 3 seeds
└── requirements.txt
```

Mỗi thư mục output của một run gồm:

```text
config.yaml  metadata.json  split.json  metrics.csv  per_class_metrics.csv
checkpoint_last.pt  checkpoint_best.pt  confusion_matrix_last.json  done.json
```

---

## 3. Cài đặt

Yêu cầu Python 3.10+ và PyTorch có hỗ trợ CUDA (khi huấn luyện full 200 epoch):

```bash
pip install -r requirements.txt
```

Các thư viện chính: `torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `tqdm`, `pyyaml`, `pytest`.

CIFAR-10 sẽ tự động tải về `./data` ở lần chạy đầu tiên (hoặc chỉ định thư mục khác bằng `data.root=/path/to/data`).

---

## 4. Hướng dẫn chạy

### Chạy 1 thực nghiệm đơn lẻ

```bash
# 1) Supervised baseline (250 nhãn)
python scripts/train.py --config configs/supervised_cifar10.yaml

# 2) FixMatch với ngưỡng mặc định τ=0.95
python scripts/train.py --config configs/fixmatch_cifar10.yaml

# 3) FixMatch với ngưỡng tuỳ chỉnh và thư mục output riêng
python scripts/train.py --config configs/fixmatch_cifar10.yaml \
  --outdir outputs/fm_t085_s42 fixmatch.threshold=0.85 seed=42

# 4) Chạy tiếp từ checkpoint
python scripts/train.py --config configs/fixmatch_cifar10.yaml \
  --resume outputs/<run>/checkpoint_last.pt
```

### Chạy theo suite và chiến dịch full 3 seeds

```bash
# Smoke test nhanh 1 epoch trên CPU
python scripts/run_experiments.py --suite smoke

# Suite core cho 1 seed: sup_250 + FixMatch τ ∈ {0.95, 0.90, 0.85, 0.80}
python scripts/run_experiments.py --suite core --epochs 200 --seed 42 --outbase outputs/full_s42

# Toàn bộ chiến dịch 3 seeds (42, 123, 2026) chạy song song trên GPU
MAX_PARALLEL=5 bash run_full.sh
```

### Đánh giá, tổng hợp kết quả và vẽ biểu đồ

```bash
# Tổng hợp bảng mean ± std qua 3 seeds
python aggregate.py

# Sinh đầy đủ biểu đồ P1–P7 và CSV kết quả vào report/
python make_full_figs.py

# Đánh giá một checkpoint bất kỳ trên tập test CIFAR-10
python scripts/evaluate.py --checkpoint outputs/<run>/checkpoint_best.pt

# Chạy toàn bộ unit test và smoke test
python -m pytest -q

# Chạy Web Demo tương tác (FastAPI + SPA, chạy mượt trên CPU ở 60fps)
uvicorn web_demo:app --host 0.0.0.0 --port 8501
```

Web demo ([web_demo.py](web_demo.py) + [web/index.html](web/index.html)) gồm 4 màn hình kỹ thuật (hỗ trợ phím tắt `1–4` và `← / →`):
1. **Giải phẫu 1 Step (64 + 448):** đi từng bước qua 1 batch thật gồm `64` ảnh có nhãn + `7 × 64 = 448` ảnh không nhãn (`Dual Augmentation → Weak no_grad → Mask τ trên 448 ảnh → Fused SimpleCNN [512, 3, 32, 32] → Loss chia 448 vs chia k & SGD Cosine`).
2. **Lab Ngưỡng τ (448 ảnh):** histogram phân bố độ tự tin của toàn bộ 448 ảnh kéo mượt 60fps, lọc mẫu sát biên / lọt nhiễu sai / bị loại và bấm soi từng ảnh `Orig / Weak / Strong`.
3. **Tiến trình 200 Epoch & Kết quả:** đồ thị tương tác Test Accuracy, PL Coverage & Precision, Cosine LR & Loss, bảng 3 seeds, chi tiết 10 lớp và ma trận nhầm lẫn tương tác.
4. **Đối chiếu Supervised vs FixMatch:** so sánh khách quan 2 checkpoint trên 2,000 ảnh Test (đủ cả chiều `FixMatch đúng — Supervised sai` và `Supervised đúng — FixMatch sai`) + hỗ trợ tải ảnh ngoài từ máy.

Ý nghĩa bộ biểu đồ trong `fetch/full/figures_full/`:
- **P1 (`P1_test_accuracy_200ep.png`)**: Test accuracy theo epoch của Supervised và các mức ngưỡng FixMatch.
- **P2 (`P2_coverage_200ep.png`)**: Độ phủ nhãn giả (*pseudo-label coverage*) theo epoch.
- **P3 (`P3_precision_200ep.png`)**: Độ chính xác nhãn giả (*pseudo-label precision*) theo epoch.
- **P4 (`P4_accepted_per_class.png`)**: Tỉ lệ chấp nhận nhãn giả theo từng lớp ở epoch cuối ($\tau=0.95$ vs $\tau=0.85$).
- **P6 (`P6_threshold_tradeoff.png`)**: Đường đánh đổi giữa Test Accuracy, PL Precision và PL Coverage khi thay đổi $\tau \in \{0.80, 0.85, 0.90, 0.95\}$.
- **P7 (`P7_confusion_*.png`)**: Ma trận nhầm lẫn (*confusion matrix*) của Supervised, FixMatch $\tau=0.95$ và $\tau=0.85$.

---

## 5. Kết quả thực nghiệm (3 seeds, 200 epoch, `fetch/full/full_results.csv`)

Độ chính xác tốt nhất trên tập test CIFAR-10 (10,000 ảnh):

| Phương pháp | Seed 42 | Seed 123 | Seed 2026 | Mean ± Std | Độ phủ nhãn giả (TB) |
|---|---:|---:|---:|---:|---:|
| **Supervised (`sup_250`)** | 47.83% | 45.15% | 45.01% | **46.00% ± 1.59%** | 0.0% |
| **FixMatch ($\tau = 0.95$)** | 79.39% | 77.11% | 72.55% | **76.35% ± 3.48%** | 78.4% |
| **FixMatch ($\tau = 0.90$)** | **80.20%** | 76.48% | 71.58% | **76.09% ± 4.32%** | 83.6% |
| **FixMatch ($\tau = 0.85$)** | 80.19% | 78.03% | **73.18%** | **77.13% ± 3.59%** | 88.6% |
| **FixMatch ($\tau = 0.80$)** | 79.63% | **81.21%** | 73.00% | **77.95% ± 4.36%** | 91.1% |

**Giải thích các chỉ số nhãn giả (*Pseudo-Label — PL*):**
- **Độ phủ nhãn giả (`PL Coverage`):** tỉ lệ ảnh không nhãn đạt độ tự tin dự đoán $\max(p) \ge \tau$ và được giữ lại để tính loss FixMatch ($\text{Coverage} = \frac{\text{số ảnh không nhãn có } \max(p) \ge \tau}{\text{tổng số ảnh không nhãn}}$). Giá trị `(TB)` là trung bình qua 3 seeds ở epoch cuối. Chỉ số này **không dùng nhãn thật** nên hoàn toàn đo được trong thực tế học bán giám sát.
- **Độ chính xác nhãn giả (`PL Precision`, biểu đồ P3 & P6):** tỉ lệ dự đoán đúng trong nhóm các ảnh không nhãn đã vượt ngưỡng $\tau$ ($\text{Precision} = \frac{\text{số ảnh vượt ngưỡng và đoán đúng}}{\text{số ảnh vượt ngưỡng}}$). Chỉ số này chỉ dùng nhãn ẩn của CIFAR-10 ở bước hậu kiểm để phân tích chất lượng nhãn giả, không tham gia huấn luyện.

**Nhận xét chính:**
- Với cùng kiến trúc **SimpleCNN** và chỉ 250 ảnh có nhãn, **FixMatch** cải thiện độ chính xác trung bình thêm **+30.4% đến +32.0%** so với huấn luyện thuần có giám sát (`46.0% → 76.1%–78.0%`, đỉnh **81.21%**).
- Khi hạ ngưỡng tin cậy $\tau$ từ `0.95` xuống `0.80`, độ phủ nhãn giả tăng rõ rệt (`78.4% → 91.1%`) trong khi độ chính xác nhãn giả giảm nhẹ (`~85.2% → ~81.3%`), mang lại cải thiện ròng về test accuracy trên backbone `SimpleCNN`.

---

## 6. Tài liệu tham khảo

- Sohn et al., *FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence*, NeurIPS 2020.
