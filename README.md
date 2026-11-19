# Đọc chỉ số công tơ cơ từ ảnh suy giảm

Project nhận dạng dãy số từ **ảnh đã crop vùng bánh số**, xử lý ảnh mờ, nhiễu, thiếu sáng, lóa, phối cảnh và JPEG. Pipeline kết hợp super-resolution, OCR nhiều frame và history prior qua learned soft gate.

Tài liệu chi tiết: [cấu trúc và API](docs/0_2026-10-17_PROJECT_STRUCTURE.md) · [dataset](docs/0_2026-10-14_DATASETS_EXTENDED.md) · [mục lục tài liệu](docs/0_2026-10-25_README.md) · [báo cáo và kết quả](reports/2026-10-25_README.md).

## Kết quả chính

Metric chính là **exact match toàn bộ dãy số**.

### Năm frame tốt hơn một frame

Gộp logit OCR của năm frame cải thiện nhất quán trên dữ liệu render, glyph ghép và ảnh thật bị attack.

| Model / dữ liệu | 1 frame | 5 frame |
|---|---:|---:|
| Joint SR–OCR không GAN, glyph ghép | 77,21% | **81,58%** |
| Joint SR–OCR không GAN, render | 75,13% | **80,73%** |
| Bicubic, yamaton L0–L5 phối hợp | 42,01% | **47,57%** |
| Real-ESRGAN pretrained, yamaton L0–L5 phối hợp | 39,76% | **46,88%** |

Trong burst, blur, noise và JPEG thay đổi giữa các frame. Gộp ở mức logit tốt hơn mean/median pixel và chọn riêng frame nét nhất.

### GAN và super-resolution

GAN train trong project không tạo lợi thế ổn định trên render/glyph: Joint không GAN đạt **81,58% / 80,73%**, trong khi Joint có GAN đạt **81,38% / 80,21%** trên glyph/render.

**Real-ESRGAN pretrained hữu ích trên yamaton:** ảnh gốc tăng từ Bicubic **61,46% lên 67,71%**; trung bình tám loại attack L1–L5 tăng từ **48,80% lên 50,60%**. Trên Quanhui, Real-ESRGAN đạt 4,55% ở L0 và 5,80% sau attack; CLAHE đạt 9,09% và 6,02%.

Fine-tune tail Real-ESRGAN bằng 768 dãy tăng yamaton attack từ **50,60% lên 51,88%** với loss L1. Khi ghép learned gate và năm frame, nhánh OCR-guided đạt **52,21%** trên yamaton; pretrained đạt 51,76%. Trên Quanhui, pretrained + gate đạt **16,54%**, cao hơn hai bản fine-tune 11,74% và 12,72%.

### Learned soft gate cho history

Gate CatBoost dùng 89 feature về OCR, độ đồng thuận giữa frame, độ cũ và độ phù hợp của history. Gate sinh trọng số liên tục `g` để trộn image posterior với image + history posterior:

`P_final = (1 - g) P_image + g P_image+history`

| Tập xác nhận | Image-only | Soft rule | Learned soft gate |
|---|---:|---:|---:|
| Test, 8.192 phòng | 83,78% | 84,36% | **84,91%** |
| Stress, 4.096 phòng | 83,11% | 86,47% | **86,62%** |

Trên ảnh thật kết hợp history mô phỏng và năm frame:

| Nhánh ảnh | Image-only | Learned soft gate |
|---|---:|---:|
| Real-ESRGAN, yamaton | 46,88% | **51,69%** |
| Real-ESRGAN, Quanhui | 5,30% | **16,60%** |
| Joint SR–OCR, yamaton | 16,32% | **33,85%** |
| Joint SR–OCR, Quanhui | 4,55% | **11,02%** |

Luôn ép history vào Real-ESRGAN làm yamaton giảm từ 46,88% xuống 39,33%. Learned gate giữ mức sử dụng history theo bằng chứng của ảnh và chuỗi kỳ.

Kết quả đầy đủ: [SR và multi-frame](reports/2026-10-14_RESULTS_SR.md) · [baseline bổ sung](reports/2026-10-15_RESULTS_BASELINES.md) · [xác nhận learned gate](reports/2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md) · [ảnh thật + history](reports/2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.md) · [fine-tune Real-ESRGAN](reports/2026-10-17_REPORT_GUI_THAY_FINETUNE.md) · [residual prior](reports/2026-10-21_RESULTS_RESIDUAL_PRIOR.md).

### Đọc từ ảnh nguyên khung (bổ sung 09/11/2026)

Thêm bước tự động định vị và nắn thẳng dãy bánh số từ ảnh chụp cả mặt công tơ, train **không cần box gán tay**. Pseudo-box được sinh từ nhãn số đọc bằng cách chọn box mà recognizer đọc đúng số đó với xác suất cao nhất. Sau đó train `StripLocalizer` (ResNet-18 + đầu CenterNet) và thích nghi recognizer sang ảnh thật, kèm một vòng self-training.

| Quanhui, ảnh nguyên khung | Exact |
|---|---:|
| Test 487 ảnh: prior box + recognizer glyph/synthetic | 5,3% |
| Test 487 ảnh: định vị cổ điển MSER + recognizer thích nghi | 1,8% |
| **Test 487 ảnh: StripLocalizer + recognizer thích nghi (vòng 2)** | **63,4%** |
| 22 ảnh audit: crop tay, recognizer trước đây | 9,1–13,6% |
| **22 ảnh audit: tự động từ ảnh nguyên khung** | **81,8%** |

Đối chứng **nhận dạng cổ điển** (CLAHE, Otsu, connected components, HOG, k-NN/SVM/template) trên cùng box: tốt nhất 29,8% exact / 75,4% từng chữ số, so với 63,4% / 91,4% của recognizer deep.

Đọc thử một ảnh:

```powershell
.venv/Scripts/python.exe examples/read_full_frame.py "data/raw/quanhui_water/images/00424.jpg" --n-digits 5 --save-vis out.png
```

Chi tiết: [phương pháp](docs/0_2026-11-09_FULL_FRAME_LOCALIZATION.md) · [kết quả (EN)](reports/2026-11-09_RESULTS_LOCALIZATION.md) · chạy lại bằng `scripts/run_localization.ps1 -SecondRound`.

## Pipeline sử dụng

```text
crop dãy số
    → resize/pad về LR 24×96
    → SR ×2
    → OCR từng bánh số trên 5 frame
    → gộp logit + calibration
    → image posterior
    → learned soft gate + history prior
    → reading / confidence / review_or_recapture
```

Các method import được gồm `bicubic`, `clahe`, `unsharp`, `sr_nongan`, `sr_gan`, `joint_nongan`, `joint_gan`, `realesrgan`, `finetuned_pixel`, `finetuned_ocr` và `ours`.

```python
from meterread.methods import create_method
from meterread.history.sim import ObservedHistory

reader = create_method("ours", device="auto")
result = reader.predict(
    ["crop_0.png", "crop_1.png", "crop_2.png", "crop_3.png", "crop_4.png"],
    n_digits=5,
    history=ObservedHistory([1200, 1260, 1315, 1372]),
)
print(result.to_dict())
```

## Cài đặt

Môi trường đã chạy: Windows, Python 3.11, PyTorch 2.5.1 CUDA 11.8 và GPU 6 GB.

```powershell
# Cài uv trước: https://docs.astral.sh/uv/getting-started/installation/
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

# Dependency cho CatBoost và xuất Word/PDF
uv pip install --python .venv/Scripts/python.exe -e ".[gate-search,reports]"

# Kiểm tra môi trường
.venv/Scripts/python.exe -m pytest -q
```

## Chạy smoke test trước

Lệnh này train cấu hình nhỏ, đánh giá synthetic và tạo kết quả trong `runs/smoke/`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Profile smoke
```

Thêm OCR ngoài và ảnh thật:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Profile smoke -WithEasyOCR -WithRealData
```

## Reproduce toàn bộ kết quả

Các bước dưới đây chạy theo thứ tự từ dữ liệu đến báo cáo.

### 1. Tải và chuẩn bị dataset

```powershell
# 22 crop Quanhui và dữ liệu real-water
.venv/Scripts/python.exe -m meterread.preparation.download_datasets
.venv/Scripts/python.exe -m meterread.preparation.prepare_real

# dbortnik glyph, 96 ảnh yamaton và các manifest mở rộng
.venv/Scripts/python.exe -m meterread.preparation.download_extra_datasets
.venv/Scripts/python.exe -m meterread.preparation.prepare_extra

# Checkpoint RealESRGAN_x2plus
.venv/Scripts/python.exe -m meterread.preparation.download_realesrgan
```

Dữ liệu sau xử lý nằm trong `data/processed/`. Nguồn, split và số lượng mẫu được mô tả tại [DATASETS_EXTENDED](docs/0_2026-10-14_DATASETS_EXTENDED.md).

### 2. Train và đánh giá pipeline cơ bản

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Profile pilot -WithEasyOCR -WithRealData
```

Pipeline pilot train recognizer, restorer không GAN, restorer GAN; sau đó đánh giá L0–L5 và ghi checkpoint, dự đoán, calibration và metric vào `runs/pilot/`.

### 3. Train OCR/SR mở rộng và multi-frame

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_sr_experiments.ps1
```

Script chạy OCR trên render + glyph, ba cấu hình SR, đánh giá một/năm frame và Real-ESRGAN pretrained. Khi đã có `runs/extended_recognizer_v2/recognizer.pt`, dùng:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_sr_experiments.ps1 -ReuseOCR
```

### 4. Tạo camera attack và đánh giá ảnh thật

Attack gồm perspective, glare, dirt, defocus, motion blur, low-light và mô phỏng camera/JPEG. `L0` là ảnh gốc; `L1–L5` tăng dần cường độ.

```powershell
# Chạy nhanh một ảnh
.venv/Scripts/python.exe -m meterread.evaluation.real_attacks --limit 1 --data data/processed/real_attacks_smoke --output runs/real_attacks_smoke

# Chạy đủ 96 yamaton + 22 Quanhui
.venv/Scripts/python.exe -m meterread.evaluation.real_attacks
.venv/Scripts/python.exe -m meterread.reporting.report_real_attacks
```

Ảnh attack, LR và manifest nằm trong `data/processed/real_attacks/`; kết quả nằm trong `runs/real_attacks/`. Chi tiết: [REAL_ATTACKS](docs/0_2026-10-17_REAL_ATTACKS.md).

### 5. Chạy các baseline ảnh và history

```powershell
.venv/Scripts/python.exe -m meterread.evaluation.baselines
.venv/Scripts/python.exe -m meterread.evaluation.sr_history
.venv/Scripts/python.exe -m meterread.reporting.report_additional_baselines
```

Nhóm này so sánh CLAHE, unsharp, chọn frame, mean/median pixel, vote, gộp probability/logit, confidence weighting, ensemble và guarded history prior.

### 6. Train learned soft gate

Chạy vòng phát triển V2:

```powershell
.venv/Scripts/python.exe -m meterread.datasets.history --split validation --count 2048
.venv/Scripts/python.exe -m meterread.training.history_gate_v2
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --freeze-plan
.venv/Scripts/python.exe -m meterread.datasets.history --split test --count 4096
.venv/Scripts/python.exe -m meterread.datasets.history --split unseen --count 2048
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --split test
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --split unseen
.venv/Scripts/python.exe -m meterread.reporting.report_history_gate_v2
```

Chạy bộ xác nhận cuối:

```powershell
.venv/Scripts/python.exe -m meterread.analysis.freeze_gate_confirmation
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --run runs/history_gate_confirmed --freeze-plan --primary-only
.venv/Scripts/python.exe -m meterread.datasets.history --split test --count 8192 --seed-version 2026101603 --output runs/history_gate_confirmed/data
.venv/Scripts/python.exe -m meterread.datasets.history --split unseen --count 4096 --seed-version 2026101603 --output runs/history_gate_confirmed/data
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --run runs/history_gate_confirmed --split test
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --run runs/history_gate_confirmed --split unseen
.venv/Scripts/python.exe -m meterread.reporting.report_history_gate_v2 --run runs/history_gate_confirmed --output reports/2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md
```

### 7. Ghép history với ảnh thật đã attack

```powershell
# Smoke
.venv/Scripts/python.exe -m meterread.evaluation.real_history --limit 1 --output runs/real_history_smoke

# Full
.venv/Scripts/python.exe -m meterread.evaluation.real_history
.venv/Scripts/python.exe -m meterread.reporting.report_real_history
```

Lượt full ghép 2.832 history với 118 ảnh thật qua L0–L5, hai nhánh ảnh, một/năm frame và năm policy history. Chi tiết: [REAL_HISTORY](docs/0_2026-10-17_REAL_HISTORY.md).

### 8. Fine-tune Real-ESRGAN

```powershell
# Smoke
.venv/Scripts/python.exe -m meterread.training.realesrgan --config configs/realesrgan_finetune_smoke.json --output runs/realesrgan_finetune_smoke
.venv/Scripts/python.exe -m meterread.evaluation.finetuned_sr --run runs/realesrgan_finetune_smoke --limit 1 --output runs/realesrgan_finetune_smoke/evaluation_v2

# Full
.venv/Scripts/python.exe -m meterread.training.realesrgan
.venv/Scripts/python.exe -m meterread.evaluation.finetuned_sr
.venv/Scripts/python.exe -m meterread.evaluation.finetuned_history
.venv/Scripts/python.exe -m meterread.reporting.report_realesrgan_finetune
```

Chi tiết cấu hình và checkpoint: [REALESRGAN_FINETUNE](docs/1_2026-10-17_REALESRGAN_FINETUNE.md).

### 9. Ablation local gate và residual prior

```powershell
# Gate theo từng bánh số
.venv/Scripts/python.exe -m meterread.training.local_gate --output runs/local_history_gate_pilot --train-rooms 1024 --val-rooms 256 --test-rooms 512 --stress-rooms 256 --epochs 40

# Neural residual prior
.venv/Scripts/python.exe -m meterread.training.residual_prior --output runs/residual_prior_v1 --epochs 35
.venv/Scripts/python.exe -m meterread.evaluation.residual_prior --run runs/residual_prior_v1
.venv/Scripts/python.exe -m meterread.evaluation.residual_prior_real --run runs/residual_prior_v1
.venv/Scripts/python.exe -m meterread.analysis.verify_residual_prior --run runs/residual_prior_v1
.venv/Scripts/python.exe -m meterread.reporting.residual_prior_report --run runs/residual_prior_v1
```

### 10. Xuất báo cáo Word và PDF

```powershell
.venv/Scripts/python.exe -m meterread.reporting.build_report_layouts
.venv/Scripts/python.exe -m meterread.reporting.export_teacher_report --source reports/2026-10-18_REPORT_GUI_THAY_V2.md --output reports/2026-10-18_REPORT_GUI_THAY_V2_DOI_CHIEU_HISTORY.docx --pdf
```

Báo cáo chính: [PDF](reports/2026-10-18_REPORT_GUI_THAY_V2_DOI_CHIEU_HISTORY.pdf) · [Word](reports/2026-10-18_REPORT_GUI_THAY_V2_DOI_CHIEU_HISTORY.docx) · [Markdown](reports/2026-10-18_REPORT_GUI_THAY_V2.md).

## Cấu trúc output

| Đường dẫn | Nội dung |
|---|---|
| `data/raw/` | Dữ liệu tải về |
| `data/processed/` | Manifest, crop, attack và LR input |
| `runs/` | Checkpoint, prediction, metric, calibration và log |
| `artifacts/report/` | Hình, chart, gallery và file kiểm chứng |
| `reports/` | Markdown, Word, PDF và draw.io |
| `docs/` | Tài liệu kỹ thuật và quy trình chi tiết |
