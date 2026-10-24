# Cấu trúc và API

Code chính nằm trong `src/meterread/`. Chỉnh sửa, import và chạy trực tiếp từ các package bên dưới.

| Thư mục | Trách nhiệm |
|---|---|
| `datasets/` | Synthetic meter, SR/glyph mixture, ảnh thật, track nhiều frame, task adaptation, manifest và dataloader |
| `preprocessing/` | Resize/pad theo số bánh số, chuyển tensor, CLAHE/unsharp, căn chỉnh geometry |
| `degrade/` | Attack và thứ tự phép biến đổi L0–L5 |
| `synth/` | Render bánh số và glyph strip |
| `models/` | OCR, restorer, SR, Real-ESRGAN, adaptation head, neural gate |
| `history/` | Mô phỏng history, prior, evidence, gate features, kiểm tra ledger, abstention |
| `methods/` | Pipeline inference và registry: ảnh → SR/OCR → fusion → reading/status |
| `training/` | Train OCR/SR/GAN/EMA và learned gate; fine-tune Real-ESRGAN |
| `evaluation/` | Benchmark, ảnh thật, history và ablation |
| `preparation/` | Download, audit và chuẩn bị dataset |
| `analysis/` | Freeze confirmation và phân tích abstention |
| `reporting/` | Tạo bảng, hình, draw.io, Word/PDF |

`configs/` chứa cấu hình; `examples/` là ví dụ Python; `tests/` kiểm tra component. `data/raw/`, `data/processed/`, checkpoint và `runs/` nằm ngoài Git. Báo cáo đã xuất giữ nguyên đường dẫn hiện tại để các liên kết và file đang mở tiếp tục dùng được.

## Import method và chạy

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

Đầu vào là ảnh **đã crop dải số**, dạng đường dẫn hoặc NumPy RGB `uint8`. `n_digits` là số bánh cần đọc, không cần nhãn đúng. Ảnh 5 số được pad phần hình học vào 6 slot. Với frame đã chuẩn bị/pad đúng 24×96, truyền `aligned=True` để tránh pad lần nữa. Đọc ảnh raw toàn công tơ cần bước tìm/crop vùng số trước.

`ours` = joint SR–OCR + learned soft gate đã freeze + bỏ history khi effective weight < 0,01. Confidence < 0,95 trả `review_or_recapture`. Đặt `rejection_threshold=None` để lấy soft fusion nguyên bản. Không có history thì quay về image-only. Nhãn 0 đầu được giữ trong chuỗi `prediction`.

Các method: `bicubic`, `clahe`, `unsharp`, `sr_nongan`, `sr_gan`, `joint_nongan`, `joint_gan`, `realesrgan`, `finetuned_pixel`, `finetuned_ocr`, `ours`. Method ảnh mặc định dùng `image_only`; ví dụ `create_method("realesrgan", policy="learned_soft")` để ghép history. `HistoryFusion` cũng nhận trực tiếp xác suất từng bánh số để chạy riêng phần history. `MeterReader` nhận model OCR/SR do người gọi tự khởi tạo.

Factory chỉ nạp nhánh được chọn. Dùng checkpoint/calibration đang có trong `runs/`; `ours` kiểm tra hash SR/OCR và gate trước khi chạy. `reader.audit` ghi hash và việc khớp checkpoint của gate. Chuyển gate sang nhánh ảnh khác dùng calibration của nhánh ảnh đó. Calibration mặc định hỗ trợ 1 hoặc 5 frame; số frame khác cần truyền `temperature` riêng. Confidence là score của các thí nghiệm đã có.

## Dataloader

Head history mới: `meterread.history.residual_prior.ResidualPriorFusion` nhận xác suất OCR, history và frame LR. Mạng tách wheel encoder, history GRU, cross attention, budget head và candidate residual head. Import/chạy từ ảnh bằng [examples/read_meter_residual.py](../examples/read_meter_residual.py); kiến trúc, temperature và protocol ở [0_2026-10-21_RESIDUAL_PRIOR.md](0_2026-10-21_RESIDUAL_PRIOR.md). Cache/dataloader dùng `LocalGateDataset`; `compact_record` tạo token và ứng viên từ bằng chứng quan sát được.

```python
from meterread.datasets import make_dataloaders

loaders = make_dataloaders("configs/refactor_smoke.json", task="sr")
loaders.set_epoch(1)
batch = next(iter(loaders.train))
# batch["lr"]: B,C,h,w; batch["hr"]: B,C,H,W; batch["digits"]: B,6

tracks = make_dataloaders("configs/refactor_smoke.json", tracks=True)
batch = next(iter(tracks.test))
# frames: B,F,C,h,w; frame_mask: B,F; digits/label_mask: B,6
```

`task="synthetic"` dùng cấu hình pilot. Loader train shuffle theo seed; val/test giữ thứ tự. Các trainer dùng chung `make_dataloader`. Mặc định `num_workers=0` phù hợp Windows và bộ nhớ máy hiện tại. Worker bổ sung dùng seed riêng và được tạo lại mỗi vòng để nhận thay đổi `dataset.epoch`; không bật `persistent_workers`.

Ảnh thật, không tạo thêm frame:

```python
from meterread.datasets import MeterCropDataset, make_dataloader, collate_tracks

dataset = MeterCropDataset("manifest.jsonl", root_dir=".")
loader = make_dataloader(dataset, batch_size=4, collate_fn=collate_tracks)
for batch in loader:
    readings = reader.predict_batch(batch)  # optional: histories=[...]
```

Manifest CSV/JSON/JSONL cần `image` và một trong `label/text/truth` là chuỗi 5/6 chữ số. Track dùng `lr_frames` (danh sách đường dẫn); `crop_box` tùy chọn là `[x0,y0,x1,y1]`. Đường dẫn ảnh tìm từ `root_dir`, rồi từ thư mục manifest. CSV giữ nhãn dưới dạng chuỗi; với JSON phải ghi `"00123"`, không ghi số nguyên. Với manifest attack đã pad, đặt `aligned=True`. Metadata nguồn được giữ nguyên; một ảnh đơn vẫn chỉ có một frame. Batch pad nhãn bằng `-100`, trả `label_mask` và `frame_mask` để bỏ phần đệm. Train/val/test kiểm tra trùng `group_id`/`source_id`.

## Train, evaluate và CLI

```python
from meterread.workflows import train, run_workflow

train("configs/refactor_smoke.json", "runs/my_smoke", task="sr", device="auto")
run_workflow("evaluate-sr", [
    "--config", "configs/refactor_smoke.json", "--run", "runs/my_smoke",
    "--cases", "2", "--calibration-cases", "2", "--levels", "0,3",
])
```

```powershell
.venv/Scripts/python.exe examples/dataloaders.py
.venv/Scripts/python.exe examples/train_small.py --output runs/my_smoke
.venv/Scripts/python.exe -m meterread workflows
.venv/Scripts/python.exe -m meterread train-sr --config configs/sr_smoke.json --output runs/new_sr
.venv/Scripts/python.exe -m meterread predict --method ours --frames crop.png --n-digits 5 --history history.json
.venv/Scripts/python.exe -m pytest -q
```

Dùng `python -m meterread.training.super_resolution`, `python -m meterread.evaluation.super_resolution` hoặc CLI thống nhất ở trên. Tài liệu, test và pipeline PowerShell gọi package chính. Cài editable bằng `pip install -e . --no-deps` trong môi trường đã có dependency để thêm lệnh `meterread`. Khi cài package sang máy khác, đặt `METERREAD_ROOT` trỏ tới thư mục cấu hình/dữ liệu/checkpoint.

Smoke dùng 8 train / 4 val / 4 test, train OCR từ đầu, chạy warm-up → nonGAN → GAN với joint OCR/EMA. Đây là kiểm tra chạy xuyên pipeline; kết quả nghiên cứu và báo cáo trước đó giữ nguyên.

## Kết quả kiểm tra refactor

- 88 test pass, gồm seed/shuffle, chống trùng capture group, mask nhãn/frame, worker Windows và API inference.
- Smoke train/eval hoàn tất trên CUDA; peak VRAM allocated 60,86 MB. Output: `runs/refactor_smoke/`.
- API mới khớp 80 dự đoán ảnh và 32 dự đoán learned-history đã lưu trên Yamaton/Quanhui, L0/L3, 1/5 frame. Giá trị gate khớp hoàn toàn. Sai khác confidence ảnh lớn nhất 0,000665 giữa các batch CUDA.
- Chi tiết: [verification JSON](../artifacts/component_refactor_verification.json). Chạy lại: `python -m meterread.analysis.verify_components --device cuda` (cần dữ liệu/checkpoint cục bộ).
