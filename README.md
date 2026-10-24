# Đọc công tơ cơ từ ảnh suy giảm

Mục lục: [tài liệu kỹ thuật](docs/0_2026-10-25_README.md) · [báo cáo và kết quả](reports/2026-10-25_README.md).

API import, dataloader, các component và train/eval: **[Cấu trúc và cách chạy](docs/0_2026-10-17_PROJECT_STRUCTURE.md)**. Ví dụ Python: [đọc ảnh](examples/read_meter.py), [dataloader](examples/dataloaders.py), [train nhỏ](examples/train_small.py).

**Báo cáo gửi thầy V2 — đối chiếu history:** [PDF](reports/2026-10-18_REPORT_GUI_THAY_V2_DOI_CHIEU_HISTORY.pdf), [Word](reports/2026-10-18_REPORT_GUI_THAY_V2_DOI_CHIEU_HISTORY.docx), [nội dung](reports/2026-10-18_REPORT_GUI_THAY_V2.md). Bố cục: tổng quan → dữ liệu ảnh → attack → dữ liệu history → phương pháp và baseline → thực nghiệm → thảo luận. Mục 6.2–6.3 dùng chung mã mẫu, nhãn và baseline ảnh/history trước fusion. Sơ đồ chỉnh sửa bằng draw.io: [reports/2026-10-17_PIPELINE_CONGTODIEN.drawio](reports/2026-10-17_PIPELINE_CONGTODIEN.drawio). Hình dataset/attack và seed lưu ở `artifacts/report/`.

Ảnh minh họa V2 được căn bằng bảng Word, từng ảnh/nhãn chỉnh riêng. Tạo lại ảnh rời và layout bằng `.venv/Scripts/python.exe -m meterread.reporting.build_report_layouts`, rồi xuất bằng `.venv/Scripts/python.exe -m meterread.reporting.export_teacher_report --source reports/2026-10-18_REPORT_GUI_THAY_V2.md --output reports/2026-10-18_REPORT_GUI_THAY_V2_DOI_CHIEU_HISTORY.docx --pdf`. Đối chiếu baseline theo mã mẫu bằng `.venv/Scripts/python.exe -m meterread.reporting.matched_history`; số đúng, mẫu số và coverage lưu tại [matched_history_results.json](artifacts/report/matched_history_results.json).

Cơ sở phần attack: [ánh xạ related work với code](docs/1_2026-10-18_ATTACK_RELATED_WORK.md), [BibTeX](docs/1_2026-10-18_references.bib). Hướng nghiên cứu tiếp theo và pilot: [1_2026-10-18_NEXT_EXPERIMENTS.md](docs/1_2026-10-18_NEXT_EXPERIMENTS.md).

Gate theo từng bánh số: [phương pháp, dataloader và API](docs/0_2026-10-18_LOCAL_HISTORY_GATE.md), [kết quả pilot cùng mẫu](reports/2026-10-18_RESULTS_LOCAL_HISTORY_GATE.md). Chạy bằng `.venv/Scripts/python.exe -m meterread.training.local_gate`; SR/OCR giữ nguyên, head dùng đặc trưng LR và history đối chứng.

So sánh prior và kiến trúc neural nhiều nhánh, 21/10: **[kết quả 20 phương pháp/cấu hình](reports/2026-10-21_RESULTS_RESIDUAL_PRIOR.md)**, [PDF](reports/2026-10-21_REPORT_RESIDUAL_PRIOR.pdf), [Word](reports/2026-10-21_REPORT_RESIDUAL_PRIOR.docx), [kiến trúc/API](docs/0_2026-10-21_RESIDUAL_PRIOR.md), [draw.io](reports/2026-10-21_PIPELINE_RESIDUAL_PRIOR.drawio). Test chính 12.192 cặp, stress 6.048 cặp sau khi loại phòng đã chạy smoke; kiểm tra Quanhui 3.168 cặp mỗi nhánh Joint/Real-ESRGAN. Ví dụ chạy từ ảnh: [read_meter_residual.py](examples/read_meter_residual.py).

History không khớp ảnh / abstention: **[định nghĩa và cách chấm](docs/1_2026-10-17_HISTORY_ABSTENTION.md)**, [kết quả](runs/history_abstention/RESULTS.md). Tách bỏ history (trọng số thực tế < 1%) khỏi yêu cầu kiểm tra/chụp lại (confidence < 95%); báo tỷ lệ bỏ history lỗi/sạch, AUROC, lỗi sửa ảnh đúng thành sai và coverage.

Ablation Quanhui: **[quy trình](docs/1_2026-10-17_QUANHUI_ALIGNMENT.md)** và [kết quả](runs/quanhui_alignment/RESULTS.md). Giữ nguyên 22 ảnh và model, so 6 cách crop/geometry/màu/chia slot trên cùng L0–L5, tổng 9.504 dự đoán. Geometry đánh dấu thủ công và khóa trước inference; không báo như detector tự động.

Fine-tune Real-ESRGAN: **[quy trình và lệnh chạy](docs/1_2026-10-17_REALESRGAN_FINETUNE.md)** — 768 mẫu train, giữ backbone/OCR cố định, học 112.515 tham số tail; ablation L1 và L1 + OCR/KL/anchor. Test lại đủ 4.838 case thật và giữ nguyên 2.832 history để so cả pipeline. Kết quả: [runs/realesrgan_finetune/RESULTS.md](runs/realesrgan_finetune/RESULTS.md).

History trên ảnh thật: **[quy trình](docs/0_2026-10-17_REAL_HISTORY.md)** — ghép 2.832 history mô phỏng với 96 yamaton và 22 Quanhui, chấm đầy đủ 5/6 số qua L0–L5. So sánh image-only, always-history, hai rule cũ và learned soft gate trên Joint SR–OCR/Real-ESRGAN, 1/5 frame. Kết quả: `runs/real_history/summary.csv` và `RESULTS.md`.

Prototype nghiên cứu theo `reports/2026-10-13_Doc_cong_to_y_tuong_nghien_cuu.docx`: ảnh dải số → recognizer hoặc restorer → phân phối từng bánh số → prior lịch sử → Accept / Estimate / Recapture.

Đã chạy pilot và thí nghiệm mở rộng trên GPU của máy này. **Kết quả mới: [SR mở rộng](reports/2026-10-14_RESULTS_SR.md)** — thêm hai nguồn dữ liệu, SR ×2, Real-ESRGAN pretrained, hai training seed và SR–OCR/EMA. [Kết quả pilot đầu](reports/2026-10-14_RESULTS.md) giữ kết quả restoration/lịch sử; checkpoint pilot ở `runs/pilot/`.

Lượt bổ sung: **[reports/2026-10-15_RESULTS_BASELINES.md](reports/2026-10-15_RESULTS_BASELINES.md)** — CLAHE/unsharp, chọn và gộp frame, ensemble/routing chọn bằng validation, cùng SR + history trên seed mô phỏng mới. Báo cáo tổng hợp: [reports/2026-10-14_FULL_RESULTS.md](reports/2026-10-14_FULL_RESULTS.md).

Learned gate và soft gate: **[reports/2026-10-15_RESULTS_LEARNED_GATE.md](reports/2026-10-15_RESULTS_LEARNED_GATE.md)**. Bộ mô phỏng có 8.192 hồ sơ phòng độc lập, gồm history sạch/lỗi/không liên quan/quá cũ và bốn loại thay đổi dành riêng cho OOD test. Gate học bằng reading NLL, dùng feature quan sát được; không nhận nhãn scenario. SR/OCR được giữ cố định. Dữ liệu JSONL, CSV từng kỳ và bằng chứng OCR nằm trong `runs/learned_history_gate/data/`.

Lượt tối ưu mới: **[reports/2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md](reports/2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md)** và [kết quả vòng tìm model V2](reports/2026-10-15_RESULTS_LEARNED_GATE_V2.md). Candidate-aware learned gate dùng 89 feature về OCR/history và hai số đọc cạnh tranh. Train có 25.553 history variants từ 7.168 phòng development; test/OOD cũ được chuyển sang development, còn đánh giá mới dùng phòng và seed mới. Model, rule và cỡ mẫu được khóa trước đợt xác nhận độc lập.

Các mô hình boosted dùng dependency tùy chọn:

```powershell
uv pip install --python .venv/Scripts/python.exe -e ".[gate-search]"
$gateConfirmedDemo = "runs/history_gate_confirmed/data/examples/test_000000"
.venv/Scripts/python.exe -m meterread.inference.history_gate_v2 --run runs/history_gate_confirmed --frames "$gateConfirmedDemo/frame_0.png" "$gateConfirmedDemo/frame_1.png" "$gateConfirmedDemo/frame_2.png" "$gateConfirmedDemo/frame_3.png" "$gateConfirmedDemo/frame_4.png" --history "$gateConfirmedDemo/history.json" --output runs/history_gate_confirmed/demo_prediction.json
```

Xem báo cáo V2 để chạy các stage sinh validation → train/search → freeze → sinh test → evaluate. Các stage có bảo vệ chống ghi đè kết quả đã hoàn tất; dùng thư mục output/run mới cho một thí nghiệm mới.

```powershell
.venv/Scripts/python.exe -m meterread.training.history_gate
.venv/Scripts/python.exe -m meterread.reporting.report_history_gate
```

Thử nhỏ: thêm `--train-records 48 --validation-records 48 --test-records 48 --ood-records 24 --output runs/learned_history_gate_smoke`. Dùng `--reuse-data` để train lại gate trên cache đã kiểm tra hash, không chạy SR/OCR lần nữa.

Đọc demo bằng learned gate đã chọn trên validation (năm ảnh crop, chấm năm bánh số nguyên):

```powershell
$gateDemo = "runs/learned_history_gate/data/examples/test_000000"
.venv/Scripts/python.exe -m meterread.inference.history_gate --frames "$gateDemo/frame_0.png" "$gateDemo/frame_1.png" "$gateDemo/frame_2.png" "$gateDemo/frame_3.png" "$gateDemo/frame_4.png" --history "$gateDemo/history.json" --output runs/learned_history_gate/demo_prediction.json
```

Không truyền `--history` thì quay về image-only. CLI kiểm tra gate dùng đúng checkpoint SR/OCR. Confidence và ngưỡng 0,95 hiện chỉ phục vụ nghiên cứu mô phỏng; chưa hiệu chỉnh trên sổ ghi số thật.

```powershell
.venv/Scripts/python.exe -m meterread.evaluation.baselines
.venv/Scripts/python.exe -m meterread.evaluation.sr_history
.venv/Scripts/python.exe -m meterread.reporting.report_additional_baselines
```

Các lệnh bổ sung dùng checkpoint đã train và chạy tuần tự. Để thử nhỏ trước, thêm `--cases 4 --calibration-cases 4 --output runs/additional_baselines_smoke` cho lệnh đầu; thêm `--validation-rooms 2 --test-rooms 2 --output runs/sr_history_smoke` cho lệnh thứ hai.

## Thí nghiệm mở rộng theo pipeline biển số

Nguồn phương pháp: [ICPR 2026 LRLPR](https://icpr26lrlpr.github.io/) và [ghi chú pipeline](docs/1_2026-10-14_LICENSE_PLATE_PIPELINES.md). Đây là bản nhỏ áp dụng ý tưởng SR/OCR/multi-frame trên bánh số; chưa tải hoặc train với dataset biển số cần xin quyền.

- OCR: 4.096 strip render + 4.096 strip ghép glyph thật, 8 epoch.
- SR: LR 24×96 → HR 48×192; 4 epoch warm-up, mỗi nhánh 4 epoch, cùng trọng số đầu.
- Hai lượt frozen OCR có seed 137/237 và cùng `data_seed=137`; một lượt joint SR–OCR + EMA.
- Tập ngoài nguồn: 96 counter yamaton và 22 crop Quanhui cũ. Ảnh thật được resize xuống LR có kiểm soát; không coi là bộ LR/HR chụp thật.
- Baseline pretrained `RealESRGAN_x2plus` chính thức; license/provenance và script tải riêng đã giữ lại.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_sr_experiments.ps1
```

Lệnh chạy download → prepare → test → OCR → ba lượt SR/evaluate → report, tuần tự để tránh tranh RAM. Dùng `-ReuseOCR` khi đã có checkpoint `runs/extended_recognizer_v2/recognizer.pt` với đúng manifest.

Xem [docs/0_2026-10-14_DATASETS_EXTENDED.md](docs/0_2026-10-14_DATASETS_EXTENDED.md) để biết nguồn, vùng đệm thời gian, hash và giới hạn. Các artifact mới nằm trong `runs/sr_mixed/`, `runs/sr_mixed_seed237/`, `runs/sr_joint_mixed/`.

## Cài đặt trên máy hiện tại

Windows, Python 3.11, RTX 3060 Laptop 6 GB, driver 527.99. Bản PyTorch CUDA 11.8 đã chạy được trên GPU này.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
.venv/Scripts/python.exe -m pytest -q
```

Không cần cập nhật driver để chạy cấu hình này. `requirements-lock.txt` ghi lại các phiên bản trong môi trường đã kiểm tra; script setup cài CUDA wheel trước khi cài package dự án.

## Chạy thử nhỏ trước

Một lệnh chạy kiểm tra, train và đánh giá tuần tự:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Profile smoke -WithEasyOCR -WithRealData
```

Hoặc chạy từng bước:

```powershell
.venv/Scripts/python.exe -m meterread.training.pilot --config configs/smoke.json --output runs/smoke
.venv/Scripts/python.exe -m meterread.evaluation.pilot --config configs/smoke.json --run runs/smoke --cases 4 --calibration-cases 8 --k 4 --easyocr
```

Smoke chỉ có 64 ảnh train và một epoch để kiểm tra tất cả nhánh code. Dùng pilot để có mô hình học được:

```powershell
.venv/Scripts/python.exe -m meterread.training.pilot --config configs/pilot.json --output runs/pilot
.venv/Scripts/python.exe -m meterread.evaluation.pilot --config configs/pilot.json --run runs/pilot --cases 32 --calibration-cases 32 --levels 0,1,2,3,4,5 --k 8 --easyocr
```

Pilot: 2.048 ảnh train, 256 validation, ảnh 48×192, batch 24, recognizer 16 epoch, mỗi restorer 6 epoch. Train/validation dùng seed và mẫu khác nhau; calibration và đánh giá dùng các seed riêng. Chạy các lệnh Torch lần lượt trên máy này vì RAM/pagefile có thể thiếu khi mở nhiều tiến trình Torch cùng lúc.

Kết quả nằm trong `runs/pilot/`: checkpoint `recognizer.pt`, `restorer_nongan.pt`, `restorer_gan.pt`, cấu hình thực chạy và `training.jsonl`. Thư mục `evaluation/` chứa từng dự đoán CSV, tổng hợp JSON, nhiệt độ calibration và ảnh so sánh.

## Đọc một ảnh crop

```powershell
.venv/Scripts/python.exe -m meterread.inference.pilot crop.png --run runs/pilot --config configs/pilot.json --method B5 --k 8 --output prediction.json
```

Demo có ảnh và lịch sử giả lập, nhãn thật lưu riêng để đối chiếu:

```powershell
.venv/Scripts/python.exe -m meterread.inference.make_demo
.venv/Scripts/python.exe -m meterread.inference.pilot runs/pilot/demo/frame_0.png --run runs/pilot --config configs/pilot.json --method B5 --k 8 --history runs/pilot/demo/history.json --output runs/pilot/demo/prediction.json
```

Đầu vào của model là **vùng dãy bánh số đã crop/căn thẳng**, mặc định 5 bánh phần nguyên và 1 bánh phần thập phân. Không đưa cả ảnh công tơ vào recognizer. Lịch sử là nguồn bằng chứng riêng, không đưa vào generator.

## Các phương pháp

| ID | Cài đặt |
|---|---|
| B0 | EasyOCR thật trên toàn crop, tùy chọn `--easyocr`; chuỗi sai độ dài tính là đọc thất bại |
| B1 | CNN + BiLSTM nhận diện crop trực tiếp |
| B2 | Wiener và Richardson–Lucy với PSF cố định, sau đó B1 |
| B3 | U-Net residual không adversarial, L1 + OCR + feature loss |
| B4 | Conditional GAN, một mẫu latent bằng 0 |
| B5 | Ảnh gốc + K mẫu GAN, gộp xác suất và temperature calibration trên validation |
| B6 | B5 + cửa sổ lịch sử đơn điệu, prior đều |
| Ours | B5 + prior tiêu thụ + quyết định theo rủi ro |

Đánh giá phần nguyên: exact match, digit accuracy, MAE, ECE, AURC, latency trên máy này, lỗi tự lưu và tỉ lệ đổi đúng thành sai. Phục hồi sinh ảnh không đồng nghĩa phục hồi đúng chữ số. Posterior/rủi ro là chính xác theo mô hình xác suất đang giả định, chưa phải bảo đảm sai số thực địa.

## Dataset và phạm vi

Đánh giá attack mới trên **96 yamaton + 22 Quanhui**: xem [quy trình và lệnh chạy](docs/0_2026-10-17_REAL_ATTACKS.md). Tập test có **4.838 trường hợp**, gồm L0 gốc, 7 phép riêng và tổ hợp L1–L5; so sánh 8 baseline trên cùng ảnh. Báo cáo kèm hình: [reports/2026-10-17_REPORT_GUI_THAY_ATTACK_ANH_THAT.pdf](reports/2026-10-17_REPORT_GUI_THAY_ATTACK_ANH_THAT.pdf).

Xem [docs/0_2026-10-13_DATASETS.md](docs/0_2026-10-13_DATASETS.md) để biết nguồn, quyền sử dụng, cách tải và kiểm tra 22 crop đồng hồ nước thật. Bộ `goodcoffee/Meter_Reading` có sẵn là đồng hồ **kim** tổng hợp, không được tính là dữ liệu OCR công tơ cơ.

```powershell
.venv/Scripts/python.exe -m meterread.preparation.download_datasets
.venv/Scripts/python.exe -m meterread.preparation.prepare_real
.venv/Scripts/python.exe -m meterread.evaluation.pilot --config configs/pilot.json --run runs/pilot --output runs/pilot/real_evaluation --manifest data/processed/real_water/manifest.csv --k 8 --easyocr
.venv/Scripts/python.exe -m meterread.reporting.report_results --run runs/pilot --output reports/2026-10-14_RESULTS.md
```

Chạy synthetic evaluation trước để có calibration. Khi test ảnh nước, model 6 slot nhận 5 bánh số thật ở 5 slot đầu và một slot nền trống ở cuối; chỉ chấm 5 slot thật. Không dùng prior điện hay báo MAE kWh cho đồng hồ nước.

Đây là pipeline crop phục vụ pilot. Các phần của đề cương cần dữ liệu/đánh giá bổ sung: detector trên ảnh toàn công tơ, prior học từ sổ điện nước thật, field test Rạch Giá/Copel, so sánh người đọc và latency trên điện thoại. Tham số tiêu thụ hiện tại được đặt thủ công; ảnh thật đồng hồ nước chỉ kiểm tra chuyển miền, không đại diện cho công tơ điện ở nhà trọ.

Email xin dataset được lưu trong `mail_xin/`; chưa gửi email thay người dùng.
