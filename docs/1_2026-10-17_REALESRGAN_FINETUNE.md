# Fine-tune Real-ESRGAN cho OCR công tơ

Khởi tạo từ `data/pretrained/RealESRGAN_x2plus.pth` chính thức; giữ nguyên 23 RRDB và model OCR. Học **112.515 tham số** ở `conv_up1`, `conv_up2`, `conv_hr`, `conv_last`, trong tổng 16.703.171 tham số SR. Đây là fine-tune tail của generator pretrained, không huấn luyện lại discriminator GAN.

Train **768 dãy**: 512 composition từ glyph dbortnik chụp thật và 256 render công tơ. Validation 192 dãy (128 + 64), test glyph/render 192 dãy (128 + 64). Kiểm tra hash glyph gốc không trùng giữa các split. Không dùng 96 ảnh yamaton hoặc 22 Quanhui để train, chọn epoch hay hiệu chỉnh confidence.

Ảnh target 48×192; LR 24×96 sinh bằng camera attack L0–L5. Một nửa mẫu có 5 số và slot nền không được chấm, nửa còn lại có đủ 6 số nguyên. Ba epoch sử dụng ba frame suy giảm cùng nội dung; không tính thành ba nguồn độc lập.

Hai nhánh bắt đầu từ đúng trọng số pretrained và nhận cùng batch/frame:

- `pixel`: loss L1 giữa SR và target.
- `ocr_guided`: L1 + 0,1 CE của OCR cố định + 0,05 KL với OCR trên target + 0,25 L1 giữ gần ảnh pretrained.

OCR và backbone SR đều không nhận cập nhật. Learning rate 2e-5, batch 8, 3 epoch. Chọn checkpoint bằng exact match validation, hòa thì chọn CE thấp hơn. Các checkpoint đã fine-tune vẫn được báo cáo riêng, kể cả khi thua pretrained trên test.

Chạy smoke rồi full tuần tự trên GPU 6 GB:

```powershell
.venv/Scripts/python.exe -m meterread.training.realesrgan --config configs/realesrgan_finetune_smoke.json --output runs/realesrgan_finetune_smoke
.venv/Scripts/python.exe -m meterread.evaluation.finetuned_sr --run runs/realesrgan_finetune_smoke --limit 1 --output runs/realesrgan_finetune_smoke/evaluation_v2
.venv/Scripts/python.exe -m meterread.training.realesrgan
.venv/Scripts/python.exe -m meterread.evaluation.finetuned_sr
.venv/Scripts/python.exe -m meterread.evaluation.finetuned_history
.venv/Scripts/python.exe -m meterread.reporting.report_realesrgan_finetune
.venv/Scripts/python.exe -m meterread.reporting.export_teacher_report --source reports/2026-10-17_REPORT_GUI_THAY_FINETUNE.md --output reports/2026-10-17_REPORT_GUI_THAY_FINETUNE.docx --pdf
```

Mỗi lượt dùng đường dẫn output mới để giữ kết quả cũ. Lượt smoke hoàn tất lưu trong `runs/realesrgan_finetune_smoke/evaluation_v2/`.

Trong `runs/realesrgan_finetune/`:

- `config.json`, `data_provenance.json`, `protocol.json`: tham số, split glyph, nguồn, hash pretrained/OCR và quy tắc chọn checkpoint.
- `pixel.pt`, `ocr_guided.pt`: chỉ lưu phần tail đã học cùng hash backbone bắt buộc; loader `meterread.training.realesrgan.load_adapted` ghép với pretrained.
- `training.json`, `training_summary.json`: loss, validation mỗi epoch, checkpoint được chọn và VRAM.
- `evaluation/`: so sánh 3 model với cùng OCR trên **4.838 case thật**, 1 frame cho mọi attack, thêm 5 frame cho baseline/tổ hợp; **16.638 dự đoán**. Calibration dùng cùng 192 validation, không dùng nhãn ảnh thật. Có thêm test glyph/render độc lập.
- `evaluation/real_logits.npz`: logits từng frame của cả ba model, checksum và thứ tự case trong manifest đi kèm.
- `history_evaluation/`: tái sử dụng nguyên 2.832 history mô phỏng từ lượt cũ; so pretrained/pixel/OCR-guided trên cùng 708 trường hợp phối hợp L0–L5 và 1/5 frame, giữ nguyên gate/rule.

Khi so pipeline với history, cả ba SR đều được hiệu chỉnh temperature trên cùng tập validation mới. Pretrained vì vậy được chạy lại với cùng quy trình calibration, thay vì ghép kết quả confidence của hai tập validation khác nhau. History và burst vẫn là mô phỏng; ảnh nguồn là crop chụp thật.

Fine-tune là thí nghiệm thích nghi domain và ablation; việc dùng pretrained hay tự train không tự quyết định tính mới của nghiên cứu. Phần phương pháp của project nằm ở fusion OCR–history và gate học mức ảnh hưởng của history; hiệu quả của fine-tune được đánh giá bằng đối chứng.
