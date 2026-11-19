# Định vị dãy số từ ảnh nguyên khung (weakly supervised)

Bổ sung ngày 09/11/2026. Trước đây pipeline nhận **crop dãy số làm sẵn bằng tay**; phần này đưa đầu vào về **ảnh chụp nguyên khung** và tự động tìm, nắn thẳng dãy bánh số trước khi OCR.

## Vì sao cần

- Người ghi số chỉ có ảnh chụp cả mặt công tơ; crop tay không có trong thực tế.
- Quanhui có **1.070 ảnh nguyên khung**, số đọc nằm trong tên file, nhưng không có box. Trước đây chỉ 22 ảnh được crop tay nên chỉ đánh giá được 22 ảnh.
- Thử định vị cổ điển (CLAHE → MSER → gom hàng ký tự → fit đường → homography, [classical.py](../src/meterread/localization/classical.py)) thất bại: chữ số dính liền khung tối của cửa sổ bánh số nên MSER không tách được, trong khi mã vạch, số serial và chữ Hán lại cho nhiều vùng giống ký tự.

## Phương pháp

```text
ảnh nguyên khung 320×240
    → StripLocalizer (ResNet-18 + đầu CenterNet)  → box xoay (cx, cy, h, pitch, góc)
    → homography về dải 24×(16·N), đệm slot trung tính tới 24×96
    → bicubic ×2 → WheelRecognizer (thích nghi ảnh thật) → số đọc + confidence
```

**1. Pseudo-box từ nhãn số đọc** ([weak.py](../src/meterread/localization/weak.py)). Với ảnh train/val, quét box ứng viên (6 chiều cao × 3 tỷ lệ pitch/chiều cao × lưới vị trí, sau đó 2 vòng tinh chỉnh tâm/kích thước/góc quanh top-6) và giữ box làm recognizer cho xác suất cao nhất với số đọc đã biết:

`box* = argmax_b Σ_k log P(label_k | crop(ảnh, b), slot k)`

Crop được tạo hàng loạt trên GPU bằng `affine_grid`/`grid_sample` ([geometry.py](../src/meterread/localization/geometry.py)), khoảng 0,8 s/ảnh. Giữ pseudo-box có xác suất trung bình mỗi chữ số ≥ 0,5.

**2. StripLocalizer** ([detector.py](../src/meterread/localization/detector.py)). ResNet-18 pretrained ImageNet, gộp layer2 + layer3 ở stride 8. Đầu ra: heatmap tâm (focal loss kiểu CenterNet), offset, log chiều cao, tỷ lệ pitch/chiều cao, góc. Số bánh N là metadata của công tơ, chỉ dùng để nhân chiều rộng. Augmentation: scale/xoay/dịch biến đổi cùng box, gamma, lệch màu, blur Gaussian/motion, nhiễu, JPEG ([localizer.py](../src/meterread/training/localizer.py)). Lúc test **không dùng nhãn**.

**3. Thích nghi recognizer** ([real_recognizer.py](../src/meterread/training/real_recognizer.py)). Fine-tune `WheelRecognizer` từ checkpoint glyph/synthetic trên crop train tại pseudo-box, nhãn từ tên file, jitter box mô phỏng lỗi định vị và degradation sau khi crop. Mỗi batch trộn 50% dữ liệu glyph/synthetic cũ để giảm quên.

**4. Self-training vòng 2** (tùy chọn). Sinh lại pseudo-box bằng recognizer đã thích nghi rồi train lại localizer và recognizer.

**5. API đọc từ ảnh nguyên khung** ([methods/full_frame.py](../src/meterread/methods/full_frame.py)). `create_full_frame_reader(policy=...)` định vị từng ảnh, nắn về 24×96, rồi dùng lại `MeterReader`: gộp logit nhiều ảnh và áp dụng `HistoryFusion` (`image_only`, `always_history`, `rule_soft`; `learned_soft` cần thư mục gate đã train). Nhiệt độ T = 1,54 được fit trên val ([calibrate_full_frame.py](../src/meterread/training/calibrate_full_frame.py)); với k ảnh dùng T_k = k·T. Demo: [examples/read_full_frame.py](../examples/read_full_frame.py).

**6. Đối chứng nhận dạng cổ điển** ([classical/digits.py](../src/meterread/classical/digits.py)). Đọc trên cùng box với recognizer deep: homography → CLAHE → chuẩn hóa cực tính → Otsu + opening + connected components → crop 32×20 → HOG → template / k-NN / SVM. Chọn cấu hình trên val ([evaluation/classical_reader.py](../src/meterread/evaluation/classical_reader.py)). Hình các bước: `artifacts/report/classical/pipeline_stages.png`.

## Protocol

- Nhóm ảnh theo chuỗi số đọc, chia bằng hash: train 449 / val 126 / test 487 ảnh ([quanhui_full.py](../src/meterread/datasets/quanhui_full.py)). Bỏ nhãn dài 4/7 và 2 ảnh đã loại vì không đọc được.
- 22 ảnh có box tay luôn thuộc test; box tay chỉ dùng để đo IoU và làm tham chiếu "manual crop".
- Chọn checkpoint localizer theo corner error trên pseudo-box val; chọn checkpoint recognizer theo exact match trên val **đọc tại box do localizer dự đoán**. Pseudo-box val được chọn bằng chính recognizer ban đầu và nhãn nên sẽ thiên vị recognizer đó.
- Mọi phương pháp định vị đi qua cùng crop homography và cùng recognizer ([evaluation/localization.py](../src/meterread/evaluation/localization.py)).
- Nhãn tên file chưa audit; một ảnh vật lý có thể xuất hiện ở nhiều split với số đọc khác nhau vì không biết danh tính công tơ.

## Chạy lại

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_localization.ps1            # vòng 1
powershell -ExecutionPolicy Bypass -File scripts/run_localization.ps1 -SkipRecognizer -SecondRound
```

Kết quả: `runs/localization*/evaluation.json`; hình: `artifacts/report/localization/`. Kết quả và phân tích: [reports/2026-11-09_RESULTS_LOCALIZATION.md](../reports/2026-11-09_RESULTS_LOCALIZATION.md).
