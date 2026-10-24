# Ablation crop/alignment Quanhui

Mục tiêu: tách ảnh hưởng của crop, căn phối cảnh, căn từng bánh, màu và ánh xạ 5 bánh vào OCR 6 slot. Dùng nguyên **22 ảnh test Quanhui**, nhãn và checkpoint từ các lượt trước. Không fine-tune model hoặc calibration trên nhãn thật trong lượt này.

Hình học được ghi thủ công vào `data/metadata/quanhui_alignment.json` trên chính crop nguồn với lưới tọa độ. Sáu đường biên giới hạn năm cửa sổ bánh số; giữ phần bánh số đang lăn. Đánh dấu trước khi chạy model; checksum annotation và protocol được khóa trước inference. Đây là chẩn đoán có cung cấp geometry bằng tay, chưa phải kết quả detector/segmenter tự động. Không dùng nhãn hiện tại để chọn phép warp hay thay nhãn ở các bánh đang chuyển.

| Biến thể | Phần thay đổi |
|---|---|
| `original` | Giữ nguyên crop cũ, 80×24 nội dung + 16×24 nền; là đối chứng regression. |
| `tight_axis` | Lấy box chữ nhật sát vùng cửa sổ đã đánh dấu. |
| `rectified` | Homography theo bốn góc cửa sổ dãy số. |
| `per_wheel` | Warp từng ô bánh số bằng quad riêng, ghép 5 ô cùng độ rộng. |
| `per_wheel_gray` | Giữ hình học `per_wheel`, chuyển RGB thành luminance grayscale. |
| `per_wheel_5slot` | Giữ hình học/màu `per_wheel`, dùng đủ chiều rộng đầu vào, đổi adaptive pooling OCR từ 6 xuống 5 vị trí. Trọng số CNN/LSTM/head giữ nguyên. |

Không thay đổi đồng thời geometry và model weights. Các bước căn thẳng dùng interpolation bilinear, sau đó resize về cùng LR 24×96. Năm biến thể đầu giữ ánh xạ 5 ô nội dung + 1 ô nền. Biến thể 5 slot thay cả chiều rộng nội dung và số vị trí pooling như một adapter 5-wheel; không coi đây là phép warp đơn thuần.

Mỗi biến thể nhận **cùng native crop sau attack** từ tập đã có: L0 và phối hợp L1–L5, 5 frame mô phỏng. Sinh lại từng frame bằng plan/seed cũ và kiểm tra pixel LR của nhánh `original` khớp checksum đã lưu. Sau đó mới áp dụng hình học mới. Biên cửa sổ được giữ cố định qua các mức, không đánh dấu lại theo ảnh attack.

Sáu nhánh: Bicubic + OCR cố định, Real-ESRGAN pretrained + cùng OCR, FT L1 + cùng OCR, FT có OCR + cùng OCR, Joint SR–OCR không GAN với OCR student tương ứng, và crop nguồn trực tiếp resize về OCR. Nhánh cuối bỏ downsample/SR, không phải reference HR sạch. Mỗi nhánh so ảnh đầu với tổng logits 5 frame. Giữ nguyên temperature validation cũ; accuracy không phụ thuộc temperature dương. Không ghép history trong ablation này.

Tổng **792 alignment cases = 22 ảnh × 6 mức × 6 biến thể**; **9.504 dự đoán = 792 × 6 nhánh × 2 chế độ frame**. Các biến thể và mức dùng chung 22 ảnh nguồn, không phải các quan sát độc lập.

Lệnh thực hiện:

```powershell
.venv/Scripts/python.exe -m pytest tests/test_quanhui_alignment.py -q
.venv/Scripts/python.exe -m meterread.evaluation.alignment --prepare-only
# Xem runs/quanhui_alignment/geometry_preview_*.png trước khi chạy OCR.
.venv/Scripts/python.exe -m meterread.evaluation.alignment --reuse-inputs
.venv/Scripts/python.exe -m meterread.reporting.report_quanhui_alignment
.venv/Scripts/python.exe -m meterread.reporting.export_teacher_report --source reports/2026-10-17_REPORT_GUI_THAY_ALIGNMENT.md --output reports/2026-10-17_REPORT_GUI_THAY_ALIGNMENT.docx --pdf
```

Dùng `--limit 1 --output runs/quanhui_alignment_smoke` cho lượt nhỏ riêng. Mỗi output mới chỉ được tạo một lần; không ghi đè kết quả hoàn tất.

Kết quả trong `runs/quanhui_alignment/`: `protocol.json`, annotation hash, PNG đầu vào từng case, `inputs.jsonl`, `inputs_manifest.json`, ảnh overlay geometry cho đủ 22 ảnh, `details.csv`, `summary.csv/.json`, `verification.json`, `RESULTS.md`. Bảng summary báo exact toàn chuỗi, accuracy từng số, số sai theo vị trí và số ca sửa đúng/làm sai so với crop cũ. `level=-1` gộp L0–L5 với trọng số bằng nhau.

Report mới `reports/2026-10-17_REPORT_GUI_THAY_ALIGNMENT.pdf/.docx/.md` giữ các thí nghiệm trước và thêm mục 10. Chỉ sử dụng ablation này để chẩn đoán geometry, cách chia slot và phần lỗi còn lại; muốn đo khả năng tự crop cần đánh giá thêm detector/segmenter tự động.
