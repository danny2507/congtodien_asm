# Ảnh công tơ thật kết hợp history mô phỏng

Nguồn ảnh: 96 yamaton (6 số nguyên), 22 crop Quanhui đã kiểm nhãn (5 số nguyên), giữ số 0 đầu. Lấy **708 trường hợp ảnh** gồm L0 và attack phối hợp L1–L5 từ tập `data/processed/real_attacks/` đã tạo. Lượt này đánh giá history trên ảnh thật, không tải nguồn ảnh mới.

Sinh **2.832 history = 118 ảnh × 12 tình huống × 2 seed**. Các tình huống: clean, missing, wrong_digit, replaced, none, unrelated_history, stale_history, usage_shift, shifted_ledger, gradual_drift, near_wrong_room, multi_typo. Mỗi history được dùng lại ở mọi mức attack, nhánh ảnh và số frame. Nhãn hiện tại chỉ dùng để neo chuỗi mô phỏng và chấm kết quả; gate chỉ nhận lịch sử quá khứ cùng bằng chứng OCR. Không chọn history theo dự đoán hoặc độ đúng của OCR.

Các chuỗi là lịch sử tổng tích lũy theo kỳ mô phỏng, đơn vị số đọc công tơ. Không gán nhãn kWh cho đồng hồ nước, không giả định đã có sổ nước hay biến đo điện/nước cùng kỳ. Nguồn có 118 ảnh, các biến thể history/attack không phải 2.832 thiết bị độc lập.

So sánh nhánh **Joint SR–OCR không GAN** với **Real-ESRGAN + OCR**, dùng cùng đầu vào 1/5 frame. Năm policy: image-only, luôn dùng history, soft rule ban đầu, soft rule tune cũ, learned soft gate CatBoost đã xác nhận. Tổng **339.840 dự đoán**. Burst 5 frame là các suy giảm khác nhau từ cùng crop nguồn.

Model gate/rule/biến đổi đầu ra được giữ nguyên từ `runs/history_gate_confirmed/selection.json`. Temperature OCR dùng calibration validation synthetic/glyph của từng nhánh và số frame tại `runs/real_attacks/calibration.json`; không fit lại trên ảnh thật. Đây là đánh giá chuyển miền, không phải xác nhận bằng sổ ghi số thật.

Gate ban đầu có 5 bộ feature vị trí. Adapter yamaton dùng đầy đủ **6 số** trong các feature tổng thể, likelihood, prior và posterior/MAP; 5 bộ feature vị trí lấy năm hàng thấp nhất (đơn vị đến chục nghìn). Không bỏ chữ số cao nhất và không coi số nguyên cuối là thập phân. Adapter được khai báo trước lượt chạy, không học từ nhãn test. Với Quanhui, chỉ chấm 5 slot có nhãn; slot nền cuối không được đưa vào gate.

Chạy thử trước:

```powershell
.venv/Scripts/python.exe -m meterread.evaluation.real_history --limit 1 --output runs/real_history_smoke
```

Chạy đủ và xuất report:

```powershell
.venv/Scripts/python.exe -m meterread.evaluation.real_history
.venv/Scripts/python.exe -m meterread.reporting.report_real_history
.venv/Scripts/python.exe -m meterread.reporting.export_teacher_report --source reports/2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.md --output reports/2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.docx --pdf
```

Mỗi lượt dùng thư mục output mới. Để chạy tiếp một lượt đã trích xong logits nhưng chưa có `summary.json`, dùng `--reuse-logits` cùng `--output` và `--limit` cũ. Không ghi đè lượt đã hoàn tất.

Trong `runs/real_history/`:

- `protocol.json`: phạm vi, nguồn, seed, checkpoint, adapter, policy được khóa trước khi sinh history.
- `histories.jsonl`, `histories_manifest.json`: lịch sử đầu vào, nhãn đối chiếu, chuỗi nền audit và checksum. Trường audit không được đưa vào gate.
- `image_logits.npz`, `image_logits_manifest.json`: cache 708 × 2 nhánh × 5 frame × 6 slot × 10 logit, cùng checksum model/ảnh.
- `details.csv`: toàn bộ dự đoán, raw/effective gate, confidence, NLL, số đọc sai lệch và cờ `harmed`/`corrected`.
- `summary.csv`, `summary.json`: theo nguồn, nhánh, 1/5 frame, policy, tình huống và mức attack; `level=-1` gộp sáu mức bằng nhau.
- `verification.json`: đối chiếu 2.832 dự đoán image-only với đợt attack cũ; kiểm tra thiếu history thì gate = 0 và dự đoán giữ nguyên; hash gate không thay đổi.
- `RESULTS.md`: bảng kết quả và hình minh họa.

Report đầy đủ: `reports/2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.pdf/.docx/.md`; mục 8 bổ sung thí nghiệm history trên ảnh chụp thật. Các mục 6–7 giữ kết quả nhánh ảnh để đối chiếu.
