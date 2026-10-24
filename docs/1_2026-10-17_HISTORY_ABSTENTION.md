# Phát hiện history không phù hợp và abstention

Phân tích dùng lại dự đoán đã khóa tại `runs/realesrgan_finetune/history_evaluation/`, không train lại. Nguồn ảnh là 96 yamaton và 22 Quanhui, crop trước ablation alignment. History và burst 5 frame là mô phỏng; dùng phối hợp L0–L5, các biến thể chia sẻ cùng ảnh nguồn. Phân tích hai nhánh `pretrained` và `ocr_guided`; không coi các ca history/attack là thiết bị độc lập.

## Định nghĩa trước khi thống kê

- **Abstain history:** `effective_history_weight < 0.01` thì dùng dự đoán và confidence từ ảnh, tương đương đặt gate = 0 cho trường hợp đó.
- **Abstain đọc số:** sau bước trên, confidence < 0.95 thì yêu cầu kiểm tra/chụp lại; không đưa chỉ số vào nhóm đủ confidence.
- Phân tích độ nhạy ở ngưỡng history 0.01/0.05/0.10/0.25; không chọn ngưỡng tốt nhất bằng nhãn test.
- Đánh giá phát hiện history lỗi: positive gồm tình huống mô phỏng `unrelated_history` và `replaced`; negative gồm `clean`. Những lỗi từng phần như sai một số, stale, nhầm công tơ có chỉ số gần được báo cáo riêng.
- Score AUROC/Average Precision là `1 - effective_history_weight`. Trọng số gate không phải xác suất mismatch đã calibration.

Nhận biết history không liên quan và nhận biết ảnh đọc sai là hai nhiệm vụ khác nhau. Quyết định history không dùng nhãn scenario hoặc ground truth; hai trường này chỉ dùng để chia nhóm chấm điểm. History bị bỏ không bảo đảm số từ ảnh đúng.

Trọng số cuối của thành phần history là:

`w = g * 0.98 * Z / (0.02 * 10^(-n) + 0.98 * Z)`

Trong đó g là learned gate, Z là likelihood ảnh trung bình dưới prior, n là 5/6 chữ số. Vì vậy history có thể bị bỏ do gate thấp hoặc do fallback khi OCR/prior hầu như không đồng thuận. Báo cáo tách riêng tỷ lệ raw g < 1% để tránh quy toàn bộ khả năng bỏ history cho learned gate.

## Đầu ra

`runs/history_abstention/protocol.json` khóa ngưỡng, model/source, nhóm và code trước khi phân tích dự đoán. `details.csv` có 407.808 dòng chẩn đoán: 101.952 ca policy/ảnh/history × 4 ngưỡng. `summary.csv/.json` chứa kết quả threshold 1%, `sensitivity.csv` chứa các ngưỡng còn lại và `discrimination.csv` chứa AUROC/AP. `verification.json` kiểm tra source/history không đổi và mọi ca reject đều quay về ảnh.

Nhóm `IMAGE_OUTSIDE_HISTORY_WINDOW` dùng chỉ số OCR nằm ngoài khoảng từ history cuối đến +1500 đơn vị; đây là thuộc tính quan sát được nhưng không được thêm thành rule mới. `TRUTH_OUTSIDE_HISTORY_WINDOW` chỉ dùng chấm lỗi history theo nhãn thật, không dùng trong suy luận.

Ví dụ minh họa tại `artifacts/report/history_abstention_example.png/.json` giữ các số đọc của image-only, always-history và learned+abstain cùng lịch sử đầu vào. Biểu đồ tỷ lệ reject trên history lỗi/sạch tại `artifacts/report/history_abstention_rates.png`.

## Lệnh tái tạo

```powershell
.venv/Scripts/python.exe -m meterread.analysis.analyze_history_abstention
.venv/Scripts/python.exe -m meterread.reporting.report_history_abstention
.venv/Scripts/python.exe -m meterread.reporting.export_teacher_report --source reports/2026-10-17_REPORT_GUI_THAY_ABSTENTION.md --output reports/2026-10-17_REPORT_GUI_THAY_ABSTENTION.docx --pdf
```

Analysis không ghi đè một output đã tồn tại. Report có thể tạo lại từ kết quả đã khóa. Các kiểm thử abstention ở `tests/test_history_abstention.py` xác nhận fallback dùng confidence của ảnh, history rejection độc lập với reading rejection, quyết định không phụ thuộc truth/scenario và các metric xử lý tie đúng.

Report chính `reports/2026-10-17_REPORT_GUI_THAY_ABSTENTION.pdf/.docx/.md` bổ sung mục 11. Ngưỡng confidence 95% hiện có coverage thấp trên ảnh thật; cần báo cả coverage lẫn số sai trong nhóm được cho qua, không dùng số accepted-wrong thấp làm bằng chứng model đọc tốt.
