# Attack trên crop ảnh chụp thật

Cơ sở nghiên cứu, mức kế thừa ý tưởng và nguồn citation cho từng nhóm phép: [1_2026-10-18_ATTACK_RELATED_WORK.md](1_2026-10-18_ATTACK_RELATED_WORK.md). BibTeX: [1_2026-10-18_references.bib](1_2026-10-18_references.bib).

Chạy trên toàn bộ **96 ảnh yamaton + 22 ảnh Quanhui** trong các manifest test hiện có. Nhãn được giữ dạng chuỗi: yamaton 6 số, Quanhui 5 số, giữ số 0 đầu. Các ảnh cùng nguồn/camera có thể tương quan; số biến thể attack không phải số ảnh chụp độc lập.

Mỗi ảnh có 41 trường hợp: L0 gốc; 7 phép suy giảm riêng và 1 tổ hợp, mỗi loại ở L1–L5. Tổng **4.838 trường hợp** gồm 3.936 yamaton và 902 Quanhui. Các phép: perspective, glare, dirt, defocus, motion blur, low light và cheap-phone/JPEG. Code và thứ tự được dùng lại từ `meterread.degrade.pipeline`, không thay đổi pipeline train.

Attack được áp dụng lên crop kích thước nguồn **trước resize**, rồi đưa về LR 24×96. Với Quanhui, nội dung 5 số chiếm 80 pixel đầu, 16 pixel cuối là nền trung vị và không được chấm nhãn. L0 khớp pixel với đầu vào ở lượt đánh giá ảnh thật trước.

Đánh giá 8 phương pháp trên cùng đầu vào: Bicubic, CLAHE, Unsharp, Real-ESRGAN x2plus, SR không/có GAN với OCR cố định, joint SR–OCR không/có GAN. Model không được train lại; temperature được lấy từ các lượt validation synthetic/glyph cũ và kiểm tra checksum checkpoint. Tổ hợp L0–L5 có thêm burst 5 frame **mô phỏng từ cùng crop** để so sánh gộp logit. Không tạo history cho ảnh thật; không báo PSNR/SSIM khi không có HR sạch tương ứng.

Chạy thử nhỏ trước (1 ảnh mỗi bộ):

```powershell
.venv/Scripts/python.exe -m meterread.evaluation.real_attacks --limit 1 --data data/processed/real_attacks_smoke --output runs/real_attacks_smoke
```

Chạy toàn bộ:

```powershell
.venv/Scripts/python.exe -m meterread.evaluation.real_attacks
```

Tái sử dụng ảnh đã tạo, ghi kết quả sang thư mục mới:

```powershell
.venv/Scripts/python.exe -m meterread.evaluation.real_attacks --reuse-data --output runs/real_attacks_repeat
```

Tổng hợp và cập nhật báo cáo minh họa:

```powershell
.venv/Scripts/python.exe -m meterread.reporting.report_real_attacks
.venv/Scripts/python.exe -m meterread.reporting.export_teacher_report --source reports/2026-10-17_REPORT_GUI_THAY_MINH_HOA.md --output reports/2026-10-17_REPORT_GUI_THAY_ATTACK_ANH_THAT.docx --pdf
```

Kết quả `runs/real_attacks/`: `details.csv` (44.368 dự đoán), `summary.json` (theo nguồn, loại attack, mức, model), `calibration.json`, `verification.json` và `RESULTS.md`. `all_attacks` chỉ gộp kết quả 1 frame trên L1–L5; `combined_L0_L5` gộp riêng tổ hợp và L0, có cả 1/5 frame. Mỗi loại và mức được tính trọng số bằng nhau. Exact match là đúng toàn chuỗi số.

Ảnh `data/processed/real_attacks/`: mỗi case lưu crop sau attack `native_0.png` và đầu vào thực tế `lr_0.png`; baseline/tổ hợp có thêm `lr_1.png` đến `lr_4.png`. `manifest.jsonl` lưu source ID, nhãn, seed, attack plan và checksum pixel. `provenance.json` lưu hash của manifest, nguồn và code. Seed mặc định: **2026101701**.

Ảnh minh họa `artifacts/report/real_attacks_by_type.png` lấy từ các PNG dùng để chấm điểm; `real_attacks_bursts.png` cho xem burst mô phỏng và `real_attacks_results.png` vẽ kết quả theo mức. `real_attacks_figures_provenance.json` truy ngược từng ô về ảnh và case ID.
