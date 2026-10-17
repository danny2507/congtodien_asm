# Kết quả pilot công tơ cơ

Số liệu dưới đây đọc trực tiếp từ checkpoint/log/CSV đánh giá đã chạy trên máy hiện tại. Đây là pilot nghiên cứu trên crop, chưa phải kết quả thực địa hoàn chỉnh.

Train 2,048 ảnh tổng hợp, validation 256; ảnh 48×192, seed 42. Recognizer 16 epoch, mỗi restorer 6 epoch.

Thiết bị NVIDIA GeForce RTX 3060 Laptop GPU, PyTorch 2.5.1+cu118, device=cuda, AMP=True. VRAM tensor peak 971.01 MB, reserved 1066.00 MB. Tổng thời gian các epoch 9.2 phút (không gồm khởi tạo/đánh giá).

## Nhận xét chính

Đã chấm 960 trường hợp synthetic. Exact phần nguyên: B1 77.3%, không GAN B3 78.3%, nhiều mẫu GAN B5 77.5%. Chênh lệch nhỏ của pilot này chưa chứng minh lợi ích của GAN; các trường hợp lặp có cặp không phải mẫu độc lập.

Với lịch sử đúng, Ours đạt 85.9%, so với B1 78.1%. Khi ghi sai một chữ số lịch sử, Ours chỉ còn 26.6%. Prior hiện tại giúp một số ảnh mờ nhưng thiếu khả năng chống lỗi sổ.

Ours accept 190/960 trường hợp, trong đó 3 sai; sai số lớn nhất trong nhóm accept sai là 500 kWh. Ngưỡng rủi ro theo mô hình chưa bảo vệ được trước lỗi lịch sử; chưa dùng quyết định này để chốt hóa đơn thực tế.

Trên 22 crop nước thật, B1 đúng 3/22 chuỗi (13.6%). Khoảng cách synthetic → ảnh thật còn lớn. Giữ nguyên checkpoint và ngưỡng sau khi xem test; cần dữ liệu train đúng miền để cải thiện.

## Synthetic test

Mỗi ô scenario × severity có 32 trường hợp; K=8 mẫu phục hồi. Calibration dùng seed validation riêng, không dùng nhãn test. Các scenario dùng chung trường hợp nền để so sánh có cặp; không coi chúng là các thiết bị độc lập.

| Method | Exact phần nguyên | Đúng chữ số | MAE kWh | Coverage | Lỗi trong số accept |
|---|---:|---:|---:|---:|---:|
| B0_EasyOCR | 11.9% | 23.1% | 8887.12 | 0.0% | — |
| B1 | 77.3% | 88.6% | 5099.15 | 0.0% | — |
| B2_rl | 75.8% | 87.8% | 5311.19 | 0.0% | — |
| B2_wiener | 75.4% | 87.0% | 6032.99 | 0.0% | — |
| B3 | 78.3% | 89.9% | 4697.63 | 0.0% | — |
| B4 | 77.6% | 88.9% | 5191.31 | 0.0% | — |
| B5 | 77.5% | 88.9% | 5257.35 | 0.0% | — |
| B6 | 68.5% | 88.2% | 3253.79 | 10.7% | 0.0% |
| Ours | 67.7% | 88.7% | 2749.84 | 19.8% | 1.6% |
| Ours_no_water | 67.7% | 88.6% | 2760.25 | 19.4% | 1.1% |

| Method | ECE | AURC ↓ | Median latency ms | Tự tin ≥95% nhưng sai | Đổi B1 đúng thành sai |
|---|---:|---:|---:|---:|---:|
| B0_EasyOCR | 0.0431 | 0.6401 | 17.00 | 0.1% | 65.4% |
| B1 | 0.0380 | 0.0329 | 3.46 | 0.0% | 0.0% |
| B2_rl | 0.0380 | 0.0356 | 46.65 | 0.0% | 1.9% |
| B2_wiener | 0.0457 | 0.0370 | 5.26 | 0.0% | 2.7% |
| B3 | 0.0525 | 0.0303 | 8.74 | 0.0% | 1.0% |
| B4 | 0.0515 | 0.0312 | 8.17 | 0.0% | 1.9% |
| B5 | 0.0433 | 0.0315 | 26.93 | 0.0% | 1.9% |
| B6 | 0.0551 | 0.0702 | 27.43 | 0.1% | 12.7% |
| Ours | 0.0954 | 0.1155 | 27.38 | 3.4% | 14.5% |
| Ours_no_water | 0.0848 | 0.1017 | 27.36 | 2.3% | 14.4% |

Các MAE của OCR chỉ tính trên chuỗi có độ dài hợp lệ; exact accuracy vẫn tính cả đọc thất bại. Coverage dùng ngưỡng cố định của prototype. Giá 3.500 VND/kWh chỉ là tham số minh họa.

### Lịch sử và độ suy giảm

| Scenario | Mức | B1 exact | B5 exact | Ours exact | Ours coverage |
|---|---:|---:|---:|---:|---:|
| clean | 0 | 100.0% | 100.0% | 100.0% | 81.2% |
| clean | 1 | 96.9% | 96.9% | 96.9% | 81.2% |
| clean | 2 | 100.0% | 100.0% | 93.8% | 78.1% |
| clean | 3 | 84.4% | 93.8% | 96.9% | 53.1% |
| clean | 4 | 56.2% | 50.0% | 84.4% | 25.0% |
| clean | 5 | 31.2% | 28.1% | 43.8% | 6.2% |
| missing | 0 | 100.0% | 100.0% | 84.4% | 56.2% |
| missing | 1 | 96.9% | 96.9% | 84.4% | 53.1% |
| missing | 2 | 100.0% | 100.0% | 84.4% | 53.1% |
| missing | 3 | 84.4% | 93.8% | 81.2% | 34.4% |
| missing | 4 | 56.2% | 50.0% | 75.0% | 15.6% |
| missing | 5 | 31.2% | 28.1% | 34.4% | 3.1% |
| none | 0 | 100.0% | 100.0% | 100.0% | 0.0% |
| none | 1 | 96.9% | 96.9% | 96.9% | 0.0% |
| none | 2 | 100.0% | 100.0% | 100.0% | 0.0% |
| none | 3 | 84.4% | 93.8% | 93.8% | 0.0% |
| none | 4 | 56.2% | 50.0% | 50.0% | 0.0% |
| none | 5 | 31.2% | 28.1% | 28.1% | 0.0% |
| replaced | 0 | 100.0% | 100.0% | 100.0% | 0.0% |
| replaced | 1 | 100.0% | 100.0% | 100.0% | 0.0% |
| replaced | 2 | 100.0% | 100.0% | 100.0% | 0.0% |
| replaced | 3 | 75.0% | 81.2% | 78.1% | 0.0% |
| replaced | 4 | 46.9% | 40.6% | 40.6% | 0.0% |
| replaced | 5 | 21.9% | 28.1% | 25.0% | 0.0% |
| wrong_digit | 0 | 100.0% | 100.0% | 34.4% | 12.5% |
| wrong_digit | 1 | 96.9% | 96.9% | 34.4% | 12.5% |
| wrong_digit | 2 | 100.0% | 100.0% | 31.2% | 15.6% |
| wrong_digit | 3 | 84.4% | 93.8% | 28.1% | 12.5% |
| wrong_digit | 4 | 56.2% | 50.0% | 21.9% | 0.0% |
| wrong_digit | 5 | 31.2% | 28.1% | 9.4% | 0.0% |

## Kiểm tra nhỏ trên ảnh thật

22 crop đồng hồ nước đã kiểm nhãn bằng mắt, chỉ dùng test. 5 bánh số đặt vào 5 slot đầu của model, thêm slot cuối trống. Chỉ so chuỗi 5 số; không diễn giải thành kWh hoặc dùng lịch sử giả.

| Method | N | Exact 5 số | Đúng chữ số |
|---|---:|---:|---:|
| B0_EasyOCR | 22 | 4.5% | 15.5% |
| B1 | 22 | 13.6% | 59.1% |
| B2_rl | 22 | 9.1% | 61.8% |
| B2_wiener | 22 | 13.6% | 65.5% |
| B3 | 22 | 9.1% | 56.4% |
| B4 | 22 | 9.1% | 60.0% |
| B5 | 22 | 13.6% | 60.0% |

## Giới hạn cần giữ khi báo cáo

- B1 dùng crop đã căn thẳng; chưa train YOLO trên ảnh toàn công tơ.
- Prior ước lượng từ lịch sử giả lập; mô hình sinh tiêu thụ/tham số mùa chưa học từ sổ điện nước thật.
- GAN sinh biến thể phục hồi, không bảo đảm giữ chữ số; xem confident-wrong và harmful-change trong JSON.
- Risk là kỳ vọng theo giả định độc lập từng bánh số. Fused posterior chưa được calibration trên dữ liệu thực địa; ngưỡng accept chưa sẵn sàng chốt hóa đơn.
- 22 ảnh nước được chọn theo khả năng đọc, có thể tương quan cùng thiết bị, không đại diện công tơ điện nhà trọ.
- Chưa có đánh giá người đọc, dữ liệu Rạch Giá/Copel, hay benchmark điện thoại.

## File kết quả

- `runs/pilot/training.jsonl`: lịch sử huấn luyện.
- `runs/pilot/evaluation/details.csv`: mọi dự đoán synthetic.
- `runs/pilot/evaluation/summary.json`: nhóm metric, AURC và latency trên máy này.
- `runs/pilot/evaluation/risk_coverage.png`: risk–coverage.
- `runs/pilot/evaluation/contact_sheet.png`: ảnh rõ/nhiễu/phục hồi.
- `docs/DATASETS.md`: nguồn và giới hạn dataset.

## Kiểm tra thực thi

Pytest: 28 passed. Đã chạy CUDA smoke đủ ba nhánh, pilot, synthetic evaluation, real evaluation và CLI inference có lịch sử.
