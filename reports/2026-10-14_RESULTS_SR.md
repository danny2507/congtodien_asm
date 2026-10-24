# Kết quả mở rộng: SR ×2, GAN và nhiều frame

Các số liệu dưới đây lấy từ những lượt train/evaluate đã hoàn tất. Phương pháp là bản nhỏ học từ ý tưởng cuộc thi, chưa phải tái lập đội thắng.

## Kết quả chính

- Trên 96 ảnh yamaton chuẩn hóa về LR, Bicubic đúng 59/96 (61.5%); Real-ESRGAN pretrained đúng 65/96 (67.7%). Chưa suy rộng sang mọi công tơ.
- Strip ghép glyph thật rồi làm nhiễu: Bicubic một frame 68.6%; SR–OCR cùng học + EMA + 5 frame: không GAN 81.6%, có GAN 81.4%. Đây là cải thiện của cả pipeline, chưa tách riêng lợi ích adversarial.
- Kiểm tra chuyển nguồn yamaton: student có GAN 37.5%, Bicubic với OCR cố định 61.5%. Cần xem riêng khả năng chuyển miền của OCR cùng học.
- Qua 2 seed frozen OCR, chênh GAN − non-GAN trên glyph/5-frame từ -0.59 đến +0.26 điểm phần trăm. Các lượt nhỏ này chưa chứng minh adversarial loss là thành phần quyết định.

## Nguồn và thiết kế

[ICPR 2026 LRLPR](https://icpr26lrlpr.github.io/) kết thúc ngày 1/3/2026. [Bài tổng kết](https://arxiv.org/html/2604.22506v1#S3.SS1) mô tả đội nhất dùng SR/OCR, teacher guidance và gộp 5 frame. GAN trong thí nghiệm này là ablation riêng của project.

- OCR được fine-tune từ checkpoint pilot trên 4.096 strip render + 4.096 strip ghép glyph thật; 8 epoch, validation 256 render + 512 glyph composition. Test không vào train hoặc chọn checkpoint.
- SR RRDB nhỏ: 24×96 → 48×192, warm-up reconstruction rồi tách hai nhánh có/không adversarial từ cùng trọng số.
- Cả hai nhánh dùng cùng số epoch, mẫu và evaluator OCR. Joint student OCR/EMA, nếu có, báo riêng.
- Bộ mới: dbortnik (glyph thật, ghép thành strip) và yamaton (96 ảnh nước thật của một camera). Giữ 22 crop Quanhui cũ để kiểm tra hồi quy.
- Phần glyph tách nguồn trước khi ghép, có vùng đệm thời gian và không chung pixel hash. Định danh thiết bị chưa đủ để khẳng định khả năng tổng quát từ split nội bộ.
- Ảnh thật được chuẩn hóa xuống LR 24×96 để so cùng đầu vào SR. Đây không phải bộ LR/HR chụp thật. Native-crop reference, nếu có, dùng ảnh gốc resize trực tiếp cho OCR và phải đọc riêng.
- Chấm toàn chuỗi 6 số, hoặc đúng 5 số được cung cấp cho Quanhui; không suy ra kWh từ ảnh nước. Các số này khác metric 5 số phần nguyên của pilot đầu.

## Các lượt đã chạy

| Run | Seed train/data | Train/val | Warm-up + mỗi nhánh | Joint OCR | Phút epoch | Peak tensor MB |
|---|---|---|---|---|---:|---:|
| sr_mixed | 137/137 | 4096/384 | 4 + 4 | False | 13.2 | 355.0 |
| sr_mixed_seed237 | 237/137 | 4096/384 | 4 + 4 | False | 12.9 | 355.0 |
| sr_joint_mixed | 137/137 | 4096/384 | 4 + 4 | True | 14.7 | 361.2 |

## Exact-match theo nguồn

Từng bảng gộp các mức nhiễu đã chạy trong cùng nguồn. Các mức của cùng ảnh có tương quan; không coi số case nhân mức nhiễu là số đồng hồ độc lập. Five-frame dùng burst mô phỏng có tương quan; ảnh thật chỉ chạy một frame.

### dbortnik

| Method | sr_mixed | sr_mixed_seed237 | sr_joint_mixed |
|---|---:|---:|---:|
| Bicubic | 68.6% (1536 cases) | 68.6% (1536 cases) | 68.6% (1536 cases) |
| Bicubic_5frame | 71.7% (1536 cases) | 71.7% (1536 cases) | 71.7% (1536 cases) |
| NativeHR_reference | 100.0% (1536 cases) | 100.0% (1536 cases) | 100.0% (1536 cases) |
| RawLR | 0.0% (1536 cases) | 0.0% (1536 cases) | 0.0% (1536 cases) |
| RawLR_5frame | 0.0% (1536 cases) | 0.0% (1536 cases) | 0.0% (1536 cases) |
| RealESRGAN_x2plus | 68.0% (1536 cases) | — | — |
| RealESRGAN_x2plus_5frame | 72.7% (1536 cases) | — | — |
| SR_GAN | 72.5% (1536 cases) | 72.1% (1536 cases) | 70.2% (1536 cases) |
| SR_GAN_5frame | 76.8% (1536 cases) | 75.7% (1536 cases) | 74.0% (1536 cases) |
| SR_GAN_student | — | — | 76.5% (1536 cases) |
| SR_GAN_student_5frame | — | — | 81.4% (1536 cases) |
| SR_nonGAN | 72.5% (1536 cases) | 72.1% (1536 cases) | 70.8% (1536 cases) |
| SR_nonGAN_5frame | 76.5% (1536 cases) | 76.2% (1536 cases) | 74.3% (1536 cases) |
| SR_nonGAN_student | — | — | 77.2% (1536 cases) |
| SR_nonGAN_student_5frame | — | — | 81.6% (1536 cases) |

### real_water

| Method | sr_mixed | sr_mixed_seed237 | sr_joint_mixed |
|---|---:|---:|---:|
| Bicubic | 4.5% (22 cases) | 4.5% (22 cases) | 4.5% (22 cases) |
| NativeHR_reference | 9.1% (22 cases) | 9.1% (22 cases) | 9.1% (22 cases) |
| RawLR | 0.0% (22 cases) | 0.0% (22 cases) | 0.0% (22 cases) |
| RealESRGAN_x2plus | 4.5% (22 cases) | — | — |
| SR_GAN | 4.5% (22 cases) | 4.5% (22 cases) | 9.1% (22 cases) |
| SR_GAN_student | — | — | 9.1% (22 cases) |
| SR_nonGAN | 4.5% (22 cases) | 4.5% (22 cases) | 9.1% (22 cases) |
| SR_nonGAN_student | — | — | 9.1% (22 cases) |

### real_yamaton_water_six_integer_wheels

| Method | sr_mixed | sr_mixed_seed237 | sr_joint_mixed |
|---|---:|---:|---:|
| Bicubic | 61.5% (96 cases) | 61.5% (96 cases) | 61.5% (96 cases) |
| NativeHR_reference | 60.4% (96 cases) | 60.4% (96 cases) | 60.4% (96 cases) |
| RawLR | 0.0% (96 cases) | 0.0% (96 cases) | 0.0% (96 cases) |
| RealESRGAN_x2plus | 67.7% (96 cases) | — | — |
| SR_GAN | 51.0% (96 cases) | 47.9% (96 cases) | 58.3% (96 cases) |
| SR_GAN_student | — | — | 37.5% (96 cases) |
| SR_nonGAN | 46.9% (96 cases) | 45.8% (96 cases) | 57.3% (96 cases) |
| SR_nonGAN_student | — | — | 21.9% (96 cases) |

### synthetic_renderer

| Method | sr_mixed | sr_mixed_seed237 | sr_joint_mixed |
|---|---:|---:|---:|
| Bicubic | 72.1% (768 cases) | 72.1% (768 cases) | 72.1% (768 cases) |
| Bicubic_5frame | 77.6% (768 cases) | 77.6% (768 cases) | 77.6% (768 cases) |
| NativeHR_reference | 100.0% (768 cases) | 100.0% (768 cases) | 100.0% (768 cases) |
| RawLR | 0.0% (768 cases) | 0.0% (768 cases) | 0.0% (768 cases) |
| RawLR_5frame | 0.0% (768 cases) | 0.0% (768 cases) | 0.0% (768 cases) |
| RealESRGAN_x2plus | 68.1% (768 cases) | — | — |
| RealESRGAN_x2plus_5frame | 74.6% (768 cases) | — | — |
| SR_GAN | 74.0% (768 cases) | 74.0% (768 cases) | 73.3% (768 cases) |
| SR_GAN_5frame | 79.7% (768 cases) | 79.8% (768 cases) | 79.3% (768 cases) |
| SR_GAN_student | — | — | 75.4% (768 cases) |
| SR_GAN_student_5frame | — | — | 80.2% (768 cases) |
| SR_nonGAN | 73.7% (768 cases) | 74.5% (768 cases) | 73.3% (768 cases) |
| SR_nonGAN_5frame | 80.1% (768 cases) | 79.7% (768 cases) | 79.4% (768 cases) |
| SR_nonGAN_student | — | — | 75.1% (768 cases) |
| SR_nonGAN_student_5frame | — | — | 80.7% (768 cases) |

## Cách đọc kết quả

- So GAN với non-GAN trong cùng run để tách tác động adversarial; so 5-frame với 1-frame để tách tác động burst.
- Không gán cải thiện do OCR học thêm dữ liệu cho riêng SR/GAN. Bicubic cùng OCR mới là đối chứng trực tiếp.
- Joint student có trọng số OCR khác evaluator cố định, vì vậy metric `_student` đo pipeline cùng học, không phải tác động riêng của ảnh SR.
- RawLR đưa trực tiếp ảnh 24×96 vào OCR vốn được học ở kích thước 48×192. Đây là chẩn đoán lệch kích thước đầu vào; Bicubic là đối chứng chính cho SR.
- PSNR/SSIM chỉ có cho target tổng hợp/ghép rồi làm nhiễu. Ảnh thật thiếu HR chuẩn không có hai metric này.
- Hai seed chỉ cho biết độ nhạy ban đầu; mẫu từ một camera có tương quan và chưa thay thế kiểm thử nhiều công tơ điện.

## Kiểm tra

41 test qua; official pretrained strict-load và forward CUDA ×2 qua. Đã kiểm hash pixel + nhãn validation/test giống nhau giữa ba lượt; GAN và không GAN trong cùng lượt có cùng hash checkpoint warm-up. Chi tiết trong `artifacts/verification_sr.json`. Các checkpoint được chọn bằng validation, không chỉnh model hoặc ngưỡng bằng nhãn test sau khi xem bảng kết quả.

## File

- [Nghiên cứu pipeline biển số](../docs/1_2026-10-14_LICENSE_PLATE_PIPELINES.md).
- [Nguồn dataset, split và quyền sử dụng](../docs/0_2026-10-14_DATASETS_EXTENDED.md).
- [sr_mixed: summary](../runs/sr_mixed/sr_evaluation/summary.json), [chi tiết](../runs/sr_mixed/sr_evaluation/details.csv), [ảnh so sánh](../runs/sr_mixed/sr_evaluation/contact_sheet.png).
- [sr_mixed_seed237: summary](../runs/sr_mixed_seed237/sr_evaluation/summary.json), [chi tiết](../runs/sr_mixed_seed237/sr_evaluation/details.csv), [ảnh so sánh](../runs/sr_mixed_seed237/sr_evaluation/contact_sheet.png).
- [sr_joint_mixed: summary](../runs/sr_joint_mixed/sr_evaluation/summary.json), [chi tiết](../runs/sr_joint_mixed/sr_evaluation/details.csv), [ảnh so sánh](../runs/sr_joint_mixed/sr_evaluation/contact_sheet.png).
