# Báo cáo thực nghiệm: Đọc chỉ số công tơ từ ảnh suy giảm kết hợp lịch sử

**Ngày báo cáo: 17/10/2026**

## 1. Bài toán và phương pháp

Bài toán là nhận dạng dãy số công tơ cơ khi ảnh có độ phân giải thấp, mờ, thiếu sáng, lóa hoặc che khuất. Đầu vào là vùng dãy số đã crop; đầu ra là chỉ số đọc và phân phối xác suất. Lịch sử ghi số được dùng để hỗ trợ nhận dạng, với trọng số thay đổi theo mức phù hợp giữa ảnh và lịch sử.

Pipeline đề xuất: **SR ×2 → OCR → gộp 5 frame → learned soft history gate → chỉ số công tơ**. SR tăng kích thước ảnh từ 24×96 lên 48×192. OCR sử dụng CNN–BiLSTM; SR và OCR được huấn luyện cùng nhau với EMA teacher. Gate CatBoost nhận 89 đặc trưng về độ chắc của OCR, lịch sử tiêu thụ và các chữ số đang cạnh tranh, rồi sinh trọng số liên tục g ∈ [0; 0,75]:

**P_final = (1 − g) P_image + g P_image+history.**

Khi lịch sử ít phù hợp, ảnh hưởng của history giảm; khi thiếu lịch sử, g = 0. Trong thí nghiệm gate, SR và OCR được giữ cố định.

## 2. Dữ liệu đã xây dựng

- **Ảnh render:** sinh dãy 6 bánh số với biến đổi font, màu nền và trạng thái chuyển số; tạo 6 mức suy giảm từ sạch đến nặng, gồm phối cảnh, lóa, bụi/che khuất, mất nét, motion blur, thiếu sáng và nén JPEG. Mỗi mẫu có burst 5 frame mô phỏng.
- **Ảnh ghép glyph thật:** từ 22.286 ảnh chữ số của dbortnik/digitsDataset, giữ 20.616 glyph sau bước tách nguồn và tạo vùng đệm. Ghép thành 5.120 dãy 6 số: 4.096 train, 512 validation, 512 test. OCR được fine-tune trên 4.096 ảnh render và 4.096 ảnh ghép glyph.
- **Ảnh chụp thật:** chuẩn hóa 96 ảnh đồng hồ nước yamaton và 22 crop Quanhui để đánh giá OCR một frame.
- **Lịch sử mô phỏng:** tạo chỉ số tích lũy theo tháng, gắn với ảnh mang đúng chỉ số hiện tại. Các tình huống gồm lịch sử sạch, thiếu kỳ, sai chữ số, thay công tơ, nhầm phòng, lịch sử cũ và thay đổi mức tiêu thụ. Bộ train gate cuối có **25.553 biến thể history từ 7.168 phòng**, validation gồm **2.048 phòng mới**. Đợt xác nhận có **8.192 phòng test** và **4.096 phòng stress** với lỗi nước không khớp, nhiều lỗi ghi số, lịch sử phòng khác có chỉ số gần nhau và thay đổi trạng thái sử dụng.

Các tập được tách theo phòng/nguồn ảnh. Model, trọng số gate và rule được khóa trước khi sinh dữ liệu xác nhận. Ảnh chụp thật dùng để kiểm tra OCR; thí nghiệm ảnh kết hợp history dùng dữ liệu mô phỏng.

## 3. Các baseline đã so sánh

- **Nhận dạng và phục hồi ảnh:** EasyOCR; CNN–BiLSTM trực tiếp; Wiener; Richardson–Lucy; U-Net có/không GAN; Bicubic; Real-ESRGAN pretrained; RRDB SR ×2 có/không GAN; joint SR–OCR với EMA teacher.
- **Xử lý nhiều frame:** chọn frame nét nhất; gộp ảnh mean/median; bỏ phiếu từng chữ số; gộp xác suất/logit; trọng số theo độ nét hoặc confidence; ensemble và routing giữa các pipeline. Đồng thời thử CLAHE và unsharp.
- **Kết hợp lịch sử:** image-only; cửa sổ chỉ số đơn điệu; prior tiêu thụ; hard gate theo rule; soft gate theo rule; learned gate tuyến tính, MLP và CatBoost. Lượt tối ưu gate so sánh 15 mô hình boosted, 4 mô hình neural và 3 ensemble; rule được tìm trên 1.050 cấu hình validation.

## 4. Kết quả chính

**Nhận dạng ảnh:** chấm đúng toàn bộ chuỗi 6 số trên 1.536 trường hợp glyph và 768 trường hợp render, tương ứng 256 và 128 dãy số ở 6 mức suy giảm.

| Phương pháp | Glyph ghép | Ảnh render |
|---|---:|---:|
| Bicubic + OCR, 1 frame | 68,55% | 72,14% |
| Bicubic + OCR, 5 frame | 71,68% | 77,60% |
| SR không GAN + OCR cố định, 5 frame | 76,50% | 80,08% |
| SR có GAN + OCR cố định, 5 frame | 76,76% | 79,69% |
| Joint SR–OCR + EMA, không GAN, 5 frame | 81,58% | 80,73% |
| Joint SR–OCR + EMA, có GAN, 5 frame | 81,38% | 80,21% |
| Ensemble hai pipeline OCR, 5 frame | 81,71% | 81,77% |

Trên 96 ảnh yamaton, Bicubic đạt 61,46%, Real-ESRGAN đạt 67,71%, SR không GAN với OCR cố định đạt 46,88%, joint student không GAN đạt 21,88%. Trên 22 crop Quanhui, Bicubic đạt 4,55% và joint student đạt 9,09%.

**Kết hợp history:** chấm đúng 5 bánh số nguyên; mỗi phòng là một trường hợp độc lập với một burst 5 frame.

| Phương pháp | Test: 8.192 phòng | Stress: 4.096 phòng |
|---|---:|---:|
| SR–OCR, không history | 83,78% | 83,11% |
| Soft gate theo rule ban đầu | 84,40% | 86,28% |
| Soft gate theo rule tune lại | 84,36% | 86,47% |
| Learned soft gate MLP phiên bản đầu | 84,56% | 86,33% |
| **Learned soft gate CatBoost** | **84,91%** | **86,62%** |

So với rule ban đầu, CatBoost tăng **0,51 điểm phần trăm** trên test và **0,34 điểm phần trăm** trên stress; khoảng tin cậy bootstrap 95% lần lượt là [0,34; 0,70] và [0,07; 0,61]. So với rule tune lại, mức tăng là 0,55 điểm trên test và 0,15 điểm trên stress; khoảng tin cậy của mức tăng ở stress chứa 0. Trên test, số ảnh vốn đọc đúng bị history sửa sai giảm từ **36 xuống 18**, còn số ảnh đọc sai được sửa đúng tăng từ **84 lên 111**.

## 5. Kết luận

Gộp nhiều frame và joint SR–OCR cải thiện nhận dạng trên dữ liệu render/glyph; GAN không tạo lợi thế nhất quán. Với bước kết hợp lịch sử, **learned soft gate CatBoost** cho độ chính xác cao nhất trong đợt xác nhận và giảm lỗi can thiệp vào kết quả OCR đúng. Phương pháp được chọn là **SR–OCR + EMA + gộp 5 frame + learned soft history gate**. Hướng tiếp theo là thu thập ảnh công tơ gắn với sổ ghi số thực tế và đánh giá cơ chế yêu cầu chụp lại.

Nguồn dữ liệu: [dbortnik/digitsDataset](https://github.com/dbortnik/digitsDataset), [yamaton/water-meter-reading](https://github.com/yamaton/water-meter-reading), [QuanhuiZhao/water-datasets](https://github.com/QuanhuiZhao/water-datasets).
