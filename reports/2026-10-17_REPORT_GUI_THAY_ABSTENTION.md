# Đọc chỉ số công tơ từ ảnh suy giảm kết hợp lịch sử

**Báo cáo thực nghiệm · 17/10/2026**

## 1. Bài toán và pipeline đề xuất

Nhận dạng chỉ số công tơ cơ từ ảnh độ phân giải thấp, mờ, thiếu sáng, lóa hoặc che khuất. Đầu vào là vùng dãy số đã crop. Lịch sử ghi số hỗ trợ OCR thông qua một trọng số học được, thay đổi theo độ phù hợp giữa ảnh và history.

![Hình 1. Pipeline suy luận, vẽ bằng draw.io; đường nét đứt biểu diễn đầu vào đặc trưng cho gate.](../artifacts/report/pipeline.png)

**Nhánh ảnh:** RRDB SR không GAN tăng kích thước 24×96 lên 48×192; CNN–BiLSTM nhận dạng từng bánh số; tổng logit của 5 frame được hiệu chỉnh bằng temperature. SR–OCR được huấn luyện cùng nhau với EMA teacher.

**Nhánh lịch sử:** mô hình tiêu thụ tạo prior từ chỉ số các kỳ và lượng nước. Gate CatBoost dùng 89 đặc trưng về độ chắc OCR, mức đồng thuận giữa frame, độ cũ/bất thường của history và các chữ số cạnh tranh. Gate sinh trọng số liên tục g ∈ [0; 0,75]:

**P_final = (1 − g) P_image + g P_image+history.**

Thiếu history thì g = 0. Khi ảnh và prior ít đồng thuận, ảnh hưởng thực tế của history giảm qua cả gate và thành phần ngoại lệ của prior. Kết quả là chỉ số MAP cùng confidence. Trong thí nghiệm gate, SR và OCR được giữ cố định.

Nguồn sơ đồ chỉnh sửa được: **reports/2026-10-17_PIPELINE_CONGTODIEN.drawio**, gồm trang pipeline suy luận và trang tạo ảnh suy giảm.

<!-- pagebreak -->

## 2. Dữ liệu: ảnh gốc, crop và dữ liệu tạo thêm

![Hình 2. Mẫu của từng nguồn. GT là chuỗi nhãn; roll là mức chuyển bánh số. Glyph chụp thật được ghép thành dãy; ảnh yamaton và Quanhui được crop từ nguồn.](../artifacts/report/datasets.png)

| Nguồn | Quy mô và cách sử dụng |
|---|---|
| Render công tơ | Sinh dãy 6 bánh số, thay font/nền/màu và trạng thái chuyển số. OCR dùng 4.096 ảnh render train. |
| dbortnik/digitsDataset | 22.286 glyph gốc; giữ 20.616 sau tách nguồn và tạo vùng đệm. Ghép 4.096/512/512 dãy train/val/test, mỗi dãy 6 số. |
| yamaton | 96 ảnh đồng hồ nước; crop 6 bánh chuyển động, bỏ số 0 in cố định. Test L0 và attack L1–L5; xem mục 6–7. |
| Quanhui | 22 crop được kiểm tra trực quan, chấm 5 bánh số nguyên. Test L0 và attack L1–L5; xem mục 6–7. |

**History tạo thêm:** mô phỏng chỉ số tích lũy theo tháng, gắn ảnh với đúng chỉ số hiện tại. Train gate có **25.553 history variants từ 7.168 phòng**; validation có **2.048 phòng mới**. Các ca gồm sạch, thiếu kỳ, sai số, thay công tơ, nhầm phòng, quá cũ, thay đổi tiêu thụ và lệch dần chỉ số. Đợt xác nhận dùng 8.192 phòng test và 4.096 phòng stress độc lập. Trong thí nghiệm xác nhận gate ở mục 5, ảnh, burst và lịch sử đều được mô phỏng.

<!-- pagebreak -->

## 3. Attack ảnh: áp dụng phép nào và mạnh đến đâu?

Attack trong báo cáo là chuỗi suy giảm mô phỏng quá trình chụp bằng camera. Mỗi ảnh chọn một tập phép, áp dụng đúng thứ tự: phối cảnh → lóa/bụi → blur → thiếu sáng → camera/JPEG → căn lại phối cảnh → downsample ×2.

![Hình 3. Tách riêng 7 phép attack trên cùng ảnh GT 124578: sạch, L1, L3 và L5. Ảnh ở đây là 48×192 trước downsample; tham số lấy trực tiếp từ code thí nghiệm.](../artifacts/report/attacks_by_type.png)

| Phép suy giảm | Cách thực hiện và tham số chính ở ảnh cao 48 px |
|---|---|
| Phối cảnh | Thu nhỏ, nghiêng, xoay rồi căn lại có sai số. L1/L3/L5: scale 0,90–0,92 / 0,70–0,76 / 0,50–0,60; góc xoay tối đa ±2° / ±6° / ±10°. |
| Lóa | Thêm đốm sáng Gaussian và lớp phản xạ; biên độ, kích thước và số đốm tăng theo mức. |
| Bụi/che khuất | Hạt bụi, giọt nước gây khúc xạ cục bộ, dây tối cắt qua dãy số. L5 có thể sinh 0–5 giọt và 0–3 dây. |
| Defocus | Tích chập kernel đĩa. Bán kính L1/L3/L5: 0,47–0,68 / 1,42–2,03 / 2,36–3,38 px. |
| Motion blur | Kernel đường theo hướng ngẫu nhiên. Độ dài L1/L3/L5: khoảng 3–4 / 6–8 / 9–13 px. |
| Thiếu sáng | Gamma/exposure, nhiễu Poisson–Gaussian và auto-gain. Độ lệch chuẩn Gaussian L1/L3/L5: 0,006 / 0,018 / 0,030 trên miền [0;1]. |
| Camera/JPEG | Lệch cân bằng trắng, giảm/tăng kích thước, oversharpen và JPEG. Quality L1/L3/L5: 70–80 / 40–50 / 10–20. |

L0 giữ ảnh sạch; L1–L5 tăng cường độ tham số. Tập phép được lấy mẫu theo seed, nên mỗi ảnh có một tổ hợp suy giảm khác nhau.

<!-- pagebreak -->

## 4. Từ ảnh sạch đến LR và burst 5 frame

![Hình 4. Trên: cùng ảnh qua L0–L5 sau downsample. Giữa: 5 frame cùng một chỉ số ở L4. Dưới: ảnh sạch, ảnh sau attack và ảnh LR đầu vào. Các ô được phóng lớn để nhìn pixel.](../artifacts/report/levels_burst.png)

Các frame dùng chung ảnh, nhãn và seed của lóa/bụi/hình học. Blur, noise và JPEG thay đổi theo frame; phối cảnh có thêm rung nhỏ. Gộp logit giúp tận dụng chữ số rõ ở các frame khác nhau.

![Hình 5. Quy trình áp dụng trên hai nguồn train: render và glyph ghép. Bicubic là phép nội suy đối chứng; SR học phục hồi từ cùng LR.](../artifacts/report/source_processing.png)

Ảnh render/glyph dùng attack rồi downsample để tạo cặp HR–LR. Test ảnh chụp thật gồm L0 gốc và attack trực tiếp crop nguồn trước resize; đánh giá 1 frame và burst 5 frame mô phỏng cho attack phối hợp (mục 6–7). Mỗi baseline nhận cùng đầu vào tương ứng.

<!-- pagebreak -->

## 5. Baseline đã so sánh và kết quả

- **Ảnh:** EasyOCR; CNN–BiLSTM; Wiener/Richardson–Lucy; U-Net có/không GAN; Bicubic; Real-ESRGAN; RRDB SR có/không GAN; joint SR–OCR + EMA; CLAHE/unsharp.
- **Nhiều frame:** chọn frame nét nhất; mean/median ảnh; vote chữ số; gộp xác suất/logit; trọng số theo độ nét/confidence; ensemble/routing.
- **History:** image-only; cửa sổ đơn điệu; prior tiêu thụ; hard/soft rule; learned gate tuyến tính, MLP, CatBoost. Lượt tối ưu so sánh 15 boosted model, 4 neural model và 3 ensemble; rule được tune trên 1.050 cấu hình validation.

**Ảnh suy giảm:** exact match toàn chuỗi 6 số, trên 256 dãy glyph và 128 dãy render, mỗi dãy ở 6 mức (1.536 và 768 trường hợp).

| Phương pháp | Glyph ghép | Render |
|---|---:|---:|
| Bicubic + OCR, 1 frame | 68,55% | 72,14% |
| Bicubic + OCR, 5 frame | 71,68% | 77,60% |
| SR không GAN + OCR cố định, 5 frame | 76,50% | 80,08% |
| SR có GAN + OCR cố định, 5 frame | 76,76% | 79,69% |
| Joint SR–OCR + EMA, không GAN, 5 frame | 81,58% | 80,73% |
| Joint SR–OCR + EMA, có GAN, 5 frame | 81,38% | 80,21% |
| Ensemble OCR, 5 frame | 81,71% | 81,77% |

**Ảnh thật gốc, chưa thêm attack (L0):** trên yamaton, Bicubic đạt 61,46%, Real-ESRGAN 67,71%, SR không GAN + OCR cố định 46,88%, joint student không GAN 21,88%. Trên Quanhui, Bicubic đạt 4,55% và joint student 9,09%.

**Ảnh + history mô phỏng:** chấm đúng 5 bánh số nguyên. Model/rule và cỡ mẫu được khóa trước khi sinh dữ liệu xác nhận mới.

| Phương pháp | Test: 8.192 phòng | Stress: 4.096 phòng |
|---|---:|---:|
| SR–OCR, không history | 83,78% | 83,11% |
| Soft rule ban đầu | 84,40% | 86,28% |
| Soft rule tune lại | 84,36% | 86,47% |
| Learned soft gate MLP phiên bản đầu | 84,56% | 86,33% |
| **Learned soft gate CatBoost** | **84,91%** | **86,62%** |

CatBoost tăng 0,51 và 0,34 điểm phần trăm so với rule ban đầu; khoảng tin cậy 95% lần lượt [0,34; 0,70] và [0,07; 0,61]. So với rule tune lại, mức tăng ở stress là 0,15 điểm, khoảng tin cậy chứa 0. Trên test, CatBoost giảm lỗi history sửa ảnh đúng thành sai từ 36 xuống 18, đồng thời sửa đúng 111 ảnh thay vì 84.

**Kết luận:** chọn SR–OCR + EMA + gộp 5 frame + learned soft history gate. Multi-frame/joint training cải thiện OCR trên ảnh render/glyph; GAN không có lợi thế nhất quán. Bước tiếp theo là ảnh công tơ kèm sổ ghi số thực tế và đánh giá quyết định chụp lại.

Nguồn ảnh: [dbortnik/digitsDataset](https://github.com/dbortnik/digitsDataset), [yamaton/water-meter-reading](https://github.com/yamaton/water-meter-reading), [QuanhuiZhao/water-datasets](https://github.com/QuanhuiZhao/water-datasets). Các hình attack được tạo bằng code dự án; seed và nguồn ảnh lưu trong artifacts/report/figures_provenance.json.

<!-- real-attacks:start -->
<!-- pagebreak -->

## 6. Attack trực tiếp trên yamaton và Quanhui

**118 ảnh chụp thật:** 96 yamaton và 22 Quanhui. Mỗi crop được áp dụng 7 phép riêng và 1 tổ hợp ở L1–L5, cộng L0 gốc: **4.838 trường hợp** (3.936 yamaton, 902 Quanhui). Attack chạy ở kích thước crop nguồn, sau đó resize/pad về LR 24×96. Kích thước blur và vật che tỷ lệ với chiều cao crop; thứ tự phép giữ như mục 3. Nhãn giữ nguyên 6 số yamaton và 5 số Quanhui, gồm cả số 0 đầu.

![Hình 6. Attack trên cùng crop chụp thật của từng bộ: L0, L3 và L5 cho từng phép; hai hàng cuối là đầu vào LR phối hợp L0–L5. Đây là các file PNG thực tế dùng trong đánh giá.](../artifacts/report/real_attacks_by_type.png)

Mỗi baseline nhận cùng ảnh. Các model và temperature từ validation cũ được giữ cố định. Tổ hợp attack được chạy thêm 5 frame mô phỏng từ cùng crop; mỗi nguồn vẫn có một ảnh chụp gốc. Mục 6–7 đánh giá riêng nhánh ảnh; history trên cùng nguồn ảnh được bổ sung ở mục 8.

<!-- pagebreak -->

## 7. Kết quả trên ảnh chụp thật sau attack

**Exact match toàn chuỗi.** YA = yamaton, QH = Quanhui. Cột L0 dùng ảnh gốc; cột attack là trung bình trên 8 kiểu × 5 mức, tương ứng 3.840 và 880 trường hợp, mỗi phương pháp dùng 1 frame.

| Phương pháp, 1 frame | YA L0 | QH L0 | YA attack | QH attack |
|---|---:|---:|---:|---:|
| Bicubic + OCR | 61,46% | 4,55% | 48,80% | 5,68% |
| CLAHE + OCR | 54,17% | 9,09% | 44,30% | 6,02% |
| Unsharp + OCR | 58,33% | 4,55% | 44,45% | 5,00% |
| Real-ESRGAN + OCR | 67,71% | 4,55% | 50,60% | 5,80% |
| SR không GAN + OCR | 46,88% | 4,55% | 40,00% | 3,86% |
| SR có GAN + OCR | 51,04% | 4,55% | 40,70% | 3,75% |
| Joint SR–OCR, không GAN | 21,88% | 9,09% | 16,22% | 4,66% |
| Joint SR–OCR, có GAN | 37,50% | 9,09% | 27,27% | 4,77% |

![Hình 7. Exact match theo L0–L5 khi phối hợp attack; đường đứt dùng 5 frame mô phỏng.](../artifacts/report/real_attacks_results.png)

yamaton: **Real-ESRGAN + OCR** cao nhất trên trung bình 8 kiểu attack × L1–L5, đạt **50,60%**. quanhui: **CLAHE + OCR** cao nhất trên trung bình 8 kiểu attack × L1–L5, đạt **6,02%**.

**Gộp 5 frame với Joint SR–OCR không GAN**, trung bình tổ hợp L0–L5: yamaton 14,06% → 16,32%; quanhui 3,79% → 4,55%.

Đợt chạy gồm **44.368 dự đoán**. Toàn bộ 944 dự đoán L0 của 8 baseline khớp lượt test ảnh gốc trước đó. File kết quả: runs/real_attacks/details.csv; summary.json; verification.json. Seed, kế hoạch attack, đường dẫn ảnh và checksum lưu trong data/processed/real_attacks/manifest.jsonl.
<!-- real-attacks:end -->

<!-- real-history:start -->
<!-- pagebreak -->

## 8. Ảnh chụp thật + history mô phỏng

Ghép **2.832 history** vào 118 ảnh thật (12 tình huống × 2 seed/ảnh), dùng lại qua **L0–L5 phối hợp attack**. Mỗi cặp chạy 1/5 frame và hai nhánh ảnh: Joint SR–OCR không GAN, Real-ESRGAN. Tổng **339.840 dự đoán**. History được sinh theo nhãn hiện tại; đầu vào gate chỉ có quá khứ và bằng chứng OCR. Các biến thể dùng chung 118 ảnh nguồn.

Giữ nguyên gate CatBoost, rule và calibration validation cũ; không train/tune bằng ảnh thật. Quanhui chấm đủ 5 số, yamaton đủ 6 số. Với yamaton, feature tổng thể và fusion dùng cả 6 số; 5 nhóm feature vị trí cuối được ánh xạ vào gate đã học.

**Exact match toàn chuỗi, trung bình L0–L5; 5 frame mô phỏng.** YA = yamaton, QH = Quanhui; Joint = Joint SR–OCR, Real = Real-ESRGAN.

| History policy, 5 frame | Joint YA | Joint QH | Real YA | Real QH |
|---|---:|---:|---:|---:|
| Không history | 16,32% | 4,55% | 46,88% | 5,30% |
| Luôn dùng history | 33,33% | 13,73% | 39,33% | 18,50% |
| Soft rule ban đầu | 26,60% | 6,69% | 50,80% | 8,84% |
| Soft rule tune cũ | 28,43% | 7,48% | 50,35% | 11,77% |
| Learned soft gate | 33,85% | 11,02% | 51,69% | 16,60% |

![Hình 8. Hai history mô phỏng cho cùng ảnh thật: đối chiếu OCR, rule và learned gate. g là trọng số gate; trọng số history thực tế còn phụ thuộc mức khớp ảnh–prior.](../artifacts/report/real_history_examples.png)

Joint SR–OCR / yamaton: learned tăng 5,42 điểm % so với rule tune cũ; Joint SR–OCR / quanhui: learned tăng 3,54 điểm % so với rule tune cũ; Real-ESRGAN / yamaton: learned tăng 1,34 điểm % so với rule tune cũ; Real-ESRGAN / quanhui: learned tăng 4,83 điểm % so với rule tune cũ.

12 tình huống: sạch, thiếu kỳ, sai một số, thay công tơ, không history, nhầm công tơ, quá cũ, đổi tiêu thụ, lệch sổ, lệch dần, nhầm công tơ có chỉ số gần và nhiều lỗi ghi số. Lịch sử và burst là mô phỏng; nguồn ảnh là crop chụp thật. Chi tiết từng dự đoán và từng tình huống: runs/real_history/details.csv và summary.csv.
<!-- real-history:end -->

<!-- fine-tune:start -->
<!-- pagebreak -->

## 9. Fine-tune Real-ESRGAN với tập nhỏ

Train **768 dãy** (512 ghép glyph chụp thật + 256 render), validation 192 dãy, 3 epoch. Giữ nguyên 23 RRDB và OCR; học **112.515 / 16.703.171 tham số SR** ở 4 lớp dựng ảnh cuối. Không dùng yamaton/Quanhui để train hoặc chọn epoch. Mỗi nhánh cùng trọng số khởi tạo, batch, learning rate 2e-5 và dữ liệu.

**Nhánh L1:** loss tái tạo. **Nhánh OCR-guided:** L1 + 0,1 CE + 0,05 KL từ OCR target + 0,25 loss giữ gần ảnh pretrained. Đây là fine-tune generator, không train lại discriminator GAN. Validation exact của nhánh OCR-guided tăng 70,83% → 75,52%; chọn epoch 2 bằng validation.

**Ảnh thật, 1 frame:** cột attack gộp 8 kiểu × L1–L5; giữ nguyên 4.838 case của mục 6–7.

| SR model, 1 frame | YA L0 | QH L0 | YA attack | QH attack |
|---|---:|---:|---:|---:|
| Pretrained gốc | 67,71% | 4,55% | 50,60% | 5,80% |
| Fine-tune L1 | 69,79% | 4,55% | 51,88% | 4,89% |
| Fine-tune L1 + OCR | 68,75% | 4,55% | 51,48% | 4,89% |

![Hình 9. Cùng LR ở phối hợp L3: pretrained, fine-tune L1 và fine-tune có OCR. Chọn cố định ảnh đầu của mỗi bộ; dòng OCR là dự đoán 1 frame.](../artifacts/report/realesrgan_finetune_examples.png)

**Cộng history:** giữ nguyên 2.832 history và gate; đánh giá trên phối hợp L0–L5. Ba SR được calibration trên cùng 192 validation. Bảng dưới dùng 5 frame mô phỏng; ảnh = không history, gate = learned soft gate.

| SR + history, 5 frame | YA ảnh | YA gate | QH ảnh | QH gate |
|---|---:|---:|---:|---:|
| Pretrained gốc | 46,88% | 51,76% | 5,30% | 16,54% |
| Fine-tune L1 | 47,05% | 52,20% | 4,55% | 11,74% |
| Fine-tune L1 + OCR | 47,57% | 52,21% | 4,55% | 12,72% |

yamaton: OCR-guided tăng 0,89 điểm % so pretrained; quanhui: OCR-guided giảm 0,91 điểm % so pretrained. Kết quả đầy đủ gồm 16.638 dự đoán nhánh ảnh và 509.760 dự đoán với history, lưu tại runs/realesrgan_finetune/. Fine-tune là ablation thích nghi SR; phần fusion/gate học mức ảnh hưởng của history là phương pháp đề xuất.
<!-- fine-tune:end -->

<!-- quanhui-alignment:start -->
<!-- pagebreak -->

## 10. Ablation crop và alignment trên Quanhui

Giữ nguyên **22 ảnh, nhãn, OCR và SR**; không train hay tune temperature bằng ảnh thật. Đánh dấu biên cửa sổ và 5 bánh số bằng mắt trước khi chạy ablation, giữ vùng bánh đang chuyển. So sánh 6 biến thể: crop cũ; crop sát; homography cả dãy; warp từng bánh về cùng độ rộng; thêm ảnh xám; thêm đầu vào/OCR 5 slot. Bốn biến thể hình học đầu vẫn dùng 5 slot nội dung + slot nền như pipeline cũ. Biến thể 5 slot chỉ đổi adaptive pooling và chiều rộng nội dung, trọng số OCR giữ nguyên.

**L0 chưa thêm attack: số ảnh đúng cả 5 chữ số / 22.** “Crop trực tiếp” bỏ bước LR/SR, resize crop nguồn về đầu vào OCR; không phải HR sạch.

| Đầu vào, L0 / 1 frame | Bicubic | Real-ESRGAN | FT có OCR | Crop trực tiếp |
|---|---:|---:|---:|---:|
| Crop cũ | 1/22 | 1/22 | 1/22 | 2/22 |
| Crop sát vùng bánh số | 1/22 | 3/22 | 2/22 | 1/22 |
| Căn thẳng cả dãy | 1/22 | 2/22 | 2/22 | 1/22 |
| Căn riêng 5 bánh | 1/22 | 3/22 | 2/22 | 1/22 |
| Căn 5 bánh + ảnh xám | 1/22 | 3/22 | 3/22 | 1/22 |
| Căn 5 bánh + OCR 5 slot | 1/22 | 4/22 | 3/22 | 1/22 |

![Hình 10. Cùng ảnh nguồn và model Real-ESRGAN, thay crop/alignment; nhãn và dự đoán 1 frame hiển thị bên dưới.](../artifacts/report/quanhui_alignment_examples.png)

**Real-ESRGAN / L0:** Crop cũ: **58,18%** từng số, số đầu sai **17/22**; Căn thẳng cả dãy: **58,18%** từng số, số đầu sai **14/22**; Căn riêng 5 bánh: **57,27%** từng số, số đầu sai **14/22**; Căn 5 bánh + OCR 5 slot: **65,45%** từng số, số đầu sai **11/22**.

| Real-ESRGAN, phối hợp L0–L5 | 1 frame | 5 frame |
|---|---:|---:|
| Crop cũ | 4,55% | 5,30% |
| Crop sát vùng bánh số | 8,33% | 4,55% |
| Căn thẳng cả dãy | 3,79% | 4,55% |
| Căn riêng 5 bánh | 6,82% | 8,33% |
| Căn 5 bánh + ảnh xám | 5,30% | 6,82% |
| Căn 5 bánh + OCR 5 slot | 8,33% | 8,33% |

**Nhận xét:** Căn từng bánh: đúng 1/22 → 3/22; đổi thêm pooling 5 slot: 4/22. Hình học đầu vào đóng góp vào lỗi OCR của crop cũ. Cách ánh xạ ảnh 5 bánh vào OCR 6 slot cũng ảnh hưởng kết quả. Sau adapter 5 slot vẫn sai 18/22 chuỗi và số đầu sai 11/22; hình học chưa giải thích hết lỗi chuyển miền OCR. Kết quả là chẩn đoán với hình học thủ công, chưa phải detector/segmenter tự động.

Đợt chạy gồm **9.504 dự đoán** trên 22 nguồn × 6 mức × 6 biến thể × 6 nhánh × 1/5 frame; 5 frame là burst mô phỏng. Cả 1.320 dự đoán crop cũ của 5 nhánh khớp các lượt trước. Annotation, input PNG, checksum và kết quả từng chữ số: data/metadata/quanhui_alignment.json; runs/quanhui_alignment/.
<!-- quanhui-alignment:end -->

<!-- history-abstention:start -->
<!-- pagebreak -->

## 11. Abstain khi history không khớp ảnh

**Hai quyết định riêng:** (1) bỏ history nếu trọng số ảnh hưởng thực tế **w_history < 0,01**, quay về dự đoán/confidence image-only; (2) nếu confidence sau đó **< 0,95**, yêu cầu kiểm tra/chụp lại. Ngưỡng cố định, không fit lại model hay chọn ngưỡng theo kết quả test.

Đánh giá trên Real-ESRGAN pretrained, 5 frame mô phỏng, phối hợp L0–L5. Nhóm “nhầm/thay” gồm history lấy từ công tơ khác và history trước khi thay công tơ; đối chứng là history sạch. Dùng lại 118 ảnh crop thật và history mô phỏng của mục 9, **chưa áp dụng geometry mới ở mục 10**. Các ca dùng chung ảnh nguồn.

| Phát hiện/bỏ history, pretrained | yamaton | Quanhui |
|---|---:|---:|
| Số ca history nhầm/thay đồng hồ | 2304 | 528 |
| Rule: bỏ history | 80,03% | 60,23% |
| Learned + fallback: bỏ history | 90,36% | 78,79% |
| Riêng raw gate g < 1% | 30,16% | 20,27% |
| History sạch bị bỏ (learned + fallback) | 1,65% | 12,12% |
| AUROC: nhầm/thay so với sạch | 0,952 | 0,901 |
| Ảnh đúng bị history sửa sai: luôn dùng | 75 | 0 |
| Ảnh đúng bị history sửa sai: rule | 7 | 0 |
| Ảnh đúng bị history sửa sai: learned + abstain | 4 | 0 |

**Phân biệt gate và fallback:** g là đầu ra learned gate, không phải xác suất history sai. Trọng số thực tế w_history = g × 0,98Z / (0,02 × 10^(-n) + 0,98Z), với Z là mức đồng thuận OCR–prior và n là số bánh. History có thể bị vô hiệu hóa do cả g thấp hoặc prior gần như không khớp ảnh; tỷ lệ bỏ history trên đây đo toàn bộ cơ chế.

![Hình 11. Một ảnh đúng bị always-history sửa sai; abstain history giữ lại số từ ảnh. Quyết định chụp lại tiếp tục phụ thuộc confidence của ảnh.](../artifacts/report/history_abstention_example.png)

| Quyết định đọc số trên history nhầm/thay | yamaton | Quanhui |
|---|---:|---:|
| Yêu cầu kiểm tra/chụp lại | 2304/2304 | 524/528 |
| Cho qua ngưỡng confidence 95% | 0/2304 | 4/528 |
| Số đọc sai trong nhóm cho qua | Không có mẫu cho qua | 0/4 |

Ngưỡng confidence 95% cho coverage rất thấp trên ảnh thật; số ca sai được cho qua thấp đi kèm nhiều yêu cầu kiểm tra/chụp lại. “Bỏ history” không đồng nghĩa “không đọc được số”, và history bị bỏ không đảm bảo OCR ảnh đúng.

Kết quả chi tiết có thêm nhánh fine-tune có OCR, từng tình huống, rule/always-history, phân nhóm ảnh nằm ngoài cửa sổ history và độ nhạy ở ngưỡng w = 1%/5%/10%/25%: runs/history_abstention/. Không dùng nhãn scenario hay ground truth trong quyết định abstain.
<!-- history-abstention:end -->
