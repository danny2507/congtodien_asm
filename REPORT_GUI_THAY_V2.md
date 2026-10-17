# BÁO CÁO GỬI THẦY V2

**Đọc chỉ số công tơ từ ảnh suy giảm kết hợp lịch sử ghi số**

**Ngày 18/10/2026**

## 1. Tổng quan

Bài toán là nhận dạng dãy số công tơ cơ khi ảnh bị mờ, thiếu sáng, lóa hoặc có độ phân giải thấp. Hướng tiếp cận kết hợp phục hồi ảnh, OCR và lịch sử ghi số; một gate học được điều chỉnh mức sử dụng lịch sử theo bằng chứng từ ảnh. Đầu vào ảnh là vùng dãy số đã crop. Báo cáo trình bày dữ liệu, quy trình mô phỏng, phương pháp so sánh và kết quả thực nghiệm.

## 2. Dữ liệu ảnh

### 2.1. Nguồn dữ liệu và vai trò

| Nguồn | Quy mô và cách sử dụng |
|---|---|
| Render công tơ | Sinh dãy 6 bánh số, thay font, nền, màu và trạng thái chuyển số. Dùng 4.096 ảnh render để train OCR. |
| dbortnik/digitsDataset | 22.286 glyph chụp thật; giữ 20.616 glyph sau tách nguồn và vùng đệm. Ghép thành 4.096/512/512 dãy train/validation/test, mỗi dãy 6 số. |
| yamaton | 96 ảnh đồng hồ nước từ cùng camera. Crop 6 bánh số chuyển động, bỏ số 0 in cố định. Dùng toàn bộ để test chuyển nguồn. |
| Quanhui | 22 crop đã kiểm tra trực quan, chấm 5 bánh số nguyên. Dùng toàn bộ để test chuyển nguồn và ablation hình học. |

![Hình 1. Mẫu của từng nguồn: ảnh render, dãy ghép từ glyph chụp thật, crop yamaton và crop Quanhui. GT là chuỗi nhãn; roll biểu diễn mức chuyển bánh số.](artifacts/report/datasets.png)

Glyph chia theo block nguồn trước khi ghép, có vùng đệm và kiểm tra trùng pixel. Nhãn giữ số 0 đầu; yamaton chấm 6 số, Quanhui chấm 5 số. Hai nguồn ảnh thật chỉ dùng ở test.

<!-- pagebreak -->

## 3. Mô phỏng suy giảm ảnh

### 3.1. Phạm vi và mục đích

Attack mô phỏng các sai lệch trong quá trình chụp: góc nhìn, phản xạ, vật che, mất nét, rung máy, thiếu sáng và xử lý camera. Mục tiêu là đo mức giảm chất lượng đọc số theo từng dạng suy giảm, kiểm tra khả năng phục hồi bằng SR và lợi ích khi kết hợp nhiều frame. Nhãn dãy số được giữ nguyên trong quá trình tạo ảnh.

### 3.2. Các phép suy giảm và mức cường độ

L0 là đầu vào sạch theo từng nguồn; L1–L5 tăng cường độ tham số. Mỗi kế hoạch chọn một tập phép và áp dụng theo thứ tự: **phối cảnh → lóa/bụi → blur → thiếu sáng → camera/JPEG → căn lại phối cảnh → downsample ×2**.

![Hình 2. Bảy phép suy giảm riêng trên cùng ảnh GT 124578 ở L1, L3 và L5. Các ô là ảnh 48×192 trước downsample; tham số lấy từ code thí nghiệm.](artifacts/report/attacks_by_type.png)

| Phép suy giảm | Cách tạo và tham số tiêu biểu ở ảnh cao 48 px |
|---|---|
| Phối cảnh | Thu nhỏ, nghiêng, xoay rồi căn lại có sai số. Scale L1/L3/L5: 0,90–0,92 / 0,70–0,76 / 0,50–0,60; xoay tối đa ±2° / ±6° / ±10°. |
| Lóa | Cộng đốm sáng Gaussian và lớp phản xạ; tăng biên độ, kích thước và số đốm theo mức. |
| Bụi/che khuất | Thêm hạt bụi, giọt nước gây khúc xạ cục bộ và dây tối cắt qua dãy số. L5 có thể sinh 0–5 giọt và 0–3 dây. |
| Defocus | Tích chập kernel đĩa. Bán kính L1/L3/L5: 0,47–0,68 / 1,42–2,03 / 2,36–3,38 px. |
| Motion blur | Tích chập kernel đường theo hướng ngẫu nhiên. Độ dài L1/L3/L5: khoảng 3–4 / 6–8 / 9–13 px. |
| Thiếu sáng | Điều chỉnh gamma/exposure, thêm nhiễu Poisson–Gaussian và auto-gain. Độ lệch chuẩn Gaussian L1/L3/L5: 0,006 / 0,018 / 0,030 trên miền [0; 1]. |
| Camera/JPEG | Lệch cân bằng trắng, resize, oversharpen và nén JPEG. Quality L1/L3/L5: 70–80 / 40–50 / 10–20. |

<!-- pagebreak -->

### 3.3. Cặp HR–LR và chuỗi nhiều frame

Với ảnh render/glyph, giữ ảnh sạch 48×192 làm HR, áp dụng kế hoạch suy giảm rồi downsample về LR 24×96. Mỗi mẫu lưu kế hoạch attack và seed để các phương pháp nhận đúng cùng đầu vào.

![Hình 3. Cùng chỉ số qua L0–L5; burst 5 frame ở L4; và ba bước ảnh sạch → ảnh sau attack → ảnh LR. Các ô được phóng lớn để quan sát pixel.](artifacts/report/levels_burst.png)

Burst 5 frame dùng chung ảnh và nhãn. Lóa, bụi và hình học nền giữ seed chung; blur, noise và JPEG thay đổi theo frame, kèm rung hình học nhỏ. Đây là năm quan sát suy giảm tạo từ cùng ảnh nguồn.

![Hình 4. Tạo cặp HR–LR từ hai nguồn train: render và dãy ghép glyph thật. Bicubic nội suy cùng LR lên kích thước HR để làm đối chứng cho SR học được.](artifacts/report/source_processing.png)

<!-- pagebreak -->

### 3.4. Suy giảm trên ảnh chụp thật

Attack được áp dụng trực tiếp lên crop ở kích thước nguồn, sau đó resize/pad về 24×96. Kích thước blur và vật che được điều chỉnh theo chiều cao crop. Mỗi ảnh có **41 trường hợp**: L0 gốc; bảy phép riêng và một tổ hợp, mỗi loại ở L1–L5. Tổng cộng **4.838 trường hợp** từ 118 ảnh: 3.936 yamaton và 902 Quanhui.

![Hình 5. Các phép attack trên cùng crop chụp thật của từng bộ ở L0, L3 và L5; hai hàng cuối là LR phối hợp qua L0–L5. Các ô lấy từ đúng file PNG dùng để đánh giá.](artifacts/report/real_attacks_by_type.png)

Đánh giá từng phép dùng 1 frame; tổ hợp L0–L5 được so thêm với 5 frame mô phỏng. Ảnh chụp thật là tham chiếu nguồn, còn cặp HR–LR sạch cho train SR được tạo từ render/glyph.

<!-- pagebreak -->

## 4. Dữ liệu lịch sử mô phỏng

### 4.1. Mô hình chuỗi chỉ số

Mỗi history là dãy chỉ số tích lũy của **6–18 kỳ trước thời điểm đọc ảnh**. Hai quy trình được sử dụng:

- **Huấn luyện và xác nhận gate:** mô phỏng phòng có trạng thái đang ở/trống, chuyển trạng thái theo thời gian. Tiêu thụ khi đang ở lấy mẫu lognormal theo nhóm phòng, mùa và hệ số người thuê; khi trống dùng phân phối tiêu thụ thấp. Cộng dồn tạo chỉ số hiện tại, rồi render ảnh theo đúng chỉ số đó. Lượng nước và tháng được cung cấp như biến phụ trong quy trình mô phỏng này.
- **Ghép với ảnh thật:** lấy nhãn hiện tại r_T của ảnh làm điểm neo; sinh mức tiêu thụ dương cho các kỳ rồi cộng ngược để tạo các chỉ số quá khứ. Mức tiêu thụ nền nằm trong 8–220 đơn vị/kỳ, biến động lognormal; co chuỗi khi tổng tiêu thụ vượt r_T và lấy phần nguyên. Quy trình này dùng số đọc công tơ, với biến phụ nước/tháng để trống.

**Chỉ số quá khứ = floor(chỉ số hiện tại − tổng tiêu thụ từ kỳ kế tiếp đến hiện tại).** Sau khi sinh chuỗi nền, thêm sai lệch theo kịch bản. Seed được xác định từ nguồn ảnh, kịch bản và lần lặp. Tất cả phương pháp và mức attack dùng lại cùng history đã tạo.

### 4.2. Tình huống đối chứng và sai lệch

Bảng dưới mô tả **12 tình huống ghép với ảnh thật**. Mỗi ảnh có hai lần lặp cho từng tình huống: **118 × 12 × 2 = 2.832 history**.

| Tình huống | Cách tạo từ chuỗi nền |
|---|---|
| Sạch — clean | Giữ nguyên chuỗi tích lũy phù hợp với nhãn hiện tại. |
| Thiếu kỳ — missing | Xóa 1–2 kỳ cuối và thêm một vị trí quá khứ ngẫu nhiên. |
| Sai một chữ số — wrong_digit | Đổi một vị trí trong chỉ số ghi gần nhất sang chữ số khác. |
| Thay công tơ — replaced | Ghép ảnh hiện tại với chuỗi tích lũy sinh từ một chỉ số độc lập, đại diện history của công tơ trước. |
| Không history — none | Đặt danh sách chỉ số quá khứ rỗng. |
| Nhầm công tơ — unrelated_history | Lấy chuỗi tích lũy của một chỉ số độc lập khác. |
| History cũ — stale_history | Xóa 3–6 kỳ cuối để tăng khoảng cách tới lần ghi gần nhất. |
| Đổi tiêu thụ — usage_shift | Nhân tiêu thụ của kỳ mới nhất với hệ số 3–8 trước khi suy ngược chuỗi. |
| Lệch sổ — shifted_ledger | Cộng cùng một độ lệch ±50, ±200 hoặc ±700 vào chuỗi, chặn tại 0. |
| Lệch dần — gradual_drift | Tăng dần độ lệch qua từng kỳ; độ lệch cuối là ±300 hoặc ±800. |
| Nhầm công tơ gần — near_wrong_room | Dịch chuỗi trong khoảng −250 đến +250 đơn vị. |
| Nhiều lỗi ghi — multi_typo | Sửa 2–4 vị trí lịch sử với độ lệch ±50 hoặc ±500. |

Trong quy trình mô phỏng phòng, ca thay công tơ giữ sổ cũ và đưa chỉ số hiện tại về 0–300. Khi ghép ảnh thật có nhãn cố định, hai ca replaced/unrelated_history đều dùng chuỗi từ chỉ số độc lập như bảng trên. Trường tên kịch bản và chuỗi đúng phục vụ kiểm tra/chấm điểm; gate nhận history quan sát được và bằng chứng OCR.

<!-- pagebreak -->

### 4.3. Biến thể huấn luyện và phân chia

Train gate gồm **25.553 history variants từ 7.168 phòng** trong tập phát triển. Với cùng bằng chứng ảnh, bổ sung các biến thể: dịch toàn bộ sổ; xóa đuôi hoặc tạo bước nhảy ở kỳ cuối; và lấy chuỗi của phòng khác rồi căn về cùng chỉ số hiện tại để tạo history hợp lệ có dạng tiêu thụ khác. Cách này cung cấp cả ca history hữu ích và ca gây sai khi ảnh giữ nguyên.

Validation gồm **2.048 phòng mới**. Sau khi chọn model/rule và khóa cỡ mẫu, đợt xác nhận sinh **8.192 phòng test** và **4.096 phòng stress** bằng seed mới. Nhóm stress gồm lệch biến nước, nhiều lỗi ghi số, nhầm phòng có chỉ số gần và thay đổi trạng thái sử dụng. Các test/OOD của vòng phát triển trước được xem là dữ liệu phát triển trong lần xác nhận này.

Với ảnh thật, 2.832 history được dùng lại trên 708 trường hợp ảnh gồm 118 nguồn × L0–L5 phối hợp. Số history/attack là số biến thể từ 118 ảnh nguồn. Phân chia train/validation/test và lựa chọn tham số được giữ theo đơn vị nguồn/phòng.

## 5. Phương pháp và thiết kế so sánh

### 5.1. Pipeline đề xuất

Nhánh ảnh gồm SR ×2, OCR từng bánh số và gộp logit nhiều frame. Nhánh lịch sử tạo prior cho số đọc hiện tại. Learned soft gate nhận đặc trưng của cả hai nhánh để điều chỉnh tỷ trọng history; cơ chế abstention đưa kết quả về image-only khi history ít phù hợp.

![Hình 6. Pipeline suy luận vẽ bằng draw.io: SR/OCR và prior lịch sử cung cấp bằng chứng cho learned gate. Đường nét đứt biểu diễn đầu vào đặc trưng.](artifacts/report/pipeline.png)

Nguồn sơ đồ chỉnh sửa: **PIPELINE_CONGTODIEN.drawio**. Gate được huấn luyện sau khi khóa checkpoint nhánh ảnh.

<!-- pagebreak -->

### 5.2. Các nhóm baseline

Thiết kế so sánh tách thành ba nhóm để xác định đóng góp của xử lý ảnh, fusion và history. Các nhóm dưới đây đã được chạy trong các đợt pilot và mở rộng.

| Nhóm baseline | Các cấu hình so sánh |
|---|---|
| OCR và phục hồi | EasyOCR; CNN–BiLSTM; Wiener/Richardson–Lucy; U-Net có/không GAN; Bicubic; CLAHE và unsharp. |
| Super-resolution | RRDB SR không/có GAN với OCR cố định; joint SR–OCR + EMA không/có GAN; Real-ESRGAN pretrained; fine-tune Real-ESRGAN. |
| Fusion nhiều frame | Frame đầu, frame nét nhất, mean/median ảnh, vote chữ số, gộp xác suất/logit, trọng số theo độ nét/confidence. |
| Ensemble/routing | Kết hợp đầu ra OCR từ nhiều nhánh và chọn nhánh theo bằng chứng ảnh; cấu hình được chọn bằng validation. |
| History và gate | Image-only; cửa sổ đơn điệu; prior tiêu thụ; always-history; hard/soft rule; gate tuyến tính, MLP và CatBoost. |

**Nhánh SR–OCR:** RRDB đưa LR 24×96 lên 48×192; CNN–BiLSTM trả phân phối 10 chữ số tại mỗi bánh. Sau warm-up tái tạo, so hai nhánh không/có GAN với cùng khởi tạo và lịch batch. Nhánh joint cập nhật SR/OCR cùng nhau, dùng EMA teacher với decay 0,995; loss kết hợp L1, nhận dạng, đặc trưng và KL. Nhánh GAN thêm loss đối kháng.

Với OCR 6 slot, crop Quanhui dùng 5 slot nội dung và slot nền cuối; chỉ chấm các slot có nhãn.

### 5.3. Fusion nhiều frame và ensemble

Với 5 frame, OCR tạo logit cho từng bánh số. Cộng logit theo frame rồi chia temperature chọn trên validation để thu phân phối ảnh P_image. Các baseline vote, trung bình ảnh và trọng số độ nét/confidence được dùng để so với cách cộng logit. Ensemble kết hợp đầu ra nhiều nhánh SR/OCR; routing chọn nhánh theo bằng chứng ảnh. Mọi cách gộp dùng cùng tập frame của từng mẫu.

### 5.4. Prior và learned soft gate

Prior H dự báo mức tăng từ lần ghi gần nhất. Các chênh lệch dương trong history được thống kê bằng median và độ phân tán; mô hình kết hợp tiêu thụ thông thường với nhánh ít hoạt động và xét số kỳ đã trôi qua. Biến nước/mùa được dùng khi có trong dữ liệu mô phỏng phòng.

Đặt ε = 0,02 và n là số bánh số. Prior có thành phần ngoại lệ đều: **B(y) = 0,98 H(y) + 0,02 / 10^n**. Kết hợp với ảnh để được **P_image+history(y) ∝ P_image(y) B(y)**, rồi trộn hai phân phối:

**P_final(y) = (1 − g) P_image(y) + g P_image+history(y).**

CatBoost nhận **89 đặc trưng**: độ chắc/entropy OCR, độ đồng thuận giữa frame, độ dài và độ cũ history, bước nhảy trong sổ, mức đồng thuận OCR–prior và chữ số của các ứng viên cạnh tranh. Nhãn học được tạo từ khả năng history sửa dự đoán ảnh và nhãn đúng của tập train. Ngoài CatBoost, so MLP và các ensemble gate; tìm 15 boosted model, 4 neural model và 3 ensemble, đồng thời tune 1.050 cấu hình rule trên validation.

Gate được chọn trả trọng số liên tục **g ∈ [0; 0,75]** sau biến đổi đầu ra chọn trên validation. Thiếu history thì g = 0. Ảnh yamaton dùng cả 6 số trong likelihood/prior/fusion; năm nhóm feature vị trí lấy năm bánh thấp nhất để tương thích gate đã học.

<!-- pagebreak -->

### 5.5. Abstention đối với history và số đọc

Gọi Z là mức đồng thuận giữa OCR và prior: **Z = tổng theo y của H(y) × P_image(y)**. Do thành phần ngoại lệ, tỷ trọng history thực tế là:

**w_history = g × 0,98 Z / (0,02 × 10^(−n) + 0,98 Z).**

Quyết định gồm hai bước: **w_history < 0,01** thì lấy số đọc và confidence image-only; sau đó **confidence < 0,95** thì yêu cầu kiểm tra/chụp lại. Tỷ lệ raw g thấp được báo riêng với tỷ lệ bỏ history của cả cơ chế gate + fallback. Hai ngưỡng được cố định trước khi phân tích.

### 5.6. Thích nghi Real-ESRGAN

So pretrained với hai nhánh fine-tune từ cùng trọng số: **L1** và **L1 + 0,1 CE + 0,05 KL + 0,25 anchor**. Anchor giữ đầu ra gần ảnh pretrained; CE/KL hướng SR phục vụ OCR. Giữ nguyên backbone 23 RRDB và OCR, học 112.515 tham số ở bốn lớp dựng ảnh cuối. Train dùng 768 dãy (512 glyph + 256 render), validation 192 dãy, learning rate 2e-5, 3 epoch. Đây là thích nghi generator; phần học cách sử dụng history nằm ở gate.

## 6. Thực nghiệm và kết quả

### 6.1. Thiết lập đánh giá

Chỉ số chính là **exact match toàn chuỗi**, giữ số 0 đầu và chấm đủ 5/6 bánh có nhãn. Chấm thêm accuracy từng chữ số, số ca history sửa đúng/sửa sai, tỷ lệ bỏ history, AUROC và coverage tại ngưỡng confidence. PSNR/SSIM dùng cho cặp render/glyph có HR sạch.

OCR ban đầu được train 8 epoch trên 4.096 dãy glyph và 4.096 render. Train SR dùng 2.048 dãy glyph + 2.048 render, validation 256 + 128 dãy; warm-up 4 epoch rồi 4 epoch cho mỗi nhánh. Chạy nhánh OCR cố định với hai seed 137/237 và nhánh joint SR–OCR/EMA. Các bảng ảnh thật giữ model và temperature đã chọn từ validation. So sánh gate được chọn trước đợt xác nhận seed mới.

### 6.2. Nhận dạng trên render và glyph ghép

Benchmark gồm 1.536 trường hợp glyph (256 dãy × 6 mức) và 768 render (128 × 6). Bảng dùng cùng LR và OCR tương ứng của từng phương pháp.

| Phương pháp | Glyph ghép | Render |
|---|---:|---:|
| Bicubic + OCR, 1 frame | 68,55% | 72,14% |
| Bicubic + OCR, 5 frame | 71,68% | 77,60% |
| SR không GAN + OCR cố định, 5 frame | 76,50% | 80,08% |
| SR có GAN + OCR cố định, 5 frame | 76,76% | 79,69% |
| Joint SR–OCR + EMA, không GAN, 5 frame | 81,58% | 80,73% |
| Joint SR–OCR + EMA, có GAN, 5 frame | 81,38% | 80,21% |
| Ensemble OCR, 5 frame | 81,71% | 81,77% |

Gộp frame và joint training cải thiện OCR trên hai nguồn này. Nhánh GAN không tạo lợi thế nhất quán so với nhánh không GAN.

<!-- pagebreak -->

### 6.3. Xác nhận learned soft gate trên dữ liệu mô phỏng

Chấm 5 bánh số nguyên, dùng cùng checkpoint SR/OCR và cùng history cho mọi policy.

| Phương pháp | Test: 8.192 phòng | Stress: 4.096 phòng |
|---|---:|---:|
| SR–OCR, không history | 83,78% | 83,11% |
| Soft rule ban đầu | 84,40% | 86,28% |
| Soft rule tune lại | 84,36% | 86,47% |
| Learned soft gate MLP phiên bản đầu | 84,56% | 86,33% |
| **Learned soft gate CatBoost** | **84,91%** | **86,62%** |

CatBoost tăng 0,51 và 0,34 điểm phần trăm so với rule ban đầu; khoảng tin cậy 95% lần lượt [0,34; 0,70] và [0,07; 0,61]. So với rule tune lại ở stress, mức tăng 0,15 điểm có khoảng tin cậy chứa 0. Trên test, số ca history sửa ảnh đúng thành sai giảm từ 36 xuống 18; số ca sửa đúng tăng từ 84 lên 111 so với rule ban đầu.

### 6.4. Nhận dạng ảnh chụp thật sau attack

YA = yamaton, QH = Quanhui. L0 là ảnh gốc; cột attack gộp **8 kiểu × L1–L5**, tương ứng 3.840 YA và 880 QH, dùng 1 frame. Toàn đợt có 44.368 dự đoán.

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

![Hình 7. Exact match theo L0–L5 phối hợp attack; đường đứt dùng 5 frame mô phỏng.](artifacts/report/real_attacks_results.png)

Real-ESRGAN cao nhất trên trung bình attack YA: 50,60%; CLAHE cao nhất trên QH: 6,02%. Với Joint không GAN, gộp 5 frame trên tổ hợp L0–L5 tăng YA 14,06% → 16,32% và QH 3,79% → 4,55%. Cả 944 dự đoán L0 của tám baseline khớp lượt test ảnh gốc trước đó.

<!-- pagebreak -->

### 6.5. Ảnh thật kết hợp history mô phỏng

Giữ nguyên gate/rule, ghép 2.832 history với 708 trường hợp ảnh phối hợp L0–L5; so 1/5 frame, hai nhánh ảnh và năm policy, tổng **339.840 dự đoán**. Bảng dưới dùng 5 frame. Joint = joint SR–OCR không GAN; Real = Real-ESRGAN.

| History policy, 5 frame | Joint YA | Joint QH | Real YA | Real QH |
|---|---:|---:|---:|---:|
| Không history | 16,32% | 4,55% | 46,88% | 5,30% |
| Luôn dùng history | 33,33% | 13,73% | 39,33% | 18,50% |
| Soft rule ban đầu | 26,60% | 6,69% | 50,80% | 8,84% |
| Soft rule tune cũ | 28,43% | 7,48% | 50,35% | 11,77% |
| Learned soft gate | 33,85% | 11,02% | 51,69% | 16,60% |

![Hình 8. Hai history mô phỏng trên cùng ảnh thật: đối chiếu OCR, rule và learned gate. g là đầu ra gate; tỷ trọng history thực tế còn phụ thuộc mức khớp ảnh–prior.](artifacts/report/real_history_examples.png)

Learned gate cao hơn rule tune cũ ở cả bốn cột: +5,42 / +3,54 / +1,34 / +4,83 điểm phần trăm. Always-history đạt exact match cao hơn learned trên Real–QH, trong khi learned cao hơn trên Real–YA. Kết quả được xét cùng số ca history gây hại và tỷ lệ bỏ history ở mục 6.8.

<!-- pagebreak -->

### 6.6. Fine-tune Real-ESRGAN

Nhánh OCR-guided tăng validation exact từ 70,83% lên 75,52%, chọn epoch 2. Test dùng lại toàn bộ 4.838 trường hợp ảnh thật.

| SR model, 1 frame | YA L0 | QH L0 | YA attack | QH attack |
|---|---:|---:|---:|---:|
| Pretrained gốc | 67,71% | 4,55% | 50,60% | 5,80% |
| Fine-tune L1 | 69,79% | 4,55% | 51,88% | 4,89% |
| Fine-tune L1 + OCR | 68,75% | 4,55% | 51,48% | 4,89% |

![Hình 9. Cùng LR phối hợp L3: pretrained, fine-tune L1 và fine-tune có OCR. Chọn cố định ảnh đầu của mỗi bộ; dòng OCR là dự đoán 1 frame.](artifacts/report/realesrgan_finetune_examples.png)

Giữ nguyên 2.832 history và gate; ba nhánh SR được calibration trên cùng 192 validation. Bảng dưới gộp phối hợp L0–L5 và dùng 5 frame.

| SR + history, 5 frame | YA ảnh | YA gate | QH ảnh | QH gate |
|---|---:|---:|---:|---:|
| Pretrained gốc | 46,88% | 51,76% | 5,30% | 16,54% |
| Fine-tune L1 | 47,05% | 52,20% | 4,55% | 11,74% |
| Fine-tune L1 + OCR | 47,57% | 52,21% | 4,55% | 12,72% |

So với pretrained, OCR-guided tăng exact nhánh ảnh YA 0,69 điểm và giảm QH 0,75 điểm ở cấu hình 5 frame. Khi thêm gate, YA tăng 0,45 điểm và QH giảm 3,82 điểm. Cột gate của đợt này dùng calibration validation riêng; mức pretrained vì vậy khác nhẹ bảng 6.5. Toàn đợt có 16.638 dự đoán ảnh và 509.760 dự đoán history.

<!-- pagebreak -->

### 6.7. Ablation crop và alignment trên Quanhui

Giữ nguyên 22 ảnh, nhãn và trọng số OCR/SR. Đánh dấu biên cửa sổ/bánh số trước inference, rồi thay đổi crop sát, homography cả dãy, warp từng bánh, ảnh xám và pooling 5 slot. Dữ liệu đánh giá giữ nguyên L0–L5 và 1/5 frame, tổng **9.504 dự đoán**.

| Đầu vào, L0 / 1 frame | Bicubic | Real-ESRGAN | FT có OCR | Crop trực tiếp |
|---|---:|---:|---:|---:|
| Crop cũ | 1/22 | 1/22 | 1/22 | 2/22 |
| Crop sát vùng bánh số | 1/22 | 3/22 | 2/22 | 1/22 |
| Căn thẳng cả dãy | 1/22 | 2/22 | 2/22 | 1/22 |
| Căn riêng 5 bánh | 1/22 | 3/22 | 2/22 | 1/22 |
| Căn 5 bánh + ảnh xám | 1/22 | 3/22 | 3/22 | 1/22 |
| Căn 5 bánh + OCR 5 slot | 1/22 | 4/22 | 3/22 | 1/22 |

![Hình 10. Cùng ảnh nguồn và model Real-ESRGAN, thay crop/alignment; nhãn và dự đoán 1 frame hiển thị bên dưới.](artifacts/report/quanhui_alignment_examples.png)

Crop trực tiếp đưa crop nguồn vào OCR, bỏ LR/SR. Căn 5 bánh + pooling 5 slot tăng Real-ESRGAN L0 từ **1/22 lên 4/22**, digit accuracy **58,18% → 65,45%**, số đầu sai **17/22 → 11/22**. Trên phối hợp L0–L5, exact 1/5 frame tăng từ **4,55%/5,30%** lên **8,33%/8,33%**. Đây là ablation với annotation hình học thủ công; bước tìm vùng số tự động là phần cần phát triển tiếp.

### 6.8. Khả năng loại history không phù hợp

Phân tích Real-ESRGAN pretrained, 5 frame, phối hợp L0–L5 và crop trước ablation hình học. Nhóm lỗi gồm replaced/unrelated_history; nhóm đối chứng là clean. Rule và learned cùng dùng ngưỡng w_history = 1%.

| Chỉ số trên history nhầm/thay | yamaton | Quanhui |
|---|---:|---:|
| Số trường hợp history nhầm/thay | 2304 | 528 |
| Rule: bỏ history | 80,03% | 60,23% |
| Learned + fallback: bỏ history | 90,36% | 78,79% |
| Riêng raw gate g < 1% | 30,16% | 20,27% |
| History sạch bị bỏ (learned + fallback) | 1,65% | 12,12% |
| AUROC: nhầm/thay so với sạch | 0,952 | 0,901 |
| Ảnh đúng bị history sửa sai: luôn dùng | 75 | 0 |
| Ảnh đúng bị history sửa sai: rule | 7 | 0 |
| Ảnh đúng bị history sửa sai: learned + abstain | 4 | 0 |

<!-- pagebreak -->

![Hình 11. Always-history sửa ảnh đúng thành sai; abstain history giữ lại số từ ảnh. Quyết định chụp lại được xét tiếp bằng confidence.](artifacts/report/history_abstention_example.png)

| Quyết định đọc số trên history nhầm/thay | yamaton | Quanhui |
|---|---:|---:|
| Yêu cầu kiểm tra/chụp lại | 2304/2304 | 524/528 |
| Cho qua ngưỡng confidence 95% | 0/2304 | 4/528 |
| Số đọc sai trong nhóm cho qua | Không có mẫu cho qua | 0/4 |

Tỷ lệ bỏ history đo **toàn bộ gate + fallback**, còn raw g đo riêng đầu ra learned gate. Ngưỡng confidence 95% cho coverage thấp trên hai nguồn ảnh thật.

## 7. Thảo luận

### 7.1. Đóng góp và diễn giải kết quả

Trọng tâm phương pháp là **fusion có learned soft gate**, điều chỉnh liên tục mức ảnh hưởng của history và quay về ảnh khi bằng chứng không phù hợp. Gate cải thiện exact match và giảm lỗi history sửa ảnh đúng thành sai so với rule trên đợt xác nhận mô phỏng. Trên ảnh thật, kết quả phụ thuộc nhánh ảnh và nguồn; exact match cần được đọc cùng tỷ lệ gây hại, bỏ history và coverage.

Gộp frame và joint SR–OCR/EMA hiệu quả trên render/glyph. Với yamaton, Real-ESRGAN pretrained cho OCR tốt hơn joint SR nhỏ; fine-tune tail cải thiện thêm ở một số cấu hình. GAN cải thiện hình ảnh không đồng nghĩa luôn cải thiện chữ số. Ablation Quanhui cho thấy crop và ánh xạ slot đóng góp vào lỗi, nhưng sau căn chỉnh vẫn còn sai 18/22 chuỗi ở L0.

### 7.2. Phạm vi dữ liệu và hướng phát triển

History và burst hiện là mô phỏng. yamaton có 96 ảnh cùng camera; Quanhui có 22 crop. Các biến thể ảnh/history dùng chung nguồn nên chưa đại diện cho số thiết bị độc lập tương ứng. Kết quả fine-tune và lợi ích gate trên hai bộ ảnh thật có hướng thay đổi khác nhau.

Bước tiếp theo là thu ảnh đi kèm sổ ghi số thật theo thiết bị/thời gian; bổ sung detector/rectifier vùng số; thích nghi SR/OCR trên dữ liệu train mới; và calibration confidence để cân bằng lỗi với tỷ lệ yêu cầu chụp lại. Thí nghiệm gate cần tiếp tục so với rule tune lại trên nguồn test độc lập.

### 7.3. Nguồn và đối chiếu

Nguồn ảnh: [dbortnik/digitsDataset](https://github.com/dbortnik/digitsDataset), [yamaton/water-meter-reading](https://github.com/yamaton/water-meter-reading), [QuanhuiZhao/water-datasets](https://github.com/QuanhuiZhao/water-datasets). Hình hiện có được giữ nguyên; seed, kế hoạch attack và nguồn ảnh lưu trong artifacts/report/figures_provenance.json và data/processed/real_attacks/manifest.jsonl.

Kết quả đối chiếu tại runs/sr_joint_mixed/, runs/history_gate_confirmed/, runs/real_attacks/, runs/real_history/, runs/realesrgan_finetune/, runs/quanhui_alignment/ và runs/history_abstention/. Báo cáo V2 tổ chức lại các thực nghiệm đã lưu theo dữ liệu → phương pháp → kết quả → thảo luận.
