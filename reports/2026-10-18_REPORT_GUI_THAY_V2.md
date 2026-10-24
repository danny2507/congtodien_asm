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

<!-- gallery: ../artifacts/report/v2_layouts/datasets.json -->

Glyph chia theo block nguồn trước khi ghép, có vùng đệm và kiểm tra trùng pixel. Nhãn giữ số 0 đầu; yamaton chấm 6 số, Quanhui chấm 5 số. Hai nguồn ảnh thật chỉ dùng ở test.

<!-- pagebreak -->

## 3. Mô phỏng suy giảm ảnh

### 3.1. Phạm vi và mục đích

Attack mô phỏng các sai lệch trong quá trình chụp: góc nhìn, phản xạ, vật che, mất nét, rung máy, thiếu sáng và xử lý camera. Mục tiêu là đo mức giảm chất lượng đọc số theo từng dạng suy giảm, kiểm tra khả năng phục hồi bằng SR và lợi ích khi kết hợp nhiều frame. Nhãn dãy số được giữ nguyên trong quá trình tạo ảnh.

Đánh giá theo loại suy giảm và năm mức cường độ đặt trong khung **common-corruption robustness** của ImageNet-C [1] và benchmark vùng chữ IC15-C/CTW-C [6]. Các phép mô phỏng điều kiện chụp được triển khai riêng cho crop công tơ; hệ số L1–L5 là tham số của project.

### 3.2. Các phép suy giảm và mức cường độ

L0 là đầu vào sạch theo từng nguồn; L1–L5 tăng cường độ tham số. Mỗi kế hoạch chọn một tập phép và áp dụng theo thứ tự: **phối cảnh → lóa/bụi → blur → thiếu sáng → camera/JPEG → căn lại phối cảnh → downsample ×2**.

Tổ hợp blur–resize–noise–JPEG liên quan tới practical degradation modeling trong **BSRGAN [2] và Real-ESRGAN [3]**; code hiện dùng thứ tự chuỗi chụp ảnh cố định. Mô phỏng noise/gain liên quan tới mô hình camera của **Unprocessing [4]**. Phối cảnh, lóa và vật che có tiền lệ trong scene transformations cho text detection [5,6]; giọt nước bám kính được nghiên cứu trong [7].

<!-- gallery: ../artifacts/report/v2_layouts/attacks_by_type.json -->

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

<!-- gallery: ../artifacts/report/v2_layouts/levels_burst.json -->

Các tổ hợp minh họa được chọn cố định để đối chiếu mất nét, rung/thiếu sáng, hình học/bụi và lóa. Trong pipeline lấy mẫu, xác suất bật phép lóa là 40%; tại L3, 49/118 tổ hợp ảnh thật đã đánh giá có bật phép này. Ví dụ burst ở trên dùng motion blur + camera/JPEG, không thêm lóa. Các minh họa bổ sung giữ nguyên dataset và kết quả benchmark đã báo cáo.

Burst dùng chung ảnh và nhãn. Với tổ hợp có lóa/bụi/hình học, các phép này giữ seed chung; blur, noise và JPEG thay đổi theo frame, kèm rung hình học nhỏ khi bật phối cảnh.

Khai thác nhiều quan sát cùng nội dung có liên hệ với **Deep Burst Super-Resolution [8]**. Thí nghiệm hiện tại gộp logit OCR trên burst RGB mô phỏng; nghiên cứu [8] thực hiện căn chỉnh và fusion đặc trưng từ burst RAW.

<!-- gallery: ../artifacts/report/v2_layouts/source_processing.json -->

<!-- pagebreak -->

### 3.4. Suy giảm trên ảnh chụp thật

Attack được áp dụng trực tiếp lên crop ở kích thước nguồn, sau đó resize/pad về 24×96. Kích thước blur và vật che được điều chỉnh theo chiều cao crop. Mỗi ảnh có **41 trường hợp**: L0 gốc; bảy phép riêng và một tổ hợp, mỗi loại ở L1–L5. Tổng cộng **4.838 trường hợp** từ 118 ảnh: 3.936 yamaton và 902 Quanhui.

<!-- gallery: ../artifacts/report/v2_layouts/real_attacks_by_type.json -->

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

![Hình 6. Pipeline suy luận vẽ bằng draw.io: SR/OCR và prior lịch sử cung cấp bằng chứng cho learned gate. Đường nét đứt biểu diễn đầu vào đặc trưng.](../artifacts/report/pipeline.png)

Nguồn sơ đồ chỉnh sửa: **reports/2026-10-17_PIPELINE_CONGTODIEN.drawio**. Gate được huấn luyện sau khi khóa checkpoint nhánh ảnh.

<!-- pagebreak -->

### 5.2. Các nhóm baseline

Thiết kế so sánh tách thành ba nhóm để xác định đóng góp của xử lý ảnh, fusion và history. Các nhóm dưới đây đã được chạy trong các đợt pilot và mở rộng.

| Nhóm baseline | Các cấu hình so sánh |
|---|---|
| OCR và phục hồi | EasyOCR; CNN–BiLSTM; Wiener/Richardson–Lucy; U-Net có/không GAN; Bicubic; CLAHE và unsharp. |
| Super-resolution | RRDB SR không/có GAN với OCR cố định; joint SR–OCR + EMA không/có GAN; Real-ESRGAN pretrained; fine-tune Real-ESRGAN. |
| Fusion nhiều frame | Frame đầu, frame nét nhất, mean/median ảnh, vote chữ số, gộp xác suất/logit, trọng số theo độ nét/confidence. |
| Ensemble/routing | Kết hợp đầu ra OCR từ nhiều nhánh và chọn nhánh theo bằng chứng ảnh; cấu hình được chọn bằng validation. |
| History và gate | History-only; image-only; cửa sổ đơn điệu; fusion g = 1; hard/soft rule; gate tuyến tính, MLP và CatBoost. |

**Nhánh SR–OCR:** RRDB đưa LR 24×96 lên 48×192; CNN–BiLSTM trả phân phối 10 chữ số tại mỗi bánh. Sau warm-up tái tạo, so hai nhánh không/có GAN với cùng khởi tạo và lịch batch. Nhánh joint cập nhật SR/OCR cùng nhau, dùng EMA teacher với decay 0,995; loss kết hợp L1, nhận dạng, đặc trưng và KL. Nhánh GAN thêm loss đối kháng.

Với OCR 6 slot, crop Quanhui dùng 5 slot nội dung và slot nền cuối; chỉ chấm các slot có nhãn.

### 5.3. Fusion nhiều frame và ensemble

Với 5 frame, OCR tạo logit cho từng bánh số. Cộng logit theo frame rồi chia temperature chọn trên validation để thu phân phối ảnh P_image. Các baseline vote, trung bình ảnh và trọng số độ nét/confidence được dùng để so với cách cộng logit. Ensemble kết hợp đầu ra nhiều nhánh SR/OCR; routing chọn nhánh theo bằng chứng ảnh. Mọi cách gộp dùng cùng tập frame của từng mẫu.

### 5.4. Prior và learned soft gate

Prior H dự báo mức tăng từ lần ghi gần nhất. Các chênh lệch dương trong history được thống kê bằng median và độ phân tán; mô hình kết hợp tiêu thụ thông thường với nhánh ít hoạt động và xét số kỳ đã trôi qua. Biến nước/mùa được dùng khi có trong dữ liệu mô phỏng phòng.

**Hai đầu ra trước fusion:** history-only dự báo **y_H = argmax H(y)**; image-only đọc **y_I = argmax P_image(y)**. History-only chỉ nhận chuỗi quá khứ và các biến phụ có sẵn. Thiếu history hoặc prior nằm ngoài miền số của công tơ thì không xuất dự báo. Accuracy vẫn chia cho toàn bộ mẫu, tính ca không dự báo là chưa đúng; coverage được báo kèm.

Ví dụ ở Hình 8: history kết thúc tại **000858**, dự báo history-only **000858**; ảnh-only đọc **040874**; learned fusion trả **000874**, khớp nhãn. Fusion nhận toàn bộ phân phối H(y), bao gồm xác suất tại các số lân cận, thay vì chỉ nhận số MAP y_H.

Đặt ε = 0,02 và n là số bánh số. Prior có thành phần ngoại lệ đều: **B(y) = 0,98 H(y) + 0,02 / 10^n**. Kết hợp với ảnh để được **P_image+history(y) ∝ P_image(y) B(y)**, rồi trộn hai phân phối:

**P_final(y) = (1 − g) P_image(y) + g P_image+history(y).**

Baseline **fusion g = 1** luôn lấy posterior ảnh + history; baseline **history-only** lấy trực tiếp y_H. Khi thiếu history, các phương pháp fusion trả về image-only.

CatBoost nhận **89 đặc trưng**: độ chắc/entropy OCR, độ đồng thuận giữa frame, độ dài và độ cũ history, bước nhảy trong sổ, mức đồng thuận OCR–prior và chữ số của các ứng viên cạnh tranh. Nhãn học được tạo từ khả năng history sửa dự đoán ảnh và nhãn đúng của tập train. Ngoài CatBoost, so MLP và các ensemble gate; tìm 15 boosted model, 4 neural model và 3 ensemble, đồng thời tune 1.050 cấu hình rule trên validation.

Gate được chọn trả trọng số liên tục **g ∈ [0; 0,75]** sau biến đổi đầu ra chọn trên validation. Thiếu history thì g = 0. Ảnh yamaton dùng cả 6 số trong likelihood/prior/fusion; năm nhóm feature vị trí lấy năm bánh thấp nhất để tương thích gate đã học.

<!-- pagebreak -->

### 5.5. Abstention đối với history và số đọc

Gọi Z là mức đồng thuận giữa OCR và prior: **Z = tổng theo y của H(y) × P_image(y)**. Do thành phần ngoại lệ, tỷ trọng history thực tế là:

**w_history = g × 0,98 Z / (0,02 × 10^(−n) + 0,98 Z).**

Quyết định gồm hai bước: **w_history < 0,01** thì lấy số đọc và confidence image-only; sau đó **confidence < 0,95** thì yêu cầu kiểm tra/chụp lại. Tỷ lệ raw g thấp được báo riêng với tỷ lệ bỏ history của cả cơ chế gate + fallback. Hai ngưỡng được cố định trước khi phân tích.

### 5.6. Thích nghi Real-ESRGAN

So pretrained với hai nhánh fine-tune từ cùng trọng số: **L1** và **L1 + 0,1 CE + 0,05 KL + 0,25 anchor**. Anchor giữ đầu ra gần ảnh pretrained; CE/KL hướng SR phục vụ OCR. Giữ nguyên backbone 23 RRDB và OCR, học 112.515 tham số ở bốn lớp dựng ảnh cuối. Train dùng 768 dãy (512 glyph + 256 render), validation 192 dãy, learning rate 2e-5, 3 epoch. Đây là thích nghi generator; phần học cách sử dụng history nằm ở gate.

### 5.7. Hiệu chỉnh prior có giới hạn

Mạng mới có **19.946 tham số**, gồm encoder OCR/quality từng bánh, GRU mã hóa sổ theo kỳ, cross attention đối chiếu bánh số–history, encoder đặc trưng toàn chuỗi và hai head học budget/điểm ứng viên. Giữ SR/OCR cố định; history tác động ở bước giải mã:

**s(y) = log P_image(y) + B(x,h) tanh f(y,x,h), với 0 ≤ B ≤ cap.**

Ứng viên là hợp image top-64 và history top-64; ngoài tập giữ nguyên điểm ảnh. Chuẩn hóa gồm toàn bộ 100.000 số. Thiếu history trả image-only; head điểm khởi tạo bằng 0. H(y) vẫn là prior tiêu thụ thiết kế sẵn. Loss gồm reading NLL và KL so với ảnh trên ca ảnh đúng; nhãn chỉ dùng khi train. Đối chứng gồm tempered/bounded log prior, xếp lại image top-10, MLP flattened, ẩn giá trị ledger (giữ mask độ dài và H), bỏ LR quality, đổi cap/KL và seed. Sơ đồ chi tiết: **reports/2026-10-21_PIPELINE_RESIDUAL_PRIOR.drawio**; báo cáo đầy đủ: **reports/2026-10-21_REPORT_RESIDUAL_PRIOR.pdf**.

## 6. Thực nghiệm và kết quả

### 6.1. Thiết lập đánh giá

Chỉ số chính là **exact match toàn chuỗi**, giữ số 0 đầu và chấm đủ 5/6 bánh có nhãn. Chấm thêm accuracy từng chữ số, số ca history sửa đúng/sửa sai, tỷ lệ bỏ history, AUROC và coverage tại ngưỡng confidence. PSNR/SSIM dùng cho cặp render/glyph có HR sạch.

OCR ban đầu được train 8 epoch trên 4.096 dãy glyph và 4.096 render. Train SR dùng 2.048 dãy glyph + 2.048 render, validation 256 + 128 dãy; warm-up 4 epoch rồi 4 epoch cho mỗi nhánh. Chạy nhánh OCR cố định với hai seed 137/237 và nhánh joint SR–OCR/EMA. Các bảng ảnh thật giữ model và temperature đã chọn từ validation. So sánh gate được chọn trước đợt xác nhận seed mới.

### 6.2. Baseline ảnh và lịch sử trước fusion

Dùng **8.192 phòng test và 4.096 phòng stress** của đợt xác nhận gate. Mỗi phòng có một history, một mức attack L0–L5 và burst 5 frame. Chấm exact match **5 bánh số nguyên**. Nhánh ảnh là Joint SR–OCR + EMA không GAN; checkpoint, temperature, ảnh, history và mã phòng giữ nguyên sang mục 6.3.

| Nguồn thông tin trước fusion | Test: 8.192 phòng | Stress: 4.096 phòng |
|---|---:|---:|
| History-only: y_H = argmax H(y) | 63/8.192 · 0,77% | 197/4.096 · 4,81% |
| Image-only: y_I = argmax P_image(y) | 6.863/8.192 · 83,78% | 3.404/4.096 · 83,11% |

History-only xuất dự báo ở 7.508/8.192 ca test (**91,65% coverage**) và 4.096/4.096 ca stress (**100%**). Các tỷ lệ exact ở bảng dùng toàn bộ mẫu, gồm cả ca thiếu history. Dự báo một số chính xác từ history có exact thấp; phân phối H(y) vẫn cung cấp thông tin về miền số cho fusion.

Benchmark so các nhánh SR/OCR trên render và glyph được trình bày riêng tại mục 6.9: tập đó chấm đủ 6 bánh số trên các dãy khác. Mức tăng do history được tính bằng các cặp cùng mã phòng trong mục 6.2–6.3.

<!-- pagebreak -->

### 6.3. Fusion và learned soft gate trên cùng mẫu

Hai dòng baseline lặp lại đúng kết quả mục 6.2. Mỗi policy được đối chiếu theo cùng mã phòng và cùng nhãn; giữ nguyên bằng chứng ảnh và history, chỉ thay cách fusion. Mỗi ô ghi số chuỗi đúng/tổng mẫu và exact match.

| Phương pháp | Test: 8.192 phòng | Stress: 4.096 phòng |
|---|---:|---:|
| History-only, trước fusion | 63/8.192 · 0,77% | 197/4.096 · 4,81% |
| Image-only, trước fusion | 6.863/8.192 · 83,78% | 3.404/4.096 · 83,11% |
| Fusion g = 1, ảnh + history | 6.753/8.192 · 82,43% | 3.504/4.096 · 85,55% |
| Fusion soft rule ban đầu | 6.914/8.192 · 84,40% | 3.534/4.096 · 86,28% |
| Fusion soft rule tune lại | 6.911/8.192 · 84,36% | 3.542/4.096 · 86,47% |
| Fusion learned gate MLP ban đầu | 6.927/8.192 · 84,56% | 3.536/4.096 · 86,33% |
| **Fusion learned soft gate CatBoost** | **6.956/8.192 · 84,91%** | **3.548/4.096 · 86,62%** |

So với image-only, CatBoost đúng thêm **93/8.192 ca test (+1,14 điểm phần trăm)** và **144/4.096 ca stress (+3,52 điểm)**. So với rule ban đầu, mức tăng là **42 ca (+0,51 điểm)** và **14 ca (+0,34 điểm)**; bootstrap ghép cặp theo phòng, 5.000 lần, cho khoảng tin cậy 95% [0,34; 0,70] và [0,07; 0,61]. So với rule tune lại ở stress, mức tăng 6 ca (+0,15 điểm) có khoảng tin cậy [−0,12; 0,42].

| Thay đổi so với image-only trên 8.192 ca test | Sửa sai thành đúng | Sửa đúng thành sai | Tăng ròng số đúng |
|---|---:|---:|---:|
| Soft rule ban đầu | 81 | 30 | +51 |
| Soft rule tune lại | 84 | 36 | +48 |
| Learned soft gate CatBoost | 111 | 18 | +93 |

<!-- pagebreak -->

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

![Hình 7. Exact match theo L0–L5 phối hợp attack; đường đứt dùng 5 frame mô phỏng.](../artifacts/report/real_attacks_results.png)

Real-ESRGAN cao nhất trên trung bình attack YA: 50,60%; CLAHE cao nhất trên QH: 6,02%. Với Joint không GAN, gộp 5 frame trên tổ hợp L0–L5 tăng YA 14,06% → 16,32% và QH 3,79% → 4,55%. Cả 944 dự đoán L0 của tám baseline khớp lượt test ảnh gốc trước đó.

<!-- pagebreak -->

### 6.5. Ảnh thật kết hợp history mô phỏng

Giữ nguyên gate/rule, ghép 2.832 history với 708 trường hợp ảnh phối hợp L0–L5; so 1/5 frame, hai nhánh ảnh và năm policy, tổng **339.840 dự đoán fusion/ảnh**. Bổ sung history-only trên cùng các cặp ảnh–history. Bảng dưới dùng 5 frame; mỗi cột YA có **13.824 cặp**, mỗi cột QH có **3.168 cặp**. Joint = joint SR–OCR không GAN; Real = Real-ESRGAN.

| History policy, 5 frame | Joint YA | Joint QH | Real YA | Real QH |
|---|---:|---:|---:|---:|
| History-only, trước fusion | 0,69% | 1,70% | 0,69% | 1,70% |
| Image-only, trước fusion | 16,32% | 4,55% | 46,88% | 5,30% |
| Fusion g = 1, ảnh + history | 33,33% | 13,73% | 39,33% | 18,50% |
| Soft rule ban đầu | 26,60% | 6,69% | 50,80% | 8,84% |
| Soft rule tune cũ | 28,43% | 7,48% | 50,35% | 11,77% |
| Learned soft gate | 33,85% | 11,02% | 51,69% | 16,60% |

History-only giống nhau giữa hai nhánh ảnh: YA đúng **96/13.824 cặp**, coverage **91,67%**; QH đúng **54/3.168 cặp**, coverage **91,10%**. Các cặp thiếu history hoặc có prior ngoài miền số vẫn nằm trong mẫu số exact. Joint image-only 16,32%/4,55% khớp cấu hình 5 frame, phối hợp L0–L5 ở mục 6.4; bảng 1 frame/8 kiểu attack của mục đó là phạm vi khác.

<!-- gallery: ../artifacts/report/v2_layouts/real_history_examples.json -->

Learned gate cao hơn rule tune cũ ở cả bốn cột: +5,42 / +3,54 / +1,34 / +4,83 điểm phần trăm. Always-history đạt exact match cao hơn learned trên Real–QH, trong khi learned cao hơn trên Real–YA. Kết quả được xét cùng số ca history gây hại và tỷ lệ bỏ history ở mục 6.8.

<!-- pagebreak -->

### 6.6. Fine-tune Real-ESRGAN

Nhánh OCR-guided tăng validation exact từ 70,83% lên 75,52%, chọn epoch 2. Test dùng lại toàn bộ 4.838 trường hợp ảnh thật.

| SR model, 1 frame | YA L0 | QH L0 | YA attack | QH attack |
|---|---:|---:|---:|---:|
| Pretrained gốc | 67,71% | 4,55% | 50,60% | 5,80% |
| Fine-tune L1 | 69,79% | 4,55% | 51,88% | 4,89% |
| Fine-tune L1 + OCR | 68,75% | 4,55% | 51,48% | 4,89% |

<!-- gallery: ../artifacts/report/v2_layouts/realesrgan_finetune_examples.json -->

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

<!-- gallery: ../artifacts/report/v2_layouts/quanhui_alignment_examples.json -->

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

<!-- gallery: ../artifacts/report/v2_layouts/history_abstention_example.json -->

| Quyết định đọc số trên history nhầm/thay | yamaton | Quanhui |
|---|---:|---:|
| Yêu cầu kiểm tra/chụp lại | 2304/2304 | 524/528 |
| Cho qua ngưỡng confidence 95% | 0/2304 | 4/528 |
| Số đọc sai trong nhóm cho qua | Không có mẫu cho qua | 0/4 |

Tỷ lệ bỏ history đo **toàn bộ gate + fallback**, còn raw g đo riêng đầu ra learned gate. Ngưỡng confidence 95% cho coverage thấp trên hai nguồn ảnh thật.

<!-- pagebreak -->

### 6.9. Ablation nhánh ảnh trên render và glyph ghép

Benchmark ảnh gồm **1.536 trường hợp glyph (256 dãy × 6 mức)** và **768 render (128 × 6)**; chấm exact match **đủ 6 bánh số**. Các phương pháp trong bảng nhận cùng LR/frame và nhãn của benchmark này. Bảng đo đóng góp của SR, GAN và gộp frame; thí nghiệm fusion ở mục 6.2–6.3 dùng tập phòng mô phỏng riêng và chấm 5 bánh số nguyên.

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

### 6.10. Pilot gate cục bộ theo từng bánh số

Mở rộng scalar gate bằng năm gate mềm điều chỉnh likelihood OCR từng bánh bên trong expert history; giải mã cả số cùng H(y). Head có **5.410 tham số**, nhận đặc trưng saturation, độ nét, gradient và biến thiên frame từ LR. SR/OCR và CatBoost nền giữ nguyên; head học phần điều chỉnh bằng reading NLL trên các nhóm cùng ảnh với history sạch/sai.

Pilot dùng **1.024 phòng train, 256 validation**; test mới có **512 phòng × 3 burst × 4 history = 6.144 cặp**, stress có **256 phòng = 3.072 cặp**. Hai vị trí glare/defocus tạo các ca sai lệch cục bộ; stress thay bằng localized motion blur và history thiếu đuôi. Các policy trong bảng nhận cùng mẫu, chấm 5 bánh số nguyên và 5 frame. Đây là cohort riêng với mục 6.2–6.3; model được khóa trước khi sinh test.

| Phương pháp | Test: 6.144 cặp | Stress: 3.072 cặp |
|---|---:|---:|
| Image-only | 81,18% | 93,75% |
| Rule tune trên validation pilot | 83,40% | 94,24% |
| Scalar CatBoost đã freeze | 83,63% | 94,60% |
| Scalar MLP + quality + đối chứng | 83,95% | 94,53% |
| Local gate bỏ quality | 84,10% | 94,17% |
| Local gate: loss chỉ history sạch | 83,63% | 94,27% |
| **Local gate + quality + đối chứng** | **84,33%** | **94,47%** |

Local đầy đủ tăng **43 ca đúng (+0,70 điểm)** so với CatBoost ở test; bootstrap theo phòng cho CI 95% **[0,44; 0,99]**. Stress giảm **4 ca (−0,13 điểm)**, CI **[−0,36; 0,07]**. So với bỏ quality, local đầy đủ tăng 14 ca test và giảm gây hại 21 → 12. So với loss chỉ history sạch, đối chứng giảm gây hại 46 → 12. Scalar CatBoost gây hại 8 ca test và 1 ca stress; local đầy đủ là 12 và 6 ca. Chi tiết cùng ảnh/gate từng bánh: **reports/2026-10-18_REPORT_LOCAL_HISTORY_GATE_PILOT.pdf**.

<!-- pagebreak -->

### 6.11. Đối chiếu prior và mạng residual nhiều nhánh

Lượt ngày **21/10/2026** so **20 phương pháp/cấu hình**. Train 1.024 phòng, validation 256 phòng của pilot; khóa model rồi sinh 1.024/512 phòng test/stress. Loại 8 phòng mỗi tập đã xuất hiện ở lượt debugging smoke trước khi khóa model, không fit lại. Kết quả chính còn **1.016 phòng test × 3 burst × 4 history = 12.192 cặp**, stress **504 phòng = 6.048 cặp**. Chấm 5 bánh nguyên, 5 frame, cùng ảnh/history cho mọi phương pháp trong bảng. Đây là cohort riêng với mục 6.2–6.3 và 6.10.

| Phương pháp | Test: 12.192 cặp | Stress: 6.048 cặp |
|---|---:|---:|
| History-only | 1,16% | 1,34% |
| Image-only | 81,56% | 93,25% |
| Rule tune trên validation pilot | 83,65% | 93,83% |
| Scalar CatBoost đã freeze | 83,91% | 94,11% |
| Local gate + quality + đối chứng | 84,60% | 93,92% |
| Bounded MLP, history flattened | 84,42% | 94,15% |
| Modular cap 4 + KL, primary | 84,38% | 93,95% |
| Modular cap 12, bỏ KL | **84,83%** | **94,23%** |

History-only tính ca không dự báo là chưa đúng. Primary chọn trong hai cấu hình cap 4/cap 2 bằng validation trước test. Cap 12 là cấu hình secondary có validation cao nhất trong 7 head mới, đồng thời đạt exact cao nhất quan sát trên test/stress. So với local gate, cap 12 tăng **0,24 điểm %**, CI 95% theo phòng **[−0,19; +0,66]** ở test; stress tăng **0,31 điểm**, CI **[−0,10; +0,71]**.

Cap 12 sửa đúng/gây sai **581/182 ca test** và **87/28 ca stress**; local gate tương ứng **410/40** và **55/15**. Tại ngưỡng confidence 0,95, cap 12 cho qua **9.476 ca test, sai 81**, local gate **9.452 ca, sai 159**. Đây là ngưỡng diagnostic cố định. Bản ẩn giá trị ledger đạt **84,49%/93,98%**, chưa cho thấy lợi ích riêng của GRU/attention. Giới hạn log-score không bảo đảm ít sửa sai hơn posterior mixture.

Kiểm tra chuyển nguồn dùng **22 crop Quanhui × L0–L5 × 24 history = 3.168 cặp mỗi nhánh**, giữ checkpoint và calibration ảnh thật trước đó. Đây là nguồn đã xem trước, history mô phỏng; không fit mạng bằng ảnh Quanhui.

| Phương pháp | Quanhui Joint | Quanhui Real-ESRGAN |
|---|---:|---:|
| History-only | 1,70% | 1,70% |
| Image-only | 4,55% | 5,30% |
| Scalar CatBoost | 11,02% | 16,60% |
| Local gate + quality + đối chứng | 10,23% | 17,36% |
| Local gate: loss history sạch | **13,89%** | **19,60%** |
| Modular cap 4 + KL | 10,10% | 17,90% |
| Modular cap 12, bỏ KL | 11,93% | 19,10% |

Local gate học với history sạch đạt cao nhất trên Quanhui nhưng thấp hơn local đầy đủ ở test/stress mô phỏng. Chưa có cấu hình đứng đầu mọi tập. Mạng mới chưa chuyển sang yamaton 6 bánh. Bảng đủ 20 cấu hình, ablation, NLL, latency và kiến trúc: **reports/2026-10-21_REPORT_RESIDUAL_PRIOR.pdf**; đối chiếu từng mã mẫu: **artifacts/report/residual_prior/verification.json**.

<!-- gallery: ../artifacts/report/residual_prior/examples.json -->

## 7. Thảo luận

### 7.1. Đóng góp và diễn giải kết quả

Trọng tâm phương pháp là **fusion có learned soft gate**, điều chỉnh liên tục mức ảnh hưởng của history và quay về ảnh khi bằng chứng không phù hợp. Gate cải thiện exact match và giảm lỗi history sửa ảnh đúng thành sai so với rule trên đợt xác nhận mô phỏng. Trên ảnh thật, kết quả phụ thuộc nhánh ảnh và nguồn; exact match cần được đọc cùng tỷ lệ gây hại, bỏ history và coverage.

Gộp frame và joint SR–OCR/EMA hiệu quả trên render/glyph. Với yamaton, Real-ESRGAN pretrained cho OCR tốt hơn joint SR nhỏ; fine-tune tail cải thiện thêm ở một số cấu hình. GAN cải thiện hình ảnh không đồng nghĩa luôn cải thiện chữ số. Ablation Quanhui cho thấy crop và ánh xạ slot đóng góp vào lỗi, nhưng sau căn chỉnh vẫn còn sai 18/22 chuỗi ở L0.

### 7.2. Phạm vi dữ liệu và hướng phát triển

History và burst hiện là mô phỏng. yamaton có 96 ảnh cùng camera; Quanhui có 22 crop. Các biến thể ảnh/history dùng chung nguồn nên chưa đại diện cho số thiết bị độc lập tương ứng. Kết quả fine-tune và lợi ích gate trên hai bộ ảnh thật có hướng thay đổi khác nhau.

Bước tiếp theo là thu ảnh đi kèm sổ ghi số thật theo thiết bị/thời gian; bổ sung detector/rectifier vùng số; thích nghi SR/OCR trên dữ liệu train mới; và calibration confidence để cân bằng lỗi với tỷ lệ yêu cầu chụp lại. Thí nghiệm gate cần tiếp tục so với rule tune lại trên nguồn test độc lập.

Pilot gate theo từng bánh số ở mục 6.10 được mở rộng bằng mạng residual và kiểm tra Quanhui ở mục 6.11. Bước tiếp theo là đối chứng learned reranker bỏ toàn bộ prior, chọn model theo giới hạn gây hại trên validation và bổ sung seed/thiết bị độc lập. Hướng **adapter SR nhận history qua gate** còn ở kế hoạch. ABINet [11] đã có gated fusion giữa ảnh và ngôn ngữ; TATT [9] đưa prior nhận dạng vào SR, còn NCAP [10] phân tích tác hại của prior sai. Điểm cần kiểm chứng của project là sử dụng history ghi số ngoài hệ thống có thể lỗi thời/nhầm thiết bị, với các cặp cùng ảnh nhưng history đúng/sai.

### 7.3. Nguồn và đối chiếu

Nguồn ảnh: [dbortnik/digitsDataset](https://github.com/dbortnik/digitsDataset), [yamaton/water-meter-reading](https://github.com/yamaton/water-meter-reading), [QuanhuiZhao/water-datasets](https://github.com/QuanhuiZhao/water-datasets). Ảnh con được xuất riêng; bố cục, seed, phép đang bật và nguồn ảnh lưu trong artifacts/report/v2_layouts/manifest.json. Kế hoạch benchmark giữ tại data/processed/real_attacks/manifest.jsonl.

Kết quả đối chiếu tại runs/sr_joint_mixed/, runs/history_gate_confirmed/, runs/real_attacks/, runs/real_history/, runs/realesrgan_finetune/, runs/quanhui_alignment/ và runs/history_abstention/. Đối chiếu baseline/fusion theo từng mã mẫu lưu tại **runs/report_matched_history/**; số đúng, mẫu số, coverage và SHA256 đầu vào lưu tại **artifacts/report/matched_history_results.json**. Chạy lại phép đối chiếu bằng `python -m meterread.reporting.matched_history`.

<!-- pagebreak -->

## 8. Tài liệu tham khảo

[1] D. Hendrycks and T. Dietterich. [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261). ICLR, 2019.

[2] K. Zhang, J. Liang, L. Van Gool and R. Timofte. [Designing a Practical Degradation Model for Deep Blind Image Super-Resolution](https://openaccess.thecvf.com/content/ICCV2021/html/Zhang_Designing_a_Practical_Degradation_Model_for_Deep_Blind_Image_Super-Resolution_ICCV_2021_paper.html). ICCV, 2021, pp. 4791–4800.

[3] X. Wang, L. Xie, C. Dong and Y. Shan. [Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data](https://arxiv.org/abs/2107.10833). ICCV Workshops, 2021.

[4] T. Brooks et al. [Unprocessing Images for Learned Raw Denoising](https://openaccess.thecvf.com/content_CVPR_2019/html/Brooks_Unprocessing_Images_for_Learned_Raw_Denoising_CVPR_2019_paper.html). CVPR, 2019, pp. 11036–11045.

[5] Y. Cao, M. Zhou and J. Chen. [Robust Scene Text Detection via Learnable Scene Transformations](https://proceedings.mlr.press/v189/cao23a.html). PMLR 189, 2023, pp. 137–152.

[6] S. Wu et al. [On Exploring and Improving Robustness of Scene Text Detection Models](https://arxiv.org/abs/2110.05700). arXiv:2110.05700, 2021.

[7] R. Qian et al. [Attentive Generative Adversarial Network for Raindrop Removal From a Single Image](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html). CVPR, 2018, pp. 2482–2491.

[8] G. Bhat, M. Danelljan, L. Van Gool and R. Timofte. [Deep Burst Super-Resolution](https://openaccess.thecvf.com/content/CVPR2021/html/Bhat_Deep_Burst_Super-Resolution_CVPR_2021_paper.html). CVPR, 2021, pp. 9209–9218.

[9] J. Ma, Z. Liang and L. Zhang. [A Text Attention Network for Spatial Deformation Robust Scene Text Image Super-Resolution](https://openaccess.thecvf.com/content/CVPR2022/html/Ma_A_Text_Attention_Network_for_Spatial_Deformation_Robust_Scene_Text_CVPR_2022_paper.html). CVPR, 2022, pp. 5911–5920.

[10] D. Park and S. P. Ko. [NCAP: Scene Text Image Super-Resolution with Non-CAtegorical Prior](https://arxiv.org/abs/2504.00410). WACV, 2025.

[11] S. Fang et al. [Read Like Humans: Autonomous, Bidirectional and Iterative Language Modeling for Scene Text Recognition](https://arxiv.org/abs/2103.06495). CVPR, 2021, pp. 7098–7107.
