# SO SÁNH CÁC CÁCH KẾT HỢP HISTORY PRIOR

**Ngày 21/10/2026**

## 1. Phạm vi và lựa chọn

Train **1.024 phòng / 12.288 cặp**, validation **256 phòng / 3.072 cặp**. Test chính **1.016 phòng / 12.192 cặp** và stress **504 phòng / 6.048 cặp**, cùng burst 5 frame và 5 bánh số nguyên cho mọi phương pháp. Mỗi phòng có 3 view × 4 history; các biến thể cùng phòng cùng split.

Ban đầu sinh 1.024/512 phòng test/stress. Loại 8 phòng mỗi tập đã xuất hiện ở lượt debugging smoke trước khi khóa model; không fit lại sau khi loại. Mọi bảng kết quả chính dùng phần còn lại.

Primary chọn bằng validation trước test trong hai cấu hình cap 4/cap 2: **Mạng modular, cap 4 + KL**. Cấu hình accuracy secondary lấy validation cao nhất trong 7 head mới: **Mạng modular, cap 12, bỏ KL**. SR/OCR và các checkpoint baseline cũ giữ nguyên. Các tỷ lệ của thí nghiệm này chỉ so trực tiếp trong cùng bảng, vì cohort khác pilot trước.

## 2. Kết quả nhận dạng cùng mẫu

| Phương pháp | Test: exact | Stress: exact | Test sửa đúng / gây sai | Stress sửa đúng / gây sai |
|---|---:|---:|---:|---:|
| History-only | 1,16% | 1,34% | 38 / 9841 | 9 / 5568 |
| Image-only | 81,56% | 93,25% | 0 / 0 | 0 / 0 |
| Posterior g = 1 | 83,98% | 93,35% | 374 / 79 | 59 / 53 |
| Soft rule tune trên validation | 83,65% | 93,83% | 298 / 43 | 45 / 10 |
| Scalar CatBoost đã freeze | 83,91% | 94,11% | 299 / 13 | 54 / 2 |
| Local gate + quality + đối chứng | 84,60% | 93,92% | 410 / 40 | 55 / 15 |
| Scalar MLP pilot | 84,29% | 94,08% | 350 / 17 | 57 / 7 |
| Local gate bỏ quality | 84,38% | 93,19% | 407 / 64 | 57 / 61 |
| Local gate: loss history sạch | 84,19% | 93,25% | 402 / 81 | 57 / 57 |
| Tempered log prior | 83,67% | 94,03% | 268 / 11 | 48 / 1 |
| Bounded log prior | 83,83% | 93,92% | 300 / 24 | 49 / 9 |
| Prior chỉ xếp lại image top-10 | 83,51% | 93,83% | 249 / 12 | 36 / 1 |
| Bounded MLP, flattened history | 84,42% | 94,15% | 513 / 165 | 85 / 31 |
| Mạng modular, cap 4 + KL **[primary]** | 84,38% | 93,95% | 504 / 161 | 76 / 34 |
| Mạng modular, cap 2 + KL mạnh | 83,10% | 93,90% | 277 / 90 | 71 / 32 |
| Mạng modular, cap 12, bỏ KL | 84,83% | 94,23% | 581 / 182 | 87 / 28 |
| Modular ẩn giá trị ledger | 84,49% | 93,98% | 508 / 151 | 87 / 43 |
| Modular bỏ LR quality | 84,48% | 93,78% | 475 / 119 | 81 / 49 |
| Modular cap 4, seed 237 | 84,33% | 94,13% | 487 / 150 | 82 / 29 |
| Verifier: giữ số từ ảnh | 81,56% | 93,25% | 0 / 0 | 0 / 0 |

History-only tính ca không dự báo là chưa đúng. Verifier giữ số ảnh và chỉ thay quyết định cho qua. Sửa đúng/gây sai đều tính theo image-only trên cùng từng mã mẫu.

## 3. Đối chiếu primary và độ tin cậy

| Primary trừ baseline | Test: điểm % [CI 95%] | Stress: điểm % [CI 95%] |
|---|---:|---:|
| Soft rule tune trên validation | +0,72 [+0,30; +1,15] | +0,12 [-0,31; +0,55] |
| Scalar CatBoost đã freeze | +0,47 [+0,07; +0,89] | -0,17 [-0,55; +0,20] |
| Local gate + quality + đối chứng | -0,22 [-0,63; +0,19] | +0,03 [-0,33; +0,40] |
| Bounded MLP, flattened history | -0,04 [-0,35; +0,28] | -0,20 [-0,50; +0,08] |
| Modular ẩn giá trị ledger | -0,11 [-0,35; +0,12] | -0,03 [-0,28; +0,21] |
| Modular bỏ LR quality | -0,11 [-0,41; +0,20] | +0,17 [-0,23; +0,56] |

CI bootstrap 3.000 lần theo phòng, chưa điều chỉnh nhiều phép so sánh.

| Secondary accuracy trừ baseline | Test: điểm % [CI 95%] | Stress: điểm % [CI 95%] |
|---|---:|---:|
| Soft rule tune trên validation | +1,18 [+0,71; +1,67] | +0,40 [-0,05; +0,86] |
| Scalar CatBoost đã freeze | +0,93 [+0,43; +1,40] | +0,12 [-0,28; +0,50] |
| Local gate + quality + đối chứng | +0,24 [-0,19; +0,66] | +0,31 [-0,10; +0,71] |
| Bounded MLP, flattened history | +0,42 [+0,09; +0,75] | +0,08 [-0,20; +0,35] |

**Cao nhất quan sát trên test: Mạng modular, cap 12, bỏ KL**, 10343/12192 (84,83%). Đây là thứ hạng sau đánh giá; primary vẫn là model đã chọn bằng validation.

**Cao nhất quan sát trên stress: Mạng modular, cap 12, bỏ KL**, 5699/6048 (94,23%). Đây là thứ hạng sau đánh giá; primary vẫn là model đã chọn bằng validation.

Giới hạn log-score không đồng nghĩa với ít gây sai hơn một posterior mixture. Trên test, secondary sửa đúng **581** ca nhưng gây sai **182** ca; local gate tương ứng **410/40**. Đọc chênh lệch exact cùng CI, số ca gây sai và lỗi trong nhóm cho qua. Lợi ích riêng của encoder ledger/attention cần đối chiếu ablation ẩn giá trị ledger và MLP flattened; không suy ra đóng góp của từng khối chỉ từ kết quả cả mạng.

| History test, 3.048 cặp/nhóm | Local gate | Primary | Secondary accuracy | Secondary gây sai |
|---|---:|---:|---:|---:|
| clean | 90,32% | 88,62% | 89,83% | 36 |
| near_wrong_room | 85,37% | 86,06% | 87,30% | 53 |
| unrelated_history | 81,14% | 81,27% | 80,64% | 93 |
| none | 81,56% | 81,56% | 81,56% | 0 |

Residual head có thể xếp lại các ứng viên từ ảnh ngay cả khi history không liên quan; các ca sửa đúng trong nhóm này không chứng minh prior chứa thông tin đúng. Ablation ẩn ledger zero các token đầu vào, giữ encoder, mask độ dài và H(y)/feature compatibility; chưa thay cho đối chứng learned reranker bỏ toàn bộ prior.

<!-- pagebreak -->

## 4. Kiến trúc neural network

![Kiến trúc mạng nhiều nhánh; sơ đồ chỉnh sửa trong reports/2026-10-21_PIPELINE_RESIDUAL_PRIOR.drawio.](../artifacts/report/residual_prior/architecture.png)

**Nhánh ảnh:** feature OCR và chất lượng LR theo từng bánh. **Nhánh history:** GRU mã hóa delta/missingness của chuỗi kỳ. **Nhánh khớp:** attention giữa hai nhánh và global context. **Hai head:** học budget và residual điểm ứng viên.

**s(y) = log P_image(y) + B(x,h) tanh f(y,x,h).** Candidate là hợp image top-64 và history top-64; ngoài tập giữ nguyên điểm ảnh. Chuẩn hóa gồm toàn bộ không gian 100.000 số. Head khởi tạo bằng 0, thiếu history trả image-only. H(y) vẫn là mô hình tiêu thụ thiết kế sẵn; encoder history học feature phục vụ kết hợp.

| Head mới | Tham số | Epoch chọn | Thời gian train (s) |
|---|---:|---:|---:|
| Bounded MLP, flattened history | 16330 | 11 | 52.9 |
| Mạng modular, cap 4 + KL | 19946 | 23 | 131.3 |
| Modular ẩn giá trị ledger | 19946 | 18 | 110.1 |
| Modular bỏ LR quality | 19946 | 29 | 149.8 |
| Mạng modular, cap 12, bỏ KL | 19946 | 8 | 67.9 |
| Mạng modular, cap 2 + KL mạnh | 19946 | 17 | 106.3 |
| Modular cap 4, seed 237 | 19946 | 19 | 115.0 |

## 5. Coverage và chất lượng phân phối

| Phương pháp | Test NLL | Stress NLL | Test cho qua / sai | Stress cho qua / sai |
|---|---:|---:|---:|---:|
| Image-only | 1.069 | 0.446 | 9584 / 268 | 5428 / 32 |
| Scalar CatBoost đã freeze | 0.924 | 0.369 | 9492 / 235 | 5361 / 29 |
| Local gate + quality + đối chứng | 0.836 | 0.377 | 9452 / 159 | 5442 / 28 |
| Verifier: giữ số từ ảnh | — | — | 9492 / 235 | 5361 / 29 |
| Mạng modular, cap 4 + KL | 0.752 | 0.396 | 9376 / 84 | 5385 / 22 |
| Mạng modular, cap 12, bỏ KL | 0.726 | 0.392 | 9476 / 81 | 5414 / 21 |

Ngưỡng confidence 0,95 là diagnostic cố định, chưa calibration riêng cho risk mục tiêu. Confidence verifier là xác suất posterior gán cho chính số image-only.

| Head/decoder, test | Thời gian ms/cặp |
|---|---:|
| Image-only | 0.083 |
| Scalar CatBoost đã freeze | 0.063 |
| Local gate + quality + đối chứng | 0.083 |
| Bounded MLP, flattened history | 0.054 |
| Mạng modular, cap 4 + KL | 0.082 |
| Mạng modular, cap 12, bỏ KL | 0.078 |

Thời gian trên cache, gồm batch/decoder và chuyển kết quả về CPU; chưa gồm SR/OCR, dựng prior và trích feature.

## 6. Chuyển nguồn trên Quanhui

22 crop thật, L0–L5 phối hợp, 24 history mô phỏng mỗi ảnh: **3.168 cặp mỗi nhánh**. Checkpoint giữ nguyên; calibration nhánh ảnh dùng đúng benchmark ảnh thật trước đó. Đây là exploratory transfer trên nguồn đã xem trước; không fit model bằng ảnh thật. Mạng mới dùng 5 bánh; chưa chuyển sang yamaton 6 bánh.

| Phương pháp | Joint QH | Real-ESRGAN QH |
|---|---:|---:|
| History-only | 1,70% | 1,70% |
| Image-only | 4,55% | 5,30% |
| Posterior g = 1 | 13,73% | 18,50% |
| Soft rule tune trên validation | 9,50% | 14,27% |
| Scalar CatBoost đã freeze | 11,02% | 16,60% |
| Local gate + quality + đối chứng | 10,23% | 17,36% |
| Scalar MLP pilot | 12,59% | 18,97% |
| Local gate bỏ quality | 13,19% | 17,36% |
| Local gate: loss history sạch | 13,89% | 19,60% |
| Tempered log prior | 8,46% | 14,61% |
| Bounded log prior | 9,82% | 15,40% |
| Prior chỉ xếp lại image top-10 | 7,67% | 13,13% |
| Bounded MLP, flattened history | 10,51% | 18,97% |
| Mạng modular, cap 4 + KL | 10,10% | 17,90% |
| Mạng modular, cap 2 + KL mạnh | 6,53% | 15,18% |
| Mạng modular, cap 12, bỏ KL | 11,93% | 19,10% |
| Modular ẩn giá trị ledger | 10,13% | 17,93% |
| Modular bỏ LR quality | 10,29% | 17,77% |
| Modular cap 4, seed 237 | 10,29% | 18,31% |
| Verifier: giữ số từ ảnh | 4,55% | 5,30% |

Cao nhất quan sát trên Joint_nonGAN: **Local gate: loss history sạch**, 440/3168 (13,89%).

Cao nhất quan sát trên RealESRGAN_x2plus: **Local gate: loss history sạch**, 621/3168 (19,60%).

Lượt sinh/evaluate cache stress gốc: peak allocated **276 MB**, peak reserved **514 MB** (PyTorch; bộ đếm được reset ở bước sinh stress, không đo peak toàn bộ lượt train hoặc mọi bộ nhớ driver).

## 7. Ví dụ ảnh và prior

<!-- gallery: ../artifacts/report/residual_prior/examples.json -->

## 8. Tái lập

Code: meterread.history.residual_prior và meterread.training.residual_prior. API import: ResidualPriorFusion. Dataloader: LocalGateDataset và compact_record. Checkpoint, seed, SHA256 và per-case CSV: runs/residual_prior_v1/. Tài liệu kiến trúc/công thức: docs/0_2026-10-21_RESIDUAL_PRIOR.md.

History và burst đều mô phỏng. Mạng mới chạy trên render và kiểm tra chuyển nguồn Quanhui; chưa train end-to-end SR–OCR–history hoặc đánh giá với sổ ghi số thật.
