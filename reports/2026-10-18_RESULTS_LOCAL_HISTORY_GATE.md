# KẾT QUẢ PILOT GATE THEO TỪNG BÁNH SỐ

**Ngày 18/10/2026**

**Kết quả chính:** local gate đạt **84,33%** trên test, so với scalar CatBoost **83,63%** và rule **83,40%**. Trên stress, local đạt **94,47%**, scalar CatBoost **94,60%**. Đây là pilot render/history mô phỏng.

## 1. Thiết lập

Train/validation: 1.024/256 phòng độc lập. Test: **512 phòng, 6.144 cặp**; stress: **256 phòng, 3.072 cặp**. Mỗi phòng có 3 burst × 4 history; chấm đủ 5 bánh số nguyên, gộp logit 5 frame. Các policy nhận cùng ảnh/history/nhãn. Test được sinh sau khi khóa model bằng validation.

Local gate điều chỉnh likelihood OCR từng bánh bên trong expert history; gate toàn chuỗi quyết định mức trộn với ảnh. Giải mã cả số cùng prior H(y). Head học phần điều chỉnh trên scalar CatBoost đã freeze; SR/OCR giữ nguyên.

Đặc trưng ảnh lấy từ LR: saturation, độ nét, gradient, tương phản và biến thiên frame. Train dùng cùng ảnh với history sạch/lệch gần/nhầm phòng/rỗng. Stress dùng localized motion blur và history thiếu đuôi; các họ lỗi này đã xuất hiện trong nghiên cứu pipeline trước đó.

## 2. Kết quả cùng mẫu

| Phương pháp | Test: 6.144 cặp | Stress: 3.072 cặp |
|---|---:|---:|
| Image-only | 4988/6144 · 81,18% | 2880/3072 · 93,75% |
| Scalar CatBoost đã freeze | 5138/6144 · 83,63% | 2906/3072 · 94,60% |
| Rule tune trên validation pilot | 5124/6144 · 83,40% | 2895/3072 · 94,24% |
| Scalar MLP + quality + đối chứng | 5158/6144 · 83,95% | 2904/3072 · 94,53% |
| Local gate + quality + đối chứng | 5181/6144 · 84,33% | 2902/3072 · 94,47% |
| Local gate bỏ quality | 5167/6144 · 84,10% | 2893/3072 · 94,17% |
| Local gate: loss chỉ history sạch | 5138/6144 · 83,63% | 2896/3072 · 94,27% |

| Policy | Test sửa đúng / gây sai | Stress sửa đúng / gây sai |
|---|---:|---:|
| Rule tune trên validation pilot | 157 / 21 | 22 / 7 |
| Scalar CatBoost đã freeze | 158 / 8 | 27 / 1 |
| Scalar MLP + quality + đối chứng | 178 / 8 | 27 / 3 |
| Local gate + quality + đối chứng | 205 / 12 | 28 / 6 |

Sửa đúng/gây sai được tính so với image-only trên đúng cùng cặp.

<!-- pagebreak -->

## 3. Đối chiếu và ablation

| Local đầy đủ trừ baseline | Test: điểm phần trăm [CI 95%] | Stress: điểm phần trăm [CI 95%] |
|---|---:|---:|
| Image-only | +3,14 [+2,60; +3,73] | +0,72 [+0,23; +1,27] |
| Rule tune trên validation pilot | +0,93 [+0,62; +1,25] | +0,23 [+0,00; +0,46] |
| Scalar CatBoost đã freeze | +0,70 [+0,44; +0,99] | -0,13 [-0,36; +0,07] |
| Scalar MLP + quality + đối chứng | +0,37 [+0,18; +0,59] | -0,07 [-0,26; +0,10] |
| Local gate bỏ quality | +0,23 [+0,08; +0,41] | +0,29 [+0,03; +0,62] |
| Local gate: loss chỉ history sạch | +0,70 [+0,44; +0,99] | +0,20 [-0,10; +0,55] |

Bootstrap 3.000 lần theo phòng, giữ chung mọi view/history của một phòng. Các khoảng này chưa điều chỉnh nhiều phép so sánh.

Trên test, quality tăng thêm **14 ca đúng** so với local bỏ quality; số ca gây hại giảm **21 → 12**. So với loss chỉ history sạch, đối chứng tăng thêm **43 ca đúng** và giảm gây hại **46 → 12**. So với CatBoost cũ, local sửa được nhiều lỗi hơn nhưng gây hại **12 so với 8 ca test**, và **6 so với 1 ca stress**. Bản đầy đủ chưa cải thiện đồng đều so với scalar CatBoost trên cả hai tập.

| Head | Tham số | Epoch chọn bằng validation |
|---|---:|---:|
| Local gate + quality + đối chứng | 5410 | 27 |
| Scalar MLP + quality + đối chứng | 5449 | 1 |
| Local gate bỏ quality | 5410 | 8 |
| Local gate: loss chỉ history sạch | 5410 | 1 |

## 4. Ví dụ quan sát

<!-- gallery: ../artifacts/report/local_gate_pilot/examples.json -->

## 5. Tái lập

Lệnh chạy: `python -m meterread.training.local_gate`. API: `from meterread.history.local_gate import LocalHistoryFusion`. Dataloader: `meterread.datasets.local_gate.LocalGateDataset`.

Chi tiết: docs/0_2026-10-18_LOCAL_HISTORY_GATE.md. Checkpoint, manifest và dự đoán từng mẫu: runs/local_history_gate_pilot/. Kết quả này là pilot trên render và history mô phỏng; các cặp dùng chung phòng được đánh giá theo nhóm nguồn.
