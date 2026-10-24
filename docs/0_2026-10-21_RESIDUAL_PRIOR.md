# Hiệu chỉnh prior có giới hạn và mạng nhiều nhánh

Thực nghiệm ngày 21/10/2026, tiếp nối pilot local gate. Đích là so sánh cách đưa history vào nhận dạng, xét cả exact match và số ca ảnh đúng bị history sửa sai.

## Kiến trúc

| Component | Đầu vào | Xử lý | Đầu ra |
|---|---|---|---|
| SR–OCR cố định | Burst 5 crop LR | Joint SR không GAN + OCR đã train | Phân phối 10 chữ số ở 5 bánh nguyên |
| Wheel encoder | Feature OCR/quality của mỗi bánh | Hai lớp Linear, SiLU, hidden 32 | 5 wheel token |
| History encoder | Tối đa 18 kỳ; delta có dấu, missing mask, tuổi kỳ, chỉ số tương đối, nước nếu có | GRU 8 → 32 | Chuỗi history token |
| Cross attention | Wheel token query; history token key/value | Multi-head attention, 2 head | Bằng chứng khớp theo bánh |
| Global encoder | Feature OCR/history/candidate quan sát được | Linear + SiLU | Context toàn chuỗi |
| Match encoder | Pool wheel, attention, history cuối và global context | Linear + SiLU | Feature chung |
| Budget head | Feature chung | Linear + sigmoid × cap | B(x,h), mức can thiệp tối đa |
| Candidate head | Context, 12 candidate feature, embedding 5 chữ số | MLP + tanh | Hiệu chỉnh điểm của từng số |
| Decoder | Điểm ảnh + hiệu chỉnh | MAP và chuẩn hóa toàn không gian | Số đọc, confidence, KL và budget |

Mạng sử dụng prior tiêu thụ H(y) thiết kế sẵn và các feature của scalar gate nền. Phần học mới là mã hóa ledger, đối chiếu với OCR và điều chỉnh điểm ứng viên; không train lại SR/OCR hoặc thay H(y) bằng mô hình dự báo tiêu thụ học được. Kiến trúc modular có 19.946 tham số, bản MLP flattened có 16.330 tham số; đây là so sánh kiến trúc pilot với capacity khác nhau, không phải ablation khớp chính xác số tham số.

## Cách đưa prior vào

`s(y) = log P_image(y) + delta(y)` với `delta(y) = B(x,h) * tanh f(y,x,h)`.

`B(x,h) = cap * sigmoid b(x,h)`; không có history thì delta = 0. Lớp cuối candidate head khởi tạo bằng 0 để model bắt đầu từ phân phối ảnh. Phân phối ảnh gốc được giữ; history không làm mềm likelihood OCR như local gate trước đó.

Mỗi residual nằm trong [−B, B]. Vì vậy, nếu hai số có chênh lệch điểm ảnh lớn hơn 2B, residual không thể đảo thứ tự của chúng. Giới hạn này bảo vệ mức thay đổi điểm; khả năng sửa đúng hay sai vẫn phải đo bằng dữ liệu.

Candidate set gồm image top-64 hợp với history top-64, bỏ trùng. Thêm ứng viên ảnh tốt nhất nằm ngoài hợp làm fallback với delta = 0. Mọi số ngoài tập được giữ nguyên điểm ảnh. Decoder tính normalizer gồm cả xác suất ảnh ngoài tập; confidence không phải softmax chỉ trên top-K. Không thêm nhãn đúng vào candidate set. Candidate recall được báo để thấy giới hạn sửa lỗi do tập ứng viên.

## Baseline và ablation

- History-only; image-only; posterior luôn dùng history; soft rule tune trên validation; scalar CatBoost.
- Scalar/local MLP ở pilot trước: đủ quality + đối chứng, bỏ quality, loss chỉ history sạch.
- Tempered prior: cộng log prior có hệ số chọn trên validation.
- Bounded prior: cộng log prior qua tanh và budget scalar đã có.
- Top-K prior: chỉ đổi điểm trong top-10 do ảnh tạo ra.
- Bounded MLP dùng history flattened và modulation; bỏ GRU/attention.
- Modular bounded; modular cap nhỏ + phạt KL mạnh; modular cap lớn + bỏ phạt KL.
- Modular ẩn giá trị ledger: zero 8 feature/token, giữ encoder và mask độ dài, H(y), global feature; modular bỏ feature quality từ LR.
- Thêm seed 237 cho cấu hình modular cap 4.
- History verifier: giữ nguyên số image-only, chỉ dùng xác suất posterior scalar gán cho chính số đó để xét ngưỡng cho qua. Không lấy confidence của một số fusion khác.

Tempered/top-K dùng cùng sparse candidate framework; đây là baseline triển khai của project. Các checkpoint pilot cũ được giữ nguyên, kể cả rule đã tune trên đúng validation đang dùng. Các model mới cũng chọn epoch và cấu hình trên validation đó.

## Train và đánh giá

Tái sử dụng 1.024 phòng train và 256 phòng validation của pilot, mỗi phòng 12 cặp. Train reading NLL, tăng trọng số cho ca ảnh sai nhưng nhãn nằm trong candidate set; thêm phạt KL so với phân phối ảnh trên ca ảnh đúng. KL dùng nhãn đúng chỉ trong loss train. Mọi input inference bỏ truth, scenario, attack, seed và mask suy giảm thật.

Sau khi khóa model, sinh test mới 1.024 phòng (12.288 cặp) và stress 512 phòng (6.144 cặp) bằng namespace seed 2026102103/2026102104. Test/stress đã báo ở pilot trước không dùng để fit hoặc chọn model vòng này. Stress có composition riêng localized motion blur + stale history; độ khó thực tế phải đọc từ image-only baseline.

Rà soát provenance loại **8 phòng mỗi tập** đã được dùng ở lượt debugging smoke trước khi khóa model. Kết quả chính chấm **1.016 phòng test / 12.192 cặp** và **504 phòng stress / 6.048 cặp**; mọi biến thể cùng phòng được loại cùng nhau. Không fit lại model sau bước này. Cache gốc giữ nguyên, evaluator tạo mask loại và ghi room ID trong `cohort_exclusions`.

Primary được chọn trong hai cấu hình modular bounded/conservative bằng validation exact, rồi harmful count và NLL. Model đạt cao nhất quan sát trên test được báo riêng với primary chọn trước test. Bootstrap ghép theo phòng, bao gồm tất cả view/history trong phòng. Không xem 12 cặp của một phòng là 12 thiết bị độc lập.

Secondary accuracy lấy cấu hình có validation cao nhất trong cả 7 head mới từ metadata đã khóa (cap 12). Báo riêng CI của secondary với rule/CatBoost/local/MLP. Không đổi model hoặc train tiếp sau khi xem kết quả test.

Chấm exact, sửa sai thành đúng, đúng thành sai, NLL toàn không gian, coverage/ngưỡng 0,95, sai được cho qua, latency head và VRAM. Ngưỡng 0,95 chỉ là diagnostic; không được xem là risk đã được calibration riêng. History-only có ca không dự báo và verifier là quyết định đọc/kiểm tra nên NLL được tách khỏi bảng so phân phối.

Kiểm tra chuyển nguồn bổ sung dùng đúng **22 crop Quanhui × L0–L5 × 24 history = 3.168 cặp mỗi nhánh ảnh**, trên Joint và Real-ESRGAN. Các ảnh đã được kiểm tra trong nghiên cứu trước nên kết quả là chuyển nguồn exploratory; không chọn checkpoint/tham số bằng nhãn Quanhui. Mạng residual hiện chỉ nhận 5 bánh, chưa chuyển sang 6 bánh của yamaton. Mọi bảng Quanhui ghi đủ nhánh ảnh và cùng số mẫu; baseline ảnh/CatBoost phải khớp log cũ.

## Tái lập và API

```powershell
.venv/Scripts/python.exe -m meterread.training.residual_prior --output runs/residual_prior_v1 --epochs 35
.venv/Scripts/python.exe -m meterread.evaluation.residual_prior --run runs/residual_prior_v1
.venv/Scripts/python.exe -m meterread.evaluation.residual_prior_real --run runs/residual_prior_v1
.venv/Scripts/python.exe -m meterread.analysis.verify_residual_prior --run runs/residual_prior_v1
.venv/Scripts/python.exe -m meterread.reporting.residual_prior_report --run runs/residual_prior_v1
```

```python
from meterread.history.residual_prior import ResidualPriorFusion

fusion = ResidualPriorFusion("runs/residual_prior_v1")
result = fusion.predict(probabilities, history, lr_frames, frame_probabilities)
print(result["prediction"], result["budget"], result["kl_from_image"])
```

Chạy từ ảnh crop bằng [examples/read_meter_residual.py](../examples/read_meter_residual.py), hoặc import hàm `read_meter` trong ví dụ. Truyền temperature của nhánh ảnh: `4.0680966377` cho benchmark render hiện tại; trên Quanhui dùng calibration riêng của Joint/Real-ESRGAN. `--aligned` dành cho burst đã chuẩn bị đúng 24×96 có 6 slot hình học.

```powershell
.venv/Scripts/python.exe examples/read_meter_residual.py --frames frame0.png frame1.png frame2.png frame3.png frame4.png --history history.json --temperature 4.0680966377 --aligned
```

Đầu vào xác suất 5 bánh nguyên; LR RGB uint8 với 6 slot hình học; temperature dùng như nhánh ảnh cố định. `LocalGateDataset` tiếp tục cung cấp data/feature cache; tensor history và candidate do `compact_record` dựng từ evidence quan sát được. Checkpoint và metadata trong `runs/residual_prior_v1/`; kết quả review ở `reports/2026-10-21_RESULTS_RESIDUAL_PRIOR.md`.
