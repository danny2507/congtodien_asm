# Pilot gate mềm theo từng bánh số

## Phương pháp

Nhánh SR–OCR giữ checkpoint Joint không GAN và temperature của đợt xác nhận cũ. CatBoost đã freeze cung cấp gate toàn chuỗi ban đầu. Một head nhỏ học phần điều chỉnh gate toàn chuỗi và năm gate cục bộ từ bằng chứng OCR, history và chất lượng ảnh LR.

Với bánh j, gate mềm g_j thuộc (0,1) điều chỉnh số mũ likelihood OCR:

`alpha_j = exp(1.5 * (1 - 2*g_j))`.

g_j = 0,5 là trung tính; g_j lớn hơn 0,5 làm giảm trọng lượng OCR trong expert có history tại bánh đó; g_j nhỏ hơn 0,5 làm sắc likelihood OCR. Giá trị này là tham số điều khiển, không phải xác suất history đúng.

Chuẩn hóa từng phân phối `p_j^alpha_j` để được q_j. Tính `Z_alpha = sum_y H(y) * product_j q_j(d_j(y))`, rồi:

`Q_alpha(y) = H(y) * product_j q_j(d_j(y)) / Z_alpha`.

`w = g_global * 0.98*Z_alpha / (0.02/100000 + 0.98*Z_alpha)`.

`P_final(y) = (1-w)*P_image(y) + w*Q_alpha(y)`.

Giải mã trên tất cả số trong support của prior và image MAP. Các bánh của một ứng viên luôn thuộc cùng một số; quan hệ phép nhớ được giữ qua H(y). Khi mọi g_j = 0,5, công thức khớp fusion scalar hiện có. Thiếu history thì w = 0 và trả về image-only.

## Đặc trưng và dữ liệu

Đặc trưng LR theo từng bánh gồm độ sáng, tương phản, tỷ lệ pixel sáng/tối, variance Laplacian, gradient và biến thiên giữa frame. Vị trí/loại attack, seed, kịch bản history và nhãn đúng chỉ dùng để tạo dữ liệu/chấm điểm; không đi vào head khi inference.

Mỗi phòng có ba burst 5 frame: một burst corruption chuẩn L0–L5; hai burst cùng kế hoạch camera nhưng di chuyển vùng glare/defocus sang hai bánh khác nhau. Mỗi burst ghép bốn history: sạch, lệch gần, nhầm phòng và rỗng. Các ảnh/history trong cùng phòng cùng split.

Pilot dùng 1.024 phòng train, 256 phòng validation, 512 phòng test và 256 phòng stress. Mỗi phòng có 12 cặp ảnh–history; test có 6.144 cặp và stress có 3.072 cặp. Stress thay localized glare/defocus bằng localized motion blur và thay history rỗng bằng thiếu đuôi sáu kỳ. Motion blur và stale history đã có trong pipeline trước đây; ở đây là tổ hợp giữ riêng cho head mới.

## Baseline và lựa chọn model

So image-only, scalar CatBoost đã freeze, rule tune trên validation pilot, scalar MLP có quality, local gate có quality, local gate bỏ quality và local gate bỏ counterfactual. Scalar MLP có ngân sách tham số gần local head; cả hai đều học phần điều chỉnh trên CatBoost ban đầu.

Các head học reading NLL, tăng trọng số bốn lần cho ca ảnh sai và nhãn đúng nằm trong candidate support. Cấu hình bỏ counterfactual khỏi loss lặp lại các clean view để giữ số bước cập nhật tương đương; thống kê chuẩn hóa feature vẫn lấy từ tập train chung. Epoch được chọn bằng exact trên validation, rồi số ca gây hại và NLL. Primary đã xác định là `local_quality_cf`; không đổi primary dựa trên test.

Chỉ sinh test/stress sau khi ghi selection và hash checkpoint. Khoảng tin cậy bootstrap theo phòng, gộp cả ba view và bốn history của cùng phòng. Không so trực tiếp tỷ lệ của pilot này với các benchmark khác cohort/số bánh trong report cũ.

## Chạy và import

```powershell
.venv/Scripts/python.exe -m meterread.training.local_gate --output runs/local_history_gate_pilot --train-rooms 1024 --val-rooms 256 --test-rooms 512 --stress-rooms 256 --epochs 40
```

```python
from meterread.datasets.local_gate import LocalGateDataset
from torch.utils.data import DataLoader

dataset = LocalGateDataset("runs/local_history_gate_pilot/data", "train")
loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

```python
from meterread.history.local_gate import LocalHistoryFusion

fusion = LocalHistoryFusion("runs/local_history_gate_pilot/local_quality_cf.pt")
result = fusion.predict(
    probabilities,       # 5 x 10, từ tổng logit 5 frame / temperature
    observed_history,    # ObservedHistory hoặc dict schema tương ứng
    lr_frames,           # uint8 RGB, 5 x 24 x 96 x 3, 6 slot hình học
    frame_probabilities, # 5 frame x 5 bánh x 10
)
print(result.prediction, result.wheel_history_gates)
```

Pilot chấm năm bánh số nguyên, với slot thứ sáu là bánh thập phân không chấm. Lượt inference đầu tính SR/OCR trên GPU; học head từ cache không cập nhật SR/OCR.

Kết quả và bảng đối chiếu: [reports/2026-10-18_RESULTS_LOCAL_HISTORY_GATE.md](../reports/2026-10-18_RESULTS_LOCAL_HISTORY_GATE.md). Per-case CSV, checkpoint và manifest nằm tại `runs/local_history_gate_pilot/`.
