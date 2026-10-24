# Dữ liệu và giới hạn đánh giá

Kiểm tra nguồn ngày 13/10/2026. Thử nghiệm nhỏ dùng dữ liệu tổng hợp của project; bộ ảnh thật dưới đây chỉ dùng kiểm tra chuyển miền.

## Bộ thật đã tải: QuanhuiZhao/water-datasets

[Nguồn tác giả](https://github.com/QuanhuiZhao/water-datasets) cho phép sử dụng phi thương mại. Archive ghim commit `0f821cbc8ec48e67c039a0d9c13a7be66bbedff3`, dung lượng **9,233,579 bytes**, có **1,070 ảnh JPEG 320×240**. Metadata và SHA-256 ở `data/raw/quanhui_water/source.json`; README nguồn được giữ nguyên.

README không công bố schema nhãn hay định danh thiết bị. Tên ảnh có chuỗi 5 hoặc 6 chữ số, đôi khi thêm số bản sao trong ngoặc. Không tự động coi toàn bộ tên ảnh là ground truth đã được tác giả xác nhận. Trong 688 ảnh tên 5 chữ số (272 giá trị khác nhau), lấy 24 giá trị trải đều để xem trực tiếp; loại 2 ảnh khó đọc, giữ **22 ảnh** đã đối chiếu nhãn với ảnh và khoanh vùng counter bằng mắt. Quyết định, nhãn và box có trong `data/metadata/quanhui_audit.json`; tấm tổng hợp ảnh gốc là `data/raw/quanhui_water/audit.jpg`.

Các crop giữ **5 bánh số đen**, giữ số 0 đầu; không có nhãn phần thập phân đỏ. Đây là đồng hồ nước, không phải công tơ điện. Chỉ chấm exact string và digit accuracy; không báo sai số kWh từ bộ này. Khi dùng model 6 vị trí của project, cần đặt nội dung 5 bánh vào 5 vị trí đầu và thêm nền trống cho vị trí cuối; chỉ chấm 5 vị trí thật. Cách chuyển hình học này phải được ghi rõ khi báo kết quả.

Toàn bộ 22 ảnh nằm ở **test**, cùng `group_id=quanhui_real_all`; không dùng để train hoặc chọn checkpoint. Vì nguồn không có device IDs, không thể khẳng định chia theo ảnh hay tên reading tạo được các tập thiết bị độc lập. Giữ toàn bộ nguồn thật ở ngoài train/val tránh vấn đề này. Mẫu nhỏ được chọn theo khả năng đọc, ảnh cùng loại thiết bị có thể tương quan; kết quả chỉ là smoke test, không đại diện độ chính xác triển khai.

```powershell
.venv/Scripts/python.exe -m meterread.preparation.download_datasets
.venv/Scripts/python.exe -m meterread.preparation.prepare_real
```

Downloader có resume `.part`, retry, kiểm checksum archive, chặn vượt ngân sách mặc định 30 MB và kiểm đường dẫn khi giải nén. Manifest kết quả: `data/processed/real_water/manifest.csv`.

| Cột | Ý nghĩa |
| --- | --- |
| `image`, `source_image` | Đường dẫn tương đối root project đến crop PNG và ảnh gốc |
| `label`, `digit_length` | Chuỗi ASCII 5 số; đọc CSV như string để giữ zero đầu |
| `split`, `group_id`, `domain` | `test`, `quanhui_real_all`, `real_water` |
| `bbox_xyxy`, `bbox_source` | Box pixel trong ảnh gốc, do `manual_visual_review` |
| `label_source`, `source_sha256` | `filename_and_visual_review`, checksum ảnh gốc |

Box được dùng như vùng crop đã chọn bằng tay, không phải annotation detector do tác giả công bố. Khi bổ sung dữ liệu, cần định danh meter/session và tách toàn bộ nhóm trước khi augmentation; không dùng augmentation của một ảnh ở nhiều split.

## Dữ liệu có sẵn bị loại khỏi bài OCR số

[goodcoffee/Meter_Reading](https://huggingface.co/datasets/goodcoffee/Meter_Reading) khai báo Apache-2.0, nhưng ảnh/JSON hiện có là **đồng hồ kim tổng hợp**, có `synth_dial_value`, `camera_matrix`, `scale-label`, không phải bộ công tơ cơ có chuỗi số. Các JSON có bbox dạng `[x,y,w,h]` và segmentation. Không chuyển góc kim thành chuỗi số hay sử dụng chúng làm ground truth OCR. Giữ các file đã có, không tải tiếp bộ sai miền.

## Các nguồn khác và tình trạng truy cập

| Bộ | Nguồn chính thức và tình trạng |
| --- | --- |
| UFPR-AMR | [Repo tác giả](https://github.com/raysonlaroca/ufpr-amr-dataset): 2,000 ảnh công tơ điện, 5 số, split 800/400/800; nhãn counter/digits. [Quy trình](https://github.com/raysonlaroca/ufpr-amr-dataset/blob/master/license-agreement.md) yêu cầu email trường đến `rblsantos@inf.ufpr.br`; nghiên cứu phi thương mại, không phân phối lại. Chưa có quyền tải. |
| Copel-AMR | [Repo tác giả](https://github.com/raysonlaroca/copel-amr-dataset): 12,500 ảnh hiện trường, gồm 2,500 ảnh lỗi/không đọc được; có vị trí counter và digit. Cần license do đại diện có thẩm quyền của trường ký, gửi `menotti@inf.ufpr.br`; tác giả không chấp nhận chữ ký sinh viên/giảng viên. PDF đã có trong `mail_xin/attachments/`. |
| SCUT-WMN | [Repo tác giả](https://github.com/HCIILAB/Water-Meter-Number-DataSet): 6,000 mẫu đồng hồ nước, phi thương mại; class 10–19 biểu diễn trạng thái đang chuyển số. OneDrive không truy cập được trong lần kiểm tra; không ép các class này thành nhãn 0–9 một cách âm thầm. |
| Word-Wheel Water Meter 2026 | [Dryad DOI](https://doi.org/10.5061/dryad.7d7wm3860): OCR 5/6 số và segmentation; ZIP 2.61 GB vượt mục tiêu thử nhỏ, endpoint download trả HTTP 403 trong phiên này. Không tải toàn bộ. |

Các bản nháp email chỉ lưu cục bộ ở `mail_xin/`; chưa gửi email, chưa ký/đồng ý điều khoản thay người dùng.
