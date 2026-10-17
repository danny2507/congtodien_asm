# Mở rộng dữ liệu, 14/10/2026

Đã tải thêm **hai nguồn độc lập với Quanhui**: dbortnik và yamaton. Giữ nguyên manifest 22 ảnh Quanhui cũ ở test; không lấy nhãn hay ảnh của chúng để train/val. Dữ liệu mới phục vụ hai phép kiểm khác nhau: học với strip ghép từ glyph thật, và kiểm tra trên ảnh counter chụp thật của một nguồn khác.

## 1. dbortnik/digitsDataset: glyph công tơ cơ trong phòng thí nghiệm

[Repo tác giả, GPL-3.0](https://github.com/dbortnik/digitsDataset), ghim commit `27a0ae75630d460f8aa9f5363c1be2a76fd09114`. ZIP **94,763,490 bytes**, SHA-256 `c3ecd9b7ed9afa4a26c8c16c3c296761e20f628052ab9902aa9c6433c4a30a9d`; có **22.286 PNG 80×100**, nhãn lấy từ thư mục lớp 0–9. README và LICENSE được giữ tại `data/raw/extra_bortnik/`.

[Bài báo nguồn](https://doi.org/10.3390/fi16110402), mục 3.4, mô tả camera cố định trước counter cơ trong phòng thí nghiệm, tăng counter bằng xung và ghi nhận nhãn từ số xung. Bài báo mô tả 3.500 trạng thái/21.000 ảnh digit; archive hiện tại có số ảnh khác, vì vậy thống kê project dựa trên archive thực tải. Đây không phải MNIST hay bộ LCD. Kích thước file phát hành không chứng minh ảnh có chi tiết quang học gốc tương ứng; không coi ảnh glyph là HR chụp đồng thời với LR.

Tên glyph có dạng `class_position_index.png`. Chia bảo thủ theo **block 500 của index cuối**: block 1 → validation, block 3 → test, các block khác → train. Ý nghĩa index là capture index được suy luận từ tên file và quy trình nguồn, chưa có data dictionary xác nhận; không xem nó là device ID. Loại các index trong khoảng `[boundary−50,boundary+50)` tại 500, 1000, 1500, 2000, tạo vùng đệm 100 index quanh ranh giới train/val/test. Còn **20.616 glyph**, loại 1.670 glyph bởi vùng đệm. Kiểm decoded-pixel SHA-256 giữa các split; nếu có hash trùng ở nhiều split, bỏ tất cả các bản đó trước khi ghép. Archive này có **0 hash trùng giữa split**. Chưa bảo đảm loại mọi near-duplicate; không khẳng định khả năng khái quát sang thiết bị mới từ split nội bộ này.

Từ các pool glyph riêng của từng split, ghép strip **6 số, 48×192**:

| Split | Strip |
| --- | ---: |
| train | 4.096 |
| val | 512 |
| test | 512 |

**Đây là ảnh tổng hợp bằng cách ghép glyph thật**, không phải 5.120 ảnh chụp nguyên counter. Mỗi strip ghi hash của 6 glyph và block nguồn; ghép sau khi tách nguồn, không tái sử dụng glyph test trong train. Các nhãn strip được sinh từ lớp của glyph đã chọn, giữ zero đầu. Không suy ra lịch sử tiêu thụ hay đơn vị kWh cho những strip này. LR dùng train SR do project tạo bằng degradation/downsampling; không phải cặp LR/HR chụp thật.

Manifest: `data/processed/extra_dbortnik/manifest.csv`, SHA-256 **`749788ebe2c92f00e17522a3ebd7e57b73174542a9c94ad237b9a01a1c7642ea`**. Provenance glyph đầy đủ: `data/metadata/extra_dbortnik_glyphs.json`. Manifest thử ban đầu trước vùng đệm chỉ giữ để truy vết ở `data/metadata/extra_dbortnik_manifest_before_embargo.csv`; không dùng nó để chạy kết quả cuối.

## 2. yamaton/water-meter-reading: counter thật và CSV đọc tay

[Repo nguồn, MIT](https://github.com/yamaton/water-meter-reading), ghim commit `5e3031daef4232b29457d13d313f4826f4b912f0`. Tải **96 JPEG crop gốc 480×160**, lấy trải đều từ 199 JPEG có tên khớp `manual_reading.csv`. Khác với tên file Quanhui, nhãn ở đây có CSV đọc tay và hàm mapping trong notebook nguồn: `seven_digits(n) = ('%06d' % n) + '0'`.

Ảnh chứa 6 bánh số chuyển động và một số 0 in cố định bên phải. Crop `[17,28,418,139]` trong ROI gốc cố định giữ **6 bánh số chuyển động**, bỏ số 0 in cố định. Nhãn là reading trong CSV padding thành **6 số phần nguyên**, ví dụ reading 856 → `000856`. Không coi vị trí cuối là một chữ số thập phân; chỉ chấm chuỗi OCR, không gọi đơn vị của dữ liệu này là kWh. Trạng thái đang chuyển số vẫn theo nhãn tác giả, có thể gây mơ hồ khi nhìn ảnh.

Đây là ảnh một đồng hồ nước với camera cố định. **Cả 96 ảnh chỉ nằm ở test**, cùng `group_id=yamaton_single_water_meter`; không chia ngẫu nhiên các thời điểm của cùng camera ra train/val để rồi gọi là kiểm tra thiết bị độc lập. Các frame có tương quan, đây là kiểm tra chuyển nguồn nhỏ. Không có HR reference riêng, không có burst chụp thật trong manifest này.

Manifest: `data/processed/extra_yamaton/manifest.csv`, SHA-256 **`66cfcbc98bea46a45415579824b50a5094ae7efa53ce5ba73b209480c2f8bd0a`**. CSV, notebook mapping, README, LICENSE và selection được giữ ở `data/raw/extra_yamaton/`. Ảnh tổng hợp xem crop: `data/processed/extra_yamaton/preview.jpg`.

## Schema và tái tạo

Cả hai manifest có `image`, `label`, `text`, `split`, `group_id`, `domain`, `digit_length=6`. Đường dẫn `image` tính từ root project; `label` và `text` là chuỗi, không ép thành integer khi đọc CSV. Domain dbortnik là `synthetic_composition_real_dbortnik_glyphs`; domain yamaton là `real_yamaton_water_six_integer_wheels`. Các cột bổ sung ghi source family, hash và box/provenance. `paired_capture=False` nghĩa là không có cặp LR/HR chụp thật.

```powershell
.venv/Scripts/python.exe -m meterread.preparation.download_extra_datasets
.venv/Scripts/python.exe -m meterread.preparation.prepare_extra
```

Downloader ghim commit, giới hạn từng file, resume/retry, kiểm SHA archive dbortnik, lưu license. Không cần tải GB dữ liệu: archive chính 94,76 MB, nguồn yamaton chỉ 96 ảnh nhỏ. Chạy lại preparation ghi đè các ảnh ghép với cùng seed; không chạy khi job training/evaluation đang đọc manifest đó.

## ICPR 2026 Low-Resolution License Plate Recognition

Cuộc thi người dùng nhắc đến khớp [ICPR 2026 LRLPR](https://icpr26lrlpr.github.io/): hạn nộp **01/03/2026**, đã kết thúc. Dataset sau cuộc thi mang tên [LRLPR-26](https://github.com/raysonlaroca/lrlpr-26-dataset): 20.000 training tracks và 3.000 test tracks có annotation. Mỗi train track có 5 LR + 5 HR của cùng biển; test có 5 LR. LR và HR chụp ở thời điểm khác nhau, không tự động coi là cặp đăng ký pixel chính xác.

**Repo được công bố không có nghĩa là file tải tự do.** Quy trình hiện tại vẫn yêu cầu license được điền/ký và gửi từ email trường đến `rayson@ppgia.pucpr.br`. Chưa tải LRLPR-26 và chưa gửi giấy tờ/email thay người dùng. Không dùng link mirror không rõ quyền để né quy trình. Có thể tham khảo cách học SR/OCR và gộp nhiều frame; model nhận dạng biển có chữ cái và layout khác không thay trực tiếp recognizer 6 số của counter. Chỉ báo transfer learning nếu thực sự tải được dữ liệu hợp lệ và thực hiện huấn luyện.

## Các nguồn chưa dùng

- [SCUT-WMN](https://github.com/HCIILAB/Water-Meter-Number-DataSet): link OneDrive vẫn dẫn đến đăng nhập khi thử download; không tải.
- [Dryad word-wheel 2026](https://doi.org/10.5061/dryad.7d7wm3860): download trực tiếp HTTP 403; API download yêu cầu bearer token. Không có dữ liệu mới từ nguồn này trong kết quả.
- [jomjol/neural-network-digital-counter-readout](https://github.com/jomjol/neural-network-digital-counter-readout): current tree không có ZIP `data_raw_all.zip` nêu trong tài liệu cũ, cũng không thấy LICENSE ở repo hiện tại. Không đưa vào tập huấn luyện của phiên này.
