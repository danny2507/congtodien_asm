# Học từ pipeline biển số độ phân giải thấp

Đã kiểm tra nguồn ngày 14/10/2026. Cuộc thi khớp mô tả là [ICPR 2026 LRLPR](https://icpr26lrlpr.github.io/), đóng submission ngày 1/3/2026. Bài tổng kết do ban tổ chức và các đội viết: [Laroca et al., 2026](https://arxiv.org/html/2604.22506v1#S3.SS1).

## Điều rút ra từ nguồn chính

Đội nhất DLmath đạt 82,13%: SR + OCR, teacher–student, EMA, loss tái tạo/nhận diện/perceptual/KL; gộp logits 5 frame. Bài không nêu adversarial loss cho đội nhất. Các đội mạnh khác cũng tận dụng nhiều frame; SR không phải thành phần bắt buộc của mọi đội.

[Repo tham dự công khai](https://github.com/vngclinh/ICPR-2026/tree/main/MultiFrame-LPR) có một baseline RRDB SR và các phương án OCR nhiều frame. Đây là repo tham dự, không xác nhận là code đội nhất. Repo chưa khai báo license; implementation trong project này được viết riêng từ ý tưởng kiến trúc.

[ESRGAN chính thức](https://github.com/xinntao/ESRGAN) dùng RRDB không BatchNorm và có các trọng số PSNR/perceptual cùng phép nội suy mạng. Bản thử của project dùng RRDB nhỏ và discriminator hinge; không gọi đó là bản tái lập đầy đủ ESRGAN.

## Thí nghiệm của project

Đây là lựa chọn triển khai của project dựa trên các nguồn trên, chưa phải kết quả của cuộc thi:

1. SR ×2 thực sự: ảnh LR 24×96 → ảnh HR 48×192. Pilot cũ chỉ phục hồi ở cùng kích thước.
2. Khởi tạo residual bằng 0 để đầu ra bắt đầu gần phép nội suy.
3. Train warm-up bằng tái tạo + OCR/feature/distillation; sau đó tách hai nhánh có/không adversarial từ cùng checkpoint, cùng dữ liệu và ngân sách epoch.
4. Chấm một frame và gộp logits 5 frame; đối chiếu exact chuỗi số, không chỉ PSNR/SSIM.
5. Bổ sung dữ liệu thật hoặc ghép glyph thật, ghi rõ nguồn, cách chia và loại ảnh. Ảnh ghép không được báo là ảnh công tơ thực địa.
6. Chọn checkpoint/calibration bằng validation. Giữ nguyên test đã xem từ pilot cũ; báo nó là kiểm tra hồi quy, không coi là test mới chưa từng xem.

Tài nguyên 6 GB không cho phép mặc định tái lập các backbone/ensemble lớn của cuộc thi. Bản nhỏ kiểm tra từng ý tưởng có đối chứng; kết quả không so trực tiếp với recognition rate biển số 7 ký tự của ban tổ chức.
