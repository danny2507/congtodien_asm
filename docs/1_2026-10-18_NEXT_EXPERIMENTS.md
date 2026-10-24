# Hướng thử nghiệm tiếp theo

Đề xuất ngày 18/10/2026. **Mục 1 đã triển khai và chạy pilot:** [phương pháp/API](0_2026-10-18_LOCAL_HISTORY_GATE.md), [kết quả](../reports/2026-10-18_RESULTS_LOCAL_HISTORY_GATE.md). Lượt 21/10 bổ sung [mạng residual nhiều nhánh](0_2026-10-21_RESIDUAL_PRIOR.md), so 20 phương pháp/cấu hình với head MLP, GRU/attention, ablation LR quality/giá trị ledger/cap và kiểm tra chuyển nguồn Quanhui. Mục 2–3 dưới đây chưa được huấn luyện hoặc đánh giá. Ưu tiên head/adapter nhỏ, tận dụng OCR/SR đã freeze và dữ liệu phát triển.

## 1. Gate cục bộ theo chất lượng từng bánh số

Gate hiện tại trả một hệ số cho toàn chuỗi. Ảnh công tơ có thể chỉ bị lóa/che một bánh trong khi các bánh còn lại rõ. Thử mô hình tách **độ phù hợp toàn history** và **mức sử dụng history tại từng bánh**.

Đầu vào quan sát gồm entropy/margin mỗi bánh, đồng thuận frame, saturation/độ nét/vùng che ước lượng từ LR và độ khớp ứng viên với prior. Global gate xử lý history nhầm/thay; local gate học vị trí nào được phép đổi theo history. Giữ H(y) trên toàn số khi giải mã để duy trì quan hệ giữa các bánh và phép nhớ; tránh ghép độc lập các chữ số từ những ứng viên khác nhau.

Học bằng các nhóm **cùng ảnh, nhiều history**: sạch, thiếu kỳ, lệch sổ gần và nhầm thiết bị. Thêm các cặp **cùng history, vùng suy giảm dịch sang bánh khác**. Mask attack thật chỉ làm nhãn phụ ở train; inference lấy chất lượng từ ảnh. Ca history rất gần nhưng sai giúp kiểm tra gate dựa vào bằng chứng thay vì chỉ khoảng cách số.

ABINet đã có gated vision–language fusion [11]; NCAP phân tích tác hại của prior sai trong SR [10]. Giả thuyết cần kiểm chứng ở đây là **history ghi số ngoài hệ thống có thể lỗi thời, kết hợp độ tin cậy cục bộ và ràng buộc toàn số**. Đây là ứng viên đóng góp cần ablation, chưa phải tuyên bố “đầu tiên”.

Pilot: 1.024 phòng train và 256 phòng validation, mỗi phòng 4 history variants; chia phòng trước khi mở rộng. Cache OCR và train MLP nhỏ. Đối chứng: image-only, rule tune trên cùng validation, scalar CatBoost hiện tại, global MLP cùng ngân sách tham số, local gate bỏ quality và local gate bỏ nhóm counterfactual. Đây là hướng thử trước vì phần học gate có thể chạy từ feature cache trên CPU.

## 2. Adapter SR nhận history qua gate

TATT đưa prior từ recognizer vào phục hồi ảnh [9]. NCAP dùng biểu diễn trước lớp phân loại để giảm tác động prior sai [10]. Mở rộng cần thử của project là đưa **prior ghi số theo thời gian** vào adapter SR thông qua gate học được từ ảnh ban đầu và history.

So ba cách conditioning: số MAP history, phân phối mềm theo bánh và embedding chuỗi history. Adapter residual/FiLM nhỏ điều chỉnh feature SR; giữ backbone và OCR freeze. Có nhánh history-null và fallback ảnh-only. Tính gate từ lượt OCR ban đầu; đánh giá lại history sai sau SR để phát hiện việc prior tự củng cố dự đoán.

Pilot: cùng 1.024/256 phòng, batch khởi đầu 2–4, mixed precision. Đo peak VRAM trước khi tăng batch trên GPU 6 GB. So adapter không history, adapter luôn nhận history và adapter có gate, giữ cùng capacity/số bước. Đích đánh giá là exact match và số ảnh đúng bị sửa sai; PSNR/SSIM là chỉ số phụ.

## 3. Kiểm chứng ứng viên bằng ảnh LR

Lấy top-K số đọc từ OCR và prior. Render lại từng ứng viên, áp dụng một họ degradation có giới hạn rồi so với LR quan sát được. Điểm phù hợp ảnh bổ sung bằng chứng cho reranker/gate khi history gần nhưng sai.

Ý tưởng là một verifier dựa trên mô hình tạo ảnh, sử dụng renderer và phép suy giảm đã có. Đây là đề xuất cho project. Thử đầu tiên trên render/glyph; với ảnh thật cần xét font, nền và vị trí bánh để tránh loại ứng viên đúng vì renderer lệch nguồn. Dùng chung ngân sách tìm tham số cho mọi ứng viên, không cung cấp seed/plan thật khi inference.

Pilot: 256 phòng validation, K = 5 hoặc 10; verifier dựa trên biên/gradient của LR, so với reranker chỉ dùng logit OCR + prior. Báo cả candidate recall: nếu nhãn đúng không nằm trong top-K thì verifier không thể sửa được. Bản đầu dùng renderer/degradation CPU, chưa cần train generator.

## Protocol đánh giá chung

Mọi baseline nhận đúng cùng mã mẫu, nhãn, số bánh, frame, history và calibration. Khóa model/lựa chọn trên validation rồi sinh test bằng seed/phòng mới; các tập xác nhận đã dùng để chọn hướng nghiên cứu thuộc dữ liệu phát triển của vòng tiếp theo. Ảnh thật giữ theo nhóm nguồn/thiết bị; các phiên bản suy giảm/history của cùng ảnh cùng nhóm.

Đánh giá exact match, sai thành đúng, đúng thành sai, NLL/calibration, coverage–risk và latency/VRAM. Báo riêng history sạch, nhầm gần, nhầm xa, lỗi thời/thay thiết bị và không history. So paired theo phòng/ảnh nguồn, không xem mỗi attack là một thiết bị độc lập.

## Tài liệu liên quan

[9] Jianqi Ma, Zhetong Liang and Lei Zhang. [A Text Attention Network for Spatial Deformation Robust Scene Text Image Super-Resolution](https://openaccess.thecvf.com/content/CVPR2022/html/Ma_A_Text_Attention_Network_for_Spatial_Deformation_Robust_Scene_Text_CVPR_2022_paper.html). CVPR, 2022, pp. 5911–5920.

[10] Dongwoo Park and Suk Pil Ko. [NCAP: Scene Text Image Super-Resolution with Non-CAtegorical Prior](https://arxiv.org/abs/2504.00410). WACV, 2025. Xem mục 3.2–3.3 về prior sai và overconfidence.

[11] Shancheng Fang, Hongtao Xie, Yuxin Wang, Zhendong Mao and Yongdong Zhang. [Read Like Humans: Autonomous, Bidirectional and Iterative Language Modeling for Scene Text Recognition](https://arxiv.org/abs/2103.06495). CVPR, 2021, pp. 7098–7107. Xem mục 3.3 về gated fusion.

Nguồn của các phép attack được ánh xạ riêng tại [1_2026-10-18_ATTACK_RELATED_WORK.md](1_2026-10-18_ATTACK_RELATED_WORK.md). Rà soát này xác định các công trình gần thiết kế; mức mới của phương pháp cuối cùng cần đối chiếu tiếp sau khi chốt công thức và protocol.
