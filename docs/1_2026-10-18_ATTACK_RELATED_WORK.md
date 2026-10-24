# Cơ sở nghiên cứu của mô phỏng suy giảm ảnh

Đối chiếu ngày 18/10/2026 với `src/meterread/degrade/pipeline.py` và `ops.py`. Thuật ngữ attack trong project chỉ các **common corruptions mô phỏng điều kiện chụp**. Lựa chọn phép biến đổi không tối ưu theo gradient/loss để đánh lừa model.

## Ánh xạ công trình và triển khai

| Thành phần | Công trình liên quan | Quan hệ với code hiện tại |
|---|---|---|
| Đánh giá từng loại, 5 mức L1–L5 và ảnh sạch L0 | Hendrycks & Dietterich, ICLR 2019 [1] | Kế thừa cách tổ chức đánh giá corruption robustness. Project dùng 7 nhóm phép và exact match công tơ; tham số mức riêng. |
| Blur, resize, noise và JPEG trong một tổ hợp | BSRGAN, ICCV 2021 [2]; Real-ESRGAN, ICCVW 2021 [3] | Cùng hướng tạo dữ liệu LR bằng tổ hợp suy giảm. Code project áp dụng thứ tự cố định theo chuỗi chụp ảnh; BSRGAN dùng random shuffle, Real-ESRGAN dùng degradation bậc hai và sinc. |
| Thiếu sáng, noise phụ thuộc tín hiệu, gain và cân bằng trắng | Unprocessing, CVPR 2019 [4] | Liên quan tới mô hình camera/ISP. Code hiện dùng Poisson–Gaussian sau gamma/exposure trên RGB, rồi auto-gain; các hằng số do project đặt. |
| Phối cảnh, lóa/phản xạ và vật che | Cao et al., PMLR 189, 2023 [5] | Paper dùng các scene transformations cho text detection, trong đó có multi-perspective, reflection, fence và glare. Code project dùng homography, hotspot Gaussian/screen blend và dây che. |
| Bụi, đường che, hình học và corruption trên vùng chữ | Wu et al., arXiv 2021 [6] | IC15-C/CTW-C có dirty, lines và rotation cùng các corruption phổ biến. Đây là liên hệ về loại lỗi và protocol; project đánh giá OCR trên crop. |
| Giọt nước trên mặt kính | Qian et al., CVPR 2018 [7] | Công trình nghiên cứu suy giảm do giọt nước bám kính/lens. Project mô phỏng giọt bằng remap khúc xạ cục bộ và blur. |
| Nhiều quan sát của cùng nội dung | Deep Burst SR, CVPR 2021 [8] | Liên quan tới khai thác nhiều frame. Burst project là RGB mô phỏng, giữ seed lóa/bụi và thay blur/noise/JPEG; hiện gộp logit OCR. Deep Burst SR căn chỉnh và fusion đặc trưng từ burst RAW. |

## Phạm vi ghi nhận nguồn

Các công trình trên là **related work và cơ sở cho các lựa chọn thiết kế** được đối chiếu với triển khai đang có. Lịch sử code hiện không ghi nhận việc sao chép công thức hay lấy tham số từ các paper này. Khi viết “inspired by”, cần gắn với ý tưởng cụ thể trong bảng; các kernel, hệ số L1–L5, xác suất bật phép và quy tắc seed là thiết kế của project.

Phép glare hiện tại là mô phỏng hotspot trên crop công tơ. Cơ chế này khác mô hình quang học lens flare. Tương tự, việc dùng generator Real-ESRGAN pretrained ở nhánh SR không làm bộ attack của project trở thành degradation pipeline chính thức của Real-ESRGAN.

## Đoạn dùng trong báo cáo

“Thiết kế đánh giá theo loại suy giảm và năm mức cường độ đặt trong khung common-corruption robustness [1,6]. Mô phỏng LR kết hợp blur, resize, noise và JPEG có liên hệ với hướng practical degradation modeling [2,3]; biến thiên thiếu sáng/gain được đặt trong bối cảnh mô hình camera [4]. Các suy giảm trên mặt kính và vùng chữ được đối chiếu với scene transformations và raindrop degradation [5,7]. Project triển khai riêng các phép trên crop công tơ, với thứ tự chuỗi chụp ảnh và tham số L1–L5 như mục 3.2.”

## Tài liệu tham khảo

[1] Dan Hendrycks and Thomas Dietterich. [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261). ICLR, 2019. Xem phần ImageNet-C về loại corruption và severity.

[2] Kai Zhang, Jingyun Liang, Luc Van Gool and Radu Timofte. [Designing a Practical Degradation Model for Deep Blind Image Super-Resolution](https://openaccess.thecvf.com/content/ICCV2021/html/Zhang_Designing_a_Practical_Degradation_Model_for_Deep_Blind_Image_Super-Resolution_ICCV_2021_paper.html). ICCV, 2021, pp. 4791–4800. Xem mô hình degradation và random shuffle.

[3] Xintao Wang, Liangbin Xie, Chao Dong and Ying Shan. [Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data](https://arxiv.org/abs/2107.10833). ICCV Workshops, 2021. Xem mục 3.2–3.3 về high-order degradation và sinc.

[4] Tim Brooks, Ben Mildenhall, Tianfan Xue, Jiawen Chen, Dillon Sharlet and Jonathan T. Barron. [Unprocessing Images for Learned Raw Denoising](https://openaccess.thecvf.com/content_CVPR_2019/html/Brooks_Unprocessing_Images_for_Learned_Raw_Denoising_CVPR_2019_paper.html). CVPR, 2019, pp. 11036–11045. Xem mô hình shot/read noise và camera pipeline.

[5] Yuheng Cao, Mengjie Zhou and Jie Chen. [Robust Scene Text Detection via Learnable Scene Transformations](https://proceedings.mlr.press/v189/cao23a.html). PMLR 189, 2023, pp. 137–152. Xem mục 3.3; trích năm theo bản ghi thư mục PMLR.

[6] Shilian Wu, Wei Zhai, Yongrui Li, Kewei Wang and Zengfu Wang. [On Exploring and Improving Robustness of Scene Text Detection Models](https://arxiv.org/abs/2110.05700). arXiv:2110.05700, 2021. Xem phần Benchmark Datasets.

[7] Rui Qian, Robby T. Tan, Wenhan Yang, Jiajun Su and Jiaying Liu. [Attentive Generative Adversarial Network for Raindrop Removal From a Single Image](https://openaccess.thecvf.com/content_cvpr_2018/html/Qian_Attentive_Generative_Adversarial_CVPR_2018_paper.html). CVPR, 2018, pp. 2482–2491.

[8] Goutam Bhat, Martin Danelljan, Luc Van Gool and Radu Timofte. [Deep Burst Super-Resolution](https://openaccess.thecvf.com/content/CVPR2021/html/Bhat_Deep_Burst_Super-Resolution_CVPR_2021_paper.html). CVPR, 2021, pp. 9209–9218.

BibTeX: [1_2026-10-18_references.bib](1_2026-10-18_references.bib). Hướng thử nghiệm tiếp theo: [1_2026-10-18_NEXT_EXPERIMENTS.md](1_2026-10-18_NEXT_EXPERIMENTS.md).
