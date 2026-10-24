# Pipeline PowerShell

Thư mục này chứa các quy trình Windows đang dùng và gọi thẳng package chính:

| File | Công việc |
|---|---|
| `setup.ps1` | Tạo môi trường và cài dependency |
| `run_pipeline.ps1` | Train/eval pilot |
| `run_sr_experiments.ps1` | Chuẩn bị dữ liệu và chạy thí nghiệm SR/OCR |
| `export_report_illustrated.ps1` | Sinh hình, draw.io và xuất báo cáo |

Lệnh thống nhất: `python -m meterread workflows`. Xem [API và dataloader](../docs/0_2026-10-17_PROJECT_STRUCTURE.md).
