# Cấu hình thí nghiệm

| Nhóm | File |
|---|---|
| Kiểm tra toàn pipeline, 8/4/4 mẫu, không cần checkpoint | `refactor_smoke.json` |
| Pilot restoration/OCR | `smoke.json`, `pilot.json` |
| SR ×2 nhỏ | `sr_smoke.json`, `sr_pilot.json` |
| SR + joint OCR/EMA nhỏ | `sr_joint_smoke.json` |
| SR trên render + glyph, hai seed | `sr_mixed.json`, `sr_mixed_seed237.json` |
| Joint SR–OCR/EMA trên render + glyph | `sr_joint_mixed.json` |
| Cấu hình ảnh 5 số | `sr_real5.json` |
| Fine-tune Real-ESRGAN | `realesrgan_finetune_smoke.json`, `realesrgan_finetune.json` |

Đọc bằng `json.load` hoặc truyền đường dẫn cho `meterread.workflows.train` / `meterread.datasets.make_dataloaders`. Các đường dẫn trong cấu hình dùng thư mục gốc project. Mỗi lần train dùng output mới trong `runs/`.
