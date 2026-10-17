# Launcher

Các file Python ở đây có hậu tố `_depreciated`, chờ xóa trong commit sau. Dùng `python -m <module>` hoặc import trực tiếp từ các package sau:

| Launcher | Package |
|---|---|
| `download_*_depreciated.py`, `prepare_*_depreciated.py` | `meterread.preparation` |
| `train_extended_recognizer_depreciated.py` | `meterread.training.recognizer` |
| `report_*_depreciated.py`, `build_report_visuals_depreciated.py`, `export_teacher_report_depreciated.py` | `meterread.reporting` |
| `analyze_history_abstention_depreciated.py`, `freeze_gate_confirmation_depreciated.py`, `verify_components_depreciated.py` | `meterread.analysis` |
| `make_demo_depreciated.py` | `meterread.inference.make_demo` |

Các file `.ps1` vẫn là quy trình setup/train/export trên Windows và gọi thẳng package chính. Lệnh thống nhất: `python -m meterread workflows`. Xem [API và dataloader](../docs/PROJECT_STRUCTURE.md), [danh sách file chờ xóa](../docs/DEPRECIATED.md).
