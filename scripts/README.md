# Launcher

Các file Python ở đây giữ lệnh gọi cũ; implementation nằm trong `src/meterread/`:

| Launcher | Package |
|---|---|
| `download_*.py`, `prepare_*.py` | `meterread.preparation` |
| `train_extended_recognizer.py` | `meterread.training.recognizer` |
| `report_*.py`, `build_report_visuals.py`, `export_teacher_report.py` | `meterread.reporting` |
| `analyze_history_abstention.py`, `freeze_gate_confirmation.py`, `verify_components.py` | `meterread.analysis` |
| `make_demo.py` | `meterread.inference.make_demo` |

Các file `.ps1` vẫn là quy trình setup/train/export trên Windows. Lệnh thống nhất: `python -m meterread workflows`. Xem [API và dataloader](../docs/PROJECT_STRUCTURE.md).
