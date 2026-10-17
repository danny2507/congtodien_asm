# Compatibility launchers: `_depreciated`

Các launcher cũ được gắn hậu tố `_depreciated` và gom vào các thư mục chờ xóa. Code, test chính và lệnh chạy hiện tại dùng package chính. Tên module/script cũ không còn được giữ tại đường dẫn ban đầu.

Các thư mục có thể xóa cùng nhau trong commit sau:

- `scripts_depreciated/`: 22 launcher Python cũ.
- `src/meterread/compat_depreciated/`: 20 module chuyển tiếp cũ.
- `tests/compat_depreciated/`: test riêng cho các module chuyển tiếp.

| File chờ xóa | Module thay thế |
|---|---|
| `scripts_depreciated/analyze_history_abstention_depreciated.py` | `meterread.analysis.analyze_history_abstention` |
| `scripts_depreciated/build_report_visuals_depreciated.py` | `meterread.reporting.build_report_visuals` |
| `scripts_depreciated/download_datasets_depreciated.py` | `meterread.preparation.download_datasets` |
| `scripts_depreciated/download_extra_datasets_depreciated.py` | `meterread.preparation.download_extra_datasets` |
| `scripts_depreciated/download_realesrgan_depreciated.py` | `meterread.preparation.download_realesrgan` |
| `scripts_depreciated/export_teacher_report_depreciated.py` | `meterread.reporting.export_teacher_report` |
| `scripts_depreciated/freeze_gate_confirmation_depreciated.py` | `meterread.analysis.freeze_gate_confirmation` |
| `scripts_depreciated/make_demo_depreciated.py` | `meterread.inference.make_demo` |
| `scripts_depreciated/prepare_extra_depreciated.py` | `meterread.preparation.prepare_extra` |
| `scripts_depreciated/prepare_real_depreciated.py` | `meterread.preparation.prepare_real` |
| `scripts_depreciated/report_additional_baselines_depreciated.py` | `meterread.reporting.report_additional_baselines` |
| `scripts_depreciated/report_history_abstention_depreciated.py` | `meterread.reporting.report_history_abstention` |
| `scripts_depreciated/report_history_gate_depreciated.py` | `meterread.reporting.report_history_gate` |
| `scripts_depreciated/report_history_gate_v2_depreciated.py` | `meterread.reporting.report_history_gate_v2` |
| `scripts_depreciated/report_quanhui_alignment_depreciated.py` | `meterread.reporting.report_quanhui_alignment` |
| `scripts_depreciated/report_real_attacks_depreciated.py` | `meterread.reporting.report_real_attacks` |
| `scripts_depreciated/report_real_history_depreciated.py` | `meterread.reporting.report_real_history` |
| `scripts_depreciated/report_realesrgan_finetune_depreciated.py` | `meterread.reporting.report_realesrgan_finetune` |
| `scripts_depreciated/report_results_depreciated.py` | `meterread.reporting.report_results` |
| `scripts_depreciated/report_sr_results_depreciated.py` | `meterread.reporting.report_sr_results` |
| `scripts_depreciated/train_extended_recognizer_depreciated.py` | `meterread.training.recognizer` |
| `scripts_depreciated/verify_components_depreciated.py` | `meterread.analysis.verify_components` |
| `src/meterread/compat_depreciated/ablate_quanhui_alignment_depreciated.py` | `meterread.evaluation.alignment` |
| `src/meterread/compat_depreciated/data_depreciated.py` | `meterread.datasets.synthetic` |
| `src/meterread/compat_depreciated/data_history_gate_v2_depreciated.py` | `meterread.datasets.history` |
| `src/meterread/compat_depreciated/evaluate_depreciated.py` | `meterread.evaluation.pilot` |
| `src/meterread/compat_depreciated/evaluate_baselines_depreciated.py` | `meterread.evaluation.baselines` |
| `src/meterread/compat_depreciated/evaluate_finetuned_history_depreciated.py` | `meterread.evaluation.finetuned_history` |
| `src/meterread/compat_depreciated/evaluate_finetuned_realesrgan_depreciated.py` | `meterread.evaluation.finetuned_sr` |
| `src/meterread/compat_depreciated/evaluate_history_gate_v2_depreciated.py` | `meterread.evaluation.history_gate_v2` |
| `src/meterread/compat_depreciated/evaluate_real_attacks_depreciated.py` | `meterread.evaluation.real_attacks` |
| `src/meterread/compat_depreciated/evaluate_real_history_depreciated.py` | `meterread.evaluation.real_history` |
| `src/meterread/compat_depreciated/evaluate_sr_depreciated.py` | `meterread.evaluation.super_resolution` |
| `src/meterread/compat_depreciated/evaluate_sr_history_depreciated.py` | `meterread.evaluation.sr_history` |
| `src/meterread/compat_depreciated/finetune_realesrgan_depreciated.py` | `meterread.training.realesrgan` |
| `src/meterread/compat_depreciated/infer_depreciated.py` | `meterread.inference.pilot` |
| `src/meterread/compat_depreciated/infer_history_gate_depreciated.py` | `meterread.inference.history_gate` |
| `src/meterread/compat_depreciated/infer_history_gate_v2_depreciated.py` | `meterread.inference.history_gate_v2` |
| `src/meterread/compat_depreciated/train_depreciated.py` | `meterread.training.pilot` |
| `src/meterread/compat_depreciated/train_history_gate_depreciated.py` | `meterread.training.history_gate` |
| `src/meterread/compat_depreciated/train_history_gate_v2_depreciated.py` | `meterread.training.history_gate_v2` |
| `src/meterread/compat_depreciated/train_sr_depreciated.py` | `meterread.training.super_resolution` |

Chạy bằng `python -m <module thay thế>` hoặc import trực tiếp. Các file có hậu tố chỉ giữ vai trò chuyển tiếp trong giai đoạn dọn code. Test riêng cho shim nằm trong `tests/compat_depreciated/test_compatibility_depreciated.py`, xóa cùng các launcher.
