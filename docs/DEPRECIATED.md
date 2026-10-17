# Compatibility launchers: `_depreciated`

Các launcher cũ được gắn hậu tố `_depreciated` để xóa trong commit sau. Code, test và lệnh chạy hiện tại dùng package chính. Tên module/script cũ không còn được giữ tại đường dẫn ban đầu.

| File chờ xóa | Module thay thế |
|---|---|
| `scripts/analyze_history_abstention_depreciated.py` | `meterread.analysis.analyze_history_abstention` |
| `scripts/build_report_visuals_depreciated.py` | `meterread.reporting.build_report_visuals` |
| `scripts/download_datasets_depreciated.py` | `meterread.preparation.download_datasets` |
| `scripts/download_extra_datasets_depreciated.py` | `meterread.preparation.download_extra_datasets` |
| `scripts/download_realesrgan_depreciated.py` | `meterread.preparation.download_realesrgan` |
| `scripts/export_teacher_report_depreciated.py` | `meterread.reporting.export_teacher_report` |
| `scripts/freeze_gate_confirmation_depreciated.py` | `meterread.analysis.freeze_gate_confirmation` |
| `scripts/make_demo_depreciated.py` | `meterread.inference.make_demo` |
| `scripts/prepare_extra_depreciated.py` | `meterread.preparation.prepare_extra` |
| `scripts/prepare_real_depreciated.py` | `meterread.preparation.prepare_real` |
| `scripts/report_additional_baselines_depreciated.py` | `meterread.reporting.report_additional_baselines` |
| `scripts/report_history_abstention_depreciated.py` | `meterread.reporting.report_history_abstention` |
| `scripts/report_history_gate_depreciated.py` | `meterread.reporting.report_history_gate` |
| `scripts/report_history_gate_v2_depreciated.py` | `meterread.reporting.report_history_gate_v2` |
| `scripts/report_quanhui_alignment_depreciated.py` | `meterread.reporting.report_quanhui_alignment` |
| `scripts/report_real_attacks_depreciated.py` | `meterread.reporting.report_real_attacks` |
| `scripts/report_real_history_depreciated.py` | `meterread.reporting.report_real_history` |
| `scripts/report_realesrgan_finetune_depreciated.py` | `meterread.reporting.report_realesrgan_finetune` |
| `scripts/report_results_depreciated.py` | `meterread.reporting.report_results` |
| `scripts/report_sr_results_depreciated.py` | `meterread.reporting.report_sr_results` |
| `scripts/train_extended_recognizer_depreciated.py` | `meterread.training.recognizer` |
| `scripts/verify_components_depreciated.py` | `meterread.analysis.verify_components` |
| `src/meterread/ablate_quanhui_alignment_depreciated.py` | `meterread.evaluation.alignment` |
| `src/meterread/data_depreciated.py` | `meterread.datasets.synthetic` |
| `src/meterread/data_history_gate_v2_depreciated.py` | `meterread.datasets.history` |
| `src/meterread/evaluate_depreciated.py` | `meterread.evaluation.pilot` |
| `src/meterread/evaluate_baselines_depreciated.py` | `meterread.evaluation.baselines` |
| `src/meterread/evaluate_finetuned_history_depreciated.py` | `meterread.evaluation.finetuned_history` |
| `src/meterread/evaluate_finetuned_realesrgan_depreciated.py` | `meterread.evaluation.finetuned_sr` |
| `src/meterread/evaluate_history_gate_v2_depreciated.py` | `meterread.evaluation.history_gate_v2` |
| `src/meterread/evaluate_real_attacks_depreciated.py` | `meterread.evaluation.real_attacks` |
| `src/meterread/evaluate_real_history_depreciated.py` | `meterread.evaluation.real_history` |
| `src/meterread/evaluate_sr_depreciated.py` | `meterread.evaluation.super_resolution` |
| `src/meterread/evaluate_sr_history_depreciated.py` | `meterread.evaluation.sr_history` |
| `src/meterread/finetune_realesrgan_depreciated.py` | `meterread.training.realesrgan` |
| `src/meterread/infer_depreciated.py` | `meterread.inference.pilot` |
| `src/meterread/infer_history_gate_depreciated.py` | `meterread.inference.history_gate` |
| `src/meterread/infer_history_gate_v2_depreciated.py` | `meterread.inference.history_gate_v2` |
| `src/meterread/train_depreciated.py` | `meterread.training.pilot` |
| `src/meterread/train_history_gate_depreciated.py` | `meterread.training.history_gate` |
| `src/meterread/train_history_gate_v2_depreciated.py` | `meterread.training.history_gate_v2` |
| `src/meterread/train_sr_depreciated.py` | `meterread.training.super_resolution` |

Chạy bằng `python -m <module thay thế>` hoặc import trực tiếp. Các file có hậu tố chỉ giữ vai trò chuyển tiếp trong giai đoạn dọn code. Test riêng cho shim nằm trong `tests/test_compatibility_depreciated.py`, xóa cùng các launcher.
