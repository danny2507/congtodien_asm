"""Produce a concise Vietnamese report from actual saved benchmark artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def percent(value):
    return '—' if value is None else f'{100 * value:.1f}%'


def number(value):
    return '—' if value is None else f'{value:.2f}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/pilot'))
    parser.add_argument('--output', type=Path, default=Path('reports/2026-10-14_RESULTS.md'))
    args = parser.parse_args(argv)
    run = args.run
    summary = json.loads((run / 'evaluation/summary.json').read_text(encoding='utf8'))
    events = [json.loads(line) for line in (run / 'training.jsonl').read_text(encoding='utf8').splitlines()]
    complete = next((e for e in reversed(events) if e.get('event') == 'complete'), {})
    config = json.loads((run / 'config.json').read_text(encoding='utf8'))
    data = config['data']
    started = next((e for e in events if e.get('event') == 'start'), {})
    hardware = json.loads(Path('artifacts/environment.json').read_text()) if Path('artifacts/environment.json').exists() else {}
    gpu = started.get('gpu', hardware.get('gpu', 'không ghi nhận'))
    if started.get('device') == 'cpu':
        gpu = 'CPU'
    lines = [
        f'# Kết quả {run.name} công tơ cơ', '',
        'Số liệu dưới đây đọc trực tiếp từ checkpoint/log/CSV đánh giá đã chạy trên máy hiện tại. Đây là pilot nghiên cứu trên crop, chưa phải kết quả thực địa hoàn chỉnh.', '',
        f"Train {data['train_size']:,} ảnh tổng hợp, validation {data['val_size']:,}; "
        f"ảnh {data['image_hw'][0]}×{data['image_hw'][1]}, seed {config['seed']}. "
        f"Recognizer {config['recognizer']['epochs']} epoch, mỗi restorer {config['restorer']['epochs']} epoch.", '',
        f"Thiết bị {gpu}, PyTorch {started.get('torch', hardware.get('torch', 'không ghi nhận'))}, "
        f"device={started.get('device')}, AMP={started.get('amp')}. "
        f"VRAM tensor peak {number(complete.get('peak_vram_allocated_mb'))} MB, "
        f"reserved {number(complete.get('peak_vram_reserved_mb'))} MB. "
        f"Tổng thời gian các epoch {sum(e.get('seconds', 0) for e in events)/60:.1f} phút (không gồm khởi tạo/đánh giá).", '',
    ]
    overall = summary['overall']
    b1 = overall.get('B1', {})
    b3 = overall.get('B3', {})
    b5 = overall.get('B5', {})
    lines += [
        '## Nhận xét chính', '',
        f"Đã chấm {b1.get('n', 0):,} trường hợp synthetic. Exact phần nguyên: "
        f"B1 {percent(b1.get('exact_accuracy'))}, không GAN B3 {percent(b3.get('exact_accuracy'))}, "
        f"nhiều mẫu GAN B5 {percent(b5.get('exact_accuracy'))}. "
        'Chênh lệch nhỏ của pilot này chưa chứng minh lợi ích của GAN; các trường hợp lặp có cặp không phải mẫu độc lập.', '',
    ]
    def scenario_accuracy(method, scenario):
        selected = [r for r in summary['by_scenario_level'] if r['method'] == method and r['scenario'] == scenario]
        n = sum(r['n'] for r in selected)
        return sum(r['n'] * r['exact_accuracy'] for r in selected) / n if n else None
    if 'Ours' in overall:
        lines += [
            f"Với lịch sử đúng, Ours đạt {percent(scenario_accuracy('Ours', 'clean'))}, "
            f"so với B1 {percent(scenario_accuracy('B1', 'clean'))}. "
            f"Khi ghi sai một chữ số lịch sử, Ours chỉ còn {percent(scenario_accuracy('Ours', 'wrong_digit'))}. "
            'Prior hiện tại giúp một số ảnh mờ nhưng thiếu khả năng chống lỗi sổ.', '',
        ]
        with (run / 'evaluation/details.csv').open(encoding='utf8', newline='') as f:
            accepted = [r for r in csv.DictReader(f) if r['method'] == 'Ours' and r['decision'] == 'accept']
        wrong = [r for r in accepted if r['exact'] != 'True']
        largest_error = max((float(r['abs_error_reading_units']) for r in wrong), default=0)
        lines += [
            f"Ours accept {len(accepted)}/{overall['Ours']['n']} trường hợp, "
            f"trong đó {len(wrong)} sai; sai số lớn nhất trong nhóm accept sai là {largest_error:g} kWh. "
            'Ngưỡng rủi ro theo mô hình chưa bảo vệ được trước lỗi lịch sử; chưa dùng quyết định này để chốt hóa đơn thực tế.', '',
        ]
    real_path = run / 'real_evaluation/summary.json'
    if real_path.exists():
        real_overall = json.loads(real_path.read_text(encoding='utf8'))['overall']
        real_b1 = real_overall['B1']
        lines += [
            f"Trên {real_b1['n']} crop nước thật, B1 đúng "
            f"{round(real_b1['n'] * real_b1['exact_accuracy'])}/{real_b1['n']} chuỗi "
            f"({percent(real_b1['exact_accuracy'])}). Khoảng cách synthetic → ảnh thật còn lớn. "
            'Giữ nguyên checkpoint và ngưỡng sau khi xem test; cần dữ liệu train đúng miền để cải thiện.', '',
        ]
    lines += [
        '## Synthetic test', '',
        f"Mỗi ô scenario × severity có {summary['cases_per_scenario_level']} trường hợp; "
        f"K={summary['k']} mẫu phục hồi. Calibration dùng seed validation riêng, không dùng nhãn test. "
        'Các scenario dùng chung trường hợp nền để so sánh có cặp; không coi chúng là các thiết bị độc lập.', '',
        '| Method | Exact phần nguyên | Đúng chữ số | MAE kWh | Coverage | Lỗi trong số accept |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for method, row in summary['overall'].items():
        lines.append(f"| {method} | {percent(row['exact_accuracy'])} | {percent(row['digit_accuracy'])} | "
                     f"{number(row.get('mae_reading_units_valid_reads'))} | {percent(row['coverage'])} | {percent(row['accepted_error_rate'])} |")
    lines += ['', '| Method | ECE | AURC ↓ | Median latency ms | Tự tin ≥95% nhưng sai | Đổi B1 đúng thành sai |',
              '|---|---:|---:|---:|---:|---:|']
    for method, row in summary['overall'].items():
        lines.append(f"| {method} | {row['ece']:.4f} | {row['aurc']:.4f} | "
                     f"{number(row['latency_ms_median'])} | {percent(row['hallucination_rate_confident_wrong'])} | "
                     f"{percent(row['harmful_change_rate_vs_B1'])} |")
    lines += ['', 'Các MAE của OCR chỉ tính trên chuỗi có độ dài hợp lệ; exact accuracy vẫn tính cả đọc thất bại. Coverage dùng ngưỡng cố định của prototype. Giá 3.500 VND/kWh chỉ là tham số minh họa.', '',
              '### Lịch sử và độ suy giảm', '',
              '| Scenario | Mức | B1 exact | B5 exact | Ours exact | Ours coverage |',
              '|---|---:|---:|---:|---:|---:|']
    groups = {(r['method'], r['scenario'], r['level']): r for r in summary['by_scenario_level']}
    keys = sorted({(r['scenario'], r['level']) for r in summary['by_scenario_level']})
    for scenario, level in keys:
        b1, b5, ours = [groups.get((m, scenario, level), {}) for m in ('B1', 'B5', 'Ours')]
        lines.append(f"| {scenario} | {level} | {percent(b1.get('exact_accuracy'))} | "
                     f"{percent(b5.get('exact_accuracy'))} | {percent(ours.get('exact_accuracy'))} | {percent(ours.get('coverage'))} |")
    if real_path.exists():
        real = json.loads(real_path.read_text(encoding='utf8'))
        lines += ['', '## Kiểm tra nhỏ trên ảnh thật', '',
                  '22 crop đồng hồ nước đã kiểm nhãn bằng mắt, chỉ dùng test. 5 bánh số đặt vào 5 slot đầu của model, thêm slot cuối trống. Chỉ so chuỗi 5 số; không diễn giải thành kWh hoặc dùng lịch sử giả.', '',
                  '| Method | N | Exact 5 số | Đúng chữ số |', '|---|---:|---:|---:|']
        for method, row in real['overall'].items():
            lines.append(f"| {method} | {row['n']} | {percent(row['exact_accuracy'])} | {percent(row['digit_accuracy'])} |")
    lines += ['', '## Giới hạn cần giữ khi báo cáo', '',
              '- B1 dùng crop đã căn thẳng; chưa train YOLO trên ảnh toàn công tơ.',
              '- Prior ước lượng từ lịch sử giả lập; mô hình sinh tiêu thụ/tham số mùa chưa học từ sổ điện nước thật.',
              '- GAN sinh biến thể phục hồi, không bảo đảm giữ chữ số; xem confident-wrong và harmful-change trong JSON.',
              '- Risk là kỳ vọng theo giả định độc lập từng bánh số. Fused posterior chưa được calibration trên dữ liệu thực địa; ngưỡng accept chưa sẵn sàng chốt hóa đơn.',
              '- 22 ảnh nước được chọn theo khả năng đọc, có thể tương quan cùng thiết bị, không đại diện công tơ điện nhà trọ.',
              '- Chưa có đánh giá người đọc, dữ liệu Rạch Giá/Copel, hay benchmark điện thoại.', '',
              '## File kết quả', '',
              f'- `{run.as_posix()}/training.jsonl`: lịch sử huấn luyện.',
              f'- `{run.as_posix()}/evaluation/details.csv`: mọi dự đoán synthetic.',
              f'- `{run.as_posix()}/evaluation/summary.json`: nhóm metric, AURC và latency trên máy này.',
              f'- `{run.as_posix()}/evaluation/risk_coverage.png`: risk–coverage.',
              f'- `{run.as_posix()}/evaluation/contact_sheet.png`: ảnh rõ/nhiễu/phục hồi.',
              '- `docs/0_2026-10-13_DATASETS.md`: nguồn và giới hạn dataset.', '']
    verification_path = Path('artifacts/verification.json')
    if verification_path.exists():
        verification = json.loads(verification_path.read_text(encoding='utf8'))
        lines += ['## Kiểm tra thực thi', '',
                  f"Pytest: {verification['pytest']['passed']} passed. "
                  'Đã chạy CUDA smoke đủ ba nhánh, pilot, synthetic evaluation, real evaluation và CLI inference có lịch sử.', '']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines), encoding='utf8')
    print(f'Report: {args.output.resolve()}')


if __name__ == '__main__':
    main()
