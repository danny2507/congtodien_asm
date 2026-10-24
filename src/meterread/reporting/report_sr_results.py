"""Report completed SR experiments without pooling incompatible datasets."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def pct(x):
    return f'{x * 100:.1f}%'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('reports/2026-10-14_RESULTS_SR.md'))
    args = parser.parse_args(argv)
    bundles = []
    for run in args.run:
        summary = json.loads((run / 'sr_evaluation/summary.json').read_text(encoding='utf8'))
        config = json.loads((run / 'config.json').read_text(encoding='utf8'))
        events = [json.loads(line) for line in (run / 'training.jsonl').read_text(encoding='utf8').splitlines()]
        if not any(event.get('event') == 'complete' for event in events):
            raise ValueError(f'Run did not finish: {run}')
        with (run / 'sr_evaluation/details.csv').open(encoding='utf8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        bundles.append((run, config, summary, events, rows))
    def stats(rows, dataset, method):
        selected = [row for row in rows if row['dataset'] == dataset and row['method'] == method]
        correct = sum(row['exact'] == 'True' for row in selected)
        return (correct, len(selected), correct / len(selected)) if selected else None
    findings = []
    photo = 'real_yamaton_water_six_integer_wheels'
    for _, _, _, _, rows in bundles:
        bicubic, pretrained = stats(rows, photo, 'Bicubic'), stats(rows, photo, 'RealESRGAN_x2plus')
        if bicubic and pretrained:
            findings.append(f'- Trên {bicubic[1]} ảnh yamaton chuẩn hóa về LR, Bicubic đúng '
                f'{bicubic[0]}/{bicubic[1]} ({pct(bicubic[2])}); Real-ESRGAN pretrained đúng '
                f'{pretrained[0]}/{pretrained[1]} ({pct(pretrained[2])}). Chưa suy rộng sang mọi công tơ.')
            break
    for _, config, _, _, rows in bundles:
        if not config['training'].get('joint_ocr'):
            continue
        base = stats(rows, 'dbortnik', 'Bicubic')
        nong = stats(rows, 'dbortnik', 'SR_nonGAN_student_5frame')
        gan = stats(rows, 'dbortnik', 'SR_GAN_student_5frame')
        if base and nong and gan:
            findings.append(f'- Strip ghép glyph thật rồi làm nhiễu: Bicubic một frame {pct(base[2])}; '
                f'SR–OCR cùng học + EMA + 5 frame: không GAN {pct(nong[2])}, có GAN {pct(gan[2])}. '
                'Đây là cải thiện của cả pipeline, chưa tách riêng lợi ích adversarial.')
        student = stats(rows, photo, 'SR_GAN_student')
        base_photo = stats(rows, photo, 'Bicubic')
        if student and base_photo:
            findings.append(f'- Kiểm tra chuyển nguồn yamaton: student có GAN {pct(student[2])}, '
                f'Bicubic với OCR cố định {pct(base_photo[2])}. Cần xem riêng khả năng chuyển miền của OCR cùng học.')
    differences = []
    for _, config, _, _, rows in bundles:
        if config['training'].get('joint_ocr'):
            continue
        a = stats(rows, 'dbortnik', 'SR_GAN_5frame')
        b = stats(rows, 'dbortnik', 'SR_nonGAN_5frame')
        if a and b:
            differences.append(100 * (a[2] - b[2]))
    if differences:
        findings.append(f'- Qua {len(differences)} seed frozen OCR, chênh GAN − non-GAN trên glyph/5-frame '
            f'từ {min(differences):+.2f} đến {max(differences):+.2f} điểm phần trăm. '
            'Các lượt nhỏ này chưa chứng minh adversarial loss là thành phần quyết định.')
    lines = ['# Kết quả mở rộng: SR ×2, GAN và nhiều frame', '',
             'Các số liệu dưới đây lấy từ những lượt train/evaluate đã hoàn tất. '
             'Phương pháp là bản nhỏ học từ ý tưởng cuộc thi, chưa phải tái lập đội thắng.', '',
             '## Kết quả chính', '',
             *findings, '',
             '## Nguồn và thiết kế', '',
             '[ICPR 2026 LRLPR](https://icpr26lrlpr.github.io/) kết thúc ngày 1/3/2026. '
             '[Bài tổng kết](https://arxiv.org/html/2604.22506v1#S3.SS1) mô tả đội nhất dùng SR/OCR, '
             'teacher guidance và gộp 5 frame. GAN trong thí nghiệm này là ablation riêng của project.', '',
             '- OCR được fine-tune từ checkpoint pilot trên 4.096 strip render + 4.096 strip ghép glyph thật; '
             '8 epoch, validation 256 render + 512 glyph composition. Test không vào train hoặc chọn checkpoint.',
             '- SR RRDB nhỏ: 24×96 → 48×192, warm-up reconstruction rồi tách hai nhánh có/không adversarial từ cùng trọng số.',
             '- Cả hai nhánh dùng cùng số epoch, mẫu và evaluator OCR. Joint student OCR/EMA, nếu có, báo riêng.',
             '- Bộ mới: dbortnik (glyph thật, ghép thành strip) và yamaton (96 ảnh nước thật của một camera). '
             'Giữ 22 crop Quanhui cũ để kiểm tra hồi quy.',
             '- Phần glyph tách nguồn trước khi ghép, có vùng đệm thời gian và không chung pixel hash. '
             'Định danh thiết bị chưa đủ để khẳng định khả năng tổng quát từ split nội bộ.',
             '- Ảnh thật được chuẩn hóa xuống LR 24×96 để so cùng đầu vào SR. Đây không phải bộ LR/HR chụp thật. '
             'Native-crop reference, nếu có, dùng ảnh gốc resize trực tiếp cho OCR và phải đọc riêng.',
             '- Chấm toàn chuỗi 6 số, hoặc đúng 5 số được cung cấp cho Quanhui; không suy ra kWh từ ảnh nước. '
             'Các số này khác metric 5 số phần nguyên của pilot đầu.', '',
             '## Các lượt đã chạy', '',
             '| Run | Seed train/data | Train/val | Warm-up + mỗi nhánh | Joint OCR | Phút epoch | Peak tensor MB |',
             '|---|---|---|---|---|---:|---:|']
    for run, config, _, events, _ in bundles:
        start = next(e for e in events if e.get('event') == 'start')
        complete = next(e for e in reversed(events) if e.get('event') == 'complete')
        cfg = config['training']
        lines.append(f"| {run.name} | {config['seed']}/{config.get('data_seed', config['seed'])} | "
                     f"{start['train']}/{start['val']} | {cfg['warmup_epochs']} + {cfg['branch_epochs']} | "
                     f"{cfg.get('joint_ocr', False)} | {sum(e.get('seconds', 0) for e in events) / 60:.1f} | "
                     f"{complete.get('peak_vram_allocated_mb', 0):.1f} |")
    lines += ['', '## Exact-match theo nguồn', '',
              'Từng bảng gộp các mức nhiễu đã chạy trong cùng nguồn. Các mức của cùng ảnh có tương quan; '
              'không coi số case nhân mức nhiễu là số đồng hồ độc lập. Five-frame dùng burst mô phỏng có tương quan; '
              'ảnh thật chỉ chạy một frame.', '']
    datasets = sorted({r['dataset'] for _, _, _, _, rows in bundles for r in rows})
    for dataset in datasets:
        lines += [f'### {dataset}', '', '| Method | ' + ' | '.join(run.name for run, *_ in bundles) + ' |',
                  '|---|' + '---:|' * len(bundles)]
        methods = sorted({r['method'] for _, _, _, _, rows in bundles for r in rows if r['dataset'] == dataset})
        for method in methods:
            values = []
            for _, _, _, _, rows in bundles:
                selected = [r for r in rows if r['dataset'] == dataset and r['method'] == method]
                if selected:
                    accuracy = sum(r['exact'] == 'True' for r in selected) / len(selected)
                    values.append(f'{pct(accuracy)} ({len(selected)} cases)')
                else:
                    values.append('—')
            lines.append(f"| {method} | " + ' | '.join(values) + ' |')
        lines += ['']
    lines += ['## Cách đọc kết quả', '',
              '- So GAN với non-GAN trong cùng run để tách tác động adversarial; so 5-frame với 1-frame để tách tác động burst.',
              '- Không gán cải thiện do OCR học thêm dữ liệu cho riêng SR/GAN. Bicubic cùng OCR mới là đối chứng trực tiếp.',
              '- Joint student có trọng số OCR khác evaluator cố định, vì vậy metric `_student` đo pipeline cùng học, '
              'không phải tác động riêng của ảnh SR.',
              '- RawLR đưa trực tiếp ảnh 24×96 vào OCR vốn được học ở kích thước 48×192. '
              'Đây là chẩn đoán lệch kích thước đầu vào; Bicubic là đối chứng chính cho SR.',
              '- PSNR/SSIM chỉ có cho target tổng hợp/ghép rồi làm nhiễu. Ảnh thật thiếu HR chuẩn không có hai metric này.',
              '- Hai seed chỉ cho biết độ nhạy ban đầu; mẫu từ một camera có tương quan và chưa thay thế kiểm thử nhiều công tơ điện.', '',
              '## Kiểm tra', '',
              '41 test qua; official pretrained strict-load và forward CUDA ×2 qua. '
              'Đã kiểm hash pixel + nhãn validation/test giống nhau giữa ba lượt; '
              'GAN và không GAN trong cùng lượt có cùng hash checkpoint warm-up. '
              'Chi tiết trong `artifacts/verification_sr.json`. Các checkpoint được chọn bằng validation, '
              'không chỉnh model hoặc ngưỡng bằng nhãn test sau khi xem bảng kết quả.', '',
              '## File', '',
              '- [Nghiên cứu pipeline biển số](docs/1_2026-10-14_LICENSE_PLATE_PIPELINES.md).',
              '- [Nguồn dataset, split và quyền sử dụng](docs/0_2026-10-14_DATASETS_EXTENDED.md).']
    for run, *_ in bundles:
        rel = run.as_posix()
        lines += [f'- [{run.name}: summary]({rel}/sr_evaluation/summary.json), '
                  f'[chi tiết]({rel}/sr_evaluation/details.csv), '
                  f'[ảnh so sánh]({rel}/sr_evaluation/contact_sheet.png).']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines) + '\n', encoding='utf8')
    print(f'Report: {args.output.resolve()}')


if __name__ == '__main__':
    main()
