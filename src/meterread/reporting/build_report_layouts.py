"""Export separate source photographs and native Word/PDF gallery layouts."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image

from meterread.paths import PROJECT_ROOT
from meterread.degrade.pipeline import ORDER, DEFAULT_PROBS, apply_plan, sample_plan
from meterread.synth.render import random_strip
from meterread.history.prior import ConsumptionPrior, history_only_map
from meterread.history.sim import ObservedHistory

ROOT = PROJECT_ROOT
OUT = ROOT / 'artifacts/report/v2_layouts'
DATA = ROOT / 'data/processed/real_attacks'
LABELS = dict(zip(ORDER, ('Phối cảnh', 'Lóa / phản xạ', 'Bụi / che khuất', 'Defocus',
                         'Motion blur', 'Thiếu sáng / nhiễu', 'Camera / JPEG')))
PROFILES = (
    ('Mất nét + camera/JPEG', ['defocus', 'cheap_phone']),
    ('Rung máy + thiếu sáng', ['motion_blur', 'low_light']),
    ('Phối cảnh + bụi', ['perspective', 'dirt']),
    ('Lóa + camera/JPEG', ['glare', 'cheap_phone']),
)


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def read_rgb(path):
    with Image.open(ROOT / path) as image:
        return np.asarray(image.convert('RGB')).copy()


def read_csv(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LayoutBuilder:
    def __init__(self):
        (OUT / 'assets').mkdir(parents=True, exist_ok=True)
        self.assets, self.layouts = {}, {}
        records = [json.loads(line) for line in (DATA / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
        self.cases = {r['case_id']: r for r in records}
        combined = [r for r in records if r['attack'] == 'combined' and r['level'] == 3]
        counts = Counter(step['op'] for r in combined for step in r['plan']['steps'])
        self.audit = {'old_illustration_seed': 907,
                      'old_illustration_ops': sample_plan(4, np.random.default_rng(907)).ops,
                      'configured_operation_probabilities': DEFAULT_PROBS,
                      'evaluated_combined_sources_at_L3': len(combined),
                      'evaluated_combined_operation_counts': dict(counts),
                      'benchmark_manifest_sha256': digest(DATA / 'manifest.jsonl'),
                      'illustration_policy': 'Fixed contrasting operation sets; three without glare and one with glare. No benchmark regeneration.'}

    def image(self, name, array, **metadata):
        array = np.asarray(array, dtype=np.uint8)
        path = OUT / 'assets' / (name + '.png')
        Image.fromarray(array).save(path)
        relative = path.relative_to(ROOT).as_posix()
        self.assets[relative] = {'shape': list(array.shape), 'sha256': digest(path),
                                 'pixel_sha256': hashlib.sha256(array.tobytes()).hexdigest(), **metadata}
        return relative

    def copy(self, name, path):
        return self.image(name, read_rgb(path), source=str(path).replace('\\', '/'),
                          source_sha256=digest(ROOT / path))

    def layout(self, name, blocks, caption):
        path = OUT / (name + '.json')
        data = {'caption': caption, 'blocks': blocks}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        self.layouts[name] = path.relative_to(ROOT).as_posix()

    def datasets(self):
        blocks = []
        row = []
        for i, (value, roll) in enumerate(zip((124578, 620419, 803761, 193289), (0., .12, .28, .42))):
            source = random_strip(np.random.default_rng(400+i), 5, 1, (48,192), .3,
                                  value_tenths=value, roll_t=roll).image
            row.append({'image': self.image(f'render_{i}', source, seed=400+i, truth=f'{value:06d}', roll=roll),
                        'label': f'GT {value:06d} · roll {roll:.2f}'})
        blocks.append({'title': 'A. Render công tơ', 'rows': [row], 'max_height_cm': 1.05})
        metadata = read_json('data/metadata/extra_dbortnik_glyphs.json')['glyphs']
        glyphs = []
        with zipfile.ZipFile(ROOT / 'data/raw/extra_bortnik/digitsDataset.zip') as archive:
            for digit in range(10):
                record = next(r for r in metadata if int(r['digit']) == digit and r['split'] == 'train')
                with Image.open(io.BytesIO(archive.read(record['member']))) as image:
                    array = np.asarray(image.convert('RGB')).copy()
                glyphs.append({'image': self.image(f'glyph_{digit}', array, archive_member=record['member']),
                               'label': str(digit)})
        blocks.append({'title': 'B. Glyph chụp thật và dãy ghép', 'rows': [glyphs], 'max_height_cm': 1.25})
        db = [r for r in read_csv('data/processed/extra_dbortnik/manifest.csv') if r['split'] == 'test']
        blocks.append({'rows': [[{'image': self.copy(f'composition_{i}', db[i]['image']),
                                  'label': 'Dãy ghép · GT ' + db[i]['label']} for i in (0,23)]], 'max_height_cm': 1.1})
        for name, path, index, height in (('yamaton','extra_yamaton',0,1.65), ('Quanhui','real_water',1,2.1)):
            record = read_csv(f'data/processed/{path}/manifest.csv')[index]
            blocks.append({'title': f'{"C" if name == "yamaton" else "D"}. {name} · GT {record["label"]}',
                           'rows': [[{'image': self.copy(f'{name}_source', record['source_image']), 'label': 'Ảnh nguồn'},
                                     {'image': self.copy(f'{name}_crop', record['image']), 'label': 'Vùng dãy số dùng cho OCR'}]],
                           'widths': [1,1.5], 'max_height_cm': height})
        self.layout('datasets', blocks, 'Hình 1. Mẫu từng nguồn: dãy render, glyph chụp thật, dãy ghép glyph và crop ảnh thật. yamaton giữ 6 bánh chuyển động; Quanhui chấm 5 bánh số.')

    def isolated_attacks(self, source):
        header = [{'label': 'Phép suy giảm'}, *[{'label': label} for label in ('Sạch','L1','L3','L5')]]
        rows = [header]
        for i, op in enumerate(ORDER):
            cells = [{'label': LABELS[op]}]
            for level in (0,1,3,5):
                plan = sample_plan(level, np.random.default_rng(810+i), only=[op])
                array = apply_plan(source, plan)
                cells.append({'image': self.image(f'isolated_{op}_L{level}', array, plan=plan.to_dict())})
            rows.append(cells)
        self.layout('attacks_by_type', [{'rows': rows, 'widths': [1.15,1,1,1,1], 'header_rows': 1,
                                        'max_height_cm': .85}],
                    'Hình 2. Mỗi hàng chỉ bật đúng phép ghi ở cột trái. Hàng lóa được tách riêng; các hàng blur, thiếu sáng và JPEG không thêm phép lóa. GT chung: 124578.')

    def levels_and_burst(self, source):
        blocks = []
        for i, (label, ops) in enumerate(PROFILES):
            cells = []
            for level in range(6):
                plan = sample_plan(level, np.random.default_rng(2100+i), only=ops)
                array = cv2.resize(apply_plan(source, plan), (96,24), interpolation=cv2.INTER_AREA)
                image = self.image(f'profile_{i}_L{level}', array, plan=plan.to_dict(),
                                   illustration_group=label, forced_operation_set=ops)
                cells.append({'image': image, 'label': f'L{level}'})
            suffix = 'có lóa' if 'glare' in ops else 'không thêm lóa'
            blocks.append({'title': f'A{i+1}. {label} — {suffix}', 'rows': [cells], 'max_height_cm': .7})
        ops = ['motion_blur','cheap_phone']
        plan = sample_plan(3, np.random.default_rng(2200), only=ops)
        cells = []
        for frame in range(5):
            array = cv2.resize(apply_plan(source,plan,frame), (96,24), interpolation=cv2.INTER_AREA)
            cells.append({'image': self.image(f'burst_{frame}', array, plan=plan.to_dict(), frame=frame),
                          'label': f'Frame {frame+1}'})
        blocks.append({'title': 'B. Burst 5 frame: motion blur + camera/JPEG, không thêm lóa',
                       'rows': [cells], 'max_height_cm': .85})
        plan = sample_plan(3, np.random.default_rng(2300), only=['defocus','cheap_phone'])
        attacked = apply_plan(source,plan)
        lr = cv2.resize(attacked,(96,24),interpolation=cv2.INTER_AREA)
        cells = [{'image': self.image('stage_hr',source), 'label': 'HR sạch · 48×192'},
                 {'image': self.image('stage_attack',attacked,plan=plan.to_dict()), 'label': 'Defocus + JPEG · L3'},
                 {'image': self.image('stage_lr',lr,plan=plan.to_dict()), 'label': 'LR · 24×96'}]
        blocks.append({'title': 'C. Ảnh sạch → attack → downsample', 'rows': [cells], 'max_height_cm': 1.25})
        self.layout('levels_burst',blocks,
                    'Hình 3. Bốn tổ hợp minh họa cố định qua L0–L5, burst và các bước tạo LR. Ba tổ hợp không thêm lóa; một tổ hợp có lóa. Các nhóm được chọn để thấy rõ tác động khác nhau, cùng GT 124578.')

    def source_processing(self, source):
        db = next(r for r in read_csv('data/processed/extra_dbortnik/manifest.csv') if r['split'] == 'test')
        blocks = []
        for i, (name, label, hr) in enumerate((('Render','124578',source), ('Glyph ghép',db['label'],read_rgb(db['image'])))):
            hr = cv2.resize(hr,(192,48),interpolation=cv2.INTER_AREA)
            plan = sample_plan(3,np.random.default_rng(2400+i),only=['defocus','cheap_phone'])
            attacked = apply_plan(hr,plan)
            lr = cv2.resize(attacked,(96,24),interpolation=cv2.INTER_AREA)
            bicubic = cv2.resize(lr,(192,48),interpolation=cv2.INTER_CUBIC)
            cells = [{'image': self.image(f'process_{i}_{j}',array,plan=plan.to_dict() if j else None), 'label': title}
                     for j,(title,array) in enumerate((('HR / crop chuẩn',hr),('Defocus + JPEG · L3',attacked),
                                                      ('LR 24×96',lr),('Bicubic 48×192',bicubic)))]
            blocks.append({'title': f'{name} · GT {label}', 'rows': [cells], 'max_height_cm': 1.1})
        self.layout('source_processing',blocks,
                    'Hình 4. Cùng quy trình tạo LR áp dụng cho render và dãy ghép glyph. Ví dụ dùng defocus + camera/JPEG, không thêm lóa; Bicubic và SR nhận cùng LR.')

    def real_attacks(self):
        blocks = []
        for dataset, index in (('yamaton',0),('quanhui',1)):
            base = self.cases[f'{dataset}:{index:04d}:baseline:L0']
            rows = [[{'label':'Phép'}, {'label':'Nguồn L0'}, {'label':'L3'}, {'label':'L5'}]]
            for op in (*ORDER,'combined'):
                row = [{'label': LABELS.get(op,'Phối hợp')}]
                for level in (0,3,5):
                    case = self.cases[f'{dataset}:{index:04d}:{op if level else "baseline"}:L{level}']
                    path = (DATA / case['native_attacked_frame0']).relative_to(ROOT)
                    row.append({'image': self.copy(f'real_{dataset}_{op}_L{level}',path)})
                rows.append(row)
            blocks.append({'title': f'{dataset} · nguồn {index:02d} · GT {base["truth"]}', 'rows': rows,
                           'widths': [1,1.5,1.5,1.5], 'header_rows': 1, 'max_height_cm': .73, 'font_size': 8})
        self.layout('real_attacks_by_type',blocks,
                    'Hình 5. Crop lấy từ PNG đã đánh giá, trước resize; ví dụ cố định yamaton 00 và Quanhui 01. Cột L0 phân biệt phản xạ có sẵn với phép lóa được thêm.')

    def history(self):
        records = read_json('artifacts/report/real_history_examples_provenance.json')['examples']
        blocks = []
        for i, row in enumerate(records):
            case = self.cases[row['case_id']]
            history = ' → '.join('thiếu' if v is None else str(int(v)) for v in row['history']['readings'][-6:])
            forecast = history_only_map(ConsumptionPrior()(ObservedHistory(**row['history'])), len(case['truth']))
            forecast_text = str(forecast).zfill(len(case['truth'])) if forecast is not None else 'không dự báo'
            text = (f'6 kỳ gần nhất: {history}\nHistory-only trước fusion: {forecast_text}\n'
                    f'Image-only trước fusion: {row["image_prediction"]}\n'
                    f'Sau fusion — Rule: {row["rule_prediction"]} · Learned: {row["learned_prediction"]}\n'
                    f'g = {float(row["gate"]):.3f}; w_history = {float(row["effective_weight"]):.3f}')
            blocks.append({'title': ('A. History hỗ trợ OCR' if i==0 else 'B. History không liên quan') + f' · {row["case_id"]}',
                           'rows': [[{'image':self.copy(f'history_{i}', (DATA/case['lr_frames'][0]).relative_to(ROOT)),
                                      'label':f'GT {case["truth"]} · ảnh {row["image_prediction"]}'}, {'text':text}]],
                           'widths':[1,2], 'max_height_cm':1.3})
        self.layout('real_history_examples',blocks,
                    'Hình 8. Dự báo history-only và số đọc image-only được trình bày trước kết quả fusion. Fusion dùng toàn bộ prior H(y); số MAP history-only là baseline riêng. g là đầu ra gate, w_history là tỷ trọng history thực tế.')

    def fine_tune(self):
        records = read_json('artifacts/report/realesrgan_finetune_examples_provenance.json')['examples']
        blocks=[]
        for row in records:
            cells=[]
            for name,title in (('LR','LR đầu vào'),('pretrained','Pretrained'),('pixel','Fine-tune L1'),('ocr_guided','Fine-tune L1 + OCR')):
                cells.append({'image':self.copy(f'ft_{row["dataset"]}_{name}',Path(row['folder'])/(name+'.png')),
                              'label':title, 'text': 'OCR: '+row['predictions'][name+'_1frame'] if name!='LR' else ''})
            blocks.append({'title':f'{row["dataset"]} · GT {row["truth"]} · phối hợp L3', 'rows':[cells], 'max_height_cm':1.1})
        self.layout('realesrgan_finetune_examples',blocks,
                    'Hình 9. Cùng LR phối hợp L3: pretrained và hai nhánh fine-tune. Chọn cố định ảnh đầu của mỗi bộ; dòng OCR là dự đoán 1 frame.')

    def alignment(self):
        records=read_json('artifacts/report/quanhui_alignment_figures_provenance.json')['examples']
        titles={'original':'Crop cũ','rectified':'Căn cả dãy','per_wheel':'Căn từng bánh','per_wheel_5slot':'Căn bánh + 5 slot'}
        blocks=[]
        for index in (1,11):
            selected=[r for r in records if r['source_index']==index]
            cells=[{'image':self.copy(f'alignment_{index}_{r["variant"]}',r['input']), 'label':titles[r['variant']],
                    'text':'OCR: '+r['RealESRGAN_prediction_1frame']} for r in selected]
            blocks.append({'title':f'Quanhui {index:02d} · GT {selected[0]["truth"]} · L0', 'rows':[cells], 'max_height_cm':1.05})
        self.layout('quanhui_alignment_examples',blocks,
                    'Hình 10. Giữ nguyên ảnh nguồn và model Real-ESRGAN, thay crop/alignment. Hai ví dụ cố định ở L0, chấm dự đoán 1 frame.')

    def abstention(self):
        record=read_json('artifacts/report/history_abstention_example.json')
        row=record['learned']; values=record['history']['readings'][-6:]
        history=' → '.join(str(int(v)) for v in values)
        forecast=history_only_map(ConsumptionPrior()(ObservedHistory(**record['history'])),len(row['truth']))
        forecast_text=str(forecast).zfill(len(row['truth'])) if forecast is not None else 'không dự báo'
        text=(f'6 kỳ gần nhất: {history}\nHistory-only trước fusion: {forecast_text}\n'
              f'Image-only trước fusion: {row["image_prediction"]}\n'
              f'Sau fusion — g = 1: {record["always_history"]["prediction"]} · Bỏ history: {row["prediction"]}\n'
              f'g = {float(row["gate"]):.6f}; w_history = {float(row["effective_history_weight"]):.6f}\n'
              f'Confidence sau fallback: {float(row["confidence"]):.4f} → kiểm tra/chụp lại')
        image=self.copy('abstention', (DATA/record['input_path']).relative_to(ROOT))
        self.layout('history_abstention_example',[{'title':f'{row["case_id"]} · GT {row["truth"]}',
                     'rows':[[{'image':image,'label':'OCR ảnh: '+row['image_prediction']},{'text':text}]],
                     'widths':[1,2], 'max_height_cm':1.3}],
                    'Hình 11. Always-history sửa ảnh đúng thành sai; abstain history giữ lại số từ ảnh. Quyết định chụp lại được xét tiếp bằng confidence.')

    def build(self):
        source=random_strip(np.random.default_rng(620),5,1,(48,192),0,value_tenths=124578,roll_t=0).image
        self.datasets(); self.isolated_attacks(source); self.levels_and_burst(source)
        self.source_processing(source); self.real_attacks(); self.history(); self.fine_tune(); self.alignment(); self.abstention()
        manifest={'assets':self.assets,'layouts':self.layouts,'attack_coverage':self.audit}
        (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(f'Exported {len(self.assets)} separate images in {len(self.layouts)} native galleries')


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    LayoutBuilder().build()


if __name__=='__main__':
    main()
