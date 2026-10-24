"""Publish all frozen Quanhui alignment diagnostic variants, including failures."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=PROJECT_ROOT;RUN=ROOT/'runs/quanhui_alignment';OUT=ROOT/'artifacts/report'
VARIANTS={'original':'Crop cũ','tight_axis':'Crop sát vùng bánh số','rectified':'Căn thẳng cả dãy',
          'per_wheel':'Căn riêng 5 bánh','per_wheel_gray':'Căn 5 bánh + ảnh xám','per_wheel_5slot':'Căn 5 bánh + OCR 5 slot'}
METHODS={'Bicubic':'Bicubic','RealESRGAN':'Real-ESRGAN','FT_pixel':'Fine-tune L1',
         'FT_ocr':'Fine-tune có OCR','Joint_nonGAN':'Joint SR–OCR','Native_reference':'Crop trực tiếp'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pct(x):return f'{100*x:.2f}%'.replace('.',',')
def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/arial'+('bd' if bold else '')+'.ttf',size)
def txt(c,xy,s,size=24,bold=False):ImageDraw.Draw(c).text(xy,s,font=font(size,bold),fill='#19384c')


def gallery(inputs,details):
    ids=[1,11];variants=('original','rectified','per_wheel','per_wheel_5slot')
    records={(r['source_index'],r['level'],r['variant']):r for r in inputs}
    predictions={(int(r['source_index']),int(r['level']),r['variant'],r['method'],int(r['frames'])):r for r in details}
    c=Image.new('RGB',(1600,535),'white');evidence=[]
    for k,v in enumerate(variants):txt(c,(235+338*k,12),VARIANTS[v],24,True)
    for row,index in enumerate(ids):
        y=80+235*row;truth=records[index,0,'original']['truth'];txt(c,(12,y+20),f'ID {index:02d}',26,True);txt(c,(12,y+65),'GT '+truth,23)
        for k,v in enumerate(variants):
            record=records[index,0,v]
            with Image.open(ROOT/record['lr_paths'][0]) as src:
                image=src.convert('RGB').resize((320,80),Image.Resampling.NEAREST)
            x=226+338*k;c.paste(image,(x,y));ImageDraw.Draw(c).rectangle((x,y,x+320,y+80),outline='#bccbd6')
            pred=predictions[index,0,v,'RealESRGAN',1]['prediction'];txt(c,(x,y+105),'OCR: '+pred,23,True)
            evidence.append({'source_index':index,'truth':truth,'variant':v,'input':record['lr_paths'][0],
                             'input_file_sha256':digest(ROOT/record['lr_paths'][0]),'RealESRGAN_prediction_1frame':pred})
    txt(c,(12,486),'Ảnh L0; model và nhãn giữ nguyên. Hai ví dụ cố định ID 01 và 11, không chọn theo kết quả.',23)
    c.save(OUT/'quanhui_alignment_examples.png')
    (OUT/'quanhui_alignment_figures_provenance.json').write_text(json.dumps({'examples':evidence,
          'image_sha256':digest(OUT/'quanhui_alignment_examples.png'),'protocol_sha256':digest(RUN/'protocol.json')},indent=2))


def main(argv=None):
    result=json.loads((RUN/'summary.json').read_text());protocol=json.loads((RUN/'protocol.json').read_text())
    audit=json.loads((RUN/'verification.json').read_text())
    assert result['source_photos']==22 and result['input_cases']==792 and result['predictions']==9504
    assert audit['old_predictions_identical']==1320 and audit['annotations_unchanged'] and audit['no_training']
    assert audit['details_sha256']==digest(RUN/'details.csv') and result['protocol_sha256']==digest(RUN/'protocol.json')
    with (RUN/'details.csv').open(encoding='utf-8',newline='') as f:details=list(csv.DictReader(f))
    inputs=[json.loads(l) for l in (RUN/'inputs.jsonl').read_text().splitlines()]
    OUT.mkdir(parents=True,exist_ok=True);gallery(inputs,details)
    index={(r['variant'],r['method'],r['frames'],r['level']):r for r in result['summary']}
    table=['| Đầu vào, L0 / 1 frame | Bicubic | Real-ESRGAN | FT có OCR | Crop trực tiếp |','|---|---:|---:|---:|---:|']
    for variant,label in VARIANTS.items():
        values=[index[variant,m,1,0] for m in ('Bicubic','RealESRGAN','FT_ocr','Native_reference')]
        table.append('| '+label+' | '+' | '.join(f'{r["exact_n"]}/22' for r in values)+' |')
    # Predetermined diagnostic comparisons, no selection of the best real-label variant.
    descriptions=[]
    for variant in ('original','rectified','per_wheel','per_wheel_5slot'):
        r=index[variant,'RealESRGAN',1,0]
        descriptions.append(f'{VARIANTS[variant]}: **{pct(r["digit_accuracy"])}** từng số, số đầu sai **{r["wrong_per_wheel"][0]}/22**')
    attack=['| Real-ESRGAN, phối hợp L0–L5 | 1 frame | 5 frame |','|---|---:|---:|']
    for variant in VARIANTS:
        attack.append('| '+VARIANTS[variant]+' | '+' | '.join(pct(index[variant,'RealESRGAN',n,-1]['exact_accuracy']) for n in (1,5))+' |')
    original=index['original','RealESRGAN',1,0];aligned=index['per_wheel','RealESRGAN',1,0];five=index['per_wheel_5slot','RealESRGAN',1,0]
    conclusion=f'Căn từng bánh: đúng {original["exact_n"]}/22 → {aligned["exact_n"]}/22; đổi thêm pooling 5 slot: {five["exact_n"]}/22. '
    if aligned['exact_accuracy']>original['exact_accuracy']:
        conclusion+='Hình học đầu vào đóng góp vào lỗi OCR của crop cũ. '
    else:conclusion+='Căn hình học thủ công ở lượt này chưa tăng exact match so với crop cũ. '
    if five['exact_accuracy']>aligned['exact_accuracy']:
        conclusion+='Cách ánh xạ ảnh 5 bánh vào OCR 6 slot cũng ảnh hưởng kết quả. '
    else:conclusion+='Bỏ slot nền thứ sáu ở lượt này chưa cải thiện exact match. '
    conclusion+=f'Sau adapter 5 slot vẫn sai {22-five["exact_n"]}/22 chuỗi và số đầu sai {five["wrong_per_wheel"][0]}/22; hình học chưa giải thích hết lỗi chuyển miền OCR. Kết quả là chẩn đoán với hình học thủ công, chưa phải detector/segmenter tự động.'
    appendix='''<!-- quanhui-alignment:start -->
<!-- pagebreak -->

## 10. Ablation crop và alignment trên Quanhui

Giữ nguyên **22 ảnh, nhãn, OCR và SR**; không train hay tune temperature bằng ảnh thật. Đánh dấu biên cửa sổ và 5 bánh số bằng mắt trước khi chạy ablation, giữ vùng bánh đang chuyển. So sánh 6 biến thể: crop cũ; crop sát; homography cả dãy; warp từng bánh về cùng độ rộng; thêm ảnh xám; thêm đầu vào/OCR 5 slot. Bốn biến thể hình học đầu vẫn dùng 5 slot nội dung + slot nền như pipeline cũ. Biến thể 5 slot chỉ đổi adaptive pooling và chiều rộng nội dung, trọng số OCR giữ nguyên.

**L0 chưa thêm attack: số ảnh đúng cả 5 chữ số / 22.** “Crop trực tiếp” bỏ bước LR/SR, resize crop nguồn về đầu vào OCR; không phải HR sạch.

'''+ '\n'.join(table)+'''

![Hình 10. Cùng ảnh nguồn và model Real-ESRGAN, thay crop/alignment; nhãn và dự đoán 1 frame hiển thị bên dưới.](../artifacts/report/quanhui_alignment_examples.png)

**Real-ESRGAN / L0:** '''+'; '.join(descriptions)+'''.

'''+ '\n'.join(attack)+ '\n\n**Nhận xét:** '+conclusion+'\n\nĐợt chạy gồm **9.504 dự đoán** trên 22 nguồn × 6 mức × 6 biến thể × 6 nhánh × 1/5 frame; 5 frame là burst mô phỏng. Cả 1.320 dự đoán crop cũ của 5 nhánh khớp các lượt trước. Annotation, input PNG, checksum và kết quả từng chữ số: data/metadata/quanhui_alignment.json; runs/quanhui_alignment/.\n<!-- quanhui-alignment:end -->\n'
    (ROOT/'reports/2026-10-17_REPORT_GUI_THAY_ALIGNMENT.md').write_text((ROOT/'reports/2026-10-17_REPORT_GUI_THAY_FINETUNE.md').read_text(encoding='utf-8').rstrip()+'\n\n'+appendix,encoding='utf-8')
    detailed=['# Quanhui crop/alignment ablation','',appendix.replace('(../artifacts/report/','(../../artifacts/report/'),'',
              '## Every model, L0, one frame','',
              '| Variant / model | Exact | Digit accuracy | Wrong per wheel L→R |','|---|---:|---:|---|']
    for variant in VARIANTS:
        for method in METHODS:
            r=index[variant,method,1,0]
            detailed.append(f'| {variant} / {method} | {r["exact_n"]}/22 | {pct(r["digit_accuracy"])} | {r["wrong_per_wheel"]} |')
    detailed.extend(['','## Paired effects versus original crop, L0','',
                     '| Variant / model | Corrected | Harmed |','|---|---:|---:|'])
    for variant in VARIANTS:
        for method in METHODS:
            r=index[variant,method,1,0]
            detailed.append(f'| {variant} / {method} | {r["corrected_n"]} | {r["harmed_n"]} |')
    (RUN/'RESULTS.md').write_text('\n'.join(detailed),encoding='utf-8')
    (OUT/'quanhui_alignment_verification.json').write_text(json.dumps({'source_photos':22,'predictions':9504,
       'old_predictions_identical':1320,'geometry_frozen_before_inference':True,'manual_geometry':True,
       'md_sha256':digest(ROOT/'reports/2026-10-17_REPORT_GUI_THAY_ALIGNMENT.md'),'summary_sha256':digest(RUN/'summary.json')},indent=2))
    print('Generated Quanhui alignment report with every predeclared diagnostic variant.')


if __name__=='__main__':main()
