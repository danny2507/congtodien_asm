"""Append matched fine-tuning ablations to the illustrated teacher report."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

ROOT=PROJECT_ROOT;RUN=ROOT/'runs/realesrgan_finetune';EVAL=RUN/'evaluation';HIST=RUN/'history_evaluation';OUT=ROOT/'artifacts/report'
METHODS=('pretrained','pixel','ocr_guided')
LABELS={'pretrained':'Pretrained gốc','pixel':'Fine-tune L1','ocr_guided':'Fine-tune L1 + OCR'}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(x):return f'{100*x:.2f}%'.replace('.',',')
def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/arial'+('bd' if bold else '')+'.ttf',size)
def txt(c,xy,s,size=24,bold=False):ImageDraw.Draw(c).text(xy,s,font=font(size,bold),fill='#19384c')


def gallery():
    examples=json.loads((EVAL/'examples.json').read_text())
    c=Image.new('RGB',(1600,590),'white');used=[]
    for k,title in enumerate(['LR đầu vào','Pretrained','Fine-tune L1','Fine-tune L1 + OCR']):txt(c,(220+345*k,15),title,25,True)
    for row,dataset in enumerate(('yamaton','quanhui')):
        record=next(r for r in examples if r['dataset']==dataset and r['level']==3)
        folder=ROOT/record['folder'];y=80+250*row
        txt(c,(10,y+10),dataset,27,True);txt(c,(10,y+60),'GT '+record['truth'],23)
        txt(c,(10,y+105),'Phối hợp L3',23)
        for k,name in enumerate(('LR',*METHODS)):
            with Image.open(folder/f'{name}.png') as source:
                im=source.convert('RGB');scale=min(325/im.width,115/im.height)
                im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.NEAREST)
            x=215+345*k;c.paste(im,(x,y+5));ImageDraw.Draw(c).rectangle((x-1,y+4,x+326,y+121),outline='#cbd6df')
            if name!='LR':txt(c,(x,y+150),'OCR: '+record['predictions'][name+'_1frame'],23,True)
        used.append(record)
    path=OUT/'realesrgan_finetune_examples.png';c.save(path)
    (OUT/'realesrgan_finetune_examples_provenance.json').write_text(json.dumps({'sha256':sha(path),'examples':used,
            'selection':'Fixed first original photo of each dataset at combined L3, regardless of improvement or harm.'},indent=2))


def main(argv=None):
    train=json.loads((RUN/'training_summary.json').read_text());protocol=json.loads((RUN/'protocol.json').read_text())
    images=json.loads((EVAL/'summary.json').read_text());history=json.loads((HIST/'summary.json').read_text())
    image_audit=json.loads((EVAL/'verification.json').read_text());history_audit=json.loads((HIST/'verification.json').read_text())
    assert images['image_cases']==4838 and images['predictions']==16638
    assert image_audit['old_pretrained_predictions_identical']==5546 and image_audit['base_unchanged'] and image_audit['ocr_unchanged']
    assert history['predictions']==509760 and history_audit['old_image_predictions_identical']==4248
    assert history_audit['original_histories_reused_unchanged'] and history_audit['missing_history_bypasses']
    assert train['train_size']==768 and train['validation_size']==192 and train['epochs']==3
    for name in METHODS[1:]:assert sha(RUN/f'{name}.pt')==train['selected'][name]['sha256']
    OUT.mkdir(parents=True,exist_ok=True);gallery()
    im={(r['dataset'],r['attack'],r['level'],r['frames'],r['method']):r for r in images['summary']}
    hm={(r['dataset'],r['branch'],r['frames'],r['policy'],r['scenario'],r['level']):r for r in history['summary']}
    t1=['| SR model, 1 frame | YA L0 | QH L0 | YA attack | QH attack |','|---|---:|---:|---:|---:|']
    for name in METHODS:
        values=[im[ds,attack,level,1,name]['exact_accuracy'] for attack,level in [('baseline',0),('all_attacks',-1)] for ds in ['yamaton','quanhui']]
        t1.append('| '+LABELS[name]+' | '+' | '.join(map(pct,values))+' |')
    t2=['| SR + history, 5 frame | YA ảnh | YA gate | QH ảnh | QH gate |','|---|---:|---:|---:|---:|']
    for name in METHODS:
        values=[hm[ds,name,5,policy,'ALL',-1]['exact_accuracy'] for ds in ['yamaton','quanhui'] for policy in ['image_only','learned_soft']]
        t2.append('| '+LABELS[name]+' | '+' | '.join(map(pct,values))+' |')
    valbase=pct(train['pretrained_validation']['exact_accuracy']);valfine=pct(train['selected']['ocr_guided']['validation']['exact_accuracy'])
    description=[]
    for ds in ('yamaton','quanhui'):
        base=im[ds,'all_attacks',-1,1,'pretrained']['exact_accuracy'];fine=im[ds,'all_attacks',-1,1,'ocr_guided']['exact_accuracy']
        description.append(f'{ds}: OCR-guided {"tăng" if fine>=base else "giảm"} {abs(fine-base)*100:.2f} điểm % so pretrained'.replace('.',','))
    appendix='''<!-- fine-tune:start -->
<!-- pagebreak -->

## 9. Fine-tune Real-ESRGAN với tập nhỏ

Train **768 dãy** (512 ghép glyph chụp thật + 256 render), validation 192 dãy, 3 epoch. Giữ nguyên 23 RRDB và OCR; học **112.515 / 16.703.171 tham số SR** ở 4 lớp dựng ảnh cuối. Không dùng yamaton/Quanhui để train hoặc chọn epoch. Mỗi nhánh cùng trọng số khởi tạo, batch, learning rate 2e-5 và dữ liệu.

**Nhánh L1:** loss tái tạo. **Nhánh OCR-guided:** L1 + 0,1 CE + 0,05 KL từ OCR target + 0,25 loss giữ gần ảnh pretrained. Đây là fine-tune generator, không train lại discriminator GAN. Validation exact của nhánh OCR-guided tăng '''+valbase+' → '+valfine+'''; chọn epoch '''+str(train['selected']['ocr_guided']['epoch'])+''' bằng validation.

**Ảnh thật, 1 frame:** cột attack gộp 8 kiểu × L1–L5; giữ nguyên 4.838 case của mục 6–7.

'''+ '\n'.join(t1)+'''

![Hình 9. Cùng LR ở phối hợp L3: pretrained, fine-tune L1 và fine-tune có OCR. Chọn cố định ảnh đầu của mỗi bộ; dòng OCR là dự đoán 1 frame.](../artifacts/report/realesrgan_finetune_examples.png)

**Cộng history:** giữ nguyên 2.832 history và gate; đánh giá trên phối hợp L0–L5. Ba SR được calibration trên cùng 192 validation. Bảng dưới dùng 5 frame mô phỏng; ảnh = không history, gate = learned soft gate.

'''+ '\n'.join(t2)+ '\n\n'+ '; '.join(description)+'. Kết quả đầy đủ gồm 16.638 dự đoán nhánh ảnh và 509.760 dự đoán với history, lưu tại runs/realesrgan_finetune/. Fine-tune là ablation thích nghi SR; phần fusion/gate học mức ảnh hưởng của history là phương pháp đề xuất.\n<!-- fine-tune:end -->\n'
    source=ROOT/'reports/2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.md'
    (ROOT/'reports/2026-10-17_REPORT_GUI_THAY_FINETUNE.md').write_text(source.read_text(encoding='utf-8').rstrip()+'\n\n'+appendix,encoding='utf-8')
    detailed=['# Real-ESRGAN fine-tuning ablation','',appendix.replace('(../artifacts/report/','(../../artifacts/report/'),'',
              '## Held-out glyph/render test','', '| Model | Exact |','|---|---:|']
    derived=json.loads((EVAL/'derived_test_summary.json').read_text())
    for r in derived['summary']:detailed.append(f'| {r["method"]} | {pct(r["exact_accuracy"])} |')
    for ds in ('yamaton','quanhui'):
        detailed.extend(['',f'## {ds}, five-frame history, combined L0–L5','',
                        '| SR / policy | Exact | Harmed | Corrected |','|---|---:|---:|---:|'])
        for name in METHODS:
            for policy in ('image_only','always_history','rule_previous','rule_retuned','learned_soft'):
                r=hm[ds,name,5,policy,'ALL',-1]
                detailed.append(f'| {name} / {policy} | {pct(r["exact_accuracy"])} | {r["harmed_n"]} | {r["corrected_n"]} |')
    (RUN/'RESULTS.md').write_text('\n'.join(detailed),encoding='utf-8')
    audit={'real_image_cases':4838,'image_predictions':16638,'history_predictions':509760,
           'train_cases':768,'validation_cases':192,'test_photos_used_for_fitting':False,
           'pretrained_prediction_regression_count':5546,'md_sha256':sha(ROOT/'reports/2026-10-17_REPORT_GUI_THAY_FINETUNE.md')}
    (OUT/'realesrgan_finetune_verification.json').write_text(json.dumps(audit,indent=2))
    print('Updated fine-tuning ablation report and actual SR image comparisons.')


if __name__=='__main__':main()
