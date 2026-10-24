"""Render actual evaluated attack PNGs, verify L0 regression, update teacher report."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=PROJECT_ROOT
DATA=ROOT/'data/processed/real_attacks';RUN=ROOT/'runs/real_attacks';OUT=ROOT/'artifacts/report'
METHODS=[('Bicubic','Bicubic + OCR'),('CLAHE','CLAHE + OCR'),('Unsharp','Unsharp + OCR'),
         ('RealESRGAN_x2plus','Real-ESRGAN + OCR'),('SR_nonGAN','SR không GAN + OCR'),
         ('SR_GAN','SR có GAN + OCR'),('Joint_nonGAN','Joint SR–OCR, không GAN'),('Joint_GAN','Joint SR–OCR, có GAN')]
OPS=[('perspective','Phối cảnh'),('glare','Lóa / phản xạ'),('dirt','Bụi / che khuất'),
     ('defocus','Defocus'),('motion_blur','Motion blur'),('low_light','Thiếu sáng'),
     ('cheap_phone','Camera / JPEG'),('combined','Phối hợp')]


def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def readim(path):return np.asarray(Image.open(path).convert('RGB'))
def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/arial'+('bd' if bold else '')+'.ttf',size)
def text(c,xy,s,size=24,bold=False):ImageDraw.Draw(c).text(xy,s,font=font(size,bold),fill='#18384c')
def paste(c,array,box,nearest=False):
    im=Image.fromarray(array);x,y,w,h=box;scale=min(w/im.width,h/im.height)
    im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    c.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2));ImageDraw.Draw(c).rectangle((x,y,x+w,y+h),outline='#bdcdd7',width=1)


def figures(cases):
    index={(c['dataset'],c['source_index'],c['attack'],c['level']):c for c in cases}
    selected=[('yamaton',0),('quanhui',11)];used=[]
    c=Image.new('RGB',(1600,1400),'white')
    text(c,(12,6),'Attack trực tiếp crop chụp thật, trước resize; mỗi ô lấy từ tập test đã lưu',27,True)
    for k,(dataset,i) in enumerate(selected):
        base=index[dataset,i,'baseline',0]
        text(c,(285+660*k,50),f'{dataset}  |  GT {base["truth"]}',28,True)
        for j,level in enumerate((0,3,5)):text(c,(265+660*k+220*j,92),f'L{level}',23,True)
    for row,(op,label) in enumerate(OPS):
        y=133+row*121
        ImageDraw.Draw(c).rectangle((0,y-5,1599,y+111),fill='#f0f5f8' if row%2==0 else 'white')
        text(c,(12,y+28),label,25,True)
        for k,(dataset,i) in enumerate(selected):
            for j,level in enumerate((0,3,5)):
                case=index[dataset,i,'baseline' if level==0 else op,level]
                path=DATA/case['native_attacked_frame0'];paste(c,readim(path),(245+660*k+220*j,y,209,98))
                used.append({'case_id':case['case_id'],'path':str(path.relative_to(ROOT)),'sha256':digest(path)})
    text(c,(12,1110),'Đầu vào OCR: phối hợp L0–L5 → LR 24×96 (phóng pixel)',26,True)
    for row,(dataset,i) in enumerate(selected):
        y=1155+row*117;text(c,(12,y+37),dataset,24,True)
        for level in range(6):
            case=index[dataset,i,'baseline' if level==0 else 'combined',level]
            path=DATA/case['lr_frames'][0];text(c,(224+228*level,y),f'L{level}',20,True)
            paste(c,readim(path),(222+228*level,y+29,216,67),True)
            used.append({'case_id':case['case_id'],'path':str(path.relative_to(ROOT)),'sha256':digest(path)})
    c.save(OUT/'real_attacks_by_type.png')
    b=Image.new('RGB',(1600,530),'white')
    for row,(dataset,i) in enumerate(selected):
        case=index[dataset,i,'combined',3];y=15+row*258
        text(b,(15,y),f'{dataset} | GT {case["truth"]} | 5 frame mô phỏng từ cùng crop, phối hợp L3',27,True)
        for k,path in enumerate(case['lr_frames']):
            text(b,(20+315*k,y+55),f'Frame {k+1}',23,True);paste(b,readim(DATA/path),(20+315*k,y+95,300,95),True)
    b.save(OUT/'real_attacks_bursts.png')
    provenance={'data_manifest_sha256':digest(DATA/'manifest.jsonl'),'sample_indices':selected,'panels':used,
                'real_attacks_by_type_sha256':digest(OUT/'real_attacks_by_type.png'),
                'real_attacks_bursts_sha256':digest(OUT/'real_attacks_bursts.png')}
    (OUT/'real_attacks_figures_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')


def verify(cases,details,result):
    provenance_path=DATA/'provenance.json';provenance=json.loads(provenance_path.read_text())
    if 'independent_sources' in provenance:
        provenance['source_photos']=provenance.pop('independent_sources')
        provenance['metadata_note']='Source-photo count; images may share a capture group. Renamed the original field to avoid implying independence.'
        provenance_path.write_text(json.dumps(provenance,indent=2))
    counts=Counter(c['dataset'] for c in cases);sources=Counter()
    originals={}
    for dataset,path in [('yamaton','extra_yamaton'),('quanhui','real_water')]:
        originals[dataset]=readcsv(ROOT/f'data/processed/{path}/manifest.csv')
    for case in cases:
        assert case['generated_frames']==(5 if case['attack'] in ('baseline','combined') else 1)
        assert len(case['lr_frames'])==case['generated_frames']==len(case['lr_sha256'])
        native_frame=readim(DATA/case['native_attacked_frame0'])
        assert hashlib.sha256(native_frame.tobytes()).hexdigest()==case['native_frame0_pixels_sha256']
        if case['attack']!='baseline':continue
        sources[case['dataset']]+=1
        original=originals[case['dataset']][case['source_index']]
        native=readim(ROOT/original['image'])
        assert np.array_equal(native,native_frame)
        # Same five/six-slot adaptation as the original real-photo evaluation.
        n=len(case['truth']);expected=np.empty((24,96,3),dtype=np.uint8)
        expected[:]=np.median(native.reshape(-1,3),axis=0).astype('uint8')
        expected[:,:16*n]=cv2.resize(native,(16*n,24),interpolation=cv2.INTER_AREA)
        assert np.array_equal(expected,readim(DATA/case['lr_frames'][0]))
        assert all(np.array_equal(readim(DATA/p),readim(DATA/case['lr_frames'][0])) for p in case['lr_frames'])
    assert sources=={'yamaton':96,'quanhui':22},sources
    assert counts=={'yamaton':3936,'quanhui':902},counts
    assert len(cases)==4838 and len(details)==44368
    assert len({(r['case_id'],r['method']) for r in details})==len(details)
    assert all(r['psnr_db']=='' and r['ssim']=='' for r in details)
    assert Counter(r['dataset'] for r in details)=={'yamaton':36096,'quanhui':8272}
    baseline_predictions={(r['case_id'],r['method']):r['prediction'] for r in details if r['attack']=='baseline'}
    for (case_id,method),pred in baseline_predictions.items():
        if method.endswith('_5frame'):
            assert pred==baseline_predictions[case_id,method.replace('_5frame','_1frame')]
    old={}
    for relative,methods in [
        ('runs/sr_mixed/sr_evaluation/details.csv',{'Bicubic':'Bicubic','SR_nonGAN':'SR_nonGAN','SR_GAN':'SR_GAN','RealESRGAN_x2plus':'RealESRGAN_x2plus'}),
        ('runs/sr_joint_mixed/sr_evaluation/details.csv',{'SR_nonGAN_student':'Joint_nonGAN','SR_GAN_student':'Joint_GAN'}),
        ('runs/additional_baselines/details.csv',{'CLAHE_1':'CLAHE','Unsharp_1':'Unsharp'})]:
        for row in readcsv(ROOT/relative):
            if row['dataset'] not in ('real_yamaton_water_six_integer_wheels','real_water') or row['method'] not in methods:continue
            dataset='yamaton' if 'yamaton' in row['dataset'] else 'quanhui'
            index=int(row['case_id'].split(':')[-1])
            old[dataset,index,methods[row['method']]+'_1frame']=(row.get('label',row.get('truth')),row['prediction'])
    checked=0
    for row in details:
        if row['attack']=='baseline' and row['method'].endswith('_1frame'):
            assert (row['truth'],row['prediction'])==old[row['dataset'],int(row['source_id'].split(':')[-1]),row['method']],row
            checked+=1
    assert checked==944
    audit={'cases':len(cases),'predictions':len(details),'source_counts':dict(sources),'case_counts':dict(counts),
           'old_L0_predictions_identical':checked,'L0_native_pixels_identical':118,'L0_LR_pixels_identical':118,
           'identical_L0_frames_leave_predictions_unchanged':True,'manifest_sha256':digest(DATA/'manifest.jsonl'),
           'summary_sha256':digest(RUN/'summary.json'),'real_frames_per_source':1,'five_frames_are_artificial':True}
    (RUN/'verification.json').write_text(json.dumps(audit,indent=2))


def results(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial','font.size':12})
    summaries={(r['dataset'],r['attack'],r['level'],r['method']):r for r in result['summary']}
    with (RUN/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result['summary'][0]));writer.writeheader();writer.writerows(result['summary'])
    def metric(ds,attack,level,method):return summaries[ds,attack,level,method]['exact_accuracy']*100
    def pct(value):return f'{value:.2f}%'.replace('.',',')
    table=['| Phương pháp, 1 frame | YA L0 | QH L0 | YA attack | QH attack |','|---|---:|---:|---:|---:|']
    for method,label in METHODS:
        values=[metric(ds,attack,level,method+'_1frame') for attack,level in [('baseline',0),('all_attacks',-1)] for ds in ['yamaton','quanhui']]
        table.append('| '+label+' | '+' | '.join(map(pct,values))+' |')
    fig,axs=plt.subplots(1,2,figsize=(13.3,4.3))
    curves=[('Bicubic_1frame','Bicubic, 1f','#687a8b','-'),('RealESRGAN_x2plus_1frame','Real-ESRGAN, 1f','#d77c25','-'),
            ('SR_nonGAN_1frame','SR nonGAN, 1f','#7b60a2','-'),('Joint_nonGAN_1frame','Joint nonGAN, 1f','#258461','-'),
            ('Joint_nonGAN_5frame','Joint nonGAN, 5f mô phỏng','#258461','--')]
    for ax,ds in zip(axs,['yamaton','quanhui']):
        highest=0
        for method,label,color,style in curves:
            values=[metric(ds,'baseline' if l==0 else 'combined',l,method) for l in range(6)]
            highest=max(highest,max(values))
            ax.plot(range(6),values,marker='o',markersize=4,label=label,color=color,linestyle=style)
        ax.set(title=f'{ds} — attack phối hợp',xlabel='Mức suy giảm',ylabel='Exact match (%)',xticks=range(6),ylim=(-1,max(75 if ds=='yamaton' else 16,highest+4)))
        ax.grid(alpha=.2);ax.spines[['right','top']].set_visible(False)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=11)
    fig.tight_layout(rect=(0,.19,1,1));fig.savefig(OUT/'real_attacks_results.png',dpi=150,bbox_inches='tight');plt.close(fig)
    summary_text=[]
    for ds in ('yamaton','quanhui'):
        best=max(METHODS,key=lambda m:metric(ds,'all_attacks',-1,m[0]+'_1frame'))
        summary_text.append(f'{ds}: **{best[1]}** cao nhất trên trung bình 8 kiểu attack × L1–L5, đạt **{pct(metric(ds,"all_attacks",-1,best[0]+"_1frame"))}**.')
    combo=[]
    for ds in ('yamaton','quanhui'):
        one=metric(ds,'combined_L0_L5',-1,'Joint_nonGAN_1frame');five=metric(ds,'combined_L0_L5',-1,'Joint_nonGAN_5frame')
        combo.append(f'{ds} {pct(one)} → {pct(five)}')
    appendix='''<!-- real-attacks:start -->
<!-- pagebreak -->

## 6. Attack trực tiếp trên yamaton và Quanhui

**118 ảnh chụp thật:** 96 yamaton và 22 Quanhui. Mỗi crop được áp dụng 7 phép riêng và 1 tổ hợp ở L1–L5, cộng L0 gốc: **4.838 trường hợp** (3.936 yamaton, 902 Quanhui). Attack chạy ở kích thước crop nguồn, sau đó resize/pad về LR 24×96. Kích thước blur và vật che tỷ lệ với chiều cao crop; thứ tự phép giữ như mục 3. Nhãn giữ nguyên 6 số yamaton và 5 số Quanhui, gồm cả số 0 đầu.

![Hình 6. Attack trên cùng crop chụp thật của từng bộ: L0, L3 và L5 cho từng phép; hai hàng cuối là đầu vào LR phối hợp L0–L5. Đây là các file PNG thực tế dùng trong đánh giá.](../artifacts/report/real_attacks_by_type.png)

Mỗi baseline nhận cùng ảnh. Các model và temperature từ validation cũ được giữ cố định. Tổ hợp attack được chạy thêm 5 frame mô phỏng từ cùng crop; mỗi nguồn vẫn có một ảnh chụp gốc. Đợt này đánh giá nhánh ảnh, không ghép history.

<!-- pagebreak -->

## 7. Kết quả trên ảnh chụp thật sau attack

**Exact match toàn chuỗi.** YA = yamaton, QH = Quanhui. Cột L0 dùng ảnh gốc; cột attack là trung bình trên 8 kiểu × 5 mức, tương ứng 3.840 và 880 trường hợp, mỗi phương pháp dùng 1 frame.

'''+ '\n'.join(table)+'''

![Hình 7. Exact match theo L0–L5 khi phối hợp attack; đường đứt dùng 5 frame mô phỏng.](../artifacts/report/real_attacks_results.png)

'''+ ' '.join(summary_text)+ '\n\n**Gộp 5 frame với Joint SR–OCR không GAN**, trung bình tổ hợp L0–L5: '+ '; '.join(combo)+'.\n\nĐợt chạy gồm **44.368 dự đoán**. Toàn bộ 944 dự đoán L0 của 8 baseline khớp lượt test ảnh gốc trước đó. File kết quả: runs/real_attacks/details.csv; summary.json; verification.json. Seed, kế hoạch attack, đường dẫn ảnh và checksum lưu trong data/processed/real_attacks/manifest.jsonl.\n<!-- real-attacks:end -->\n'
    report=ROOT/'reports/2026-10-17_REPORT_GUI_THAY_MINH_HOA.md';content=report.read_text(encoding='utf-8')
    if '<!-- real-attacks:start -->' in content:content=content.split('<!-- real-attacks:start -->')[0].rstrip()+'\n\n'
    content=content.replace('Dùng test OCR một frame.','Test L0 và attack L1–L5; xem mục 6–7.')
    content=content.replace('Test ảnh chụp thật dùng crop nguồn và resize về LR; mỗi ảnh chạy một frame.','Test ảnh chụp thật gồm L0 gốc và attack trực tiếp crop nguồn trước resize; đánh giá 1 frame và burst 5 frame mô phỏng cho attack phối hợp (mục 6–7).')
    content=content.replace('**Ảnh thật:** trên yamaton','**Ảnh thật gốc, chưa thêm attack (L0):** trên yamaton')
    report.write_text(content.rstrip()+'\n\n'+appendix,encoding='utf-8')
    (RUN/'RESULTS.md').write_text('# Attack on real counter photos\n\n'+appendix.replace('(../artifacts/report/','(../../artifacts/report/'),encoding='utf-8')
    print('Updated real-photo figures, result charts, verification and teacher report.')


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--figures-only',action='store_true');args=p.parse_args(argv)
    cases=[json.loads(l) for l in (DATA/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    OUT.mkdir(parents=True,exist_ok=True);figures(cases)
    if not args.figures_only:
        result=json.loads((RUN/'summary.json').read_text());details=readcsv(RUN/'details.csv')
        verify(cases,details,result);results(result)


if __name__=='__main__':main()
