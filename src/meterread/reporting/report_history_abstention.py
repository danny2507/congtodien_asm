"""Explicitly distinguish history rejection, image fallback and reading review."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=PROJECT_ROOT;RUN=ROOT/'runs/history_abstention';OUT=ROOT/'artifacts/report'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pct(x):return '—' if x is None else f'{100*x:.2f}%'.replace('.',',')
def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/arial'+('bd' if bold else '')+'.ttf',size)


def figure(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial','font.size':12})
    index={(r['dataset'],r['branch'],r['policy'],r['group']):r for r in result['summary']}
    fig,axs=plt.subplots(1,2,figsize=(13.2,3.8))
    for ax,d in zip(axs,('yamaton','quanhui')):
        x=np.arange(2);width=.24
        for i,(p,label,color) in enumerate([('always_history','Luôn dùng history','#8c9aa5'),('rule_retuned','Rule tune cũ','#d38731'),('learned_soft','Learned + fallback','#368563')]):
            yy=[100*index[d,'pretrained',p,g]['history_abstained_rate'] for g in ('MISMATCH','CLEAN')]
            rects=ax.bar(x+(i-1)*width,yy,width,label=label,color=color)
            ax.bar_label(rects,fmt='%.1f',fontsize=10,padding=2)
        ax.set(title=d,xticks=x,xticklabels=['History nhầm / thay đồng hồ','History sạch'],ylabel='Bỏ history (%)',ylim=(0,105))
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.15)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.15,1,1));fig.savefig(OUT/'history_abstention_rates.png',dpi=150,bbox_inches='tight');plt.close(fig)


def example():
    rows=[]
    with (RUN/'details.csv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            if r['threshold']=='0.01' and r['branch']=='pretrained' and r['family']=='MISMATCH':rows.append(r)
    lookup={(r['case_id'],r['history_id'],r['policy']):r for r in rows}
    candidates=[]
    for r in rows:
        if r['policy']!='learned_soft' or r['history_abstained']!='True' or r['image_correct']!='True' or r['exact']!='True':continue
        always=lookup[r['case_id'],r['history_id'],'always_history']
        if always['soft_correct']=='False':candidates.append(r)
    r=min(candidates,key=lambda x:(x['case_id'],x['history_id']))
    h=next(json.loads(l) for l in (ROOT/'runs/realesrgan_finetune/history_evaluation/histories.jsonl').read_text().splitlines() if json.loads(l)['history_id']==r['history_id'])
    case=next(json.loads(l) for l in (ROOT/'data/processed/real_attacks/manifest.jsonl').read_text().splitlines() if json.loads(l)['case_id']==r['case_id'])
    im=Image.open(ROOT/'data/processed/real_attacks'/case['lr_frames'][0]).convert('RGB').resize((450,113),Image.Resampling.NEAREST)
    c=Image.new('RGB',(1600,360),'white');draw=ImageDraw.Draw(c)
    def txt(x,y,s,size=25,bold=False):draw.text((x,y),s,font=font(size,bold),fill='#19384c')
    txt(15,10,f'{r["dataset"]} | GT {r["truth"]} | L{r["level"]} | history nhầm/thay đồng hồ',29,True)
    c.paste(im,(20,70));txt(20,210,'OCR ảnh: '+r['image_prediction'],26,True)
    txt(500,65,'6 kỳ history gần nhất:',25,True)
    txt(500,108,' → '.join('thiếu' if v is None else str(int(v)) for v in h['history']['readings'][-6:]),25)
    always=lookup[r['case_id'],r['history_id'],'always_history']
    txt(500,162,'Luôn dùng history: '+always['soft_prediction']+'   |   Bỏ history: '+r['prediction'],27,True)
    txt(500,213,f'g = {float(r["gate"]):.4f}; w_history = {float(r["effective_history_weight"]):.4f}',24)
    txt(20,280,'Abstain history → quay về ảnh. Confidence sau fallback: '+f'{float(r["confidence"]):.4f}'+f' → {r["reading_status"]}',24)
    txt(20,322,'Ảnh nguồn chụp thật; history và attack/burst mô phỏng.',22)
    c.save(OUT/'history_abstention_example.png')
    (OUT/'history_abstention_example.json').write_text(json.dumps({'learned':r,'always_history':always,'history':h['history'],
         'selection':'Lexicographically first rejected-history case where image and abstain are correct, but always-history soft prediction is wrong.',
         'input_path':case['lr_frames'][0],'image_sha256':sha(OUT/'history_abstention_example.png')},indent=2))
    return r


def main(argv=None):
    result=json.loads((RUN/'summary.json').read_text());protocol=json.loads((RUN/'protocol.json').read_text());audit=json.loads((RUN/'verification.json').read_text())
    assert result['protocol_sha256']==sha(RUN/'protocol.json') and audit['details_sha256']==sha(RUN/'details.csv')
    assert result['input_source_rows']==101952 and result['derived_rows']==407808
    assert audit['every_rejected_history_returns_image_prediction'] and audit['no_model_fitting'] and audit['no_threshold_fitting']
    OUT.mkdir(parents=True,exist_ok=True);figure(result);ex=example()
    idx={(r['dataset'],r['branch'],r['policy'],r['group']):r for r in result['summary']}
    discr={(r['dataset'],r['branch'],r['policy']):r for r in result['mismatch_vs_clean_discrimination']}
    table=['| Phát hiện/bỏ history, pretrained | yamaton | Quanhui |','|---|---:|---:|']
    specs=[('Số ca history nhầm/thay đồng hồ',lambda d:str(idx[d,'pretrained','learned_soft','MISMATCH']['n'])),
           ('Rule: bỏ history',lambda d:pct(idx[d,'pretrained','rule_retuned','MISMATCH']['history_abstained_rate'])),
           ('Learned + fallback: bỏ history',lambda d:pct(idx[d,'pretrained','learned_soft','MISMATCH']['history_abstained_rate'])),
           ('Riêng raw gate g < 1%',lambda d:pct(idx[d,'pretrained','learned_soft','MISMATCH']['raw_gate_below_001_n']/idx[d,'pretrained','learned_soft','MISMATCH']['n'])),
           ('History sạch bị bỏ (learned + fallback)',lambda d:pct(idx[d,'pretrained','learned_soft','CLEAN']['history_abstained_rate'])),
           ('AUROC: nhầm/thay so với sạch',lambda d:f'{discr[d,"pretrained","learned_soft"]["auroc"]:.3f}'.replace('.',',')),
           ('Ảnh đúng bị history sửa sai: luôn dùng',lambda d:str(idx[d,'pretrained','always_history','MISMATCH']['soft_harmed_n'])),
           ('Ảnh đúng bị history sửa sai: rule',lambda d:str(idx[d,'pretrained','rule_retuned','MISMATCH']['soft_harmed_n'])),
           ('Ảnh đúng bị history sửa sai: learned + abstain',lambda d:str(idx[d,'pretrained','learned_soft','MISMATCH']['abstain_harmed_n']))]
    for label,fn in specs:table.append('| '+label+' | '+fn('yamaton')+' | '+fn('quanhui')+' |')
    reading=['| Quyết định đọc số trên history nhầm/thay | yamaton | Quanhui |','|---|---:|---:|']
    for label,key in [('Yêu cầu kiểm tra/chụp lại','reading_abstained_n'),('Cho qua ngưỡng confidence 95%','accepted_n'),('Số đọc sai trong nhóm cho qua','accepted_wrong_n')]:
        vals=[]
        for d in ('yamaton','quanhui'):
            r=idx[d,'pretrained','learned_soft','MISMATCH'];vals.append(f'{r[key]}/{r["n"]}' if key!='accepted_wrong_n' else f'{r[key]}/{r["accepted_n"]}' if r['accepted_n'] else 'Không có mẫu cho qua')
        reading.append('| '+label+' | '+' | '.join(vals)+' |')
    appendix='''<!-- history-abstention:start -->
<!-- pagebreak -->

## 11. Abstain khi history không khớp ảnh

**Hai quyết định riêng:** (1) bỏ history nếu trọng số ảnh hưởng thực tế **w_history < 0,01**, quay về dự đoán/confidence image-only; (2) nếu confidence sau đó **< 0,95**, yêu cầu kiểm tra/chụp lại. Ngưỡng cố định, không fit lại model hay chọn ngưỡng theo kết quả test.

Đánh giá trên Real-ESRGAN pretrained, 5 frame mô phỏng, phối hợp L0–L5. Nhóm “nhầm/thay” gồm history lấy từ công tơ khác và history trước khi thay công tơ; đối chứng là history sạch. Dùng lại 118 ảnh crop thật và history mô phỏng của mục 9, **chưa áp dụng geometry mới ở mục 10**. Các ca dùng chung ảnh nguồn.

'''+ '\n'.join(table)+'''

**Phân biệt gate và fallback:** g là đầu ra learned gate, không phải xác suất history sai. Trọng số thực tế w_history = g × 0,98Z / (0,02 × 10^(-n) + 0,98Z), với Z là mức đồng thuận OCR–prior và n là số bánh. History có thể bị vô hiệu hóa do cả g thấp hoặc prior gần như không khớp ảnh; tỷ lệ bỏ history trên đây đo toàn bộ cơ chế.

![Hình 11. Một ảnh đúng bị always-history sửa sai; abstain history giữ lại số từ ảnh. Quyết định chụp lại tiếp tục phụ thuộc confidence của ảnh.](../artifacts/report/history_abstention_example.png)

'''+ '\n'.join(reading)+'''

Ngưỡng confidence 95% cho coverage rất thấp trên ảnh thật; số ca sai được cho qua thấp đi kèm nhiều yêu cầu kiểm tra/chụp lại. “Bỏ history” không đồng nghĩa “không đọc được số”, và history bị bỏ không đảm bảo OCR ảnh đúng.

Kết quả chi tiết có thêm nhánh fine-tune có OCR, từng tình huống, rule/always-history, phân nhóm ảnh nằm ngoài cửa sổ history và độ nhạy ở ngưỡng w = 1%/5%/10%/25%: runs/history_abstention/. Không dùng nhãn scenario hay ground truth trong quyết định abstain.
<!-- history-abstention:end -->
'''
    (ROOT/'reports/2026-10-17_REPORT_GUI_THAY_ABSTENTION.md').write_text((ROOT/'reports/2026-10-17_REPORT_GUI_THAY_ALIGNMENT.md').read_text(encoding='utf-8').rstrip()+'\n\n'+appendix,encoding='utf-8')
    detailed=['# History mismatch and abstention','',appendix.replace('(../artifacts/report/','(../../artifacts/report/'),'',
              '## Every branch and policy','',
              '| Dataset / branch / policy | Mismatch reject | Clean reject | AUROC | Mismatch harmful changes | Reading coverage |','|---|---:|---:|---:|---:|---:|']
    for d in ('yamaton','quanhui'):
        for b in protocol['branches']:
            for p in protocol['policies']:
                m=idx[d,b,p,'MISMATCH'];c=idx[d,b,p,'CLEAN'];a=discr[d,b,p]
                detailed.append(f'| {d} / {b} / {p} | {pct(m["history_abstained_rate"])} | {pct(c["history_abstained_rate"])} | {a["auroc"]:.4f} | {m["abstain_harmed_n"]} | {pct(m["coverage"])} |')
    (RUN/'RESULTS.md').write_text('\n'.join(detailed),encoding='utf-8')
    verification={'source_comparisons':101952,'threshold_rows':407808,'source_model_predictions_preserved':True,
                  'no_new_model_or_threshold_fitting':True,'primary_history_threshold':.01,'reading_threshold':.95,
                  'pdf_source_sha256':sha(ROOT/'reports/2026-10-17_REPORT_GUI_THAY_ABSTENTION.md'),'analysis_summary_sha256':sha(RUN/'summary.json')}
    (OUT/'history_abstention_verification.json').write_text(json.dumps(verification,indent=2))
    print('Generated history abstention report, detection rates and an actual paired example.')


if __name__=='__main__':main()
