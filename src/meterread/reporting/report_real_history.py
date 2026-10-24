"""Report real-image / simulated-history transfer without fitting on real labels."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=PROJECT_ROOT;RUN=ROOT/'runs/real_history';OUT=ROOT/'artifacts/report'
BRANCHES=('Joint_nonGAN','RealESRGAN_x2plus')
LABELS={'image_only':'Không history','always_history':'Luôn dùng history',
        'rule_previous':'Soft rule ban đầu','rule_retuned':'Soft rule tune cũ','learned_soft':'Learned soft gate'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pct(value):return f'{100*value:.2f}%'.replace('.',',')
def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/arial'+('bd' if bold else '')+'.ttf',size)
def text(c,xy,s,size=24,bold=False,fill='#19384c'):ImageDraw.Draw(c).text(xy,s,font=font(size,bold),fill=fill)
def paste(c,im,box):
    x,y,w,h=box;scale=min(w/im.width,h/im.height)
    im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.NEAREST)
    c.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))


def example_figure(details,histories,cases):
    histories={h['history_id']:h for h in histories};cases={c['case_id']:c for c in cases}
    lookup={(r['case_id'],r['history_id'],r['branch'],r['frames'],r['policy']):r for r in details}
    learned=[r for r in details if r['policy']=='learned_soft' and r['frames']=='5']
    # Deterministic illustrative selection, with its rule recorded in provenance.
    improved=[r for r in learned if r['corrected']=='True' and r['scenario']=='clean' and int(r['truth'])>0
              and lookup[r['case_id'],r['history_id'],r['branch'],r['frames'],'rule_retuned']['exact']=='False']
    if not improved:improved=[r for r in learned if r['corrected']=='True' and r['scenario']=='clean' and int(r['truth'])>0]
    if not improved:improved=[r for r in learned if r['corrected']=='True']
    first=min(improved or learned,key=lambda r:(r['dataset']!='yamaton',r['case_id'],r['history_id'],r['branch']))
    irrelevant=[r for r in learned if r['scenario'] in ('unrelated_history','replaced','shifted_ledger')
                and r['case_id']==first['case_id'] and r['branch']==first['branch']]
    second=min(irrelevant,key=lambda r:(float(r['effective_history_weight']),r['history_id']))
    chosen=[first,second];c=Image.new('RGB',(1600,720),'white');meta=[]
    for i,row in enumerate(chosen):
        y=12+i*355;h=histories[row['history_id']];case=cases[row['case_id']]
        rule=lookup[row['case_id'],row['history_id'],row['branch'],row['frames'],'rule_retuned']
        title='A. History hỗ trợ OCR' if i==0 else 'B. History không liên quan: gate và mức ảnh hưởng thực tế'
        text(c,(15,y),title,28,True)
        text(c,(15,y+44),f'{row["dataset"]} | GT {row["truth"]} | L{row["level"]} | {row["scenario"]} | {row["branch"]}',23)
        with Image.open(ROOT/'data/processed/real_attacks'/case['lr_frames'][0]) as im:paste(c,im.convert('RGB'),(20,y+93,425,115))
        text(c,(25,y+219),f'Ảnh: {row["image_prediction"]}',25,True)
        text(c,(480,y+94),'6 kỳ gần nhất (chỉ đưa quá khứ vào gate):',25,True)
        values=h['history']['readings'][-6:]
        label=' → '.join('thiếu' if v is None else str(int(v)) for v in values)
        text(c,(480,y+141),label,24)
        text(c,(480,y+194),f'Rule: {rule["prediction"]}     Learned: {row["prediction"]}',27,True)
        text(c,(480,y+243),f'g = {float(row["gate"]):.3f}; trọng số history thực tế = {float(row["effective_history_weight"]):.3f}',24)
        text(c,(20,y+298),'Ảnh crop là ảnh thật có attack; chuỗi quá khứ được sinh mô phỏng, không phải sổ ghi số thu thập.',22)
        ImageDraw.Draw(c).line((10,y+337,1590,y+337),fill='#bdced8',width=2)
        meta.append({'case_id':row['case_id'],'history_id':row['history_id'],'branch':row['branch'],'frames':5,
                     'history':h['history'],'image_prediction':row['image_prediction'],'rule_prediction':rule['prediction'],
                     'learned_prediction':row['prediction'],'gate':row['gate'],'effective_weight':row['effective_history_weight']})
    path=OUT/'real_history_examples.png';c.save(path)
    (OUT/'real_history_examples_provenance.json').write_text(json.dumps({'sha256':sha(path),'examples':meta,
      'selection':'Prefer nonzero clean-history case corrected by learned but not retuned rule; then corrected clean, then any corrected. Prefer yamaton then lexical IDs. Same image/branch, irrelevant history with lowest effective weight.'},indent=2))


def chart(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial','font.size':12})
    index={(r['dataset'],r['branch'],r['frames'],r['policy'],r['scenario'],r['level']):r for r in result['summary']}
    fig,axs=plt.subplots(1,2,figsize=(13,4.2))
    for ax,dataset in zip(axs,('yamaton','quanhui')):
        for policy,color,style in [('image_only','#6d7e8b','-'),('rule_retuned','#d27b22','-'),('learned_soft','#25835f','-')]:
            ys=[100*index[dataset,'Joint_nonGAN',5,policy,'ALL',l]['exact_accuracy'] for l in range(6)]
            ax.plot(range(6),ys,marker='o',label=LABELS[policy],color=color,linestyle=style)
        ax.set(title=dataset,xlabel='Mức attack phối hợp',ylabel='Exact match (%)',xticks=range(6))
        ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.spines[['right','top']].set_visible(False)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.13,1,1));fig.savefig(OUT/'real_history_levels.png',dpi=150,bbox_inches='tight');plt.close(fig)


def main(argv=None):
    plan=json.loads((RUN/'protocol.json').read_text());result=json.loads((RUN/'summary.json').read_text())
    verify=json.loads((RUN/'verification.json').read_text())
    assert result['protocol_sha256']==sha(RUN/'protocol.json')
    assert result['histories']==2832 and result['predictions']==339840 and result['image_cases']==708
    assert result['source_counts']=={'yamaton':96,'quanhui':22}
    assert verify['missing_history_bypasses'] and verify['gate_checkpoint_unchanged'] and verify['gate_selection_unchanged']
    assert verify['old_image_predictions_identical']==2832
    assert verify['details_sha256']==sha(RUN/'details.csv')
    with (RUN/'details.csv').open(encoding='utf-8',newline='') as f:details=list(csv.DictReader(f))
    histories=[json.loads(l) for l in (RUN/'histories.jsonl').read_text().splitlines()]
    cases=[json.loads(l) for l in (ROOT/'data/processed/real_attacks/manifest.jsonl').read_text().splitlines()]
    OUT.mkdir(parents=True,exist_ok=True);example_figure(details,histories,cases);chart(result)
    index={(r['dataset'],r['branch'],r['frames'],r['policy'],r['scenario'],r['level']):r for r in result['summary']}
    table=['| History policy, 5 frame | Joint YA | Joint QH | Real YA | Real QH |','|---|---:|---:|---:|---:|']
    for policy,label in LABELS.items():
        values=[index[dataset,branch,5,policy,'ALL',-1]['exact_accuracy'] for branch in BRANCHES for dataset in ('yamaton','quanhui')]
        table.append('| '+label+' | '+' | '.join(map(pct,values))+' |')
    comparisons=[]
    for branch in BRANCHES:
        short='Joint SR–OCR' if branch=='Joint_nonGAN' else 'Real-ESRGAN'
        for dataset in ('yamaton','quanhui'):
            a=index[dataset,branch,5,'rule_retuned','ALL',-1];b=index[dataset,branch,5,'learned_soft','ALL',-1]
            diff=(b['exact_accuracy']-a['exact_accuracy'])*100
            comparisons.append(f'{short} / {dataset}: learned {"tăng" if diff>=0 else "giảm"} {abs(diff):.2f} điểm % so với rule tune cũ'.replace('.',','))
    appendix='''<!-- real-history:start -->
<!-- pagebreak -->

## 8. Ảnh chụp thật + history mô phỏng

Ghép **2.832 history** vào 118 ảnh thật (12 tình huống × 2 seed/ảnh), dùng lại qua **L0–L5 phối hợp attack**. Mỗi cặp chạy 1/5 frame và hai nhánh ảnh: Joint SR–OCR không GAN, Real-ESRGAN. Tổng **339.840 dự đoán**. History được sinh theo nhãn hiện tại; đầu vào gate chỉ có quá khứ và bằng chứng OCR. Các biến thể dùng chung 118 ảnh nguồn.

Giữ nguyên gate CatBoost, rule và calibration validation cũ; không train/tune bằng ảnh thật. Quanhui chấm đủ 5 số, yamaton đủ 6 số. Với yamaton, feature tổng thể và fusion dùng cả 6 số; 5 nhóm feature vị trí cuối được ánh xạ vào gate đã học.

**Exact match toàn chuỗi, trung bình L0–L5; 5 frame mô phỏng.** YA = yamaton, QH = Quanhui; Joint = Joint SR–OCR, Real = Real-ESRGAN.

'''+ '\n'.join(table)+'''

![Hình 8. Hai history mô phỏng cho cùng ảnh thật: đối chiếu OCR, rule và learned gate. g là trọng số gate; trọng số history thực tế còn phụ thuộc mức khớp ảnh–prior.](../artifacts/report/real_history_examples.png)

'''+ '; '.join(comparisons)+'.\n\n12 tình huống: sạch, thiếu kỳ, sai một số, thay công tơ, không history, nhầm công tơ, quá cũ, đổi tiêu thụ, lệch sổ, lệch dần, nhầm công tơ có chỉ số gần và nhiều lỗi ghi số. Lịch sử và burst là mô phỏng; nguồn ảnh là crop chụp thật. Chi tiết từng dự đoán và từng tình huống: runs/real_history/details.csv và summary.csv.\n<!-- real-history:end -->\n'
    base=(ROOT/'reports/2026-10-17_REPORT_GUI_THAY_MINH_HOA.md').read_text(encoding='utf-8')
    base=base.replace('Đợt này đánh giá nhánh ảnh, không ghép history.','Mục 6–7 đánh giá riêng nhánh ảnh; history trên cùng nguồn ảnh được bổ sung ở mục 8.')
    base=base.replace('Ảnh, burst và lịch sử của thí nghiệm gate đều được mô phỏng.','Trong thí nghiệm xác nhận gate ở mục 5, ảnh, burst và lịch sử đều được mô phỏng.')
    (ROOT/'reports/2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.md').write_text(base.rstrip()+'\n\n'+appendix,encoding='utf-8')
    detailed=['# Real photos + simulated history','',appendix.replace('(../artifacts/report/','(../../artifacts/report/')]
    for branch in BRANCHES:
        for frames in (1,5):
            detailed.extend(['',f'## {branch}, {frames} frame','',
                '| Nguồn / policy | Exact | Hại ảnh đúng | Sửa ảnh sai | Mean g |','|---|---:|---:|---:|---:|'])
            for dataset in ('yamaton','quanhui'):
                for policy in LABELS:
                    r=index[dataset,branch,frames,policy,'ALL',-1]
                    detailed.append(f'| {dataset} / {policy} | {pct(r["exact_accuracy"])} | {r["harmed_n"]} | {r["corrected_n"]} | {r["mean_gate"]:.3f} |')
    (RUN/'RESULTS.md').write_text('\n'.join(detailed),encoding='utf-8')
    audit={'histories':2832,'prediction_rows':len(details),'source_images':118,'frozen_models':True,
           'histories_are_simulated':True,'old_image_predictions_identical':verify['old_image_predictions_identical'],
           'md_sha256':sha(ROOT/'reports/2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.md')}
    (OUT/'real_history_verification.json').write_text(json.dumps(audit,indent=2))
    print('Generated real-photo history examples, detailed results and updated teacher report.')


if __name__=='__main__':main()
