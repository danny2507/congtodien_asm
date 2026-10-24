"""Native architecture diagram and complete paired prior-injection report."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import torch

from meterread.paths import PROJECT_ROOT

LABELS={'history_only':'History-only','image_only':'Image-only','always_history':'Posterior g = 1',
        'rule_retuned':'Soft rule tune trên validation','scalar_catboost':'Scalar CatBoost đã freeze',
        'local_quality_cf':'Local gate + quality + đối chứng','scalar_quality_cf':'Scalar MLP pilot',
        'local_noquality_cf':'Local gate bỏ quality','local_quality_nocf':'Local gate: loss history sạch',
        'tempered_prior':'Tempered log prior','bounded_prior':'Bounded log prior',
        'image_topk_prior':'Prior chỉ xếp lại image top-10','bounded_mlp':'Bounded MLP, flattened history',
        'modular_bounded':'Mạng modular, cap 4 + KL',
        'modular_conservative':'Mạng modular, cap 2 + KL mạnh',
        'modular_relaxed':'Mạng modular, cap 12, bỏ KL',
        'modular_nohistory':'Modular ẩn giá trị ledger','modular_noquality':'Modular bỏ LR quality',
        'modular_seed237':'Modular cap 4, seed 237','history_verifier':'Verifier: giữ số từ ảnh'}


def architecture():
    mx=ET.Element('mxfile',host='app.diagrams.net',version='32.4.1')
    d=ET.SubElement(mx,'diagram',id='residual-prior',name='Bounded prior network')
    model=ET.SubElement(d,'mxGraphModel',page='1',pageScale='1',pageWidth='1300',pageHeight='820',background='#ffffff')
    root=ET.SubElement(model,'root');ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
    def node(id,label,x,y,w,h,color='#eaf2f8'):
        c=ET.SubElement(root,'mxCell',id=id,value=label,vertex='1',parent='1',
            style=f'rounded=1;whiteSpace=wrap;html=1;fillColor={color};strokeColor=#487899;fontFamily=Arial;fontSize=18;fontColor=#17384D;spacing=8;')
        ET.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
    def edge(id,a,b,ports='',points=(),dashed=False):
        c=ET.SubElement(root,'mxCell',id=id,edge='1',parent='1',source=a,target=b,
            style='edgeStyle=orthogonalEdgeStyle;html=1;endArrow=block;strokeColor=#45677d;strokeWidth=2;'+ports+('dashed=1;' if dashed else ''))
        geo=ET.SubElement(c,'mxGeometry',relative='1',attrib={'as':'geometry'})
        if points:
            arr=ET.SubElement(geo,'Array',attrib={'as':'points'})
            for x,y in points:ET.SubElement(arr,'mxPoint',x=str(x),y=str(y))
    node('title','<b>BOUNDED RESIDUAL PRIOR NETWORK</b>',20,15,1260,55,'#ffffff')
    node('image','<b>5 LR frames</b><br/>Frozen SR + OCR<br/>5 integer wheels',25,105,225,100)
    node('quality','<b>Wheel encoder</b><br/>OCR + LR quality<br/>MLP: 23 → 32 → 32',295,105,240,100)
    node('attention','<b>Cross attention</b><br/>Query: wheel tokens<br/>Key/value: history<br/>2 heads, width 32',590,170,250,125,'#e4f3eb')
    node('hist','<b>Observed ledger</b><br/>Up to 18 periods<br/>Signed deltas + masks',25,335,225,100,'#fff3df')
    node('gru','<b>History encoder</b><br/>GRU: 8 → 32<br/>No scenario labels',295,335,240,100,'#fff3df')
    node('global','<b>Global encoder</b><br/>Observable compatibility<br/>MLP: 110 → 32',295,540,240,100)
    node('match','<b>Match encoder</b><br/>Wheel / attention / ledger<br/>+ global context<br/>128 → 32',900,235,340,125,'#e4f3eb')
    node('budget','<b>Budget head</b><br/>B = cap × sigmoid(b)<br/>No history → B = 0',620,470,270,100,'#e4f3eb')
    node('candidate','<b>Candidate head</b><br/>Digit embedding + H(y)<br/>+ image evidence<br/>delta = B × tanh(f)',950,470,290,125,'#e4f3eb')
    node('output','<b>Joint reading decoder</b><br/>score = log P_image + delta<br/>Exact full-space normalizer<br/>Prediction + confidence + KL',875,665,365,110)
    node('note','<b>Preserve image evidence</b><br/>Image top-64 ∪ history top-64; outside candidates retain image scores.<br/>Candidate head starts at zero; missing history returns image-only.<br/>Prior H(y) is handcrafted. Only the residual network is trained.',25,685,795,110,'#f6f8fa')
    straight='exitX=1;exitY=0.5;entryX=0;entryY=0.5;'
    edge('e0','image','quality',straight);edge('e1','hist','gru',straight)
    edge('e2','quality','attention','exitX=1;exitY=0.6;entryX=0;entryY=0.25;',[(555,165),(555,201)])
    edge('e3','gru','attention','exitX=1;exitY=0.5;entryX=0;entryY=0.8;',[(565,385),(565,270)])
    edge('e4','attention','match',straight)
    edge('e5','quality','match','exitX=1;exitY=0.2;entryX=0.25;entryY=0;',[(855,125),(985,125)])
    edge('e6','gru','match','exitX=1;exitY=0.8;entryX=0;entryY=0.8;',[(850,415),(850,335)])
    edge('e7','global','match','exitX=1;exitY=0.5;entryX=0;entryY=0.95;',[(575,590),(575,450),(875,450),(875,354)])
    edge('e8','match','budget','exitX=0.2;exitY=1;entryX=0.5;entryY=0;',[(968,400),(755,400)])
    edge('e9','match','candidate','exitX=0.8;exitY=1;entryX=0.8;entryY=0;',[(1172,420),(1182,420)])
    edge('e10','budget','candidate',straight)
    edge('e11','candidate','output','exitX=0.8;exitY=1;entryX=0.8;entryY=0;')
    edge('image-score','image','output','exitX=0.5;exitY=0;entryX=1;entryY=0.5;',
         [(137,85),(1270,85),(1270,720)],True)
    path=PROJECT_ROOT/'reports/2026-10-21_PIPELINE_RESIDUAL_PRIOR.drawio'
    ET.ElementTree(mx).write(path,encoding='utf8',xml_declaration=True)
    return path


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path('runs/residual_prior_v1'))
    p.add_argument('--diagram-only',action='store_true');args=p.parse_args(argv)
    architecture()
    if args.diagram_only:return
    root=args.run;selection=json.loads((root/'selection.json').read_text())
    results={s:json.loads((root/f'{s}_checked_results.json').read_text()) for s in ('test','stress')}
    primary=selection['selected'];summary={s:r['summary'] for s,r in results.items()}
    secondary=results['test']['secondary_accuracy_selected_on_validation']
    grouped=lambda n:f'{n:,}'.replace(',','.')
    test_n=summary['test']['image_only']['n'];stress_n=summary['stress']['image_only']['n']
    path=PROJECT_ROOT/'artifacts/report/residual_prior';path.mkdir(parents=True,exist_ok=True)
    (path/'results.json').write_text(json.dumps({'selection':selection,'results':results},ensure_ascii=False,indent=2),encoding='utf8')
    pct=lambda x:f'{100*x:.2f}%'.replace('.',',')
    lines=['# SO SÁNH CÁC CÁCH KẾT HỢP HISTORY PRIOR','','**Ngày 21/10/2026**','',
           '## 1. Phạm vi và lựa chọn','',
           'Train **1.024 phòng / 12.288 cặp**, validation **256 phòng / 3.072 cặp**. '
           f'Test chính **{grouped(results["test"]["rooms"])} phòng / {grouped(test_n)} cặp** '
           f'và stress **{grouped(results["stress"]["rooms"])} phòng / {grouped(stress_n)} cặp**, '
           'cùng burst 5 frame và 5 bánh số nguyên cho mọi phương pháp. '
           'Mỗi phòng có 3 view × 4 history; các biến thể cùng phòng cùng split.','',
           'Ban đầu sinh 1.024/512 phòng test/stress. Loại 8 phòng mỗi tập đã xuất hiện ở lượt debugging smoke '
           'trước khi khóa model; không fit lại sau khi loại. Mọi bảng kết quả chính dùng phần còn lại.','',
           f'Primary chọn bằng validation trước test trong hai cấu hình cap 4/cap 2: **{LABELS[primary]}**. '
           f'Cấu hình accuracy secondary lấy validation cao nhất trong 7 head mới: **{LABELS[secondary]}**. '
           'SR/OCR và các checkpoint baseline cũ giữ nguyên. '
           'Các tỷ lệ của thí nghiệm này chỉ so trực tiếp trong cùng bảng, vì cohort khác pilot trước.','',
           '## 2. Kết quả nhận dạng cùng mẫu','',
           '| Phương pháp | Test: exact | Stress: exact | Test sửa đúng / gây sai | Stress sửa đúng / gây sai |',
           '|---|---:|---:|---:|---:|']
    for name in LABELS:
        if name not in summary['test']:continue
        a,b=(summary[s][name] for s in ('test','stress'))
        label=LABELS[name]+(' **[primary]**' if name==primary else '')
        lines.append(f'| {label} | {pct(a["exact_accuracy"])} | {pct(b["exact_accuracy"])} | {a["corrected_n"]} / {a["harmed_n"]} | {b["corrected_n"]} / {b["harmed_n"]} |')
    lines+=['','History-only tính ca không dự báo là chưa đúng. Verifier giữ số ảnh và chỉ thay quyết định cho qua. '
            'Sửa đúng/gây sai đều tính theo image-only trên cùng từng mã mẫu.','',
            '## 3. Đối chiếu primary và độ tin cậy','',
            '| Primary trừ baseline | Test: điểm % [CI 95%] | Stress: điểm % [CI 95%] |','|---|---:|---:|']
    for name in ('rule_retuned','scalar_catboost','local_quality_cf','bounded_mlp','modular_nohistory','modular_noquality'):
        cells=[]
        for split in ('test','stress'):
            c=results[split]['comparisons'][name];lo,hi=c['cluster_bootstrap_95_pp']
            cells.append(f'{c["gain_pp"]:+.2f} [{lo:+.2f}; {hi:+.2f}]'.replace('.',','))
        lines.append(f'| {LABELS[name]} | {cells[0]} | {cells[1]} |')
    lines+=['','CI bootstrap 3.000 lần theo phòng, chưa điều chỉnh nhiều phép so sánh.','']
    lines+=['| Secondary accuracy trừ baseline | Test: điểm % [CI 95%] | Stress: điểm % [CI 95%] |',
            '|---|---:|---:|']
    for name in ('rule_retuned','scalar_catboost','local_quality_cf','bounded_mlp'):
        cells=[]
        for split in ('test','stress'):
            c=results[split]['secondary_comparisons'][name];lo,hi=c['cluster_bootstrap_95_pp']
            cells.append(f'{c["gain_pp"]:+.2f} [{lo:+.2f}; {hi:+.2f}]'.replace('.',','))
        lines.append(f'| {LABELS[name]} | {cells[0]} | {cells[1]} |')
    lines+=['']
    for split in ('test','stress'):
        winner=max((n for n in summary[split] if n not in ('history_only','history_verifier')),key=lambda n:summary[split][n]['correct_n'])
        m=summary[split][winner]
        lines.append(f'**Cao nhất quan sát trên {split}: {LABELS[winner]}**, {m["correct_n"]}/{m["n"]} ({pct(m["exact_accuracy"])}). '
                     'Đây là thứ hạng sau đánh giá; primary vẫn là model đã chọn bằng validation.')
        lines.append('')
    a=summary['test'][secondary];b=summary['test']['local_quality_cf']
    lines+=['Giới hạn log-score không đồng nghĩa với ít gây sai hơn một posterior mixture. '
            f'Trên test, secondary sửa đúng **{a["corrected_n"]}** ca nhưng gây sai **{a["harmed_n"]}** ca; '
            f'local gate tương ứng **{b["corrected_n"]}/{b["harmed_n"]}**. '
            'Đọc chênh lệch exact cùng CI, số ca gây sai và lỗi trong nhóm cho qua. '
            'Lợi ích riêng của encoder ledger/attention cần đối chiếu ablation ẩn giá trị ledger và MLP flattened; '
            'không suy ra đóng góp của từng khối chỉ từ kết quả cả mạng.','']
    lines+=[f'| History test, {grouped(test_n//4)} cặp/nhóm | Local gate | Primary | Secondary accuracy | Secondary gây sai |',
            '|---|---:|---:|---:|---:|']
    by_history={(r['method'],r['value']):r for r in results['test']['breakdown'] if r['field']=='scenario'}
    for scenario in ('clean','near_wrong_room','unrelated_history','none'):
        x,y,z=(by_history[(n,scenario)] for n in ('local_quality_cf',primary,secondary))
        lines.append(f'| {scenario} | {pct(x["exact_accuracy"])} | {pct(y["exact_accuracy"])} | '
                     f'{pct(z["exact_accuracy"])} | {z["harmed_n"]} |')
    lines+=['','Residual head có thể xếp lại các ứng viên từ ảnh ngay cả khi history không liên quan; '
            'các ca sửa đúng trong nhóm này không chứng minh prior chứa thông tin đúng. '
            'Ablation ẩn ledger zero các token đầu vào, giữ encoder, mask độ dài và H(y)/feature compatibility; '
            'chưa thay cho đối chứng learned reranker bỏ toàn bộ prior.','']
    lines+=['<!-- pagebreak -->','','## 4. Kiến trúc neural network','',
            '![Kiến trúc mạng nhiều nhánh; sơ đồ chỉnh sửa trong 2026-10-21_PIPELINE_RESIDUAL_PRIOR.drawio.](../artifacts/report/residual_prior/architecture.png)','',
            '**Nhánh ảnh:** feature OCR và chất lượng LR theo từng bánh. **Nhánh history:** GRU mã hóa delta/missingness của chuỗi kỳ. '
            '**Nhánh khớp:** attention giữa hai nhánh và global context. **Hai head:** học budget và residual điểm ứng viên.','',
            '**s(y) = log P_image(y) + B(x,h) tanh f(y,x,h).** '
            'Candidate là hợp image top-64 và history top-64; ngoài tập giữ nguyên điểm ảnh. '
            'Chuẩn hóa gồm toàn bộ không gian 100.000 số. Head khởi tạo bằng 0, thiếu history trả image-only. '
            'H(y) vẫn là mô hình tiêu thụ thiết kế sẵn; encoder history học feature phục vụ kết hợp.','',
            '| Head mới | Tham số | Epoch chọn | Thời gian train (s) |','|---|---:|---:|---:|']
    for name,m in selection['models'].items():
        lines.append(f'| {LABELS[name]} | {m["parameters"]} | {m["best_epoch"]} | {m["seconds"]:.1f} |')
    lines+=['','## 5. Coverage và chất lượng phân phối','',
            '| Phương pháp | Test NLL | Stress NLL | Test cho qua / sai | Stress cho qua / sai |','|---|---:|---:|---:|---:|']
    for name in ('image_only','scalar_catboost','local_quality_cf','history_verifier',primary,secondary):
        a,b=(summary[s][name] for s in ('test','stress'))
        def nll(m):return '—' if m['nll'] is None else f'{m["nll"]:.3f}'
        lines.append(f'| {LABELS[name]} | {nll(a)} | {nll(b)} | {a["accepted_n"]} / {a["accepted_wrong_n"]} | {b["accepted_n"]} / {b["accepted_wrong_n"]} |')
    lines+=['','Ngưỡng confidence 0,95 là diagnostic cố định, chưa calibration riêng cho risk mục tiêu. '
            'Confidence verifier là xác suất posterior gán cho chính số image-only.','',
            '| Head/decoder, test | Thời gian ms/cặp |','|---|---:|']
    for name in ('image_only','scalar_catboost','local_quality_cf','bounded_mlp',primary,secondary):
        m=summary['test'][name]
        if m['inference_seconds'] is not None:
            lines.append(f'| {LABELS[name]} | {1000*m["inference_seconds"]/m["n"]:.3f} |')
    lines+=['','Thời gian trên cache, gồm batch/decoder và chuyển kết quả về CPU; chưa gồm SR/OCR, dựng prior và trích feature.','',
            '## 6. Chuyển nguồn trên Quanhui','',
            '22 crop thật, L0–L5 phối hợp, 24 history mô phỏng mỗi ảnh: **3.168 cặp mỗi nhánh**. '
            'Checkpoint giữ nguyên; calibration nhánh ảnh dùng đúng benchmark ảnh thật trước đó. '
            'Đây là exploratory transfer trên nguồn đã xem trước; không fit model bằng ảnh thật. '
            'Mạng mới dùng 5 bánh; chưa chuyển sang yamaton 6 bánh.','',
            '| Phương pháp | Joint QH | Real-ESRGAN QH |','|---|---:|---:|']
    real={}
    for branch in ('Joint_nonGAN','RealESRGAN_x2plus'):
        f=root/f'quanhui_{branch}_checked_results.json'
        if f.exists():real[branch]=json.loads(f.read_text())
    if len(real)==2:
        for name in LABELS:
            a,b=(real[branch]['summary'][name] for branch in ('Joint_nonGAN','RealESRGAN_x2plus'))
            lines.append(f'| {LABELS[name]} | {pct(a["exact_accuracy"])} | {pct(b["exact_accuracy"])} |')
        for branch,r in real.items():
            winner=max((n for n in r['summary'] if n not in ('history_only','history_verifier')),
                       key=lambda n:r['summary'][n]['correct_n'])
            m=r['summary'][winner]
            lines+=['',f'Cao nhất quan sát trên {branch}: **{LABELS[winner]}**, '
                    f'{m["correct_n"]}/{m["n"]} ({pct(m["exact_accuracy"])}).']
        (path/'real_results.json').write_text(json.dumps(real,ensure_ascii=False,indent=2),encoding='utf8')
    else:lines.append('| Kết quả | Chưa hoàn tất | Chưa hoàn tất |')
    gpu=json.loads((root/'gpu.json').read_text()) if (root/'gpu.json').exists() else {}
    if gpu:
        lines+=['',f'Lượt sinh/evaluate cache stress gốc: peak allocated **{gpu["peak_allocated_mb"]:.0f} MB**, '
                f'peak reserved **{gpu["peak_reserved_mb"]:.0f} MB** '
                '(PyTorch; bộ đếm được reset ở bước sinh stress, không đo peak toàn bộ lượt train hoặc mọi bộ nhớ driver).']
    # Separate PNGs and native Word table labels for new-cohort examples.
    from meterread.datasets.local_gate import LocalGateDataset,SPLIT_SEEDS
    from meterread.reporting.local_gate_report import reconstructed_frames
    from meterread.history.residual_prior import ResidualPriorFusion
    from meterread.history.prior import ConsumptionPrior,history_only_map
    from meterread.history.sim import ObservedHistory
    ds=LocalGateDataset(root/'data','test');SPLIT_SEEDS['test']=ds.manifest['seed']
    with (root/'test_checked_details.csv').open(newline='',encoding='utf8') as f:
        cases=[r for r in csv.DictReader(f) if r['method']==primary]
    row_index={r['id']:r for r in ds.rows};blocks=[]
    reader=ResidualPriorFusion(root)
    # Public inference requires original frame probabilities; reconstruct with
    # frozen SR/OCR only for two display examples, never to select a model.
    from meterread.models.recognizer import load_recognizer
    from meterread.models.superres import load_superres
    from meterread.preprocessing.images import to_tensor
    rec,_=load_recognizer('runs/sr_joint_mixed/recognizer_nongan.pt','cpu')
    sr,_=load_superres('runs/sr_joint_mixed/sr_nongan.pt','cpu');torch.set_num_threads(4)
    for kind,label in (('corrected','Sửa lỗi ảnh'),('harmed','Fusion sửa ảnh đúng thành sai')):
        choices=[r for r in cases if r[kind]=='True']
        if kind=='corrected':
            choices=[r for r in choices if row_index[r['id']]['attack']=='defocus'] or choices
        if not choices:continue
        r=choices[0];row=row_index[r['id']];frames=reconstructed_frames(row,'test')
        with torch.inference_mode():logits=rec(sr(to_tensor(frames,'cpu')))[:,:5]
        temp=ds.manifest['temperature'];fp=(logits/temp).softmax(-1).numpy();probs=(logits.sum(0)/temp).softmax(-1).numpy()
        inferred=reader.predict(probs,row['history'],frames,fp)
        assert int(inferred['prediction'])==int(r['prediction'])
        forecast=history_only_map(ConsumptionPrior()(ObservedHistory(**row['history'])),5)
        history=' → '.join('thiếu' if v is None else f'{v:.1f}' for v in row['history']['readings'][-6:])
        photo=path/f'{kind}.png';cv2.imwrite(str(photo),cv2.cvtColor(frames[0],cv2.COLOR_RGB2BGR))
        text=(f'History 6 kỳ cuối: {history}\nHistory-only: {str(forecast).zfill(5) if forecast is not None else "không dự báo"}\n'
              f'Image-only: {int(r["image_prediction"]):05d} → residual: {int(r["prediction"]):05d}\n'
              f'Budget B = {inferred["budget"]:.3f}; đổi điểm = {inferred["chosen_log_score_change"]:.3f}; KL = {inferred["kl_from_image"]:.3f}')
        blocks.append({'title':f'{label} · {row["attack"]} L{row["level"]} · {row["scenario"]}',
                       'rows':[[{'image':photo.relative_to(PROJECT_ROOT).as_posix(),'label':f'GT {int(row["truth"]):05d}'},{'text':text}]],
                       'widths':[1,2.4],'max_height_cm':1.3})
    (path/'examples.json').write_text(json.dumps({'caption':'LR frame đầu của cohort mới; số history trước fusion, số ảnh và số sau residual. Public API khớp prediction đã đánh giá.',
                                                'blocks':blocks},ensure_ascii=False,indent=2),encoding='utf8')
    lines+=['','## 7. Ví dụ ảnh và prior','',
            '<!-- gallery: ../artifacts/report/residual_prior/examples.json -->']
    lines+=['',
            '## 8. Tái lập','',
            'Code: meterread.history.residual_prior và meterread.training.residual_prior. '
            'API import: ResidualPriorFusion. Dataloader: LocalGateDataset và compact_record. '
            'Checkpoint, seed, SHA256 và per-case CSV: runs/residual_prior_v1/. '
            'Tài liệu kiến trúc/công thức: docs/0_2026-10-21_RESIDUAL_PRIOR.md.','',
            'History và burst đều mô phỏng. Mạng mới chạy trên render và kiểm tra chuyển nguồn Quanhui; '
            'chưa train end-to-end SR–OCR–history hoặc đánh giá với sổ ghi số thật.']
    (PROJECT_ROOT/'reports/2026-10-21_RESULTS_RESIDUAL_PRIOR.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Saved reports/2026-10-21_RESULTS_RESIDUAL_PRIOR.md')


if __name__=='__main__':main()
