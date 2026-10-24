"""Concise paired pilot report, local gates and separate editable images."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from meterread.datasets.local_gate import SPLIT_SEEDS,LocalGateDataset
from meterread.datasets.history import profile,rng_for_v2
from meterread.degrade.pipeline import degrade
from meterread.degrade import ops
from meterread.synth.render import random_strip
from meterread.preprocessing.images import sha256
from meterread.preprocessing.wheel_quality import wheel_quality
from meterread.paths import PROJECT_ROOT
from meterread.history.local_gate import LocalGate,posterior
from meterread.history.prior import ConsumptionPrior,history_only_map
from meterread.history.sim import ObservedHistory


LABELS={'image_only':'Image-only','scalar_catboost_frozen':'Scalar CatBoost đã freeze',
        'rule_retuned':'Rule tune trên validation pilot','scalar_quality_cf':'Scalar MLP + quality + đối chứng',
        'local_quality_cf':'Local gate + quality + đối chứng',
        'local_noquality_cf':'Local gate bỏ quality','local_quality_nocf':'Local gate: loss chỉ history sạch'}
ORDER=list(LABELS)


def pct(x):return f'{100*x:.2f}%'.replace('.',',')


def reconstructed_frames(row,split):
    """Reproduce displayed LR, checked against observable cache features."""
    seed=SPLIT_SEEDS[split];i=int(row['room_id'].split(':')[-1])
    source=profile('validation',i*72,seed)
    strip=random_strip(rng_for_v2('validation',i,2,seed),5,1,(48,192),.3,value_tenths=source['truth_tenths'])
    if row['attack']=='standard':
        frames,_=degrade(strip.image,i%6,rng_for_v2('validation',i,4,seed),n_frames=5)
    else:
        common,_=degrade(strip.image,i%3,rng_for_v2('validation',i,3,seed),n_frames=5,only=['cheap_phone'])
        frames=[];position=row['position_audit_only'];kind=row['attack'];level=row['level']
        for frame,image in enumerate(common):
            x=image.copy();left,right=position*32,(position+1)*32
            rng=np.random.default_rng([seed,i,991,frame if kind=='motion_blur' else 0])
            patch=x[:,left:right].astype('float32')/255
            x[:,left:right]=(ops.OPS[kind](patch,level,rng)*255+.5).clip(0,255).astype('uint8')
            frames.append(x)
    return [cv2.resize(x,(96,24),interpolation=cv2.INTER_AREA) for x in frames]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=Path('runs/local_history_gate_pilot'))
    args=p.parse_args(argv);root=args.run
    results={s:json.loads((root/f'{s}_results.json').read_text()) for s in ('test','stress')}
    selection=json.loads((root/'selection.json').read_text())
    directory=PROJECT_ROOT/'artifacts/report/local_gate_pilot';directory.mkdir(parents=True,exist_ok=True)
    dataset=LocalGateDataset(root/'data','test')
    with (root/'test_details.csv').open(newline='',encoding='utf8') as stream:details=list(csv.DictReader(stream))
    by_id={}
    for r in details:by_id.setdefault(r['id'],{})[r['method']]=r
    assert set(by_id)=={r['id'] for r in dataset.rows}
    assert all(set(m)==set(ORDER) for m in by_id.values())
    selected=[]
    ck=torch.load(root/'local_quality_cf.pt',map_location='cpu',weights_only=True)
    model=LocalGate(**ck['model_args']);model.load_state_dict(ck['state_dict']);model.eval()
    for label,predicate in (
        ('Sửa lỗi ảnh',lambda r,p:int(p['local_quality_cf']['prediction'])==r['truth'] and int(p['image_only']['prediction'])!=r['truth']),
        ('History làm sai ảnh đúng',lambda r,p:int(p['local_quality_cf']['prediction'])!=r['truth'] and int(p['image_only']['prediction'])==r['truth']),
        ('History nhầm phòng',lambda r,p:r['scenario']=='unrelated_history' and r['attack']!='standard')):
        hits=[(i,r) for i,r in enumerate(dataset.rows) if predicate(r,by_id[r['id']]) and r['id'] not in [v[1]['id'] for v in selected]]
        if hits:selected.append((hits[0][0],hits[0][1],label))
    blocks=[];examples=[]
    for number,(i,row,label) in enumerate(selected):
        frames=reconstructed_frames(row,'test');quality=wheel_quality(frames)
        np.testing.assert_allclose(quality,dataset.arrays['local'][i,:,-10:],atol=1e-6)
        path=directory/f'example_{number}.png'
        cv2.imwrite(str(path),cv2.cvtColor(frames[0],cv2.COLOR_RGB2BGR))
        preds=by_id[row['id']];r=preds['local_quality_cf'];gates=json.loads(r['wheel_gates'])
        glob=np.clip((dataset.arrays['global'][i]-np.asarray(ck['global_mean']))/np.asarray(ck['global_std']),-8,8)
        local=np.clip((dataset.arrays['local'][i]-np.asarray(ck['local_mean']))/np.asarray(ck['local_std']),-8,8)
        batch={k:torch.as_tensor(v[i:i+1]) for k,v in dataset.arrays.items()}
        with torch.inference_mode():
            g,_,powers=model(torch.tensor(glob[None],dtype=torch.float32),torch.tensor(local[None],dtype=torch.float32),
                             batch['base_gate'].float(),batch['has_history'].float())
            scores,_,weight=posterior(batch,g,powers)
        assert int(batch['values'][0,scores[0].argmax()])==int(r['prediction'])
        forecast=history_only_map(ConsumptionPrior()(ObservedHistory(**row['history'])),5)
        forecast_text=str(forecast).zfill(5) if forecast is not None else 'không dự báo'
        history=' → '.join('thiếu' if v is None else f'{v:.1f}' for v in row['history']['readings'][-6:])
        text=(f'History 6 kỳ cuối: {history}\nHistory-only trước fusion: {forecast_text}\n'
              f'Image-only: {int(preds["image_only"]["prediction"]):05d} · '
              f'Scalar CatBoost: {int(preds["scalar_catboost_frozen"]["prediction"]):05d}\n'
              f'Local gate: {int(r["prediction"]):05d} · g = {float(r["gate"]):.3f} · w_history = {float(weight[0]):.6f}\n'
              'g từng bánh: '+', '.join(f'{v:.2f}' for v in gates))
        blocks.append({'title':f'{label} · {row["attack"]} · L{row["level"]} · {row["scenario"]}',
                       'rows':[[{'image':path.relative_to(PROJECT_ROOT).as_posix(),'label':f'GT {row["truth"]:05d}'},
                                {'text':text}]],'widths':[1,2.3],'max_height_cm':1.3})
        examples.append({'id':row['id'],'lr_frame0_sha256':sha256(path),'quality_matches_evaluated_cache':True,
                         'history_only':forecast,'effective_history_weight':float(weight[0])})
    gallery=directory/'examples.json'
    gallery.write_text(json.dumps({'caption':'Ảnh LR frame đầu được tái tạo đúng seed; chất lượng từng bánh khớp feature cache đã đánh giá. Gate cục bộ trung tính là 0,5; w_history là tỷ trọng history thực tế sau kiểm tra đồng thuận.',
                                  'blocks':blocks},ensure_ascii=False,indent=2),encoding='utf8')
    summary={s:v['summary'] for s,v in results.items()}
    lines=['# KẾT QUẢ PILOT GATE THEO TỪNG BÁNH SỐ','','**Ngày 18/10/2026**','',
           '**Kết quả chính:** local gate đạt **84,33%** trên test, so với scalar CatBoost **83,63%** và rule **83,40%**. '
           'Trên stress, local đạt **94,47%**, scalar CatBoost **94,60%**. Đây là pilot render/history mô phỏng.','',
           '## 1. Thiết lập','',
           'Train/validation: 1.024/256 phòng độc lập. Test: **512 phòng, 6.144 cặp**; stress: **256 phòng, 3.072 cặp**. '
           'Mỗi phòng có 3 burst × 4 history; chấm đủ 5 bánh số nguyên, gộp logit 5 frame. '
           'Các policy nhận cùng ảnh/history/nhãn. Test được sinh sau khi khóa model bằng validation.','',
           'Local gate điều chỉnh likelihood OCR từng bánh bên trong expert history; gate toàn chuỗi quyết định mức trộn với ảnh. '
           'Giải mã cả số cùng prior H(y). Head học phần điều chỉnh trên scalar CatBoost đã freeze; SR/OCR giữ nguyên.','',
           'Đặc trưng ảnh lấy từ LR: saturation, độ nét, gradient, tương phản và biến thiên frame. Train dùng cùng ảnh với history sạch/lệch gần/nhầm phòng/rỗng. '
           'Stress dùng localized motion blur và history thiếu đuôi; các họ lỗi này đã xuất hiện trong nghiên cứu pipeline trước đó.','',
           '## 2. Kết quả cùng mẫu','','| Phương pháp | Test: 6.144 cặp | Stress: 3.072 cặp |','|---|---:|---:|']
    for method in ORDER:
        a,b=(summary[s][method] for s in ('test','stress'))
        lines.append(f'| {LABELS[method]} | {a["correct_n"]}/{a["n"]} · {pct(a["exact_accuracy"])} | {b["correct_n"]}/{b["n"]} · {pct(b["exact_accuracy"])} |')
    lines+=['','| Policy | Test sửa đúng / gây sai | Stress sửa đúng / gây sai |','|---|---:|---:|']
    for method in ('rule_retuned','scalar_catboost_frozen','scalar_quality_cf','local_quality_cf'):
        a,b=(summary[s][method] for s in ('test','stress'))
        lines.append(f'| {LABELS[method]} | {a["corrected_n"]} / {a["harmed_n"]} | {b["corrected_n"]} / {b["harmed_n"]} |')
    lines+=['','Sửa đúng/gây sai được tính so với image-only trên đúng cùng cặp.','',
            '<!-- pagebreak -->','',
            '## 3. Đối chiếu và ablation','',
            '| Local đầy đủ trừ baseline | Test: điểm phần trăm [CI 95%] | Stress: điểm phần trăm [CI 95%] |','|---|---:|---:|']
    for method in ('image_only','rule_retuned','scalar_catboost_frozen','scalar_quality_cf','local_noquality_cf','local_quality_nocf'):
        cells=[]
        for split in ('test','stress'):
            c=results[split]['comparisons'][method];lo,hi=c['cluster_bootstrap_95_pp']
            cells.append(f'{c["gain_pp"]:+.2f} [{lo:+.2f}; {hi:+.2f}]'.replace('.',','))
        lines.append(f'| {LABELS[method]} | {cells[0]} | {cells[1]} |')
    lines+=['','Bootstrap 3.000 lần theo phòng, giữ chung mọi view/history của một phòng. Các khoảng này chưa điều chỉnh nhiều phép so sánh.','',
            'Trên test, quality tăng thêm **14 ca đúng** so với local bỏ quality; số ca gây hại giảm **21 → 12**. '
            'So với loss chỉ history sạch, đối chứng tăng thêm **43 ca đúng** và giảm gây hại **46 → 12**. '
            'So với CatBoost cũ, local sửa được nhiều lỗi hơn nhưng gây hại **12 so với 8 ca test**, và **6 so với 1 ca stress**. '
            'Bản đầy đủ chưa cải thiện đồng đều so với scalar CatBoost trên cả hai tập.','',
            '| Head | Tham số | Epoch chọn bằng validation |','|---|---:|---:|']
    for name,m in selection['models'].items():lines.append(f'| {LABELS[name]} | {m["parameters"]} | {m["best_epoch"]} |')
    lines+=['','## 4. Ví dụ quan sát','',
            '<!-- gallery: ../artifacts/report/local_gate_pilot/examples.json -->','',
            '## 5. Tái lập','',
            'Lệnh chạy: `python -m meterread.training.local_gate`. '
            'API: `from meterread.history.local_gate import LocalHistoryFusion`. '
            'Dataloader: `meterread.datasets.local_gate.LocalGateDataset`.','',
            'Chi tiết: docs/0_2026-10-18_LOCAL_HISTORY_GATE.md. Checkpoint, manifest và dự đoán từng mẫu: runs/local_history_gate_pilot/. '
            'Kết quả này là pilot trên render và history mô phỏng; các cặp dùng chung phòng được đánh giá theo nhóm nguồn.']
    path=PROJECT_ROOT/'reports/2026-10-18_RESULTS_LOCAL_HISTORY_GATE.md';path.write_text('\n'.join(lines)+'\n',encoding='utf8')
    audit={'results':results,'selection_sha256':sha256(root/'selection.json'),'examples':examples,
           'data_manifests':{s:json.loads((root/'data'/f'{s}.manifest.json').read_text()) for s in ('train','validation','test','stress')}}
    (directory/'results.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print('Saved',path)


if __name__=='__main__':main()
