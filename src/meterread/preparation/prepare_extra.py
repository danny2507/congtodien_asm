"""Prepare source-disjoint real-glyph compositions and actual meter test crops."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image,ImageDraw

ROOT=PROJECT_ROOT

def rel(p): return p.resolve().relative_to(ROOT).as_posix()
def write_manifest(out,rows,summary):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'manifest.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    canvas=Image.new('RGB',(768,4*86),'white');draw=ImageDraw.Draw(canvas)
    chosen=[rows[round(i*(len(rows)-1)/15)] for i in range(16)]
    for i,r in enumerate(chosen):
        with Image.open(ROOT/r['image']) as img:
            img=img.convert('RGB');img.thumbnail((190,64));x=i%4*192;y=i//4*86
            canvas.paste(img,(x,y));draw.text((x,y+65),r['label']+' '+r['split'],fill='black')
    canvas.save(out/'preview.jpg')
    print(json.dumps(summary),flush=True)

def dbortnik(args):
    raw=ROOT/'data/raw/extra_bortnik';out=ROOT/'data/processed/extra_dbortnik';out.mkdir(parents=True,exist_ok=True)
    records=[];digest_splits=defaultdict(set)
    with zipfile.ZipFile(raw/'digitsDataset.zip') as archive:
        for member in sorted(archive.namelist()):
            if not member.endswith('.png'):continue
            name=Path(member).stem;digit,position,index=name.split('_')
            if len(digit)!=1 or not digit.isdigit():raise ValueError(member)
            # Same capture index across digit positions stays together; neighboring 500-index blocks too.
            index=int(index)
            # Temporal embargo excludes 100 successive indices around every split boundary.
            # No immediate neighbors straddle train/val/test even under the capture-index interpretation.
            if any(boundary-50 <= index < boundary+50 for boundary in (500,1000,1500,2000)):
                continue
            block=index//500
            split='val' if block==1 else 'test' if block==3 else 'train'
            payload=archive.read(member)
            with Image.open(io.BytesIO(payload)) as image:
                image=image.convert('RGB');digest=hashlib.sha256(image.tobytes()+str(image.size).encode()).hexdigest()
            digest_splits[digest].add(split)
            records.append({'member':member,'digit':digit,'position':position,'capture_index':index,'block':block,'split':split,'pixel_sha256':digest})
        # Exclude every exact pixel duplicate spanning any split, before creating glyph pools.
        conflict={h for h,splits in digest_splits.items() if len(splits)>1}
        pools=defaultdict(lambda:defaultdict(list));unique=set()
        for r in records:
            if r['pixel_sha256'] in conflict or r['pixel_sha256'] in unique:continue
            unique.add(r['pixel_sha256']);pools[r['split']][r['digit']].append(r)
        for split in ['train','val','test']:
            if set(pools[split])!=set('0123456789'):raise ValueError(f'Missing classes in {split}: {list(pools[split])}')
        selected=[r for pool in pools.values() for rs in pool.values() for r in rs]
        meta=ROOT/'data/metadata';meta.mkdir(parents=True,exist_ok=True)
        (meta/'extra_dbortnik_glyphs.json').write_text(json.dumps({'split_rule':'Capture-index blocks of 500: block1 val, block3 test, others train. Exclude indices [boundary-50,boundary+50) at boundaries500,1000,1500,2000. Numeric filename mapping assumed capture index, not asserted device ID. Cross-split exact decoded-pixel duplicates all excluded.','glyphs':selected},indent=2),encoding='utf8')
        rows=[];cache={};rng=random.Random(args.seed)
        for split,count in [('train',args.train),('val',args.val),('test',args.test)]:
            destination=out/split;destination.mkdir(parents=True,exist_ok=True)
            for i in range(count):
                label=''.join(str(rng.randrange(10)) for _ in range(6));parts=[rng.choice(pools[split][digit]) for digit in label]
                strip=Image.new('RGB',(192,48),(35,35,35))
                for slot,r in enumerate(parts):
                    key=r['member']
                    if key not in cache:
                        with Image.open(io.BytesIO(archive.read(key))) as im:cache[key]=im.convert('RGB').resize((32,48),Image.Resampling.LANCZOS)
                    strip.paste(cache[key],(slot*32,0))
                path=destination/f'{i:05d}.png';strip.save(path)
                rows.append({'image':rel(path),'label':label,'text':label,'split':split,'group_id':'dbortnik_compositions_'+split,'domain':'synthetic_composition_real_dbortnik_glyphs','digit_length':6,'source_family':'dbortnik','capture_group_ids':json.dumps(sorted({f"frameblock_{r['block']}" for r in parts})),'source_pixel_sha256':json.dumps([r['pixel_sha256'] for r in parts]),'paired_capture':False})
    write_manifest(out,rows,{'source_glyphs_after_temporal_embargo':len(records),'retained_unique_glyphs':len(selected),'excluded_cross_split_pixel_hashes':len(conflict),'composition_counts':dict(Counter(r['split'] for r in rows)),'glyph_counts':{s:{d:len(rs) for d,rs in pool.items()} for s,pool in pools.items()},'scope':'Synthetic six-wheel strips composed from labeled real glyphs; not captured whole counters or true LR/HR pairs; unknown device identity; 100-index temporal embargo between splits','seed':args.seed})

def yamaton(args):
    raw=ROOT/'data/raw/extra_yamaton';out=ROOT/'data/processed/extra_yamaton';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for entry in json.loads((raw/'selection.json').read_text(encoding='utf8')):
        source=raw/'images'/entry['File'];label=f"{int(entry['Reading']):06d}"
        if len(label)!=6:raise ValueError(label)
        # All selected upstream JPGs are already fixed-camera 480x160 seven-position ROI.
        # Pixel box manually estimated once from that stable ROI: six moving wheels, no printed final 0.
        bbox=[17,28,418,139]
        with Image.open(source) as image:
            if image.size!=(480,160):raise ValueError(f'Unexpected geometry: {source} {image.size}')
            target=out/(source.stem+'.png');image.convert('RGB').crop(bbox).save(target)
        rows.append({'image':rel(target),'label':label,'text':label,'split':'test','group_id':'yamaton_single_water_meter','domain':'real_yamaton_water_six_integer_wheels','digit_length':6,'source_family':'yamaton','source_image':rel(source),'bbox_xyxy':json.dumps(bbox),'label_source':'upstream_manual_reading_csv_and_notebook_mapping','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'paired_capture':False})
    write_manifest(out,rows,{'images':len(rows),'splits':{'train':0,'val':0,'test':len(rows)},'scope':'One fixed camera/water meter, all six moving integer wheels, entire dataset external test only. No decimal label or captured HR reference. Manual CSV readings may include rolling ambiguity.','crop_xyxy':[17,28,418,139]})

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sources',default='dbortnik,yamaton')
    p.add_argument('--train',type=int,default=4096);p.add_argument('--val',type=int,default=512);p.add_argument('--test',type=int,default=512);p.add_argument('--seed',type=int,default=20261014)
    args=p.parse_args(argv)
    if min(args.train,args.val,args.test)<1:p.error('Split sizes must be positive')
    for source in args.sources.split(','):
        if source=='dbortnik':dbortnik(args)
        elif source=='yamaton':yamaton(args)
        else:p.error('Unknown source '+source)

if __name__=='__main__':main()
