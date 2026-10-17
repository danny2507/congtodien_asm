"""Fetch small, pinned extra meter sources without account credentials."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import argparse
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from .download_datasets import download

ROOT=PROJECT_ROOT
BORTNIK='27a0ae75630d460f8aa9f5363c1be2a76fd09114'
YAMATON='5e3031daef4232b29457d13d313f4826f4b912f0'
BORTNIK_ARCHIVE_SHA256='c3ecd9b7ed9afa4a26c8c16c3c296761e20f628052ab9902aa9c6433c4a30a9d'

def fetch_source(name,repo,commit,files):
    out=ROOT/'data/raw'/name;out.mkdir(parents=True,exist_ok=True)
    base=f'https://raw.githubusercontent.com/{repo}/{commit}'
    for filename in files:
        expected=BORTNIK_ARCHIVE_SHA256 if repo=='dbortnik/digitsDataset' and filename=='digitsDataset.zip' else None
        download(base+'/'+requests.utils.quote(filename),out/filename,150_000_000,expected)
    return out,base

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources',default='dbortnik,yamaton')
    p.add_argument('--yamaton-count',type=int,default=96)
    args=p.parse_args(argv)
    for source in args.sources.split(','):
        if source=='dbortnik':
            out,base=fetch_source('extra_bortnik','dbortnik/digitsDataset',BORTNIK,['README.md','LICENSE','digitsDataset.zip'])
            meta={'source':'https://github.com/dbortnik/digitsDataset','commit':BORTNIK,'license':'GPL-3.0','archive_bytes':(out/'digitsDataset.zip').stat().st_size,'archive_sha256':hashlib.sha256((out/'digitsDataset.zip').read_bytes()).hexdigest()}
        elif source=='yamaton':
            out,base=fetch_source('extra_yamaton','yamaton/water-meter-reading',YAMATON,['README.md','LICENSE','manual_reading.csv','labels.csv','OpenCV Water Meter.ipynb'])
            tree_path=out/'tree.json'
            if not tree_path.exists():
                response=requests.get(f'https://api.github.com/repos/yamaton/water-meter-reading/git/trees/{YAMATON}?recursive=1',timeout=30)
                response.raise_for_status();tree_path.write_text(json.dumps(response.json()),encoding='utf8')
            tree=json.loads(tree_path.read_text(encoding='utf8'))
            available={r['path'] for r in tree['tree']}
            rows=[r for r in csv.DictReader(io.StringIO((out/'manual_reading.csv').read_text(encoding='utf8'))) if 'trainset_originals/'+r['File'] in available]
            if args.yamaton_count<1: p.error('yamaton-count must be positive')
            n=min(args.yamaton_count,len(rows))
            selection=[rows[round(i*(len(rows)-1)/max(n-1,1))] for i in range(n)]
            def fetch(row): download(base+'/trainset_originals/'+row['File'],out/'images'/row['File'],2_000_000)
            with ThreadPoolExecutor(max_workers=4) as executor: list(executor.map(fetch,selection))
            (out/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf8')
            meta={'source':'https://github.com/yamaton/water-meter-reading','commit':YAMATON,'license':'MIT','available_labeled_jpg':len(rows),'downloaded_labeled_jpg':len(selection),'label_definition':'Upstream notebook seven_digits(n)=(%06d % n)+0; first six moving wheels retained, printed final zero excluded','group_policy':'Entire source one fixed camera/water meter; test only'}
        else: p.error('Unknown source '+source)
        (out/'source.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
        print(json.dumps(meta),flush=True)

if __name__=='__main__':main()
