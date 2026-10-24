"""Reproducible dataset/attack figures and native editable draw.io diagrams."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from meterread.synth.render import random_strip
from meterread.degrade import ops
from meterread.degrade.pipeline import ORDER, apply_plan, degrade, sample_plan

ROOT=PROJECT_ROOT;OUT=ROOT/'artifacts/report'
FONT=Path('C:/Windows/Fonts/arial.ttf');BOLD=Path('C:/Windows/Fonts/arialbd.ttf')
META={'figures':{},'seed':20261017,'source':'Existing dataset files and actual meterread degradation code'}


def font(size=25,bold=False):return ImageFont.truetype(str(BOLD if bold else FONT),size)
def txt(canvas,xy,text,size=25,bold=False,fill='#19384c'):ImageDraw.Draw(canvas).text(xy,text,font=font(size,bold),fill=fill)
def imread(path):return np.asarray(Image.open(ROOT/path).convert('RGB'))
def rows(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def paste(canvas,array,box,nearest=False):
    image=Image.fromarray(np.asarray(array,dtype='uint8'));x,y,w,h=box
    scale=min(w/image.width,h/image.height)
    image=image.resize((max(1,round(image.width*scale)),max(1,round(image.height*scale))),Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    canvas.paste(image,(x+(w-image.width)//2,y+(h-image.height)//2))
    ImageDraw.Draw(canvas).rectangle((x-1,y-1,x+w,y+h),outline='#cbd5df',width=2)
def save(canvas,name,provenance):
    canvas.save(OUT/name);META['figures'][name]=provenance


def dataset_figure():
    c=Image.new('RGB',(1600,1160),'white');draw=ImageDraw.Draw(c)
    for y in (0,225,460,760):draw.rounded_rectangle((0,y,1599,y+46),radius=8,fill='#e9f0f5')
    txt(c,(18,7),'A. Render công tơ — dãy số, font và trạng thái chuyển số được sinh bằng code',27,True)
    render=[]
    for i,value in enumerate([124578,620419,803761,193289]):
        image=random_strip(np.random.default_rng(400+i),5,1,(48,192),.3,value_tenths=value,roll_t=[0,.12,.28,.42][i]).image
        paste(c,image,(25+395*i,68,365,92));txt(c,(28+395*i,171),f'GT: {value:06d} | roll={ [0,.12,.28,.42][i]:.2f}',23)
        render.append({'value_tenths':value,'seed':400+i,'roll_t':[0,.12,.28,.42][i]})
    txt(c,(18,232),'B. dbortnik — glyph chụp thật → ghép thành dãy 6 chữ số',27,True)
    metadata=json.loads((ROOT/'data/metadata/extra_dbortnik_glyphs.json').read_text())['glyphs'];members=[]
    with zipfile.ZipFile(ROOT/'data/raw/extra_bortnik/digitsDataset.zip') as z:
        for digit in range(10):
            record=next(x for x in metadata if int(x['digit'])==digit and x['split']=='train')
            image=np.asarray(Image.open(io.BytesIO(z.read(record['member']))).convert('RGB'))
            paste(c,image,(25+82*digit,292,73,92));txt(c,(48+82*digit,389),str(digit),23);members.append(record['member'])
    txt(c,(872,320),'→',48,True)
    db=[r for r in rows('data/processed/extra_dbortnik/manifest.csv') if r['split']=='test']
    for k,r in enumerate([db[0],db[23]]):
        paste(c,imread(r['image']),(965,282+k*83,330,70));txt(c,(1310,305+k*83),r['label'],26,True)
    txt(c,(18,467),'C. yamaton — ảnh gốc và crop 6 bánh số chuyển động',27,True)
    ya=rows('data/processed/extra_yamaton/manifest.csv');r=ya[0]
    paste(c,imread(r['source_image']),(25,530,590,194));paste(c,imread(r['image']),(700,548,510,148))
    txt(c,(1235,585),f'GT {r["label"]}',26,True)
    txt(c,(35,730),'Ảnh nguồn 480×160',22);txt(c,(710,708),'Crop [17,28,418,139]; bỏ số 0 in cố định',22)
    txt(c,(18,767),'D. Quanhui — ảnh toàn đồng hồ và crop 5 bánh số nguyên',27,True)
    qu=rows('data/processed/real_water/manifest.csv');r=qu[len(qu)//2]
    original=imread(r['source_image']);boxed=original.copy();x0,y0,x1,y1=json.loads(r['bbox_xyxy'])
    cv2.rectangle(boxed,(x0,y0),(x1,y1),(0,220,100),2)
    paste(c,boxed,(25,828,385,290));paste(c,imread(r['image']),(490,875,515,160))
    txt(c,(1050,897),f'GT {r["label"]}',29,True);txt(c,(1050,950),'Khung xanh: vùng crop',24)
    txt(c,(490,1061),'Chấm đúng 5 số trong crop',24)
    save(c,'datasets.png',{'render':render,'glyph_members':members,'compositions':[db[0],db[23]],'yamaton':ya[0],'quanhui':r})


def attack_figure():
    image=random_strip(np.random.default_rng(620),5,1,(48,192),0,value_tenths=124578,roll_t=0).image
    Image.fromarray(image).save(OUT/'attack_clean.png')
    c=Image.new('RGB',(1600,1065),'white');labels=['Phối cảnh + căn lại','Lóa / phản xạ','Bụi, giọt nước, dây che','Mất nét (defocus)','Nhòe chuyển động','Thiếu sáng + nhiễu','Camera rẻ + JPEG']
    heads=['Ảnh sạch','Mức 1','Mức 3','Mức 5'];x0=380;cw=292
    txt(c,(12,8),'Tách từng phép suy giảm trên cùng ảnh GT 124578; ảnh hiển thị trước downsample ×2',26,True)
    for k,h in enumerate(heads):txt(c,(x0+cw*k+65,54),h,26,True)
    plans=[]
    for i,(op,label) in enumerate(zip(ORDER,labels)):
        y=99+i*136
        ImageDraw.Draw(c).rectangle((0,y-5,1599,y+123),fill='#f3f6f8' if i%2==0 else 'white')
        txt(c,(15,y+34),label,26,True)
        for col,level in enumerate((0,1,3,5)):
            frames,plan=degrade(image,level,np.random.default_rng(810+i),only=[op])
            paste(c,frames[0],(x0+col*cw,y+5,278,94))
            plans.append({'op':op,'level':level,'seed':810+i,'plan':plan.to_dict()})
    save(c,'attacks_by_type.png',{'truth':'124578','render_seed':620,'input_hw':[48,192],'plans':plans,'display':'Before LR downsampling; identical draw seed within each operation'})


def levels_and_burst():
    source=imread('artifacts/report/attack_clean.png');c=Image.new('RGB',(1600,1120),'white')
    txt(c,(15,5),'A. Mẫu phối hợp nhiều phép: L0–L5, sau downsample 48×192 → 24×96',27,True)
    records=[]
    # Same RNG seed, so chosen operations/static seeds are held fixed across levels.
    for level in range(6):
        frames,plan=degrade(source,level,np.random.default_rng(907),n_frames=1)
        lr=cv2.resize(frames[0],(96,24),interpolation=cv2.INTER_AREA)
        row,col=divmod(level,3);x=25+col*530;y=65+row*175
        txt(c,(x,y),f'L{level}',26,True);paste(c,lr,(x,y+39,490,123),True)
        records.append({'level':level,'seed':907,'plan':plan.to_dict()})
    txt(c,(15,435),'B. Cùng ảnh/nhãn; lóa, bụi và hình học dùng chung seed trong burst',27,True)
    plan=sample_plan(4,np.random.default_rng(907));burst=[]
    for k in range(5):
        f=apply_plan(source,plan,k);lr=cv2.resize(f,(96,24),interpolation=cv2.INTER_AREA);burst.append(lr)
        x=20+315*k;txt(c,(x,494),f'Frame {k+1}',25,True);paste(c,lr,(x,533,300,90),True)
        Image.fromarray(lr).save(OUT/f'burst_frame_{k}.png')
    txt(c,(15,646),'Blur / nhiễu / JPEG được biến đổi giữa frame; OCR gộp logit của cả 5 ảnh.',25)
    txt(c,(15,715),'C. Nhãn và ảnh: HR sạch → attack phối hợp → LR 24×96 → SR ×2',27,True)
    for k,(name,array) in enumerate([('HR sạch 48×192',source),('Sau attack L4',apply_plan(source,plan,0)),('LR 24×96',burst[0])]):
        x=25+530*k;txt(c,(x,777),name,26,True);paste(c,array,(x,829,490,123),True)
    txt(c,(22,987),'Các ô được phóng to để nhìn pixel; nhãn gốc giữ nguyên: 124578.',25)
    txt(c,(22,1034),'Attack mô phỏng camera: hình học → bề mặt → quang học → cảm biến → JPEG.',25)
    save(c,'levels_burst.png',{'source':'attack_clean.png','combined_levels':records,'burst_plan':plan.to_dict(),'burst_frame_indices':list(range(5)),'downsample':'cv2.INTER_AREA ×2'})


def crop_processing():
    c=Image.new('RGB',(1600,615),'white');records=[]
    txt(c,(15,5),'Cùng bước attack / downsample áp dụng cho ảnh render và strip ghép glyph',28,True)
    db=next(r for r in rows('data/processed/extra_dbortnik/manifest.csv') if r['split']=='test')
    examples=[('Render','124578',imread('artifacts/report/attack_clean.png')),('Glyph ghép',db['label'],imread(db['image']))]
    for k,name in enumerate(['HR / crop chuẩn','Attack phối hợp L3','LR 24×96','LR phóng bicubic']):txt(c,(330+310*k,55),name,24,True)
    for i,(name,label,image) in enumerate(examples):
        hr=cv2.resize(image,(192,48),interpolation=cv2.INTER_AREA);frames,plan=degrade(hr,3,np.random.default_rng(1700+i))
        lr=cv2.resize(frames[0],(96,24),interpolation=cv2.INTER_AREA);bic=cv2.resize(lr,(192,48),interpolation=cv2.INTER_CUBIC)
        y=122+i*195;txt(c,(15,y+19),name,27,True);txt(c,(15,y+67),f'GT {label}',24)
        for j,array in enumerate([hr,frames[0],lr,bic]):paste(c,array,(330+310*j,y,290,100),True)
        records.append({'name':name,'label':label,'seed':1700+i,'plan':plan.to_dict()})
    txt(c,(20,521),'Ảnh yamaton và Quanhui: attack trên crop gốc → resize LR → OCR/SR; L0 giữ ảnh nguồn.',25)
    txt(c,(20,566),'Cùng nguồn ảnh được giữ nhất quán giữa các baseline; model và tham số được chọn bằng validation.',24)
    save(c,'source_processing.png',{'examples':records,'glyph_source':db})


def drawio():
    mx=ET.Element('mxfile',host='app.diagrams.net',agent='Native editable diagram',version='32.4.1')
    def page(name,width,height):
        d=ET.SubElement(mx,'diagram',id=name.lower().replace(' ','-'),name=name)
        model=ET.SubElement(d,'mxGraphModel',dx='1280',dy='800',grid='1',gridSize='10',page='1',pageScale='1',pageWidth=str(width),pageHeight=str(height),background='#ffffff')
        r=ET.SubElement(model,'root');ET.SubElement(r,'mxCell',id='0');ET.SubElement(r,'mxCell',id='1',parent='0');return r
    def node(root,id,text,x,y,w,h,fill='#eaf2f8',stroke='#487899',size=18,extra=''):
        cell=ET.SubElement(root,'mxCell',id=id,value=text,style=f'rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontColor=#17384D;fontFamily=Arial;fontSize={size};spacing=10;arcSize=12;{extra}',vertex='1',parent='1')
        ET.SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
    def edge(root,id,a,b,extra='',points=None):
        cell=ET.SubElement(root,'mxCell',id=id,style='edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;strokeWidth=2;strokeColor=#45677D;'+extra,edge='1',parent='1',source=a,target=b)
        g=ET.SubElement(cell,'mxGeometry',relative='1',attrib={'as':'geometry'})
        if points:
            ar=ET.SubElement(g,'Array',attrib={'as':'points'})
            for x,y in points:ET.SubElement(ar,'mxPoint',x=str(x),y=str(y))
    r=page('Pipeline suy luan',1280,775)
    node(r,'title','<b>ĐỌC CÔNG TƠ VỚI LEARNED SOFT HISTORY GATE</b>',25,15,1220,55,'#ffffff','#ffffff',24)
    blocks=[('crop','<b>5 ảnh crop</b><br/>LR 24×96<br/>cùng một chỉ số',30,110),('sr','<b>SR ×2</b><br/>RRDB không GAN<br/>HR 48×192',275,110),('ocr','<b>OCR student</b><br/>CNN + BiLSTM<br/>xác suất từng bánh',520,110),('burst','<b>Gộp 5 frame</b><br/>Tổng logit<br/>+ temperature',765,110),('image','<b>Image-only: y_I</b><br/>argmax P_image(y)<br/>Số đọc trước fusion',1010,110)]
    for id,text,x,y in blocks:node(r,id,text,x,y,215,110)
    for i,(a,b) in enumerate(zip(['crop','sr','ocr','burst'],['sr','ocr','burst','image'])):edge(r,f'e{i}',a,b,'exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
    node(r,'hist','<b>Lịch sử quan sát</b><br/>Chỉ số các kỳ<br/>Lượng nước / thời điểm',30,355,215,120,'#fff3df','#c5984c')
    node(r,'prior','<b>History-only: y_H</b><br/>argmax H(y)<br/>Prior tiêu thụ H(y)<br/>Dự báo trước fusion',275,355,215,120,'#fff3df','#c5984c',17)
    node(r,'expert','<b>P_image+history</b><br/>P_image × (0,98 H<br/>+ 0,02 / 10^n)',520,355,215,120,'#fff3df','#c5984c')
    node(r,'gate','<b>Learned soft gate</b><br/>CatBoost · 89 feature<br/><b>g ∈ [0; 0,75]</b>',765,355,215,120,'#e4f3eb','#478366')
    node(r,'mix','<b>Trộn posterior</b><br/>(1−g) P_image<br/>+ g P_image+history',1010,355,215,120,'#e4f3eb','#478366')
    node(r,'output','<b>Chỉ số dự đoán</b><br/>MAP + confidence<br/>5 / 6 bánh số nguyên',1010,580,215,110,'#eaf2f8','#487899')
    edge(r,'h1','hist','prior','exitX=1;exitY=0.5;entryX=0;entryY=0.5;');edge(r,'h2','prior','expert','exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
    edge(r,'h3','expert','gate','exitX=1;exitY=0.5;entryX=0;entryY=0.5;dashed=1;')
    edge(r,'g1','gate','mix','exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
    edge(r,'i1','image','mix','exitX=0.5;exitY=1;entryX=0.5;entryY=0;')
    edge(r,'i2','image','expert','exitX=0.5;exitY=1;entryX=0.5;entryY=0;',[(1117,275),(627,275)])
    edge(r,'i3','burst','gate','exitX=0.5;exitY=1;entryX=0.5;entryY=0;dashed=1;')
    edge(r,'i4','expert','mix','exitX=0.5;exitY=1;entryX=0.2;entryY=1;',[(627,530),(1053,530)])
    edge(r,'o1','mix','output','exitX=0.8;exitY=1;entryX=0.8;entryY=0;')
    node(r,'note','<b>Gate học mức hữu ích của history từ đặc trưng quan sát được.</b><br/>Feature: độ chắc OCR, đồng thuận frame, độ cũ / bất thường của history,<br/>độ khớp ảnh–prior và các chữ số đang cạnh tranh.<br/>Ảnh 6 số: evidence/fusion đủ 6; 5 nhóm feature cục bộ lấy 5 hàng thấp.<br/>Thiếu history → g = 0 → image-only.<br/>EMA teacher dùng trong huấn luyện SR–OCR, không chạy trong suy luận.',30,575,920,155,'#f6f8fa','#cbd5df',17,'align=left;')
    r=page('Tao du lieu va attack',1280,690)
    node(r,'t','<b>TẠO ẢNH SUY GIẢM VÀ BURST MÔ PHỎNG</b>',25,15,1220,55,'#ffffff','#ffffff',24)
    labels=[('clean','Ảnh đầu vào<br/>Render / glyph / crop thật'),('warp','Phối cảnh'),('scene','Lóa + bụi / dây che'),('blur','Mất nét<br/>+ motion blur')]
    for k,(id,label) in enumerate(labels):node(r,id,label,35+310*k,110,270,90)
    for k,(a,b) in enumerate(zip(['clean','warp','scene'],['warp','scene','blur'])):edge(r,f'top{k}',a,b)
    for k,(id,label) in enumerate([('sensor','Thiếu sáng<br/>+ nhiễu cảm biến'),('isp','Camera rẻ / JPEG'),('rect','Căn lại phối cảnh'),('lr','Resize / pad<br/>LR 24×96')]):node(r,id,label,965-310*k,305,270,90)
    edge(r,'turn','blur','sensor','exitX=0.5;exitY=1;entryX=0.5;entryY=0;')
    for k,(a,b) in enumerate(zip(['sensor','isp','rect'],['isp','rect','lr'])):edge(r,f'bot{k}',a,b)
    node(r,'b','<b>Lặp 5 frame cùng ảnh / cùng nhãn</b><br/>Giữ seed của phối cảnh, lóa và bụi; đổi blur, nhiễu và JPEG theo frame.<br/>Mức L0 sạch; L1–L5 tăng cường độ suy giảm. Mỗi mẫu chọn một tập phép biến đổi.',35,490,1200,135,'#e4f3eb','#478366',21)
    edge(r,'lrb','lr','b','exitX=0.5;exitY=1;entryX=0.1;entryY=0;')
    path=ROOT/'reports/2026-10-17_PIPELINE_CONGTODIEN.drawio';ET.ElementTree(mx).write(path,encoding='utf-8',xml_declaration=True)
    META['drawio']={'file':str(path.relative_to(ROOT)),'pages':['Pipeline suy luan','Tao du lieu va attack'],'native_editable_cells':True}


def main(argv=None):
    OUT.mkdir(parents=True,exist_ok=True)
    dataset_figure();attack_figure();levels_and_burst();crop_processing();drawio()
    for name in META['figures']:META['figures'][name]['sha256']=hashlib.sha256((OUT/name).read_bytes()).hexdigest()
    (OUT/'figures_provenance.json').write_text(json.dumps(META,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Generated dataset gallery, isolated attacks, severity/burst panels, processing examples and native draw.io diagram.')


if __name__=='__main__':main()
