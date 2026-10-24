"""Export the concise Vietnamese report to a formatted Word document."""
from meterread.paths import PROJECT_ROOT
from pathlib import Path
import argparse
import re
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from meterread.reporting.gallery import gallery_path, add_word_gallery, pdf_gallery

ROOT = PROJECT_ROOT


def inline(paragraph, text):
    for chunk in re.split(r'(\*\*.*?\*\*|\[[^]]+\]\([^)]+\))', text):
        match = re.fullmatch(r'\[([^]]+)\]\(([^)]+)\)', chunk)
        if match:
            link = OxmlElement('w:hyperlink')
            link.set(qn('r:id'), paragraph.part.relate_to(match[2], RT.HYPERLINK, is_external=True))
            run = OxmlElement('w:r'); props = OxmlElement('w:rPr')
            color = OxmlElement('w:color'); color.set(qn('w:val'), '245A81'); props.append(color)
            run.append(props); content = OxmlElement('w:t'); content.text = match[1]
            run.append(content); link.append(run); paragraph._p.append(link)
        else:
            run = paragraph.add_run(chunk[2:-2] if chunk.startswith('**') else chunk)
            run.bold = chunk.startswith('**')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',default='reports/2026-10-17_REPORT_GUI_THAY.md')
    parser.add_argument('--output',default='reports/2026-10-17_REPORT_GUI_THAY.docx')
    parser.add_argument('--pdf',action='store_true')
    args=parser.parse_args(argv)
    doc = Document(); section = doc.sections[0]
    section.page_width = Cm(21); section.page_height = Cm(29.7)
    section.top_margin = Cm(1.5); section.bottom_margin = Cm(1.5)
    section.left_margin = Cm(1.7); section.right_margin = Cm(1.7)
    normal = doc.styles['Normal']; normal.font.name = 'Calibri'; normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(5); normal.paragraph_format.line_spacing = 1.05
    for name in ('Heading 1', 'Heading 2'):
        doc.styles[name].font.name = 'Calibri'; doc.styles[name].font.size = Pt(12)
        doc.styles[name].font.color.rgb = RGBColor.from_string('173F59')
        doc.styles[name].paragraph_format.space_before = Pt(8)
        doc.styles[name].paragraph_format.space_after = Pt(4)
    source_path = ROOT / args.source
    source_dir = source_path.parent
    lines = source_path.read_text(encoding='utf-8').splitlines(); i = 0
    report_title = next((line[2:].strip() for line in lines if line.startswith('# ')), 'Báo cáo thực nghiệm')
    explicit_breaks=any('<!-- pagebreak -->' in line for line in lines)
    if explicit_breaks:
        normal.font.name='Arial';normal.font.size=Pt(10)
        normal.paragraph_format.space_after=Pt(4)
        normal.paragraph_format.line_spacing=1.0
    while i < len(lines):
        line = lines[i].strip(); i += 1
        if not line: continue
        if gallery_path(line, source_dir):
            add_word_gallery(doc, gallery_path(line, source_dir))
            continue
        if line.startswith('<!--') and line!='<!-- pagebreak -->':continue
        if line=='<!-- pagebreak -->':
            doc.add_page_break()
        elif line.startswith('!['):
            match=re.fullmatch(r'!\[([^]]*)\]\(([^)]+)\)',line)
            if not match:raise ValueError('Malformed report figure')
            p=doc.add_paragraph();p.paragraph_format.space_after=Pt(2)
            p.paragraph_format.keep_with_next=True
            p.add_run().add_picture(str(source_dir/match[2]),width=Cm(17.6))
            caption=doc.add_paragraph(match[1]);caption.paragraph_format.space_after=Pt(5)
            for run in caption.runs:run.font.size=Pt(9);run.font.italic=True
        elif line.startswith('# '):
            p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(7)
            run = p.add_run(line[2:]); run.bold = True; run.font.size = Pt(16)
            run.font.color.rgb = RGBColor.from_string('173F59')
        elif line.startswith('## '):
            p = doc.add_heading(line[3:], level=1)
            if line.startswith('## 4.') and not explicit_breaks:
                p.paragraph_format.page_break_before = True
        elif line.startswith('### '):
            doc.add_heading(line[4:], level=2)
        elif line.startswith('|'):
            rows = [line]
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(lines[i].strip()); i += 1
            cells = [[c.strip() for c in row.strip('|').split('|')] for row in rows]
            cells = [r for r in cells if not all(re.fullmatch(r':?-+:?', c) for c in r)]
            table = doc.add_table(rows=0, cols=len(cells[0])); table.style = 'Table Grid'
            table.autofit = False
            widths = [3.5,14.1] if len(cells[0])==2 else ([6.8,2.7,2.7,2.7,2.7] if len(cells[0])==5 else [10.6]+[(17.6-10.6)/(len(cells[0])-1)]*(len(cells[0])-1))
            for column,width in zip(table.columns,widths):column.width=Cm(width)
            for values in cells:
                row = table.add_row()
                for j, (cell, value) in enumerate(zip(row.cells, values)):
                    cell.width = Cm(widths[j]); p = cell.paragraphs[0]; inline(p, value)
                    p.paragraph_format.space_after = Pt(3); p.paragraph_format.space_before = Pt(3)
                    for run in p.runs: run.font.size = Pt(9 if explicit_breaks else 10)
                # Keep each row on a page.
                trprops = row._tr.get_or_add_trPr(); trprops.append(OxmlElement('w:cantSplit'))
            for cell in table.rows[0].cells:
                shade = OxmlElement('w:shd'); shade.set(qn('w:fill'), 'EAF0F4'); cell._tc.get_or_add_tcPr().append(shade)
                for run in cell.paragraphs[0].runs: run.bold = True
            table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
        else:
            p = doc.add_paragraph(style='List Bullet' if line.startswith('- ') else None)
            inline(p, line[2:] if line.startswith('- ') else line)
    footer = section.footer.paragraphs[0]; footer.alignment = 2
    field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE'); footer._p.append(field)
    doc.core_properties.title = report_title
    doc.core_properties.subject = 'Báo cáo thực nghiệm'
    doc.save(ROOT/args.output)
    print('Saved',args.output)
    if args.pdf:export_pdf(lines,(ROOT/args.output).with_suffix('.pdf'),source_dir)


def pdf_inline(text):
    from xml.sax.saxutils import escape
    text=escape(text)
    text=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',text)
    return re.sub(r'\[([^]]+)\]\(([^)]+)\)',r'<link href="\2" color="#245A81">\1</link>',text)


def export_pdf(lines,path,source_dir=ROOT):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.enums import TA_LEFT
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak,KeepTogether
    for name,filename in [('Arial','arial.ttf'),('Arial-Bold','arialbd.ttf'),('Arial-Italic','ariali.ttf'),('Arial-BoldItalic','arialbi.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/filename)))
    pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial-Italic',boldItalic='Arial-BoldItalic')
    normal=ParagraphStyle('report',fontName='Arial',fontSize=10,leading=12.2,spaceAfter=5,textColor=colors.HexColor('#172f3f'))
    heading=ParagraphStyle('report_heading',parent=normal,fontName='Arial-Bold',fontSize=12,leading=14,spaceBefore=5,spaceAfter=7,keepWithNext=True)
    title=ParagraphStyle('report_title',parent=heading,fontSize=16,leading=19,spaceAfter=9)
    subheading=ParagraphStyle('report_subheading',parent=heading,fontSize=10.5,leading=13,spaceBefore=5,spaceAfter=5)
    caption=ParagraphStyle('report_caption',parent=normal,fontName='Arial-Italic',fontSize=8.6,leading=10.3,spaceAfter=7)
    tabletext=ParagraphStyle('report_table',parent=normal,fontSize=9,leading=10.8,spaceAfter=0)
    from PIL import Image as PILImage
    story=[];i=0;width=17.6*cm
    while i<len(lines):
        line=lines[i].strip();i+=1
        if not line:continue
        if gallery_path(line, source_dir):
            story.extend(pdf_gallery(gallery_path(line, source_dir), normal, caption))
            continue
        if line.startswith('<!--') and line!='<!-- pagebreak -->':continue
        if line=='<!-- pagebreak -->':story.append(PageBreak())
        elif line.startswith('!['):
            match=re.fullmatch(r'!\[([^]]*)\]\(([^)]+)\)',line);image_path=source_dir/match[2]
            w,h=PILImage.open(image_path).size
            story.append(KeepTogether([Image(str(image_path),width=width,height=width*h/w),Spacer(1,3),Paragraph(pdf_inline(match[1]),caption)]))
        elif line.startswith('# '):story.append(Paragraph(pdf_inline(line[2:]),title))
        elif line.startswith('## '):story.append(Paragraph(pdf_inline(line[3:]),heading))
        elif line.startswith('### '):story.append(Paragraph(pdf_inline(line[4:]),subheading))
        elif line.startswith('|'):
            source=[line]
            while i<len(lines) and lines[i].strip().startswith('|'):source.append(lines[i].strip());i+=1
            rows=[[c.strip() for c in row.strip('|').split('|')] for row in source]
            rows=[r for r in rows if not all(re.fullmatch(r':?-+:?',c) for c in r)]
            widths=([3.5*cm,14.1*cm] if len(rows[0])==2 else ([6.8*cm]+[2.7*cm]*4 if len(rows[0])==5 else [10.6*cm]+[(17.6-10.6)*cm/(len(rows[0])-1)]*(len(rows[0])-1)))
            cells=[[Paragraph(pdf_inline('**'+v+'**' if k==0 else v),tabletext) for v in row] for k,row in enumerate(rows)]
            table=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#EAF0F4')),
                ('GRID',(0,0),(-1,-1),.45,colors.HexColor('#b8c8d2')),('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
            story.extend([table,Spacer(1,7)])
        else:
            if line.startswith('- '):line='• '+line[2:]
            story.append(Paragraph(pdf_inline(line),normal))
    report_title = next((line[2:].strip() for line in lines if line.startswith('# ')), 'Báo cáo thực nghiệm')
    footer_title = ('Báo cáo gửi thầy V2 · Đọc công tơ từ ảnh suy giảm'
                    if report_title == 'BÁO CÁO GỬI THẦY V2' else 'Đọc công tơ từ ảnh suy giảm · Báo cáo thực nghiệm')
    def footer(canvas,doc):
        canvas.setFont('Arial',8);canvas.setFillColor(colors.HexColor('#607483'))
        canvas.drawString(1.7*cm,.8*cm,footer_title)
        canvas.drawRightString(19.3*cm,.8*cm,str(doc.page))
    pdf=SimpleDocTemplate(str(path),pagesize=(21*cm,29.7*cm),leftMargin=1.7*cm,rightMargin=1.7*cm,
                          topMargin=1.3*cm,bottomMargin=1.3*cm,title=report_title,author='')
    pdf.build(story,onFirstPage=footer,onLaterPages=footer)
    print('Saved',path.name)


if __name__ == '__main__': main()
