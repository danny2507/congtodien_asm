"""Native document galleries: separate pictures, labels and editable tables."""
import json
from pathlib import Path
import re

from PIL import Image
from meterread.paths import PROJECT_ROOT


def gallery_path(line, base_dir=PROJECT_ROOT):
    match = re.fullmatch(r'<!-- gallery: ([^>]+) -->', line.strip())
    return Path(base_dir) / match[1].strip() if match else None


def load_gallery(path):
    spec = json.loads(Path(path).read_text(encoding='utf-8'))
    for block in spec['blocks']:
        if not block['rows'] or not block['rows'][0]:
            raise ValueError('Gallery blocks require nonempty rows')
        columns = len(block['rows'][0])
        weights = block.get('widths', [1] * columns)
        if len(weights) != columns or any(w <= 0 for w in weights):
            raise ValueError('Gallery column widths must match the positive column weights')
        if any(len(row) != columns for row in block['rows']):
            raise ValueError('Gallery rows must have equal column counts within a block')
        for row in block['rows']:
            for cell in row:
                if cell.get('image') and not (PROJECT_ROOT / cell['image']).is_file():
                    raise FileNotFoundError(cell['image'])
    return spec


def column_widths(block, total=17.6):
    weights = block.get('widths', [1] * len(block['rows'][0]))
    return [total * w / sum(weights) for w in weights]


def image_size(path, width, height):
    with Image.open(path) as image:
        ratio = image.height / image.width
    width = min(width, height / ratio)
    return width, width * ratio


def add_word_gallery(doc, path):
    from docx.shared import Cm, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    def paragraph(cell, text, *, bold=False, size=8.5):
        p = cell.add_paragraph() if cell.paragraphs[0].text or cell.paragraphs[0].runs else cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(text)
        run.bold = bold
        run.font.name = 'Arial'
        run.font.size = Pt(size)
        run.font.color.rgb = RGBColor.from_string('173F59')
        return p

    spec = load_gallery(path)
    for block in spec['blocks']:
        if block.get('title'):
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(block['title'])
            run.bold = True
            run.font.size = Pt(9)
        table = doc.add_table(rows=0, cols=len(block['rows'][0]))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        widths = column_widths(block)
        for col, width in zip(table.columns, widths):
            col.width = Cm(width)
        borders = OxmlElement('w:tblBorders')
        for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            node = OxmlElement('w:' + side)
            node.set(qn('w:val'), 'nil')
            borders.append(node)
        table._tbl.tblPr.insert_element_before(borders, 'w:shd', 'w:tblLayout', 'w:tblCellMar', 'w:tblLook')
        for row_index, items in enumerate(block['rows']):
            row = table.add_row()
            row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
            if row_index < block.get('header_rows', 0):
                row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
            for cell, item, width in zip(row.cells, items, widths):
                cell.width = Cm(width)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                margins = OxmlElement('w:tcMar')
                for side in ('top', 'left', 'bottom', 'right'):
                    node = OxmlElement('w:' + side)
                    node.set(qn('w:w'), '35')
                    node.set(qn('w:type'), 'dxa')
                    margins.append(node)
                cell._tc.get_or_add_tcPr().insert_element_before(margins, 'w:textDirection', 'w:tcFitText', 'w:vAlign', 'w:hideMark')
                if item.get('label'):
                    paragraph(cell, item['label'], bold=True, size=block.get('font_size', 8.5))
                if item.get('image'):
                    image_path = PROJECT_ROOT / item['image']
                    w, h = image_size(image_path, width - .18, block.get('max_height_cm', 1.6))
                    p = paragraph(cell, '')
                    p.add_run().add_picture(str(image_path), width=Cm(w), height=Cm(h))
                if item.get('text'):
                    paragraph(cell, item['text'], size=block.get('font_size', 8.5))
        for note in block.get('notes', []):
            p = doc.add_paragraph(note)
            p.paragraph_format.space_after = Pt(3)
            for run in p.runs:
                run.font.size = Pt(8.5)
    p = doc.add_paragraph(spec['caption'])
    p.paragraph_format.space_after = Pt(5)
    for run in p.runs:
        run.font.size = Pt(9)
        run.font.italic = True


def pdf_gallery(path, normal, caption):
    from reportlab.platypus import Paragraph, Image as PDFImage, Table, TableStyle, Spacer
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from xml.sax.saxutils import escape

    style = ParagraphStyle('gallery_cell', parent=normal, fontSize=8.2, leading=10, spaceAfter=2, alignment=1)
    heading = ParagraphStyle('gallery_title', parent=normal, fontName='Arial-Bold', fontSize=9, leading=11,
                             spaceBefore=4, spaceAfter=3, keepWithNext=True)
    text = lambda value: escape(value).replace('\n', '<br/>')
    spec = load_gallery(path)
    story = []
    for block in spec['blocks']:
        if block.get('title'):
            story.append(Paragraph(text(block['title']), heading))
        widths = column_widths(block)
        rows = []
        for row in block['rows']:
            cells = []
            for item, width in zip(row, widths):
                content = []
                if item.get('label'):
                    content.append(Paragraph('<b>' + text(item['label']) + '</b>', style))
                if item.get('image'):
                    image_path = PROJECT_ROOT / item['image']
                    w, h = image_size(image_path, width - .18, block.get('max_height_cm', 1.6))
                    content.append(PDFImage(str(image_path), width=w*cm, height=h*cm, hAlign='CENTER'))
                if item.get('text'):
                    content.append(Paragraph(text(item['text']), style))
                cells.append(content or [Spacer(1, 1)])
            rows.append(cells)
        table = Table(rows, colWidths=[w*cm for w in widths], hAlign='CENTER', repeatRows=block.get('header_rows', 0))
        table.setStyle(TableStyle([('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                                  ('LEFTPADDING', (0,0), (-1,-1), 2), ('RIGHTPADDING', (0,0), (-1,-1), 2),
                                  ('TOPPADDING', (0,0), (-1,-1), 2), ('BOTTOMPADDING', (0,0), (-1,-1), 2)]))
        story.extend([table, Spacer(1, 3)])
        story.extend(Paragraph(text(note), normal) for note in block.get('notes', []))
    story.append(Paragraph(text(spec['caption']), caption))
    return story
