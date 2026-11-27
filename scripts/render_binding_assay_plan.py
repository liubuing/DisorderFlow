"""Build the Chinese experiment discussion document using bundled python-docx.

Render with the document skill's render_docx.py and inspect every page before
delivery. This helper does not execute any experiment or approve parameters.
"""
from __future__ import annotations

from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/binding_validation_plan_20261118'


def text_runs(p, text):
    for part in re.split(r'(https?://\S+)', text):
        if part.startswith(('https://','http://')):
            rel = p.part.relate_to(part,RT.HYPERLINK,is_external=True)
            link = OxmlElement('w:hyperlink'); link.set(qn('r:id'),rel)
            run = OxmlElement('w:r'); props=OxmlElement('w:rPr')
            color=OxmlElement('w:color'); color.set(qn('w:val'),'255679'); props.append(color)
            run.append(props); token=OxmlElement('w:t');token.text='[来源链接]';run.append(token)
            link.append(run);p._p.append(link)
        else:
            p.add_run(part)


def borders(table):
    pr = table._tbl.tblPr
    edges = OxmlElement('w:tblBorders')
    for edge in ('top','left','bottom','right','insideH','insideV'):
        node=OxmlElement('w:'+edge);node.set(qn('w:val'),'single')
        node.set(qn('w:sz'),'4');node.set(qn('w:color'),'D9D9D9');edges.append(node)
    pr.append(edges)


def add_table(doc, rows):
    count=len(rows[0])
    widths = [1.3,2.35,.55,2.8] if count==4 else [1.45,2.2,3.35]
    if rows[0][0]=='编号': widths=[.55,3.45,3.0]
    if rows[0][0]=='条件': widths=[3.8,1.6,1.6]
    if rows[0][0]=='观察结果': widths=[2.8,1.4,2.8]
    if rows[0][0]=='阶段': widths=[2.1,1.2,3.7]
    table=doc.add_table(rows=0,cols=count);table.alignment=WD_TABLE_ALIGNMENT.CENTER
    table.autofit=False
    for col,w in zip(table.columns,widths):col.width=Inches(w)
    for i,record in enumerate(rows):
        row=table.add_row()
        for cell,value,width in zip(row.cells,record,widths):
            cell.width=Inches(width);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0)
            p.paragraph_format.line_spacing=1.1
            run=p.add_run(value);run.font.size=Pt(10.5);run.bold=i==0
            pr=cell._tc.get_or_add_tcPr()
            shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'DFE8ED' if i==0 else ('F5F7F8' if i%2==0 else 'FFFFFF'));pr.append(shade)
            margins=OxmlElement('w:tcMar')
            for side in ('top','bottom','left','right'):
                item=OxmlElement('w:'+side);item.set(qn('w:w'),'90');item.set(qn('w:type'),'dxa');margins.append(item)
            pr.append(margins)
        rowpr=row._tr.get_or_add_trPr();rowpr.append(OxmlElement('w:cantSplit'))
        if i==0:rowpr.append(OxmlElement('w:tblHeader'))
    borders(table)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)


def build():
    doc=Document();sec=doc.sections[0]
    sec.page_width,sec.page_height=Inches(8.5),Inches(11)
    sec.top_margin,sec.bottom_margin=Inches(.7),Inches(.65)
    sec.left_margin,sec.right_margin=Inches(.75),Inches(.75)
    for name in ('Normal','Title','Heading 1','Heading 2'):
        style=doc.styles[name];style.font.name='Times New Roman';style.font.color.rgb=RGBColor(0,0,0)
        fonts=style.element.get_or_add_rPr().find(qn('w:rFonts'))
        if fonts is not None:
            for attr in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme','csTheme'):
                fonts.attrib.pop(qn('w:'+attr),None)
            fonts.set(qn('w:eastAsia'),'宋体' if name=='Normal' else '黑体')
        for border in list(style.element.iter(qn('w:pBdr'))):border.getparent().remove(border)
    normal=doc.styles['Normal'];normal.font.size=Pt(11.5)
    normal.paragraph_format.line_spacing=1.15;normal.paragraph_format.space_after=Pt(7)
    doc.styles['Title'].font.size=Pt(20)
    doc.styles['Title'].paragraph_format.space_after=Pt(10)
    doc.styles['Heading 1'].font.size=Pt(14)
    doc.styles['Heading 1'].paragraph_format.space_before=Pt(12)
    doc.styles['Heading 1'].paragraph_format.space_after=Pt(6)
    lines=(BASE/'ASSAY_DESIGN.md').read_text(encoding='utf-8').splitlines();i=0
    while i<len(lines):
        text=lines[i].strip()
        if not text:i+=1;continue
        if text.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                parts=[v.strip() for v in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',v) for v in parts):rows.append(parts)
                i+=1
            add_table(doc,rows);continue
        if text.startswith('# '):doc.add_paragraph(text[2:],style='Title');i+=1;continue
        if text.startswith('## '):doc.add_heading(text[3:],level=1);i+=1;continue
        parts=[text];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|')):
            parts.append(lines[i].strip());i+=1
        p=doc.add_paragraph();text_runs(p,' '.join(parts))
    doc.core_properties.title='4HIX 设计抗体结合验证实验方案'
    doc.core_properties.subject='前瞻性讨论稿，实验未执行，参数待预实验锁定'
    doc.core_properties.author=''
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=footer.add_run('实验讨论稿  ·  未执行  |  ');run.font.size=Pt(9)
    page=OxmlElement('w:fldSimple');page.set(qn('w:instr'),'PAGE');footer._p.append(page)
    path=BASE/'ASSAY_DESIGN.docx';doc.save(path)
    print(path)


if __name__=='__main__':build()
