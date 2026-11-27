"""Create the editable adopted ECLS manuscript with the bundled document runtime.

Rendering and page-image inspection are separate required delivery steps.
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]


def inline(paragraph, text):
    formula = 'ECLS(s) = NLL_complex(s) - NLL_peptide-stripped(s)'
    if formula in text:
        before, after = text.split(formula, 1)
        paragraph.add_run(before)
        math = OxmlElement('m:oMath')
        def token(value):
            run = OxmlElement('m:r')
            t = OxmlElement('m:t'); t.text = value; run.append(t)
            return run
        math.append(token('ECLS(s) = '))
        for index, label in enumerate(('complex', 'peptide-stripped')):
            sub = OxmlElement('m:sSub')
            expression = OxmlElement('m:e'); expression.append(token('NLL'))
            subscript = OxmlElement('m:sub'); subscript.append(token(label))
            sub.extend([expression, subscript]); math.append(sub)
            math.append(token('(s)' + (' - ' if index == 0 else '')))
        paragraph._p.append(math)
        paragraph.add_run(after)
        return
    for part in re.split(r'(\*\*.*?\*\*|`[^`]+`)', text):
        run = paragraph.add_run(part.strip('*`') if part.startswith(('**', '`')) else part)
        if part.startswith('**'):
            run.bold = True


def build():
    source = ROOT/'publication/MANUSCRIPT_DRAFT.md'
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin, sec.bottom_margin = Inches(.75), Inches(.7)
    sec.left_margin, sec.right_margin = Inches(.8), Inches(.8)
    for name in ('Normal','Title','Heading 1','Heading 2','Heading 3','Caption'):
        style = doc.styles[name]
        style.font.name = 'Times New Roman'
        style.font.color.rgb = RGBColor(0,0,0)
        fonts = style.element.get_or_add_rPr().find(qn('w:rFonts'))
        if fonts is not None:
            for attr in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme','csTheme'):
                fonts.attrib.pop(qn('w:'+attr), None)
            for attr in ('ascii','hAnsi','eastAsia','cs'):
                fonts.set(qn('w:'+attr), 'Times New Roman')
        for border in list(style.element.iter(qn('w:pBdr'))):
            border.getparent().remove(border)
    doc.styles['Normal'].font.size = Pt(11.5)
    doc.styles['Normal'].paragraph_format.line_spacing = 1.12
    doc.styles['Normal'].paragraph_format.space_after = Pt(7)
    doc.styles['Title'].font.size = Pt(20)
    doc.styles['Title'].paragraph_format.space_after = Pt(12)
    for name, size in (('Heading 1',14),('Heading 2',12)):
        doc.styles[name].font.size = Pt(size)
        doc.styles[name].paragraph_format.space_before = Pt(12)
        doc.styles[name].paragraph_format.space_after = Pt(6)
    doc.styles['Caption'].font.size = Pt(10)
    doc.styles['Caption'].font.italic = False
    doc.styles['Caption'].font.bold = False
    doc.core_properties.title = source.read_text(encoding='utf-8').splitlines()[0][2:]
    doc.core_properties.author = ''
    doc.core_properties.subject = 'Unified author-review manuscript 17 November 2026'
    lines = source.read_text(encoding='utf-8').splitlines()
    i = 0
    while i < len(lines):
        text = lines[i].strip()
        if not text:
            i += 1
            continue
        if text.startswith('!['):
            match = re.match(r'!\[(.*?)\]\((.*?)\)', text)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str(source.parent/match.group(2)), width=Inches(6.9))
            i += 1
            continue
        if text.startswith('# '):
            doc.add_paragraph(text[2:], style='Title')
        elif text.startswith('### '):
            doc.add_heading(text[4:], level=2)
        elif text.startswith('## '):
            doc.add_heading(text[3:], level=1)
        else:
            parts = [text]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(('#','![')) and not re.match(r'^\d+\.\s', lines[i]):
                parts.append(lines[i].strip())
                i += 1
            text = ' '.join(parts)
            p = doc.add_paragraph(style='Caption' if re.match(r'^Figure [1-4]\.',text) else 'Normal')
            inline(p, text)
            if re.match(r'^\d+\.\s', text):
                p.paragraph_format.left_indent = Inches(.25)
                p.paragraph_format.first_line_indent = Inches(-.25)
                p.paragraph_format.space_after = Pt(5)
                for run in p.runs:
                    run.font.size = Pt(10.5)
            if text.startswith('Author-review version'):
                p.runs[0].font.size = Pt(10)
            continue
        i += 1
    footer = sec.footer.paragraphs[0]
    for border in list(doc.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE')
    run._r.addnext(field)
    out = ROOT/'publication/ECLS_MANUSCRIPT.docx'
    doc.save(out)
    print(out)


if __name__ == '__main__':
    build()
