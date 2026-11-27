# -*- coding: utf-8 -*-
"""Rebuild ECLS_BIOADV_EN.pdf from ECLS_BIOADV_EN.md.

Layout replicates the 2026-11-21 author-review PDF:
A4, Calibri running head/foot, Times New Roman body 11.2/13.7,
Calibri-Bold section heads (15/12), TNR 10 figure captions,
centered figures (max 455 x 220 pt), hanging-indent references.

Usage: python build_review_pdf.py
"""
import os
import re
import sys

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageTemplate,
                                Paragraph, Spacer)

HERE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(HERE, "ECLS_BIOADV_EN.md")
OUT = os.path.join(HERE, "ECLS_BIOADV_EN.pdf")
FIGDIR = os.path.normpath(os.path.join(HERE, "..", "figures"))

W, H = A4
LEFT, RIGHT = 57.0, 538.0
TOP, BOTTOM = 59.0, 790.0
CW = RIGHT - LEFT

FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
for name, fn in [("Calibri", "calibri.ttf"), ("Calibri-Bold", "calibrib.ttf"),
                 ("TNR", "times.ttf"), ("TNR-Bold", "timesbd.ttf"),
                 ("TNR-Italic", "timesi.ttf"), ("TNR-BoldItalic", "timesbi.ttf")]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(FONTS, fn)))
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-Bold",
                              italic="TNR-Italic", boldItalic="TNR-BoldItalic")

SUP = {"\u2070": "0", "\u00b9": "1", "\u00b2": "2", "\u00b3": "3", "\u2074": "4",
       "\u2075": "5", "\u2076": "6", "\u2077": "7", "\u2078": "8", "\u2079": "9",
       "\u207b": "-", "\u207a": "+"}
SUB = {"\u2080": "0", "\u2081": "1", "\u2082": "2", "\u2083": "3", "\u2084": "4",
       "\u2085": "5", "\u2086": "6", "\u2087": "7", "\u2088": "8", "\u2089": "9"}


def inline(text):
    """Markdown inline -> ReportLab paragraph markup."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # strip reference anchors
    text = re.sub(r'&lt;a id="[^"]*"&gt;&lt;/a&gt;', "", text)
    # links: external -> blue link, internal anchors -> plain text
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",
                  r'<link href="\2" color="#1a3e6e">\1</link>', text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    # bold then italic
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    # unicode super/subscripts -> real markup
    text = re.sub("[" + "".join(SUP) + "]+",
                  lambda m: "<super>" + "".join(SUP[c] for c in m.group(0)) + "</super>",
                  text)
    text = re.sub("[" + "".join(SUB) + "]+",
                  lambda m: "<sub>" + "".join(SUB[c] for c in m.group(0)) + "</sub>",
                  text)
    return text.strip()


def on_page(canv, doc):
    canv.saveState()
    canv.setFont("Calibri", 8.5)
    canv.setFillColorRGB(0.25, 0.25, 0.25)
    canv.drawString(51, H - 31, "STRUCTURAL BIOINFORMATICS")
    canv.drawRightString(544, H - 31, "Original Article  /  Author review")
    canv.setFont("Calibri", 9)
    canv.drawString(51, 24, "Peptide-context likelihood for antibody H3")
    canv.drawRightString(544, 24, str(canv.getPageNumber()))
    canv.restoreState()


def figure(path):
    p = os.path.join(FIGDIR, os.path.basename(path))
    iw, ih = ImageReader(p).getSize()
    scale = min(455.0 / iw, 220.0 / ih)
    img = Image(p, width=iw * scale, height=ih * scale)
    img.hAlign = "CENTER"
    return img


def build():
    with open(MD, encoding="utf-8") as f:
        lines = f.read().splitlines()

    title = ParagraphStyle("title", fontName="TNR-Bold", fontSize=23, leading=25,
                           spaceAfter=8)
    subtitle = ParagraphStyle("subtitle", fontName="Calibri", fontSize=10,
                              leading=13, textColor="#444444", spaceAfter=14)
    h1 = ParagraphStyle("h1", fontName="Calibri-Bold", fontSize=15, leading=18,
                        spaceBefore=16, spaceAfter=8)
    h2 = ParagraphStyle("h2", fontName="Calibri-Bold", fontSize=12, leading=15,
                        spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("body", fontName="TNR", fontSize=11.2, leading=13.7,
                          spaceAfter=6, alignment=0)
    caption = ParagraphStyle("caption", fontName="TNR", fontSize=10, leading=12,
                             spaceBefore=4, spaceAfter=10)
    ref = ParagraphStyle("ref", parent=body, firstLineIndent=-14, leftIndent=14,
                         spaceAfter=5)

    story = []
    in_refs = False
    para = []

    def flush():
        nonlocal para
        if not para:
            return
        text = " ".join(para).strip()
        para = []
        if not text:
            return
        if text.startswith("**Figure"):
            story.append(Paragraph(inline(text), caption))
        elif in_refs:
            story.append(Paragraph(inline(text), ref))
        else:
            story.append(Paragraph(inline(text), body))

    for ln in lines:
        s = ln.strip()
        if not s:
            flush()
            continue
        if s.startswith("# "):
            flush()
            story.append(Paragraph(inline(s[2:]), title))
        elif s.startswith("## "):
            flush()
            head = s[3:]
            if head == "References":
                in_refs = True
            story.append(Paragraph(inline(head), h1))
        elif s.startswith("### "):
            flush()
            story.append(Paragraph(inline(s[4:]), h2))
        elif s.startswith("!["):
            flush()
            m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", s)
            story.append(Spacer(1, 6))
            story.append(figure(m.group(1)))
        elif s.startswith("*") and s.endswith("*") and not s.startswith("**"):
            flush()
            story.append(Paragraph(inline(s[1:-1]), subtitle))
        else:
            para.append(s)
    flush()

    doc = BaseDocTemplate(OUT, pagesize=A4,
                          leftMargin=LEFT, rightMargin=W - RIGHT,
                          topMargin=TOP, bottomMargin=H - BOTTOM,
                          title="Peptide-context likelihood for native antibody H3 "
                                "recognition and candidate ranking",
                          author="Author-review manuscript")
    frame = Frame(LEFT, H - BOTTOM, CW, BOTTOM - TOP + 0.0,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=on_page)])
    doc.build(story)
    print("built:", OUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()