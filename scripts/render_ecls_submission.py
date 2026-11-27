"""Render the rewritten ECLS review manuscript using saved evidence only."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from xml.sax.saxutils import escape

from plot_ecls_narrative import build as build_figures
from plot_ecls_extensions import build as build_extension_figures
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, KeepTogether, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "publication/figures"


def read(path):
    # 读取仓库内 JSON 工件（相对仓库根）。
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def figures_and_table():
    # 重绘图并从既有冻结结果汇总主表（不做任何新计算）:
    # 各行的 (标签, 簇数, 效应均值, CI95, 证据等级) 直接来自
    # results/publication 下已落盘的分析工件，证据等级如实标注
    # （如 development_gate_failed / exploratory / superiority_unestablished）。
    build_figures(ROOT)
    build_extension_figures(ROOT)
    a = read("results/publication/h3_ecls_adaptation_v1/results.json")["aggregate"]
    t = read("results/publication/h3_ecls_temporal_final_v1/results.json")["aggregate"]
    u = read("results/publication/h3_candidate_reranking_dev_v1/results.json")["aggregate"]
    c = read("results/publication/h3_generator_calibration_v1/analysis.json")["development"]
    rows = [
        ("Exposed adaptation",46,a["mean_ecls_advantage"],a["ecls_advantage_mean_ci95"],"exposed_adaptation"),
        ("Temporal final",15,t["mean_ecls_advantage"],t["ecls_advantage_mean_ci95"],"primary_final"),
        ("Universal ECLS vs complex NLL",7,u["overall_mean_gain"],u["overall_gain_ci95"],"development_gate_failed"),
        ("Calibrated vs random",7,c["mean_generator_aware_nnr"]-.5,c["generator_aware_over_random_ci95"],"exploratory"),
        ("Calibrated vs complex NLL",7,c["mean_gain_over_complex_nll"],c["gain_over_complex_nll_ci95"],"superiority_unestablished")]
    with (ROOT/'release/ecls_v1/primary_results.csv').open('w',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['analysis','clusters','mean','ci95_low','ci95_high','evidence_class'])
        for name,n,value,ci,status in rows:writer.writerow([name,n,value,*ci,status])


class NumberedParagraph(Paragraph):
    # 段落级行号渲染（评审用）: 在每行右侧画灰色小号行号，
    # 便于审稿人引用具体行。
    def draw(self):
        super().draw()
        canvas=self.canv
        canvas.saveState();canvas.setFont('Times-Roman',7);canvas.setFillColor(colors.HexColor('#888888'))
        for i in range(len(self.blPara.lines)):
            canvas._ecls_line=getattr(canvas,'_ecls_line',0)+1
            canvas.drawRightString(-16,self.height-self.style.fontSize-i*self.style.leading,str(canvas._ecls_line))
        canvas.restoreState()


def inline(text):
    # 轻量 Markdown 内联转 ReportLab 标记: HTML 转义 → `code` →
    # **粗体** → CJK 字符段切到中文字体（宋体），避免缺字形。
    text=escape(text)
    text=re.sub(r'`([^`]+)`',r'<font name="Courier" size="10">\1</font>',text)
    text=re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',text)
    text=re.sub(r'([\u3000-\u9fff\uff00-\uffef]+)',r'<font name="CJK">\1</font>',text)
    return text


def render(source, output, label, stamp=True):
    # 把 Markdown 手稿渲染为 A4 PDF（ReportLab platypus）:
    # 支持图片（等比缩放 + Figure 题注 KeepTogether）、管道表格、
    # 三级标题与段落合并；首页前置区不加行号。stamp=False 生成
    # 无评审页眉的 clean 版本。返回源文本词数（含参考文献）。
    if 'CJK' not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont('CJK',r'C:\Windows\Fonts\simsun.ttc',subfontIndex=0))
    styles={
        'body':ParagraphStyle('body',fontName='Times-Roman',fontSize=12,leading=24,spaceAfter=8,allowWidows=0,allowOrphans=0),
        'front':ParagraphStyle('front',fontName='Times-Roman',fontSize=11,leading=15,spaceAfter=8),
        'h1':ParagraphStyle('h1',fontName='Times-Bold',fontSize=17,leading=21,spaceAfter=15,keepWithNext=True),
        'h2':ParagraphStyle('h2',fontName='Times-Bold',fontSize=13,leading=18,spaceBefore=14,spaceAfter=8,keepWithNext=True),
        'h3':ParagraphStyle('h3',fontName='Times-Bold',fontSize=12,leading=18,spaceBefore=8,spaceAfter=6,keepWithNext=True),
        'caption':ParagraphStyle('caption',fontName='Times-Roman',fontSize=11,leading=15,spaceAfter=10),
        'table':ParagraphStyle('table',fontName='Times-Roman',fontSize=10,leading=13),
    }
    source=Path(source);source_text=source.read_text(encoding='utf-8');lines=source_text.splitlines();story=[];i=0
    revision=re.search(r'(?:Author-review version, |Revision: )([^\.]+)\.',source_text)
    review_date=revision.group(1) if revision else 'Undated'
    front = source.name == 'MANUSCRIPT_DRAFT.md'
    while i<len(lines):
        line=lines[i].strip()
        if not line:i+=1;continue
        if line.startswith('!['):
            match=re.match(r'!\[(.*?)\]\((.*?)\)',line);path=source.parent/match.group(2)
            from PIL import Image as PILImage
            with PILImage.open(path) as im:w,h=im.size
            img=Image(str(path),width=466,height=466*h/w)
            j=i+1
            while j<len(lines) and not lines[j].strip():j+=1
            block=[img,Spacer(1,8)]
            if j<len(lines) and lines[j].startswith('Figure '):
                block.append(Paragraph(inline(lines[j]),styles['caption']));i=j
            story.append(KeepTogether(block));i+=1;continue
        if line.startswith('|'):
            tab=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                cells=[x.strip() for x in lines[i].strip().strip('|').split('|')]
                if not all(re.match(r'^:?-+:?$',c) for c in cells):
                    tab.append([Paragraph(inline(c),styles['table']) for c in cells])
                i+=1
            weights = {5:[1.6,.65,1.0,1.8,1.45], 6:[1.0,.55,1.2,1.75,.9,.6]}.get(len(tab[0]), [1]*len(tab[0]))
            table=Table(tab,colWidths=[466*w/sum(weights) for w in weights],repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eeef')),
                ('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#405862')),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),
                ('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#cccccc'))]))
            story.extend([table,Spacer(1,12)]);continue
        if line.startswith('# '):story.append(Paragraph(inline(line[2:]),styles['h1']));i+=1;continue
        if line.startswith('## '):
            front=False
            story.append(Paragraph(inline(line[3:]),styles['h2']));i+=1;continue
        if line.startswith('### '):story.append(Paragraph(inline(line[4:]),styles['h3']));i+=1;continue
        para=[line];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','![','|')) and not re.match(r'^\d+\.\s', lines[i]):
            para.append(lines[i].strip());i+=1
        story.append((Paragraph if front else NumberedParagraph)(inline(' '.join(para)),styles['front' if front else 'body']))
    def page(canvas,doc):
        canvas.saveState();canvas.setFont('Times-Roman',9);canvas.setFillColor(colors.HexColor('#58636a'))
        if stamp:
            canvas.drawString(67,A4[1]-34,label+' | Author-review draft | '+review_date)
        canvas.drawRightString(A4[0]-62,30,str(doc.page));canvas.restoreState()
    doc=SimpleDocTemplate(str(output),pagesize=A4,rightMargin=62,leftMargin=67,topMargin=57,bottomMargin=52,
                          title=lines[0].lstrip('# '),author='',
                          pageCompression=1)
    doc.build(story,onFirstPage=page,onLaterPages=page)
    return len(re.findall(r'\b\S+\b',source.read_text(encoding='utf-8')))


STANDALONE_NAMES={'ECLS_MANUSCRIPT_clean.pdf':'Peptide-context_scoring_of_antibody_loops_manuscript',
                  'ECLS_SUPPLEMENT_clean.pdf':'Peptide-context_scoring_of_antibody_loops_supplement'}

if __name__=='__main__':
    import argparse,shutil
    from datetime import date
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean',action='store_true',
                        help='render without the Author-review-draft page header, '
                             'to *clean-named* outputs; the stamped review PDFs are kept')
    parser.add_argument('--standalone-dir',type=Path,
                        help='copy the clean PDFs into this directory under '
                             '<title-slug>_<manuscript|supplement>_<YYYY-MM-DD>.pdf')
    parser.add_argument('--standalone-date',default=date.today().isoformat(),
                        help='date stamp for standalone filenames; pass the manuscript '
                             'version date (YYYY-MM-DD) to match the PDF front matter')
    args=parser.parse_args()
    figures_and_table()
    outputs=[]
    pairs=[('MANUSCRIPT_DRAFT.md','ECLS_MANUSCRIPT.pdf','ECLS main manuscript'),
           ('ECLS_SUPPLEMENT.md','ECLS_SUPPLEMENT.pdf','ECLS supplementary methods')]
    for md,pdf,label in pairs:
        if args.clean:
            pdf=pdf.replace('.pdf','_clean.pdf')
            words=render(ROOT/'publication'/md,ROOT/'publication'/pdf,label,stamp=False)
        else:
            words=render(ROOT/'publication'/md,ROOT/'publication'/pdf,label)
        outputs.append({'file':'publication/'+pdf,'source_word_count_including_references':words})
        if args.standalone_dir and pdf in STANDALONE_NAMES:
            args.standalone_dir.mkdir(parents=True,exist_ok=True)
            standalone_dir=(ROOT/args.standalone_dir).resolve()
            target=standalone_dir/f'{STANDALONE_NAMES[pdf]}_{args.standalone_date}.pdf'
            shutil.copy2(ROOT/'publication'/pdf,target)
            outputs.append({'standalone':str(target.relative_to(ROOT))})
    print(json.dumps(outputs,indent=2))
