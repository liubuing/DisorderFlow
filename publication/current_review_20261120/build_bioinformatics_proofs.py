"""Typeset both Bioinformatics review manuscripts and their supplements with Chromium."""
from pathlib import Path
import os
import re
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote

from bs4 import BeautifulSoup
import fitz
import markdown
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
LOCAL_LINK = "https://local-document.invalid/"
STYLE = """
@page { size:A4; margin:17mm 19mm 17mm;
 @bottom-right { content:counter(page); font:8.5pt Arial; color:#56656a } }
* { box-sizing:border-box }
body { margin:0; font:11pt/1.30 'Times New Roman',serif; color:#18222a }
body:lang(zh) { font:10pt/1.54 'Microsoft YaHei',sans-serif }
body.supplement:lang(zh) { line-height:1.46 }
body.supplement:lang(zh) p { margin-bottom:4.8pt }
:lang(zh) h2.results-start { break-before:page }
h1,h2,h3 { font-family:Arial,'Microsoft YaHei',sans-serif; line-height:1.17;
  break-after:avoid; color:#182c37 }
h1 { font-size:22pt; margin:0 0 6pt }
h2 { font-size:15pt; margin:13pt 0 5pt }
h3 { font-size:11.4pt; margin:10pt 0 4pt }
p { margin:0 0 5.6pt; orphans:2; widows:2 }
p.meta { font:9pt/1.35 Arial,'Microsoft YaHei',sans-serif; color:#57666b }
figure { break-inside:avoid; margin:8pt 0 9pt }
figure img { display:block; margin:0 auto 5pt; width:100%; max-height:85mm; object-fit:contain }
figure.hero img { max-height:105mm }
figcaption { font:9pt/1.28 'Times New Roman','Microsoft YaHei',serif }
:lang(zh) figcaption { font-size:8.8pt; line-height:1.45 }
a { color:#244f62; text-decoration:none }
a[href^="#"] { color:inherit }
p.ref { padding-left:11pt; text-indent:-11pt; break-inside:avoid;
  font:9.8pt/1.23 'Times New Roman','Microsoft YaHei',serif; margin:0 0 4pt }
table { border-collapse:collapse; width:100%; margin:3pt 0 9pt;
  font:8.3pt/1.23 Arial,'Microsoft YaHei',sans-serif; font-variant-numeric:tabular-nums }
thead { border-top:1pt solid #384f58; background:#f1f5f5 }
th,td { padding:3pt 4pt; border-bottom:.4pt solid #c6d1d3 }
tr { break-inside:avoid }
table.compact { break-inside:avoid }
.table-title { break-after:avoid }
code { font:8.4pt Consolas,monospace; overflow-wrap:anywhere }
.equation { margin:7pt 0; text-align:center }
"""


def page_html(source):
    raw = source.read_text(encoding="utf-8")
    raw = re.sub(r"\$\$.*?\$\$", '<p class="equation"><b>ECLS(<i>s</i>) = NLL(<i>s</i> | <i>B</i>, <i>P</i>) − NLL(<i>s</i> | <i>B</i>).</b></p>', raw, flags=re.S)
    formulas = {r"A=\overline{\mathrm{ECLS}}_{\rm shuffle}-\mathrm{ECLS}_{\rm native}":
                "A = mean(ECLS<sub>shuffle</sub>) − ECLS<sub>native</sub>",
                r"9-\mathrm{median}(\log_{10} K_d)": "9 − median(log<sub>10</sub> K<sub>d</sub>)"}
    raw = re.sub(r"\$([^$\n]+)\$", lambda m: formulas.get(m[1], "<i>"+m[1]+"</i>"),raw)
    soup = BeautifulSoup(markdown.markdown(raw,extensions=["tables","sane_lists"]), "html.parser")
    for a in soup.select("a[href]"):
        href = a["href"]
        if not href.startswith(("#","http:","https:","mailto:")):
            a["href"] = LOCAL_LINK + quote(href.replace(".md",".pdf") if href.startswith("ECLS_BIOINFORMATICS") else href, safe="")
    for image in soup.find_all("img"):
        paragraph = image.parent
        caption = paragraph.find_next_sibling("p")
        assert caption and caption.strong, image["src"]
        local = (HERE/image["src"]).resolve(strict=True)
        image["src"] = local.as_uri()
        wrapper = soup.new_tag("figure")
        if "structure_evidence" in local.name:
            wrapper["class"] = "hero"
        paragraph.insert_before(wrapper)
        wrapper.append(image.extract())
        paragraph.decompose()
        caption.name = "figcaption"
        wrapper.append(caption.extract())
    for table in soup.find_all("table"):
        if len(table.find_all("tr")) < 9:
            table["class"] = "compact"
        title = table.find_previous_sibling("p")
        if title and title.strong:
            title["class"] = "table-title"
    for heading in soup.find_all("h2"):
        if heading.get_text(strip=True).replace("　"," ") == "3 结果":
            heading["class"] = "results-start"
        if heading.get_text(strip=True) in ("References","参考文献"):
            for p in heading.find_next_siblings("p"):
                p["class"] = "ref"
    for p in soup.h1.find_next_siblings():
        if p.name != "p":
            break
        p["class"] = "meta"
    language = "zh" if source.stem.endswith("ZH") else "en"
    kind = "supplement" if "SUPPLEMENT" in source.stem else "main"
    return f'<!doctype html><html lang="{language}"><meta charset="utf-8"><title>{soup.h1.get_text()}</title><style>{STYLE}</style><body class="{kind}">{soup}</body></html>'


def restore_relative_links(data, dest):
    # Local review supplements and analysis files must travel with the manuscript.
    with fitz.open(stream=data,filetype="pdf") as pdf:
        for page in pdf:
            for link in page.get_links():
                uri = link.get("uri", "")
                if uri.startswith(LOCAL_LINK):
                    filename = unquote(uri[len(LOCAL_LINK):]).split("#")[0]
                    link.update(kind=fitz.LINK_LAUNCH,file=filename)
                    page.update_link(link)
        pdf.save(dest,garbage=4,deflate=True)


def main():
    candidates = [Path(os.environ["ProgramFiles"])/"Google/Chrome/Application/chrome.exe",
                  Path(os.environ["ProgramFiles(x86)"])/"Microsoft/Edge/Application/msedge.exe"]
    with sync_playwright() as driver, TemporaryDirectory() as tmp:
        browser = driver.chromium.launch(executable_path=next(p for p in candidates if p.exists()),headless=True)
        page = browser.new_page()
        for source in sorted(HERE.glob("ECLS_BIOINFORMATICS*.md")):
            file = Path(tmp)/f"{source.stem}.html"
            file.write_text(page_html(source), encoding="utf-8")
            page.goto(file.as_uri(),wait_until="load")
            page.evaluate("Promise.all([...document.images].map(img => img.decode()))")
            page.evaluate("document.fonts.ready")
            pdf = page.pdf(prefer_css_page_size=True,print_background=True)
            restore_relative_links(pdf,source.with_suffix(".pdf"))
        browser.close()


if __name__ == "__main__":
    main()
