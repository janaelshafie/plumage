"""Turns docs/report/final_report.md into the report PDF.

    pip install markdown pymupdf
    python docs/report/build_report.py            (needs Chrome or Edge, which prints the PDF)

Besides normal Markdown, final_report.md uses:
    !fig[id] file.png 80 | file2.png 40 :: caption     figure (width in % of the page), one or more files
    !tab[id] caption                                   caption of the table that follows
    @fig:id  @tab:id                                   -> "Figure 3", "Table 2"
    [@key]                                             -> "[4]", from the list in the References section
    - [key] ...                                        an entry of the References section
"""

import base64
import io
import os
import re
import subprocess
import tempfile
from pathlib import Path

import markdown
import pymupdf
from PIL import Image

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent / "figures"
OUTPUT = HERE.parent.parent / "Team_03_Report_Final.pdf"
BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome", "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]

CSS = """
@page { size: A4; margin: 2.1cm 2.2cm 2cm; @bottom-center { content: counter(page); font: 9pt Cambria, Georgia, serif; } }
@page :first { @bottom-center { content: ""; } }
body { font: 10.8pt/1.42 Cambria, Georgia, serif; color: #111; margin: 0; }
h1 { font-size: 17pt; margin: 22pt 0 8pt; } h2 { font-size: 13pt; margin: 15pt 0 5pt; } h3 { font-size: 11.3pt; margin: 11pt 0 3pt; }
h1, h2, h3 { break-after: avoid; line-height: 1.2; }
p { margin: 0 0 7pt; text-align: justify; } ul, ol { margin: 2pt 0 8pt; padding-left: 18pt; } li { margin-bottom: 3pt; }
a { color: #1f3f77; text-decoration: none; }
code { font: 9pt Consolas, monospace; } pre { background: #f5f5f5; padding: 7pt; font-size: 8pt; white-space: pre-wrap; break-inside: avoid; }
pre code { font-size: 8pt; }
figure { margin: 10pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { vertical-align: middle; margin: 0 0.5%; }
figcaption { font-size: 9.3pt; margin-top: 5pt; line-height: 1.3; }
figure table { border-collapse: collapse; margin: 0 auto; font-size: 8.9pt; line-height: 1.28; border-top: 1.3pt solid; border-bottom: 1.3pt solid; }
th { border-bottom: 0.7pt solid; white-space: nowrap; } th, td { padding: 2.5pt 6pt; text-align: left; vertical-align: top; }
.title { text-align: center; padding-top: 4.2cm; break-after: page; } .title p { text-align: center; }
.title .name { font-size: 23pt; font-weight: bold; line-height: 1.25; margin-bottom: 14pt; } .title .sub { font-size: 13pt; margin-bottom: 26pt; }
.title table { margin: 0 auto 26pt; font-size: 11pt; } .abstract { text-align: left; margin: 0 1cm; } .abstract p { text-align: justify; font-size: 10pt; }
.toc { break-after: page; } .toc div { display: flex; } .toc .l2 { padding-left: 16pt; font-size: 10pt; } .toc .l1 { font-weight: bold; margin-top: 5pt; }
.toc span.dots { flex: 1; border-bottom: 1px dotted #999; margin: 0 5pt 4pt; }
.eq { text-align: center; font-style: italic; margin: 8pt 0; }
"""


def image_uri(name):
    """The figure as a data URI. Big PNGs become JPEGs of at most 1700 px, so the PDF stays small."""
    path = FIGURES / name
    if path.suffix == ".svg":
        return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode()
    image = Image.open(path).convert("RGB")
    image.thumbnail((1700, 2600))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def to_html(text):
    """Returns (body html, [(level, title, anchor)])."""
    numbers = {}
    for kind in ("fig", "tab"):
        for n, key in enumerate(re.findall(rf"^!{kind}\[(.+?)\]", text, re.M), start=1):
            numbers[f"{kind}:{key}"] = n
    cites = {key: n for n, key in enumerate(re.findall(r"^- \[([\w-]+)\] ", text, re.M), start=1)}

    for kind, word in (("fig", "Figure"), ("tab", "Table")):
        text = re.sub(rf"@{kind}:(\w+)", lambda m: f'<a href="#{kind}-{m[1]}">{word}&nbsp;{numbers[kind + ":" + m[1]]}</a>', text)
    text = re.sub(r"\[((?:@[\w-]+(?:, )?)+)\]", lambda m: "[" + ", ".join(
        f'<a href="#ref-{k}">{cites[k]}</a>' for k in re.findall(r"@([\w-]+)", m[1])) + "]", text)
    inline = lambda s: re.sub(r"^<p>|</p>$", "", markdown.markdown(s))
    text = re.sub(r"^- \[([\w-]+)\] (.+)$", lambda m: f'<p id="ref-{m[1]}">[{cites[m[1]]}] {inline(m[2])}</p>\n', text, flags=re.M)

    def figure(m):
        key, files, caption = m[1], m[2], m[3]
        images = "".join(f'<img src="{image_uri(f.split()[0])}" style="width:{f.split()[1]}%">' for f in files.split("|"))
        return (f'<figure id="fig-{key}">{images}<figcaption><b>Figure {numbers["fig:" + key]}.</b> '
                f"{inline(caption)}</figcaption></figure>")

    def table(m):
        key, caption, rows = m[1], m[2], m[3]
        html = markdown.markdown(rows, extensions=["tables"])
        return (f'<figure id="tab-{key}">{html}<figcaption><b>Table {numbers["tab:" + key]}.</b> '
                f"{inline(caption)}</figcaption></figure>\n")

    text = re.sub(r"^!fig\[(.+?)\] (.+?) :: (.+)$", figure, text, flags=re.M)
    text = re.sub(r"^!tab\[(.+?)\] (.+)\n\n((?:\|.*\n)+)", table, text, flags=re.M)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html"])

    headings = []

    def number(m, count=[0, 0]):
        level, title = int(m[1]), m[2]
        if level == 1:
            count[0], count[1] = count[0] + 1, 0
            label = f"{count[0]}"
        else:
            count[1] += 1
            label = f"{count[0]}.{count[1]}"
        anchor = "sec-" + label.replace(".", "-")
        headings.append((level, f"{label}&ensp;{title}", anchor))
        return f'<h{level} id="{anchor}">{label}&ensp;{title}</h{level}>'

    return re.sub(r"<h([12])>(.+?)</h\1>", number, body), headings


def print_pdf(html, path):
    browser = next(b for b in BROWSERS if os.path.exists(b))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = Path(folder) / "report.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={folder}/profile",
                        f"--print-to-pdf={path}", page.as_uri()], check=True, capture_output=True, timeout=180)


def main():
    text = (HERE / "final_report.md").read_text(encoding="utf-8")
    front, text = text.split("<!-- contents -->")
    front = markdown.markdown(front, extensions=["tables", "md_in_html"])
    body, headings = to_html(text)

    # Two passes: the first PDF tells on which page every section starts, the second prints those numbers.
    pages = {}
    for _ in range(2):
        rows = "".join(f'<div class="l{level}"><a href="#{anchor}">{title}</a><span class="dots"></span>{pages.get(anchor, 0)}</div>'
                       for level, title, anchor in headings)
        html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Plumage: final report</title><style>{CSS}</style></head>'
                f'<body>{front}<div class="toc"><h3 style="font-size:17pt">Contents</h3>{rows}</div>{body}</body></html>')
        print_pdf(html, OUTPUT)
        with pymupdf.open(OUTPUT) as pdf:
            links = [link for page in pdf.pages(1, 3) for link in page.get_links() if link.get("page", -1) >= 0 or link.get("nameddest")]
            names = pdf.resolve_names()
            for _, _, anchor in headings:
                if anchor in names:
                    pages[anchor] = names[anchor]["page"] + 1
            print(f"{OUTPUT.name}: {len(pdf)} pages, {len(links)} contents links, {len(pages)}/{len(headings)} sections located")


if __name__ == "__main__":
    main()
