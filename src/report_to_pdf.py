r"""Render report/report.md to report/report.pdf (A4, 11 pt, 2 cm margins) with headless Chrome.

Minimal markdown -> HTML (headings, paragraphs, lists, tables, images, bold/italic/code); no extra packages.
Run: venv\Scripts\python src\report_to_pdf.py [report.md] [table font, pt]   (default: report/report.md, body size)
Add --compact for 1.5 cm margins and tighter line and paragraph spacing (same font size).
"""
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
compact = "--compact" in sys.argv
if compact:
    sys.argv.remove("--compact")
src = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "report" / "report.md"
pdf = src.with_suffix(".pdf")
out = Path(tempfile.gettempdir()) / "mamo_report.html"
lines = src.read_text(encoding="utf-8").splitlines()


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", lambda m: f'<img alt="{m[1]}" src="{(src.parent / m[2]).resolve().as_uri()}">', t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", t)
    return t


body, i = [], 0
while i < len(lines):
    ln = lines[i]
    if not ln.strip():
        i += 1; continue
    if m := re.match(r"(#{1,6}) (.*)", ln):
        n = len(m[1]); body.append(f"<h{n}>{inline(m[2])}</h{n}>"); i += 1; continue
    if ln.lstrip().startswith("|"):
        rows = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            rows.append(lines[i].strip()); i += 1
        cells = lambda r: [c.strip() for c in r.strip("|").split("|")]  # noqa: E731
        h = "".join(f"<th>{inline(c)}</th>" for c in cells(rows[0]))
        b = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells(r)) + "</tr>" for r in rows[2:])
        body.append(f"<table><tr>{h}</tr>{b}</table>"); continue
    if re.match(r"\s*(- |\d+\. )", ln):
        ordered = bool(re.match(r"\s*\d+\. ", ln))
        items = []
        while i < len(lines) and (re.match(r"\s*(- |\d+\. )", lines[i]) or (lines[i].startswith("  ") and lines[i].strip())):
            l2 = lines[i]
            if re.match(r"\s*(- |\d+\. )", l2):
                depth = (len(l2) - len(l2.lstrip())) // 2
                items.append([depth, re.sub(r"^\s*(- |\d+\. )", "", l2)])
            else:
                items[-1][1] += " " + l2.strip()
            i += 1
        tag = "ol" if ordered else "ul"
        h, d = f"<{tag}>", 0
        for depth, t in items:
            while depth > d: h += "<ul>"; d += 1
            while depth < d: h += "</ul>"; d -= 1
            h += f"<li>{inline(t)}</li>"
        h += "</ul>" * d + f"</{tag}>"
        body.append(h); continue
    para = []
    while i < len(lines) and lines[i].strip() and not re.match(r"(#|\||\s*- |\s*\d+\. )", lines[i]):
        para.append(lines[i].strip()); i += 1
    body.append(f"<p>{inline(' '.join(para))}</p>")

css = """@page { size: A4; margin: 2cm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 11pt; line-height: 1.35; }
h1 { font-size: 16pt; margin: 0 0 6pt; } h2 { font-size: 13pt; margin: 12pt 0 4pt; }
p, ul, ol { margin: 4pt 0; } table { border-collapse: collapse; margin: 6pt 0; }
th, td { border: 1px solid #999; padding: 2pt 5pt; text-align: left; }
img { max-width: 100%; } code { font-size: 10pt; }"""
if len(sys.argv) > 2:
    css += f" table {{ font-size: {float(sys.argv[2])}pt; }} td:first-child {{ white-space: nowrap; }}"
    # no line break inside ranges such as 0.66–0.82 (word joiner around the dash)
    body = [re.sub(r"(?<=\d)–(?=\d)", "\u2060–\u2060", b) for b in body]
if compact:
    css += (" @page { margin: 1.5cm; } body { line-height: 1.2; } p, ul, ol { margin: 2pt 0; }"
            " h2 { margin: 6pt 0 2pt; } img { max-width: 90%; display: block; margin: 0 auto; }")
# keep every heading together with the block that follows it (no orphan headings at page bottom)
grouped, k = [], 0
while k < len(body):
    if body[k].startswith(("<h1", "<h2", "<h3")) and k + 1 < len(body):
        grouped.append(f'<div class="keep">{body[k]}{body[k+1]}</div>'); k += 2
    else:
        grouped.append(body[k]); k += 1
css += " .keep { break-inside: avoid; page-break-inside: avoid; } h1,h2,h3 { break-after: avoid; }"
out.write_text(f"<!doctype html><meta charset='utf-8'><style>{css}</style>" + "\n".join(grouped), encoding="utf-8")

subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", out.as_uri()], check=True, capture_output=True)
n_pages = len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))
print(f"saved {pdf.relative_to(ROOT)}: {n_pages} pages")
