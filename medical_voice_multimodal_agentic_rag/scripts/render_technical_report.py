"""Render the Vietnamese technical report Markdown to print-ready HTML.

The renderer intentionally uses only the Python standard library so it can run
inside the repository's existing environment. Chrome/Edge performs the final
HTML-to-PDF conversion with native Unicode font support.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path


def inline(text: str) -> str:
    value = html.escape(text, quote=False)
    value = re.sub(r"`([^`]+)`", r"<code>\1</code>", value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", value)
    value = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", value)
    value = re.sub(
        r"(https?://[^\s<]+)",
        lambda match: f'<a href="{match.group(1)}">{match.group(1)}</a>',
        value,
    )
    return value


def slugify(text: str, used: set[str]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"
    base = slug
    number = 2
    while slug in used:
        slug = f"{base}-{number}"
        number += 1
    used.add(slug)
    return slug


def parse_table(lines: list[str], start: int) -> tuple[str, int] | None:
    if start + 1 >= len(lines) or "|" not in lines[start]:
        return None
    separator = lines[start + 1].strip()
    if not re.match(r"^\|?\s*:?-{3,}", separator):
        return None

    rows: list[list[str]] = []
    index = start
    while index < len(lines) and "|" in lines[index] and lines[index].strip():
        cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
        rows.append(cells)
        index += 1
    if len(rows) < 2:
        return None

    header = rows[0]
    body = rows[2:]
    parts = ["<table><thead><tr>"]
    parts.extend(f"<th>{inline(cell)}</th>" for cell in header)
    parts.append("</tr></thead><tbody>")
    for row in body:
        parts.append("<tr>")
        parts.extend(f"<td>{inline(cell)}</td>" for cell in row)
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts), index


def markdown_to_html(markdown: str) -> tuple[str, list[tuple[int, str, str]]]:
    lines = markdown.replace("\r\n", "\n").split("\n")
    output: list[str] = []
    headings: list[tuple[int, str, str]] = []
    used_slugs: set[str] = set()
    paragraph: list[str] = []
    list_type: str | None = None
    in_code = False
    code_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            output.append(f"<p>{inline(' '.join(paragraph))}</p>")
            paragraph.clear()

    def close_list() -> None:
        nonlocal list_type
        if list_type:
            output.append(f"</{list_type}>")
            list_type = None

    index = 0
    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            close_list()
            if in_code:
                output.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
                code_lines.clear()
                in_code = False
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(raw)
            index += 1
            continue

        if stripped == "<!-- pagebreak -->":
            flush_paragraph()
            close_list()
            output.append('<div class="page-break"></div>')
            index += 1
            continue

        table = parse_table(lines, index)
        if table:
            flush_paragraph()
            close_list()
            table_html, index = table
            output.append(table_html)
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading_match:
            flush_paragraph()
            close_list()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            slug = slugify(title, used_slugs)
            headings.append((level, title, slug))
            output.append(f'<h{level} id="{slug}">{inline(title)}</h{level}>')
            index += 1
            continue

        quote_match = re.match(r"^>\s?(.*)$", stripped)
        if quote_match:
            flush_paragraph()
            close_list()
            output.append(f"<blockquote>{inline(quote_match.group(1))}</blockquote>")
            index += 1
            continue

        bullet_match = re.match(r"^[-*]\s+(.+)$", stripped)
        ordered_match = re.match(r"^\d+[.)]\s+(.+)$", stripped)
        if bullet_match or ordered_match:
            flush_paragraph()
            desired = "ul" if bullet_match else "ol"
            if list_type != desired:
                close_list()
                list_type = desired
                output.append(f"<{desired}>")
            item = bullet_match.group(1) if bullet_match else ordered_match.group(1)
            output.append(f"<li>{inline(item)}</li>")
            index += 1
            continue

        if stripped == "---":
            flush_paragraph()
            close_list()
            output.append("<hr>")
            index += 1
            continue

        if not stripped:
            flush_paragraph()
            close_list()
        else:
            paragraph.append(stripped)
        index += 1

    flush_paragraph()
    close_list()
    return "\n".join(output), headings


CSS = r"""
@page { size: A4; margin: 18mm 16mm 18mm 18mm; }
* { box-sizing: border-box; }
html { font-family: Arial, "Segoe UI", sans-serif; color: #172033; font-size: 10.5pt; line-height: 1.52; }
body { margin: 0; background: white; }
.cover { height: 258mm; display: flex; flex-direction: column; justify-content: center; padding: 20mm 14mm; page-break-after: always; position: relative; overflow: hidden; }
.cover::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 12mm; background: linear-gradient(90deg, #075985, #0891b2, #0f766e); }
.cover::after { content: ""; position: absolute; width: 150mm; height: 150mm; right: -65mm; bottom: -55mm; border-radius: 50%; background: #e0f2fe; z-index: 0; }
.cover > * { position: relative; z-index: 1; }
.cover .kicker { color: #0e7490; text-transform: uppercase; letter-spacing: .14em; font-size: 10pt; font-weight: 700; margin-bottom: 10mm; }
.cover h1 { color: #0c4a6e; font-size: 28pt; line-height: 1.14; border: 0; margin: 0 0 7mm; padding: 0; }
.cover h2 { font-size: 18pt; color: #0f766e; margin: 0 0 14mm; border: 0; }
.cover .meta { border-left: 4px solid #0891b2; padding-left: 6mm; color: #475569; font-size: 11pt; }
.cover .notice { margin-top: 18mm; max-width: 150mm; padding: 5mm; border-radius: 4mm; background: #f0fdfa; border: 1px solid #99f6e4; color: #115e59; }
.cover .brand { margin-top: auto; font-weight: 700; color: #0c4a6e; }
.toc { page-break-after: always; }
.toc h1 { margin-top: 0; }
.toc ol { list-style: none; padding: 0; columns: 2; column-gap: 12mm; }
.toc li { break-inside: avoid; margin: 0 0 2.4mm; font-size: 9.5pt; }
.toc a { text-decoration: none; color: #334155; }
main > h1:first-child, main > h2:first-of-type { display: none; }
h1, h2, h3, h4 { color: #0c4a6e; line-height: 1.25; break-after: avoid-page; }
h1 { font-size: 23pt; margin: 0 0 8mm; border-bottom: 2px solid #0e7490; padding-bottom: 3mm; }
h2 { font-size: 17pt; margin: 10mm 0 4mm; border-bottom: 1px solid #bae6fd; padding-bottom: 2mm; }
h3 { font-size: 13pt; margin: 7mm 0 2.5mm; color: #0f766e; }
h4 { font-size: 11pt; margin: 5mm 0 2mm; }
p { margin: 0 0 3.2mm; text-align: justify; orphans: 3; widows: 3; }
ul, ol { margin: 2mm 0 4mm 6mm; padding-left: 5mm; }
li { margin-bottom: 1.4mm; }
blockquote { margin: 5mm 0; padding: 4mm 5mm; border-left: 4px solid #f59e0b; background: #fffbeb; color: #78350f; border-radius: 0 2mm 2mm 0; }
code { font-family: Consolas, "Courier New", monospace; background: #f1f5f9; padding: .2mm 1mm; border-radius: 1mm; font-size: 9pt; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #0f172a; color: #e2e8f0; padding: 4mm; border-radius: 2.5mm; font-size: 8.6pt; line-height: 1.4; break-inside: avoid-page; }
pre code { background: transparent; padding: 0; color: inherit; }
table { width: 100%; border-collapse: collapse; margin: 4mm 0 6mm; font-size: 8.7pt; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #0e7490; color: white; text-align: left; font-weight: 700; padding: 2.4mm; border: 1px solid #0e7490; }
td { vertical-align: top; padding: 2.2mm; border: 1px solid #cbd5e1; }
tbody tr:nth-child(even) { background: #f8fafc; }
a { color: #0369a1; text-decoration: underline; overflow-wrap: anywhere; }
hr { border: 0; border-top: 1px solid #cbd5e1; margin: 8mm 0; }
.page-break { page-break-before: always; }
.footer { position: fixed; bottom: -12mm; left: 0; right: 0; text-align: center; color: #64748b; font-size: 8pt; }
.footer::after { content: "Medical Voice Multimodal Agentic RAG — Báo cáo kỹ thuật"; }
@media screen { body { max-width: 210mm; margin: 0 auto; box-shadow: 0 0 20px #cbd5e1; padding: 16mm; } .cover { height: 250mm; } }
"""


def build_document(markdown: str) -> str:
    body, headings = markdown_to_html(markdown)
    toc_items = []
    for level, title, slug in headings:
        if level == 2 and re.match(r"^\d+\.", title):
            toc_items.append(f'<li><a href="#{slug}">{inline(title)}</a></li>')
    toc = "\n".join(toc_items)
    return f"""<!doctype html>
<html lang="vi">
<head><meta charset="utf-8"><title>Báo cáo kỹ thuật toàn bộ hệ thống Medical RAG</title><style>{CSS}</style></head>
<body>
<section class="cover">
  <div class="kicker">Báo cáo kiến trúc và triển khai</div>
  <h1>Medical Voice Multimodal Agentic RAG</h1>
  <h2>Toàn bộ kỹ thuật sử dụng trong dự án</h2>
  <div class="meta"><strong>Phiên bản 1.0</strong><br>Chốt số liệu: 13/07/2026<br>Ngôn ngữ: Tiếng Việt</div>
  <div class="notice">Tài liệu mô tả trung thực cả phần đã triển khai, phần đang ở local prototype, các provider chưa được kiểm thử live và các rủi ro dữ liệu còn mở.</div>
  <div class="brand">Medical HUST · Technical System Report</div>
</section>
<section class="toc"><h1>Mục lục</h1><ol>{toc}</ol></section>
<main>{body}</main>
<div class="footer"></div>
</body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    markdown = args.input.read_text(encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_document(markdown), encoding="utf-8")
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
