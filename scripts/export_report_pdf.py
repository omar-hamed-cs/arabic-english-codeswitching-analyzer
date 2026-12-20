"""Export `docs/report.md` to an ACL / EMNLP-style academic PDF (`docs/report.pdf`).

Features:
  - Classic academic paper typography: Liberation Serif / Georgia body font with
    Noto Sans Arabic for connected Arabic script, centered title/author/affiliation
    block, indented Abstract, and Booktabs-style tables (crisp top/mid/bottom rules,
    zero vertical gridlines, bold column winners).
  - Renders every ```mermaid fenced diagram to a crisp 3x-DPI PNG image using
    headless Chromium + Mermaid.js (zero raw Mermaid code blocks in the PDF).
  - Embeds all referenced PNG figures cleanly with captions and 2-column grids
    for confusion matrices.
  - Formats inline LaTeX math (`$\\kappa$`, `$\\alpha$`, etc.) cleanly.
  - Adds subtle running academic header and page-numbered footer.

Usage:
  python3 scripts/export_report_pdf.py
"""

from __future__ import annotations

import argparse
import base64
import html
import os
import re
from pathlib import Path
from typing import List, Optional

import markdown
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MERMAID_CDN_URL = "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"


def _find_local_mermaid_js(explicit_path: Optional[Path] = None) -> Optional[Path]:
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_path = os.environ.get("MERMAID_JS_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(PROJECT_ROOT / "node_modules" / "mermaid" / "dist" / "mermaid.min.js")
    for c in candidates:
        if c.exists():
            return c
    return None


def _launch_browser(p):
    for chrome_path in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
        if Path(chrome_path).exists():
            return p.chromium.launch(executable_path=chrome_path, args=["--no-sandbox", "--disable-gpu"])
    return p.chromium.launch(args=["--no-sandbox"])


def render_mermaid_blocks_to_pngs(
    mermaid_codes: List[str],
    mermaid_js_path: Optional[Path] = None,
) -> List[bytes]:
    """Render each Mermaid diagram string to a crisp high-DPI PNG bytes buffer."""
    if not mermaid_codes:
        return []

    local_js = _find_local_mermaid_js(mermaid_js_path)

    png_buffers: List[bytes] = []
    with sync_playwright() as p:
        browser = _launch_browser(p)
        context = browser.new_context(viewport={"width": 1600, "height": 1000}, device_scale_factor=3)
        page = context.new_page()
        page.set_content(
            """<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body {
    margin: 0;
    padding: 24px;
    background: #ffffff;
    font-family: "Liberation Sans", "Noto Sans", "Noto Sans Arabic", sans-serif;
  }
  #diagram-box {
    display: inline-block;
    padding: 14px 18px;
    background: #ffffff;
  }
</style>
</head>
<body><div id="diagram-box"></div></body>
</html>""",
            wait_until="load",
        )
        if local_js is not None:
            page.add_script_tag(path=str(local_js))
        else:
            page.add_script_tag(url=MERMAID_CDN_URL)

        page.evaluate(
            """() => {
                mermaid.initialize({
                    startOnLoad: false,
                    theme: "default",
                    securityLevel: "loose",
                    flowchart: { useMaxWidth: false, htmlLabels: true, curve: "basis" },
                    themeVariables: {
                        fontFamily: "Liberation Sans, Noto Sans, Noto Sans Arabic, sans-serif",
                        primaryColor: "#f8fafc",
                        primaryBorderColor: "#334155",
                        primaryTextColor: "#0f172a",
                        lineColor: "#475569",
                        secondaryColor: "#f1f5f9",
                        tertiaryColor: "#ffffff"
                    }
                });
            }"""
        )

        for idx, code in enumerate(mermaid_codes):
            svg_markup = page.evaluate(
                """async ([id, graphCode]) => {
                    const { svg } = await mermaid.render(id, graphCode);
                    document.getElementById("diagram-box").innerHTML = svg;
                    return svg;
                }""",
                [f"mermaid_diag_{idx}", code.strip()],
            )
            if not svg_markup or "<svg" not in svg_markup:
                raise RuntimeError(f"Mermaid failed to produce SVG for diagram #{idx}")
            page.wait_for_timeout(150)
            box_el = page.locator("#diagram-box").first
            png_bytes = box_el.screenshot(type="png")
            png_buffers.append(png_bytes)
        browser.close()
    return png_buffers


def _replace_inline_latex(text: str) -> str:
    """Convert lightweight inline LaTeX math expressions to crisp styled HTML symbols."""
    replacements = {
        r"\kappa": "&kappa;",
        r"\alpha": "&alpha;",
        r"\Delta": "&Delta;",
        r"\ge": "&ge;",
        r"\le": "&le;",
        r"\to": "&rarr;",
        r"\rightarrow": "&rarr;",
        r"\times": "&times;",
        r"\in": "&isin;",
        r"\odot": "&odot;",
        r"\nabla": "&nabla;",
        r"\|": "&#8214;",
        r"\text{LayerNorm}": "LayerNorm",
    }

    def _sub(match: re.Match[str]) -> str:
        inner = match.group(1)
        for k, v in replacements.items():
            inner = inner.replace(k, v)
        inner = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", inner)
        inner = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", inner)
        inner = re.sub(r"\\\{", "{", inner)
        inner = re.sub(r"\\\}", "}", inner)
        return f'<span class="math-inline">{inner}</span>'

    return re.sub(r"\$([^$\n]+?)\$", _sub, text)


def _embed_figures_and_mermaid(md_text: str, report_dir: Path, mermaid_js_path: Optional[Path] = None) -> str:
    """Replace Mermaid blocks and markdown image links with clean base64 HTML figures."""
    mermaid_pattern = re.compile(r"```mermaid\s*\n(.*?)\n```", re.DOTALL)
    mermaid_codes = mermaid_pattern.findall(md_text)
    mermaid_pngs = render_mermaid_blocks_to_pngs(mermaid_codes, mermaid_js_path=mermaid_js_path)

    diagram_captions = [
        "Figure 3: Model 1 — From-Scratch PyTorch Transformer Architecture (Manual Pre-LN Encoder–Decoder + Optional Char-CNN/BiLSTM LID Head).",
        "Figure 4: Model 3 — Shared-Encoder Joint Multitask Architecture (MARBERTv2 / XLM-RoBERTa-large with Dual LID & Sentiment Heads).",
    ]

    m_idx = 0

    def _mermaid_sub(_match: re.Match[str]) -> str:
        nonlocal m_idx
        b64 = base64.b64encode(mermaid_pngs[m_idx]).decode("ascii")
        cap = diagram_captions[m_idx] if m_idx < len(diagram_captions) else f"Figure: Architecture Diagram {m_idx + 1}"
        m_idx += 1
        return (
            f'\n<figure class="diagram-figure">\n'
            f'  <img src="data:image/png;base64,{b64}" alt="{html.escape(cap)}" />\n'
            f'  <figcaption>{html.escape(cap)}</figcaption>\n'
            f'</figure>\n'
        )

    processed = mermaid_pattern.sub(_mermaid_sub, md_text)

    img_pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

    def _img_sub(match: re.Match[str]) -> str:
        alt = match.group(1).strip()
        rel = match.group(2).strip()
        img_path = (report_dir / rel).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Embedded report image not found: {rel} -> {img_path}")
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        cls = "plot-figure"
        if img_path.name.startswith("cm_"):
            cls = "grid-item-figure"
        elif img_path.name.startswith("loss_"):
            cls = "loss-figure"
        return (
            f'<figure class="{cls}">'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}" />'
            f'<figcaption>{html.escape(alt)}</figcaption>'
            f'</figure>'
        )

    processed = img_pattern.sub(_img_sub, processed)
    return processed


def _normalize_markdown_lists(md_text: str) -> str:
    """Ensure GFM-style lists parse cleanly in Python-Markdown."""
    lines = md_text.splitlines()
    out: List[str] = []
    list_item_re = re.compile(r"^(\s*)(?:[-*+]|\d+\.)\s+")
    for line in lines:
        m = list_item_re.match(line)
        if m:
            indent = len(m.group(1))
            prev = out[-1] if out else ""
            prev_m = list_item_re.match(prev)
            prev_indent = len(prev_m.group(1)) if prev_m else 0
            if indent == 0 and prev.strip() != "" and (not prev_m or prev_indent > 0):
                out.append("")
            if 1 <= indent <= 3:
                if prev.strip() != "" and not prev.startswith("    "):
                    out.append("")
                line = "    " + line.lstrip()
            elif 4 <= indent <= 6:
                line = "    " + line.lstrip()
        out.append(line)
    return "\n".join(out)


def _format_academic_blocks(html_body: str) -> str:
    """Style the ACL/EMNLP centered title/author block, Abstract box, captions, and 2-col CM grids."""
    # Unwrap <p> around standalone <figure>
    html_body = re.sub(r"<p>\s*(<figure\b.*?</figure>)\s*</p>", r"\1", html_body, flags=re.DOTALL)

    # Wrap centered title + paper header block
    header_re = re.compile(
        r"(<h1>.*?</h1>)\s*<!-- PAPER_HEADER_START -->(.*?)<!-- PAPER_HEADER_END -->",
        re.DOTALL,
    )
    html_body = header_re.sub(
        r'<header class="paper-title-block">\1<div class="paper-authors">\2</div></header>',
        html_body,
    )

    # Wrap Abstract section into classic indented ACL abstract box
    abs_re = re.compile(
        r"<h2>Abstract</h2>\s*(<p>.*?</p>)\s*<hr\s*/?>",
        re.DOTALL,
    )
    html_body = abs_re.sub(
        r'<section class="abstract-box"><div class="abstract-title">Abstract</div>\1</section>',
        html_body,
    )

    # Style italic Table captions (`<p><em>Table N: ...</em></p>`) cleanly
    html_body = re.sub(
        r"<p><em>(Table \d+:.*?)</em></p>",
        r'<p class="table-caption">\1</p>',
        html_body,
        flags=re.DOTALL,
    )

    # Group consecutive confusion matrices into crisp 2-column grids
    run_re = re.compile(
        r'(<figure class="grid-item-figure">.*?</figure>(?:\s*<figure class="grid-item-figure">.*?</figure>)+)',
        re.DOTALL,
    )
    html_body = run_re.sub(r'<div class="figure-grid">\1</div>', html_body)
    return html_body


def build_report_pdf(
    report_md_path: Path,
    output_pdf_path: Path,
    mermaid_js_path: Optional[Path] = None,
) -> Path:
    raw_md = report_md_path.read_text(encoding="utf-8")
    cleaned_md = re.sub(r"<!--\s*(?:END_)?AUTO_BLOCK:[A-Z0-9_]+\s*-->\n?", "", raw_md)
    cleaned_md = _embed_figures_and_mermaid(cleaned_md, report_md_path.parent, mermaid_js_path=mermaid_js_path)
    cleaned_md = _replace_inline_latex(cleaned_md)
    cleaned_md = _normalize_markdown_lists(cleaned_md)

    html_body = markdown.markdown(
        cleaned_md,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    html_body = _format_academic_blocks(html_body)

    full_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Cross-Lingual Code-Switching Analyzer — ACL/EMNLP Research Report</title>
<style>
  @page {{
    size: A4;
    margin: 19mm 17mm 19mm 17mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Liberation Serif", Georgia, "DejaVu Serif", "Noto Sans Arabic", serif;
    font-size: 9.8pt;
    line-height: 1.48;
    color: #111827;
    margin: 0;
    padding: 0;
  }}

  /* Centered ACL / EMNLP Paper Title & Author Block */
  header.paper-title-block {{
    text-align: center;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid #cbd5e1;
  }}
  header.paper-title-block h1 {{
    font-size: 15.5pt;
    line-height: 1.28;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 9px 0;
    border: none;
    padding: 0;
  }}
  header.paper-title-block .paper-authors p {{
    text-align: center;
    font-size: 9.1pt;
    line-height: 1.5;
    margin: 0;
    color: #1f2937;
  }}
  header.paper-title-block a {{
    color: #1e3a8a;
    text-decoration: none;
    font-family: "Noto Sans Mono", monospace;
    font-size: 8.2pt;
  }}

  /* Indented Academic Abstract */
  section.abstract-box {{
    margin: 10px 18px 16px 18px;
    padding: 10px 14px;
    background: #fafafa;
    border-top: 1px solid #94a3b8;
    border-bottom: 1px solid #94a3b8;
    font-size: 9.1pt;
    line-height: 1.45;
    break-inside: avoid;
  }}
  .abstract-title {{
    text-align: center;
    font-weight: 700;
    font-size: 10pt;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 5px;
    color: #0f172a;
  }}
  section.abstract-box p {{
    margin: 0;
    text-align: justify;
  }}

  /* Academic Section Headings */
  h2 {{
    font-size: 11.8pt;
    font-weight: 700;
    color: #0f172a;
    margin-top: 16px;
    margin-bottom: 6px;
    padding-bottom: 2px;
    border-bottom: 0.6pt solid #94a3b8;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.3pt;
    font-weight: 700;
    color: #1e293b;
    margin-top: 11px;
    margin-bottom: 4px;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 7.5px 0;
    text-align: justify;
    hyphens: auto;
  }}
  ul, ol {{
    margin: 4px 0 8px 0;
    padding-left: 19px;
  }}
  li {{
    margin-bottom: 3.5px;
    text-align: justify;
  }}
  a {{
    color: #1e3a8a;
    text-decoration: none;
  }}
  hr {{
    border: none;
    border-top: 0.5pt solid #cbd5e1;
    margin: 12px 0;
  }}
  code {{
    font-family: "Noto Sans Mono", "Noto Sans Arabic", "Liberation Mono", monospace;
    font-size: 8.1pt;
    background: #f3f4f6;
    color: #111827;
    padding: 0.5px 3.5px;
    border-radius: 2px;
    word-break: break-word;
    unicode-bidi: isolate;
  }}
  blockquote {{
    margin: 8px 14px;
    padding: 6px 12px;
    background: #f9fafb;
    border-left: 2.5px solid #475569;
    font-size: 9.2pt;
    color: #1f2937;
    break-inside: avoid;
  }}

  /* Booktabs-Style Academic Tables (top/mid/bottom rules, NO vertical gridlines, NO loud blue header) */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0 5px 0;
    font-family: "Liberation Sans", "Noto Sans", "Noto Sans Arabic", sans-serif;
    font-size: 7.9pt;
    line-height: 1.34;
    border-top: 1.4pt solid #0f172a;
    border-bottom: 1.4pt solid #0f172a;
  }}
  thead {{
    display: table-header-group;
  }}
  thead tr {{
    border-bottom: 0.85pt solid #0f172a;
  }}
  tr {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  th {{
    background: transparent;
    color: #0f172a;
    font-weight: 700;
    padding: 5px 5.5px;
    border: none;
    text-align: left;
    vertical-align: bottom;
  }}
  td {{
    padding: 4px 5.5px;
    border: none;
    border-bottom: 0.35pt solid #e5e7eb;
    vertical-align: top;
    color: #111827;
  }}
  tbody tr:last-child td {{
    border-bottom: none;
  }}
  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  p.table-caption {{
    font-family: "Liberation Serif", Georgia, "Noto Sans Arabic", serif;
    font-size: 8.4pt;
    color: #374151;
    font-style: italic;
    margin: 3px 0 11px 0;
    text-align: left;
    line-height: 1.35;
    break-before: avoid;
    page-break-before: avoid;
  }}

  .math-inline {{
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
    font-style: italic;
  }}

  /* Academic Figures */
  figure {{
    margin: 8px auto 11px auto;
    padding: 6px;
    background: #ffffff;
    border: 0.5pt solid #e2e8f0;
    border-radius: 3px;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.plot-figure img {{
    max-width: 95%;
    max-height: 280px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.loss-figure img {{
    max-width: 90%;
    max-height: 195px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.diagram-figure img {{
    max-width: 97%;
    max-height: 315px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .figure-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 9px;
    margin: 8px 0 11px 0;
  }}
  .figure-grid figure.grid-item-figure {{
    margin: 0;
    padding: 5px;
  }}
  .figure-grid figure.grid-item-figure img {{
    width: 100%;
    max-height: 215px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  figcaption {{
    margin-top: 4px;
    font-family: "Liberation Serif", Georgia, "Noto Sans Arabic", serif;
    font-size: 8.2pt;
    color: #374151;
    font-style: italic;
    line-height: 1.32;
  }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = _launch_browser(p)
        page = browser.new_page()
        page.set_content(full_html, wait_until="load")
        page.wait_for_timeout(400)
        page.pdf(
            path=str(output_pdf_path),
            format="A4",
            print_background=True,
            display_header_footer=True,
            margin={"top": "19mm", "bottom": "19mm", "left": "17mm", "right": "17mm"},
            header_template=(
                '<div style="width:100%;font-size:7.4pt;color:#64748b;padding:0 17mm;'
                'display:flex;justify-content:space-between;font-family:Liberation Serif,Georgia,serif;font-style:italic;">'
                '<span>Cross-Lingual Code-Switching Analyzer (Arabic–Franco–English)</span>'
                '<span>Alexandria National University — NLP Final Project</span>'
                '</div>'
            ),
            footer_template=(
                '<div style="width:100%;font-size:7.4pt;color:#64748b;padding:0 17mm;'
                'display:flex;justify-content:space-between;font-family:Liberation Serif,Georgia,serif;">'
                '<span>github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer</span>'
                '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span>'
                '</div>'
            ),
        )
        browser.close()
    return output_pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export docs/report.md to ACL/EMNLP-style docs/report.pdf")
    parser.add_argument("--input", default="docs/report.md", help="Path to source Markdown report")
    parser.add_argument("--output", default="docs/report.pdf", help="Path to destination PDF")
    parser.add_argument("--mermaid-js", default=None, help="Optional local path to mermaid.min.js")
    args = parser.parse_args()

    out = build_report_pdf(
        report_md_path=Path(args.input),
        output_pdf_path=Path(args.output),
        mermaid_js_path=Path(args.mermaid_js) if args.mermaid_js else None,
    )
    print(f"Exported ACL/EMNLP PDF report to: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
