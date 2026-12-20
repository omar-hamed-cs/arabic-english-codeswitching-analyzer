"""Export `docs/report.md` to an IEEE two-column research paper PDF (`docs/report.pdf`).

Features:
  - Authentic IEEE two-column layout (`US Letter`, balanced margins, 9.5pt serif
    body text in Liberation Serif / Times / Noto Sans Arabic, justified prose,
    clean 0.24in column gutter).
  - Full-width (`column-span: all`) centered IEEE title block with all 5 authors,
    Student IDs, Alexandria National University affiliation, and GitHub link.
  - Inline bold-italic `Abstract—` and `Index Terms—` at the top of Column 1.
  - Centered IEEE small-caps Roman-numeral section headings (`I. INTRODUCTION`),
    italic flush-left subsections (`A. ...`), hanging-indent `[1]` IEEE
    references, centered `TABLE I`–`TABLE XI` captions ABOVE Booktabs tables,
    and sequential `Fig. 1.`–`Fig. 15.` captions BELOW figures.
  - Wide multi-column tables and wide figures/2-up grids span both columns
    (`column-span: all`) while compact single-column plots flow naturally inside
    individual columns.
  - Renders every ```mermaid fenced diagram to a crisp 3x-DPI PNG image using
    headless Chromium + Mermaid.js (zero raw Mermaid code blocks in the PDF).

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
    padding: 20px;
    background: #ffffff;
    font-family: "Liberation Sans", "Noto Sans", "Noto Sans Arabic", sans-serif;
  }
  #diagram-box {
    display: inline-block;
    padding: 12px 16px;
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
                        primaryBorderColor: "#1e293b",
                        primaryTextColor: "#0f172a",
                        lineColor: "#334155",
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
    """Replace Mermaid blocks and markdown images with sequential IEEE `Fig. N.` figures."""
    mermaid_pattern = re.compile(r"```mermaid\s*\n(.*?)\n```", re.DOTALL)
    mermaid_codes = mermaid_pattern.findall(md_text)
    mermaid_pngs = render_mermaid_blocks_to_pngs(mermaid_codes, mermaid_js_path=mermaid_js_path)

    diagram_meta = [
        (
            "Model 1 — From-Scratch PyTorch Transformer Architecture (Manual Pre-LN Encoder–Decoder + Optional Char-CNN/BiLSTM LID Head).",
            "ieee-figure diagram-wide span-all",
        ),
        (
            "Model 3 — Shared-Encoder Joint Multitask Architecture (MARBERTv2 / XLM-RoBERTa-large with Dual LID & Sentiment Heads).",
            "ieee-figure diagram-col",
        ),
    ]

    # Walk Mermaid blocks AND image links in exact document order so Fig. 1..N are strictly sequential!
    combined_pattern = re.compile(r"```mermaid\s*\n(.*?)\n```|!\[([^\]]*)\]\(([^)]+)\)", re.DOTALL)
    fig_num = 0
    m_idx = 0

    def _replace_any(match: re.Match[str]) -> str:
        nonlocal fig_num, m_idx
        fig_num += 1
        if match.group(1) is not None:
            b64 = base64.b64encode(mermaid_pngs[m_idx]).decode("ascii")
            cap_body, cls = (
                diagram_meta[m_idx]
                if m_idx < len(diagram_meta)
                else (f"Architecture Diagram {m_idx + 1}.", "ieee-figure diagram-wide span-all")
            )
            m_idx += 1
            caption = f"Fig. {fig_num}. {cap_body}"
            return (
                f'\n<figure class="{cls}">'
                f'<img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}" />'
                f'<figcaption>{html.escape(caption)}</figcaption>'
                f'</figure>\n'
            )

        alt = match.group(2).strip()
        rel = match.group(3).strip()
        img_path = (report_dir / rel).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Embedded report image not found: {rel} -> {img_path}")
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        name = img_path.name
        if name.startswith("cm_"):
            cls = "ieee-figure grid-cm-item"
        elif name.startswith("loss_"):
            cls = "ieee-figure grid-loss-item"
        elif name in ("eda_distributions.png", "robustness_degradation.png"):
            cls = "ieee-figure plot-wide span-all"
        else:
            cls = "ieee-figure plot-col"

        cap_body = alt if alt.endswith(".") else f"{alt}."
        caption = f"Fig. {fig_num}. {cap_body}"
        return (
            f'\n<figure class="{cls}">'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}" />'
            f'<figcaption>{html.escape(caption)}</figcaption>'
            f'</figure>\n'
        )

    return combined_pattern.sub(_replace_any, md_text)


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


def _format_ieee_blocks(html_body: str) -> str:
    """Transform parsed Markdown HTML into authentic IEEE two-column direct-child blocks."""
    # Unwrap <p> around standalone <figure>
    html_body = re.sub(r"<p>\s*(<figure\b.*?</figure>)\s*</p>", r"\1", html_body, flags=re.DOTALL)

    # 1. Full-width centered IEEE Title + Author + Affiliation Header
    header_re = re.compile(
        r"(<h1>.*?</h1>)\s*<!-- PAPER_HEADER_START -->(.*?)<!-- PAPER_HEADER_END -->",
        re.DOTALL,
    )

    def _build_header(match: re.Match[str]) -> str:
        h1_html = match.group(1)
        authors_raw = match.group(2).strip()
        # Format 5-author line into 2 balanced centered rows for IEEE polish
        authors_raw = authors_raw.replace(
            ", <strong>Mohamed Elsayed Mohamed Ahmed</strong>",
            "<br /><strong>Mohamed Elsayed Mohamed Ahmed</strong>",
        )
        return (
            f'<header class="ieee-title-block span-all">\n'
            f'  {h1_html}\n'
            f'  <div class="ieee-authors">{authors_raw}</div>\n'
            f'</header>'
        )

    html_body = header_re.sub(_build_header, html_body)

    # 2. Inline IEEE Abstract— + Index Terms— at top of Column 1
    abs_re = re.compile(
        r"<h2>Abstract</h2>\s*<p>(.*?)</p>\s*<p><strong>Index Terms—</strong>\s*(.*?)</p>",
        re.DOTALL,
    )
    html_body = abs_re.sub(
        r'<p class="ieee-abstract"><span class="ieee-lead">Abstract—</span>\1</p>\n'
        r'<p class="ieee-keywords"><span class="ieee-lead">Index Terms—</span>\2</p>',
        html_body,
    )

    # 3. Wrap IEEE Table Captions ABOVE Tables (`*TABLE I: ...*` followed by `<table>`)
    #    Every table wrapper is a direct child with `span-all` so wide tables span both columns cleanly.
    table_re = re.compile(
        r"<p><em>(TABLE [IVXLCDM]+):\s*(.*?)</em></p>\s*(<table>.*?</table>)",
        re.DOTALL,
    )

    def _wrap_table(match: re.Match[str]) -> str:
        t_label = match.group(1).strip()
        t_title = match.group(2).strip().rstrip(".")
        t_html = match.group(3)
        return (
            f'<div class="ieee-table-wrap span-all">\n'
            f'  <div class="ieee-table-label">{t_label}</div>\n'
            f'  <div class="ieee-table-title">{t_title}</div>\n'
            f'  {t_html}\n'
            f'</div>'
        )

    html_body = table_re.sub(_wrap_table, html_body)

    # 4. Pair consecutive loss-curve figures into 2-up full-width rows (3 clean rows of 2)
    loss_pair_re = re.compile(
        r'(<figure class="ieee-figure grid-loss-item">.*?</figure>)\s*(<figure class="ieee-figure grid-loss-item">.*?</figure>)',
        re.DOTALL,
    )
    html_body = loss_pair_re.sub(r'<div class="ieee-fig-grid loss-grid span-all">\1\2</div>', html_body)

    # 5. Pair consecutive confusion matrices into 2-up full-width rows (2 clean rows of 2)
    cm_pair_re = re.compile(
        r'(<figure class="ieee-figure grid-cm-item">.*?</figure>)\s*(<figure class="ieee-figure grid-cm-item">.*?</figure>)',
        re.DOTALL,
    )
    html_body = cm_pair_re.sub(r'<div class="ieee-fig-grid cm-grid span-all">\1\2</div>', html_body)

    # 6. Style IEEE References `<ol>` with bracketed `[1]` hanging indents
    refs_re = re.compile(r"(<h2>References</h2>\s*)<ol>(.*?)</ol>", re.DOTALL)
    html_body = refs_re.sub(r'\1<ol class="ieee-refs">\2</ol>', html_body)

    # 7. Span Appendix A heading + 1-line intro so XI + References balance cleanly above Appendix A + Table XI
    app_re = re.compile(r"(<h2>Appendix A:.*?</h2>)\s*(<p>.*?</p>)", re.DOTALL)
    html_body = app_re.sub(
        r'<div class="ieee-appendix-head span-all">\1\2</div>',
        html_body,
    )

    # 8. Strip standalone `<hr />` dividers (IEEE style uses clean typography/spacing)
    html_body = re.sub(r"<hr\s*/?>", "", html_body)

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
    html_body = _format_ieee_blocks(html_body)

    full_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Cross-Lingual Code-Switching Analyzer — IEEE Research Paper</title>
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.60in 0.78in 0.60in;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Liberation Serif", "Times New Roman", "Noto Serif", "DejaVu Serif", "Noto Sans Arabic", Georgia, serif;
    font-size: 9.5pt;
    line-height: 1.30;
    color: #0f172a;
    margin: 0;
    padding: 0;
  }}

  /* IEEE Two-Column Flow Container */
  .ieee-body {{
    column-count: 2;
    column-gap: 0.24in;
    column-fill: balance;
  }}
  .span-all {{
    column-span: all;
  }}

  /* Full-Width Centered IEEE Title & Author Block */
  header.ieee-title-block {{
    text-align: center;
    margin: 0 0 12px 0;
    padding: 0 10px 9px 10px;
    border-bottom: 0.75pt solid #cbd5e1;
  }}
  header.ieee-title-block h1 {{
    font-size: 18pt;
    line-height: 1.20;
    font-weight: 700;
    color: #000000;
    margin: 0 0 9px 0;
    letter-spacing: -0.01em;
  }}
  header.ieee-title-block .ieee-authors p {{
    text-align: center;
    text-indent: 0;
    font-size: 9.2pt;
    line-height: 1.42;
    margin: 0;
    color: #111827;
  }}
  header.ieee-title-block a {{
    color: #1e3a8a;
    text-decoration: none;
    font-family: "Liberation Mono", "Noto Sans Mono", monospace;
    font-size: 7.9pt;
  }}

  /* IEEE Abstract & Index Terms (Column 1 Top) */
  p.ieee-abstract {{
    font-size: 8.8pt;
    line-height: 1.30;
    text-align: justify;
    text-indent: 0;
    margin: 0 0 6px 0;
    font-weight: 400;
    hyphens: auto;
  }}
  p.ieee-keywords {{
    font-size: 8.5pt;
    line-height: 1.28;
    text-align: justify;
    text-indent: 0;
    margin: 0 0 10px 0;
    color: #1f2937;
  }}
  span.ieee-lead {{
    font-weight: 700;
    font-style: italic;
    color: #000000;
  }}

  /* IEEE Roman-Numeral Centered Small-Caps Section Headings */
  h2 {{
    font-size: 10pt;
    font-weight: 700;
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #000000;
    margin: 13px 0 5px 0;
    padding: 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  /* IEEE Italic Flush-Left Subsections */
  h3 {{
    font-size: 9.5pt;
    font-weight: 700;
    font-style: italic;
    text-align: left;
    color: #111827;
    margin: 9px 0 3.5px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  .ieee-appendix-head {{
    margin: 8px 0 2px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  .ieee-appendix-head h2 {{
    margin: 6px 0 3px 0;
  }}
  .ieee-appendix-head p {{
    text-align: center;
    text-indent: 0;
    font-size: 8.6pt;
    margin: 0 0 4px 0;
    color: #374151;
  }}

  /* Justified IEEE Body Paragraphs */
  p {{
    margin: 0 0 5.5px 0;
    text-align: justify;
    text-indent: 0.14in;
    hyphens: auto;
  }}
  h2 + p, h3 + p, .span-all + p, figure + p {{
    text-indent: 0;
  }}

  ul, ol {{
    margin: 3px 0 6px 0;
    padding-left: 16px;
  }}
  li {{
    margin-bottom: 2.5px;
    text-align: justify;
  }}
  a {{
    color: #1e3a8a;
    text-decoration: none;
  }}
  code {{
    font-family: "Noto Sans Mono", "Noto Sans Arabic", "Liberation Mono", monospace;
    font-size: 7.4pt;
    background: #f3f4f6;
    color: #111827;
    padding: 0.2px 2.4px;
    border-radius: 2px;
    word-break: break-word;
    unicode-bidi: isolate;
  }}
  .math-inline {{
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
    font-style: italic;
  }}

  /* IEEE Booktabs Tables (Centered TABLE I Caption ABOVE Top Rule, Spanning Both Columns) */
  .ieee-table-wrap {{
    margin: 8px 0 10px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .ieee-table-label {{
    text-align: center;
    font-size: 8.4pt;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #000000;
    margin-bottom: 1.5px;
  }}
  .ieee-table-title {{
    text-align: center;
    font-size: 8.0pt;
    font-variant: small-caps;
    letter-spacing: 0.02em;
    color: #1f2937;
    margin-bottom: 4.5px;
    line-height: 1.25;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 0;
    font-family: "Liberation Sans", "Noto Sans", "Noto Sans Arabic", sans-serif;
    font-size: 7.4pt;
    line-height: 1.28;
    border-top: 1.35pt solid #000000;
    border-bottom: 1.35pt solid #000000;
  }}
  thead {{
    display: table-header-group;
  }}
  thead tr {{
    border-bottom: 0.8pt solid #000000;
  }}
  tr {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  th {{
    background: transparent;
    color: #000000;
    font-weight: 700;
    padding: 4px 4.5px;
    border: none;
    text-align: left;
    vertical-align: bottom;
  }}
  td {{
    padding: 3.2px 4.5px;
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

  /* IEEE Figures (Single-Column and Full-Width Spanned, Fig. N. Caption Below) */
  figure.ieee-figure {{
    margin: 7px 0 9px 0;
    padding: 4px;
    background: #ffffff;
    border: 0.45pt solid #e2e8f0;
    border-radius: 2px;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.plot-col img {{
    width: 100%;
    max-height: 195px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  figure.diagram-col img {{
    max-width: 96%;
    max-height: 280px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.plot-wide img {{
    max-width: 98%;
    max-height: 210px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.diagram-wide img {{
    max-width: 99%;
    max-height: 225px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}

  /* Full-Width 2-Up Figure Grids (Loss Curves & Confusion Matrices) */
  .ieee-fig-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 6px 0 8px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .ieee-fig-grid figure.ieee-figure {{
    margin: 0;
    padding: 4px;
  }}
  .loss-grid figure img {{
    width: 100%;
    max-height: 145px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  .cm-grid figure img {{
    width: 100%;
    max-height: 185px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  figcaption {{
    margin-top: 3.5px;
    font-family: "Liberation Serif", "Times New Roman", "Noto Sans Arabic", Georgia, serif;
    font-size: 7.9pt;
    color: #1f2937;
    font-style: normal;
    line-height: 1.24;
    text-align: center;
  }}

  /* IEEE Bracketed Hanging-Indent References */
  ol.ieee-refs {{
    list-style: none;
    counter-reset: ref-counter;
    padding-left: 0;
    margin: 4px 0 8px 0;
  }}
  ol.ieee-refs li {{
    counter-increment: ref-counter;
    position: relative;
    padding-left: 19px;
    margin-bottom: 3.8px;
    font-size: 8.1pt;
    line-height: 1.28;
    text-align: justify;
    hyphens: auto;
  }}
  ol.ieee-refs li::before {{
    content: "[" counter(ref-counter) "]";
    position: absolute;
    left: 0;
    top: 0;
    color: #000000;
  }}
</style>
</head>
<body>
<main class="ieee-body">
{html_body}
</main>
</body>
</html>"""

    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = _launch_browser(p)
        page = browser.new_page()
        page.set_content(full_html, wait_until="load")
        page.wait_for_timeout(450)
        page.pdf(
            path=str(output_pdf_path),
            format="Letter",
            print_background=True,
            display_header_footer=True,
            margin={"top": "0.72in", "bottom": "0.78in", "left": "0.60in", "right": "0.60in"},
            header_template=(
                '<div style="width:100%;font-size:7.3pt;color:#475569;padding:0 0.60in;'
                'display:flex;justify-content:space-between;font-family:Liberation Serif,Times New Roman,serif;font-style:italic;">'
                '<span>Cross-Lingual Code-Switching Analyzer (Arabic–Franco–English)</span>'
                '<span>Alexandria National University — NLP Final Project</span>'
                '</div>'
            ),
            footer_template=(
                '<div style="width:100%;font-size:7.3pt;color:#475569;padding:0 0.60in;'
                'display:flex;justify-content:space-between;font-family:Liberation Serif,Times New Roman,serif;">'
                '<span>https://github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer</span>'
                '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span>'
                '</div>'
            ),
        )
        browser.close()
    return output_pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export docs/report.md to IEEE two-column docs/report.pdf")
    parser.add_argument("--input", default="docs/report.md", help="Path to source Markdown report")
    parser.add_argument("--output", default="docs/report.pdf", help="Path to destination PDF")
    parser.add_argument("--mermaid-js", default=None, help="Optional local path to mermaid.min.js")
    args = parser.parse_args()

    out = build_report_pdf(
        report_md_path=Path(args.input),
        output_pdf_path=Path(args.output),
        mermaid_js_path=Path(args.mermaid_js) if args.mermaid_js else None,
    )
    print(f"Exported IEEE two-column PDF report to: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
