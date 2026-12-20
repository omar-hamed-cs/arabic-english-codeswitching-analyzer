"""Export `docs/report.md` to a modern single-column Technical Project Report PDF (`docs/report.pdf`).

Companion to `scripts/export_paper_pdf.py` (which exports `docs/paper.md` as an
IEEE two-column research paper to `docs/paper.pdf`).

Features:
  - Dedicated executive Cover Page (Alexandria National University banner, title,
    4-card KPI scorecard, 5-member Team Roster table, and hardware/repo metadata).
  - Modern single-column technical engineering layout (`A4`, crisp Liberation Sans
    + Noto Sans Arabic typography, navy section accent bars, highlighted callout
    boxes, dark terminal blocks for CLI runbooks, and slate-header tables).
  - Renders every ```mermaid fenced diagram to a crisp 3x-DPI PNG image using
    headless Chromium + Mermaid.js (zero raw Mermaid code blocks in the PDF).
  - Embeds all referenced PNG figures cleanly with sequential captions and 2-up
    grids for loss curves and confusion matrices.
  - Formats both inline and display LaTeX math cleanly without raw backslashes.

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
                        primaryColor: "#eff6ff",
                        primaryBorderColor: "#1e3a8a",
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


def _convert_latex_expr(inner: str) -> str:
    """Convert inline/display LaTeX expressions into clean styled HTML with zero raw backslashes."""
    s = inner.strip()
    # 1. Handle \text{...} first (non-italic upright)
    s = re.sub(r"\\text\{([^}]+)\}", r'<span class="math-text">\1</span>', s)
    # 2. Subscripts/superscripts with braces BEFORE \sqrt/\frac so nested d_{\text{model}} resolves cleanly
    s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    # 3. Symbols — ordered longest-key-first so \top, \rightarrow never collide with \to
    replacements = [
        (r"\rightarrow", "&rarr;"),
        (r"\qquad", "&emsp;&emsp;"),
        (r"\Sigma", "&Sigma;"),
        (r"\Delta", "&Delta;"),
        (r"\kappa", "&kappa;"),
        (r"\alpha", "&alpha;"),
        (r"\sigma", "&sigma;"),
        (r"\times", "&times;"),
        (r"\cdot", "&middot;"),
        (r"\odot", "&odot;"),
        (r"\nabla", "&nabla;"),
        (r"\quad", "&emsp;"),
        (r"\big(", "("),
        (r"\big)", ")"),
        (r"\Big(", "("),
        (r"\Big)", ")"),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\left[", "["),
        (r"\right]", "]"),
        (r"\sum", "&Sigma;"),
        (r"\sin", '<span class="math-text">sin</span>'),
        (r"\cos", '<span class="math-text">cos</span>'),
        (r"\top", "T"),
        (r"\ge", "&ge;"),
        (r"\le", "&le;"),
        (r"\to", "&rarr;"),
        (r"\in", "&isin;"),
        (r"\|", "&#8214;"),
        (r"\{", "{"),
        (r"\}", "}"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)
    # 4. Single-char subscripts & superscripts (e.g., d_k, K^T, L_2)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9T])", r"<sup>\1</sup>", s)
    # 5. Fractions and square roots (after inner braces have been resolved)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"&radic;(\1)", s)
    return s


def _replace_latex(text: str) -> str:
    """Convert display $$...$$ and inline $...$ LaTeX expressions to crisp HTML."""
    # Protect fenced code blocks so shell variables like $HOME aren't touched
    code_blocks: List[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        code_blocks.append(m.group(0))
        return f"@@CODE_BLOCK_{len(code_blocks) - 1}@@"

    text = re.sub(r"```.*?```", _stash_code, text, flags=re.DOTALL)

    # Display math $$...$$
    text = re.sub(
        r"\$\$(.*?)\$\$",
        lambda m: f'\n<div class="math-display">{_convert_latex_expr(m.group(1))}</div>\n',
        text,
        flags=re.DOTALL,
    )
    # Inline math $...$
    text = re.sub(
        r"(?<!\$)\$([^$\n]+?)\$(?!\$)",
        lambda m: f'<span class="math-inline">{_convert_latex_expr(m.group(1))}</span>',
        text,
    )

    for idx, block in enumerate(code_blocks):
        text = text.replace(f"@@CODE_BLOCK_{idx}@@", block)
    return text


def _embed_figures_and_mermaid(md_text: str, report_dir: Path, mermaid_js_path: Optional[Path] = None) -> str:
    """Replace Mermaid blocks and markdown image links with sequential numbered report figures."""
    mermaid_pattern = re.compile(r"```mermaid\s*\n(.*?)\n```", re.DOTALL)
    mermaid_codes = mermaid_pattern.findall(md_text)
    mermaid_pngs = render_mermaid_blocks_to_pngs(mermaid_codes, mermaid_js_path=mermaid_js_path)

    diagram_captions = [
        "Model 1 — From-Scratch PyTorch Transformer Architecture (Manual Pre-LN Encoder–Decoder + Optional Char-CNN/BiLSTM LID Head).",
        "Model 3 — Shared-Encoder Joint Multitask Architecture (MARBERTv2 / XLM-RoBERTa-large with Dual LID & Sentiment Heads).",
    ]

    combined_pattern = re.compile(r"```mermaid\s*\n(.*?)\n```|!\[([^\]]*)\]\(([^)]+)\)", re.DOTALL)
    fig_num = 0
    m_idx = 0

    def _replace_any(match: re.Match[str]) -> str:
        nonlocal fig_num, m_idx
        fig_num += 1
        if match.group(1) is not None:
            b64 = base64.b64encode(mermaid_pngs[m_idx]).decode("ascii")
            cap_body = diagram_captions[m_idx] if m_idx < len(diagram_captions) else f"Architecture Diagram {m_idx + 1}"
            cls = "diagram-wide" if m_idx == 0 else "diagram-tall"
            m_idx += 1
            caption = f"Figure {fig_num}: {cap_body}"
            return (
                f'\n<figure class="report-figure {cls}">\n'
                f'  <img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}" />\n'
                f'  <figcaption>{html.escape(caption)}</figcaption>\n'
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
            cls = "grid-cm-item"
        elif name.startswith("loss_"):
            cls = "grid-loss-item"
        else:
            cls = "plot-figure"
        caption = f"Figure {fig_num}: {alt}"
        return (
            f'\n<figure class="report-figure {cls}">'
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
    in_code = False
    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
            out.append(line)
            continue
        if in_code:
            out.append(line)
            continue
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


def _format_report_blocks(html_body: str) -> str:
    """Post-process rendered Markdown HTML for clean single-column technical report presentation."""
    # Remove the redundant top markdown H1 since the dedicated cover page renders the cover title
    html_body = re.sub(
        r"<h1>.*?</h1>\s*<!-- REPORT_COVER_START -->",
        "<!-- REPORT_COVER_START -->",
        html_body,
        count=1,
        flags=re.DOTALL,
    )
    html_body = html_body.replace("<!-- REPORT_COVER_START -->", "").replace("<!-- REPORT_COVER_END -->", "")

    # Unwrap <p> around standalone <figure> or math-display
    html_body = re.sub(r"<p>\s*(<figure\b.*?</figure>)\s*</p>", r"\1", html_body, flags=re.DOTALL)
    html_body = re.sub(r"<p>\s*(<div class=\"math-display\">.*?</div>)\s*</p>", r"\1", html_body, flags=re.DOTALL)

    # Pair consecutive loss figures into 2-up rows
    loss_pair_re = re.compile(
        r'(<figure class="report-figure grid-loss-item">.*?</figure>)\s*(<figure class="report-figure grid-loss-item">.*?</figure>)',
        re.DOTALL,
    )
    html_body = loss_pair_re.sub(r'<div class="figure-grid loss-grid">\1\2</div>', html_body)

    # Pair consecutive confusion matrices into 2-up rows
    cm_pair_re = re.compile(
        r'(<figure class="report-figure grid-cm-item">.*?</figure>)\s*(<figure class="report-figure grid-cm-item">.*?</figure>)',
        re.DOTALL,
    )
    html_body = cm_pair_re.sub(r'<div class="figure-grid cm-grid">\1\2</div>', html_body)

    return html_body


def build_report_pdf(
    report_md_path: Path,
    output_pdf_path: Path,
    mermaid_js_path: Optional[Path] = None,
) -> Path:
    raw_md = report_md_path.read_text(encoding="utf-8")
    cleaned_md = re.sub(r"<!--\s*(?:END_)?AUTO_BLOCK:[A-Z0-9_]+\s*-->\n?", "", raw_md)
    cleaned_md = _embed_figures_and_mermaid(cleaned_md, report_md_path.parent, mermaid_js_path=mermaid_js_path)
    cleaned_md = _replace_latex(cleaned_md)
    cleaned_md = _normalize_markdown_lists(cleaned_md)

    html_body = markdown.markdown(
        cleaned_md,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    html_body = _format_report_blocks(html_body)

    full_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Cross-Lingual Code-Switching Analyzer — Technical Project Report</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Liberation Sans", "Noto Sans", "DejaVu Sans", "Noto Sans Arabic", sans-serif;
    font-size: 9.4pt;
    line-height: 1.50;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}

  /* ===================== DEDICATED EXECUTIVE COVER PAGE ===================== */
  .cover-page {{
    page-break-after: always;
    break-after: page;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 254mm;
    padding: 4px 0 2px 0;
  }}
  .cover-banner {{
    background: #0f172a;
    color: #ffffff;
    padding: 18px 22px;
    border-radius: 6px;
    border-bottom: 4px solid #2563eb;
    box-shadow: inset 0 -2px 0 #0d9488;
  }}
  .cover-uni {{
    font-size: 13.5pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #93c5fd;
    margin-bottom: 4px;
  }}
  .cover-course {{
    font-size: 10pt;
    color: #e2e8f0;
  }}
  .cover-title-area {{
    margin: 22px 0 18px 0;
    padding: 16px 20px;
    background: #f8fafc;
    border-left: 5px solid #1e3a8a;
    border-radius: 0 6px 6px 0;
  }}
  .cover-tag {{
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #2563eb;
    margin-bottom: 6px;
  }}
  h1.cover-title {{
    font-size: 22pt;
    line-height: 1.22;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 8px 0;
    border: none;
    padding: 0;
  }}
  p.cover-subtitle {{
    font-size: 11pt;
    line-height: 1.45;
    color: #475569;
    margin: 0;
    text-align: left;
  }}

  /* 4-Card KPI Scorecard on Cover */
  .cover-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 8px 0 20px 0;
  }}
  .kpi-box {{
    padding: 12px 10px;
    border-radius: 6px;
    text-align: center;
    border: 1px solid #cbd5e1;
  }}
  .kpi-blue  {{ background: #eff6ff; border-color: #93c5fd; }}
  .kpi-teal  {{ background: #f0fdfa; border-color: #5eead4; }}
  .kpi-green {{ background: #ecfdf5; border-color: #86efac; }}
  .kpi-slate {{ background: #f8fafc; border-color: #cbd5e1; }}
  .kpi-val {{
    font-size: 14.5pt;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 3px;
  }}
  .kpi-blue .kpi-val  {{ color: #1d4ed8; }}
  .kpi-teal .kpi-val  {{ color: #0f766e; }}
  .kpi-green .kpi-val {{ color: #15803d; }}
  .kpi-slate .kpi-val {{ color: #1e293b; }}
  .kpi-lbl {{
    font-size: 8.5pt;
    font-weight: 700;
    color: #0f172a;
  }}
  .kpi-sub {{
    font-size: 7.7pt;
    color: #64748b;
    margin-top: 2px;
  }}

  .cover-section-label {{
    font-size: 8.8pt;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #1e3a8a;
    margin: 4px 0 6px 0;
  }}
  table.cover-team-table {{
    margin: 0 0 18px 0;
    font-size: 8.8pt;
  }}
  .cover-meta-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    padding: 12px 14px;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
  }}
  .meta-item {{
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .meta-k {{
    font-size: 7.6pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #2563eb;
  }}
  .meta-v {{
    font-size: 8.5pt;
    color: #0f172a;
    word-break: break-word;
  }}

  /* ===================== TECHNICAL REPORT BODY ===================== */
  h2 {{
    font-size: 12.8pt;
    font-weight: 700;
    color: #0f172a;
    margin: 18px 0 8px 0;
    padding: 4px 0 4px 10px;
    border-left: 4px solid #2563eb;
    border-bottom: 1px solid #cbd5e1;
    background: #f8fafc;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #1e3a8a;
    margin: 13px 0 5px 0;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 9px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 4px;
  }}
  a {{
    color: #1d4ed8;
    text-decoration: none;
  }}
  hr {{
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 14px 0;
  }}
  code {{
    font-family: "Noto Sans Mono", "Liberation Mono", "Noto Sans Arabic", monospace;
    font-size: 8.0pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    border-radius: 3px;
    word-break: break-word;
    unicode-bidi: isolate;
  }}

  /* Dark Terminal Code Block for CLI Runbook */
  pre {{
    background: #0f172a;
    color: #e2e8f0;
    padding: 11px 14px;
    border-radius: 6px;
    border-left: 4px solid #38bdf8;
    overflow-x: auto;
    margin: 8px 0 12px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  pre code {{
    background: transparent;
    color: #e2e8f0;
    padding: 0;
    font-size: 7.9pt;
    line-height: 1.45;
    white-space: pre-wrap;
  }}

  /* Technical Highlight Callouts */
  blockquote {{
    margin: 9px 0 11px 0;
    padding: 9px 13px;
    background: #f0f7ff;
    border-left: 3.5px solid #2563eb;
    border-radius: 0 5px 5px 0;
    font-size: 8.9pt;
    line-height: 1.46;
    color: #0f172a;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  blockquote p {{
    text-align: left;
  }}
  blockquote p:last-child {{
    margin-bottom: 0;
  }}

  /* Math Formatting */
  .math-inline {{
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
    font-style: italic;
  }}
  .math-text {{
    font-style: normal;
  }}
  .math-display {{
    margin: 8px 0 10px 0;
    padding: 8px 12px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    text-align: center;
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
    font-size: 10.2pt;
    font-style: italic;
    color: #0f172a;
    break-inside: avoid;
  }}

  /* Modern Technical Report Tables (Navy Header + Crisp Borders) */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 11px 0;
    font-size: 8.0pt;
    line-height: 1.36;
    border: 1px solid #cbd5e1;
  }}
  thead {{
    display: table-header-group;
  }}
  tr {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 700;
    padding: 6px 6px;
    border-bottom: 2px solid #2563eb;
    text-align: left;
    vertical-align: middle;
  }}
  td {{
    padding: 5px 6px;
    border-bottom: 0.6pt solid #e2e8f0;
    vertical-align: top;
    color: #1e293b;
  }}
  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  tbody tr:last-child td {{
    border-bottom: none;
  }}

  /* Report Figures & 2-Up Grids */
  figure.report-figure {{
    margin: 9px auto 12px auto;
    padding: 7px;
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.plot-figure img {{
    max-width: 96%;
    max-height: 260px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.diagram-wide img {{
    max-width: 98%;
    max-height: 280px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.diagram-tall img {{
    max-width: 60%;
    max-height: 320px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .figure-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin: 8px 0 11px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .figure-grid figure.report-figure {{
    margin: 0;
    padding: 6px;
  }}
  .loss-grid figure img {{
    width: 100%;
    max-height: 155px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  .cm-grid figure img {{
    width: 100%;
    max-height: 195px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  figcaption {{
    margin-top: 5px;
    font-size: 8.1pt;
    color: #475569;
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
        page.wait_for_timeout(450)
        page.pdf(
            path=str(output_pdf_path),
            format="A4",
            print_background=True,
            display_header_footer=True,
            margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
            header_template=(
                '<div style="width:100%;font-size:7.3pt;color:#64748b;padding:0 16mm;'
                'display:flex;justify-content:space-between;font-family:Liberation Sans,sans-serif;">'
                '<span>Cross-Lingual Code-Switching Analyzer &mdash; Technical Project Report</span>'
                '<span>Alexandria National University (NLP Option 1)</span>'
                '</div>'
            ),
            footer_template=(
                '<div style="width:100%;font-size:7.3pt;color:#64748b;padding:0 16mm;'
                'display:flex;justify-content:space-between;font-family:Liberation Sans,sans-serif;">'
                '<span>github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer</span>'
                '<span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>'
                '</div>'
            ),
        )
        browser.close()
    return output_pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export docs/report.md to single-column Technical Project Report PDF")
    parser.add_argument("--input", default="docs/report.md", help="Path to source Markdown report")
    parser.add_argument("--output", default="docs/report.pdf", help="Path to destination PDF")
    parser.add_argument("--mermaid-js", default=None, help="Optional local path to mermaid.min.js")
    args = parser.parse_args()

    out = build_report_pdf(
        report_md_path=Path(args.input),
        output_pdf_path=Path(args.output),
        mermaid_js_path=Path(args.mermaid_js) if args.mermaid_js else None,
    )
    print(f"Exported Technical Project Report PDF to: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
