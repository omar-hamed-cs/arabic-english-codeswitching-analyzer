"""Export `docs/report.md` to a publication-ready PDF (`docs/report.pdf`).

Features:
  - Renders every ```mermaid fenced diagram to a crisp 3x-DPI PNG image using
    headless Chromium + Mermaid.js (zero raw Mermaid code blocks in the PDF).
  - Embeds all referenced PNG figures cleanly (base64 data URIs) with captions
    and automatic 2-column grids for consecutive loss curves / confusion matrices.
  - Formats inline LaTeX Greek symbols (`$\\kappa$`, `$\\alpha$`, etc.) cleanly.
  - Supports mixed English + Arabic RTL script via Noto Sans / Noto Sans Arabic.
  - Adds running academic header and page-numbered footer.

Usage:
  python3 scripts/export_report_pdf.py
"""

from __future__ import annotations

import argparse
import base64
import html
import re
from pathlib import Path
from typing import List, Optional, Tuple

import markdown
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MERMAID_CDN_URL = "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"


def _find_local_mermaid_js(explicit_path: Optional[Path] = None) -> Optional[Path]:
    import os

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
    font-family: "Noto Sans", "Noto Sans Arabic", "DejaVu Sans", sans-serif;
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
                        fontFamily: "Noto Sans, Noto Sans Arabic, DejaVu Sans, sans-serif",
                        primaryColor: "#eef4ff",
                        primaryBorderColor: "#2563eb",
                        primaryTextColor: "#0f172a",
                        lineColor: "#475569",
                        secondaryColor: "#f8fafc",
                        tertiaryColor: "#f1f5f9"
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
    """Convert lightweight inline LaTeX math expressions to clean styled HTML symbols."""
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
    }

    def _sub(match: re.Match[str]) -> str:
        inner = match.group(1)
        for k, v in replacements.items():
            inner = inner.replace(k, v)
        return f'<span class="math-inline">{inner}</span>'

    return re.sub(r"\$([^$\n]+?)\$", _sub, text)


def _embed_figures_and_mermaid(md_text: str, report_dir: Path, mermaid_js_path: Optional[Path] = None) -> str:
    """Replace Mermaid blocks and markdown image links with clean base64 HTML figures."""
    mermaid_pattern = re.compile(r"```mermaid\s*\n(.*?)\n```", re.DOTALL)
    mermaid_codes = mermaid_pattern.findall(md_text)
    mermaid_pngs = render_mermaid_blocks_to_pngs(mermaid_codes, mermaid_js_path=mermaid_js_path)

    diagram_captions = [
        "Figure: Model 1 — From-Scratch PyTorch Transformer Architecture (Manual Pre-LN Encoder–Decoder + Optional Char-CNN/BiLSTM LID Head)",
        "Figure: Model 3 — Shared-Encoder Joint Multitask Architecture (MARBERTv2 / XLM-RoBERTa-large with Dual LID & Sentiment Heads)",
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

    # Replace standard markdown image links ![Alt](path) with embedded base64 figures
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
    """Ensure GFM-style lists (without preceding blank lines or with 2-3 space nested indents) parse cleanly in Python-Markdown."""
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
            # Insert a blank line before a top-level list if preceded by a non-list line OR an indented nested list item
            if indent == 0 and prev.strip() != "" and (not prev_m or prev_indent > 0):
                out.append("")
            # Python-Markdown requires 4 spaces per nested list level (convert 2-3 spaces -> 4 spaces)
            if 1 <= indent <= 3:
                if prev.strip() != "" and not prev.startswith("    "):
                    out.append("")
                line = "    " + line.lstrip()
            elif 4 <= indent <= 6:
                line = "    " + line.lstrip()
        out.append(line)
    return "\n".join(out)


def _group_consecutive_grid_figures(html_body: str) -> str:
    """Wrap runs of 2+ consecutive `.grid-item-figure` blocks into clean 2-column CSS grids."""
    # Remove any <p> wrappers markdown puts around standalone <figure> tags
    html_body = re.sub(r"<p>\s*(<figure\b.*?</figure>)\s*</p>", r"\1", html_body, flags=re.DOTALL)

    run_re = re.compile(
        r'(<figure class="grid-item-figure">.*?</figure>(?:\s*<figure class="grid-item-figure">.*?</figure>)+)',
        re.DOTALL,
    )
    return run_re.sub(r'<div class="figure-grid">\1</div>', html_body)


def build_report_pdf(
    report_md_path: Path,
    output_pdf_path: Path,
    mermaid_js_path: Optional[Path] = None,
) -> Path:
    raw_md = report_md_path.read_text(encoding="utf-8")
    # Strip HTML AUTO_BLOCK comments before conversion
    cleaned_md = re.sub(r"<!--\s*(?:END_)?AUTO_BLOCK:[A-Z0-9_]+\s*-->\n?", "", raw_md)
    cleaned_md = _embed_figures_and_mermaid(cleaned_md, report_md_path.parent, mermaid_js_path=mermaid_js_path)
    cleaned_md = _replace_inline_latex(cleaned_md)
    cleaned_md = _normalize_markdown_lists(cleaned_md)

    html_body = markdown.markdown(
        cleaned_md,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    html_body = _group_consecutive_grid_figures(html_body)

    full_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Cross-Lingual Code-Switching Analyzer — Final NLP Report</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 14mm 18mm 14mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Noto Sans", "Noto Sans Arabic", "DejaVu Sans", sans-serif;
    font-size: 9.5pt;
    line-height: 1.5;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}
  h1 {{
    font-size: 16.5pt;
    line-height: 1.25;
    color: #0f172a;
    border-bottom: 2.5px solid #1d4ed8;
    padding-bottom: 8px;
    margin-top: 0;
    margin-bottom: 12px;
  }}
  h2 {{
    font-size: 12.5pt;
    color: #1e3a8a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 4px;
    margin-top: 18px;
    margin-bottom: 8px;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    color: #0f172a;
    margin-top: 13px;
    margin-bottom: 6px;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 8px 0;
    text-align: left;
  }}
  ul, ol {{
    margin: 4px 0 9px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 3.5px;
  }}
  a {{
    color: #1d4ed8;
    text-decoration: none;
  }}
  code {{
    font-family: "Noto Sans Mono", "Noto Sans Arabic", "DejaVu Sans Mono", monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 1px 4px;
    border-radius: 3px;
    word-break: break-word;
    unicode-bidi: isolate;
  }}
  pre {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 8px 10px;
    overflow-x: auto;
    font-size: 8pt;
    break-inside: avoid;
  }}
  blockquote {{
    margin: 8px 0 10px 0;
    padding: 8px 12px;
    background: #eff6ff;
    border-left: 3.5px solid #2563eb;
    border-radius: 0 4px 4px 0;
    color: #1e293b;
    break-inside: avoid;
  }}
  blockquote p:last-child {{
    margin-bottom: 0;
  }}
  hr {{
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 14px 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 8.1pt;
    line-height: 1.35;
  }}
  thead {{
    display: table-header-group;
  }}
  tr {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  th {{
    background: #1e3a8a;
    color: #ffffff;
    font-weight: 600;
    padding: 5.5px 6px;
    border: 1px solid #1e3a8a;
    text-align: left;
  }}
  td {{
    padding: 4.5px 6px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  .math-inline {{
    font-family: "DejaVu Serif", Georgia, serif;
    font-style: italic;
  }}
  figure {{
    margin: 8px auto 10px auto;
    padding: 7px;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.plot-figure img {{
    max-width: 96%;
    max-height: 300px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.loss-figure img {{
    max-width: 92%;
    max-height: 205px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure.diagram-figure img {{
    max-width: 98%;
    max-height: 340px;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .figure-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin: 10px 0 12px 0;
  }}
  .figure-grid figure.grid-item-figure {{
    margin: 0;
    padding: 6px;
  }}
  .figure-grid figure.grid-item-figure img {{
    width: 100%;
    max-height: 220px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  figcaption {{
    margin-top: 5px;
    font-size: 7.9pt;
    color: #475569;
    font-style: italic;
    line-height: 1.3;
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
            margin={"top": "18mm", "bottom": "18mm", "left": "14mm", "right": "14mm"},
            header_template=(
                '<div style="width:100%;font-size:7.5pt;color:#64748b;padding:0 14mm;'
                'display:flex;justify-content:space-between;font-family:Noto Sans,sans-serif;">'
                '<span>Cross-Lingual Code-Switching Analyzer — NLP Final Project (Option 1)</span>'
                '<span>Alexandria National University</span>'
                '</div>'
            ),
            footer_template=(
                '<div style="width:100%;font-size:7.5pt;color:#64748b;padding:0 14mm;'
                'display:flex;justify-content:space-between;font-family:Noto Sans,sans-serif;">'
                '<span>github.com/omar-hamed-cs/arabic-english-codeswitching-analyzer</span>'
                '<span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>'
                '</div>'
            ),
        )
        browser.close()
    return output_pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export docs/report.md to docs/report.pdf with rendered Mermaid diagrams & embedded figures")
    parser.add_argument("--input", default="docs/report.md", help="Path to source Markdown report")
    parser.add_argument("--output", default="docs/report.pdf", help="Path to destination PDF")
    parser.add_argument("--mermaid-js", default=None, help="Optional local path to mermaid.min.js")
    args = parser.parse_args()

    out = build_report_pdf(
        report_md_path=Path(args.input),
        output_pdf_path=Path(args.output),
        mermaid_js_path=Path(args.mermaid_js) if args.mermaid_js else None,
    )
    print(f"Exported clean PDF report to: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
