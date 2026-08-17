#!/usr/bin/env python3
"""Render a Markdown file to PDF via python-markdown + headless Chrome.

Usage: python3 md2pdf.py INPUT.md [OUTPUT.pdf]

Relative image paths (e.g. figures/foo.png) are resolved against the Markdown
file's directory, so keep this next to the report or pass an absolute path.
"""
import base64
import mimetypes
import pathlib
import re
import subprocess
import sys
import tempfile

import markdown

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
* { box-sizing: border-box; }
body {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 10.5pt; line-height: 1.5; color: #1a1a1a; max-width: 100%;
}
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 6px; }
h2 { font-size: 15pt; border-bottom: 1px solid #ccc; padding-bottom: 4px;
     margin-top: 22px; }
h3 { font-size: 12pt; margin-top: 16px; }
code { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 9pt;
       background: #f2f2f2; padding: 1px 4px; border-radius: 3px; }
pre { background: #f6f8fa; padding: 10px 12px; border-radius: 6px;
      border: 1px solid #e1e4e8; overflow-x: auto; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 9.5pt; }
th, td { border: 1px solid #d0d0d0; padding: 5px 8px; text-align: left; }
th { background: #f2f2f2; }
tr:nth-child(even) td { background: #fafafa; }
blockquote { border-left: 4px solid #999; margin: 12px 0; padding: 4px 14px;
             background: #f7f7f7; color: #333; }
img { max-width: 100%; height: auto; display: block; margin: 10px auto; }
h1, h2, h3 { page-break-after: avoid; }
table, pre, img, blockquote { page-break-inside: avoid; }
a { color: #0b5cad; text-decoration: none; }
"""


def embed_images(html: str, base: pathlib.Path) -> str:
    """Inline <img src="rel/path"> as base64 data URIs so Chrome needs no file access."""
    def repl(m):
        src = m.group(1)
        if src.startswith(("http:", "https:", "data:")):
            return m.group(0)
        p = (base / src).resolve()
        if not p.exists():
            return m.group(0)
        mime = mimetypes.guess_type(str(p))[0] or "image/png"
        data = base64.b64encode(p.read_bytes()).decode()
        return m.group(0).replace(src, f"data:{mime};base64,{data}")

    return re.sub(r'<img[^>]*\ssrc="([^"]+)"', repl, html)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    md_path = pathlib.Path(sys.argv[1]).resolve()
    out_path = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 \
        else md_path.with_suffix(".pdf")

    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "codehilite", "toc", "sane_lists"],
        extension_configs={"codehilite": {"guess_lang": False, "noclasses": True}},
    )
    body = embed_images(body, md_path.parent)
    html = f"<!doctype html><html><head><meta charset='utf-8'>" \
           f"<style>{CSS}</style></head><body>{body}</body></html>"

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False,
                                     encoding="utf-8") as f:
        f.write(html)
        html_path = f.name

    subprocess.run(
        [CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={out_path}", f"file://{html_path}"],
        check=True, capture_output=True,
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
