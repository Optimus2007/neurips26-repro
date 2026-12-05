"""Render README.md (minus the Space front matter) into index.html, the static Space's front page.
  pip install markdown==3.10 && python build_index.py
"""
import re
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
src = (HERE / "README.md").read_text()
src = re.sub(r"\A---\n.*?\n---\n", "", src, flags=re.S)  # drop YAML front matter
src = re.sub(r"<!--.*?-->", "", src, flags=re.S)  # drop authoring comments
title = re.search(r"^# (.+)$", src, flags=re.M).group(1)
body = markdown.markdown(src, extensions=["tables", "fenced_code"])
css = """
:root{color-scheme:light;--bg:#fff;--fg:#191919;--muted:#666;--line:#e3e3e3;--code:#f4f4f2;--accent:#257de0}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--fg:#efefef;--muted:#9c9c9c;--line:#333;--code:#232323;--accent:#338ced}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 20px 48px}
h1{font-size:24px;line-height:1.3}h2{font-size:19px;margin-top:28px;border-bottom:1px solid var(--line);padding-bottom:4px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0}th,td{border-bottom:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top}
code{background:var(--code);padding:1px 4px;border-radius:4px;font-size:13px}pre{background:var(--code);padding:10px 12px;border-radius:8px;overflow:auto}pre code{padding:0}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff}a{color:var(--accent)}
"""
html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{css}</style></head>
<body><main>
{body}
</main></body></html>
"""
(HERE / "index.html").write_text(html)
print("wrote index.html:", title)
