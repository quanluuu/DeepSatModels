"""Assemble chapters/*.html into urd.html (numbered captions, TOC, lists, highlighted code); --pdf exports via Chrome.

Chapters are <section class="chapter" data-num="1|2|..|A|B">. Captions are written without a number;
the build prefixes "Hình c.n: " / "Bảng c.n: ". Code goes in <pre class="code" data-lang="python">.
"""
import argparse
import html
import re
import subprocess
import unicodedata
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

HERE = Path(__file__).parent
OUT = HERE / 'urd.html'
PDF = HERE.parent / 'URD_DeepSatModels.pdf'
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'

SECTION = re.compile(r'<section class="chapter" data-num="(\w+)">(.*?)</section>', re.S)
HEAD = re.compile(r'<h([123])( data-ref="([\w-]+)")?>(.*?)</h\1>', re.S)
CAP = re.compile(r'<(figcaption|caption)( data-ref="([\w-]+)")?>(.*?)</\1>', re.S)
REF = re.compile(r'\[\[([\w-]+)(:n)?\]\]')


def resolve_refs(html_text, figs, tabs, toc=()):
    """[[name]] -> "Bảng 1.4" / "Hình 2.3" / "Mục 2.3.5" for the caption or heading declared with
    data-ref="name"; [[name:n]] -> the number alone ("2.3.5"); KeyError if undeclared"""
    pairs = [(ref, label) for _, _, ref, label in figs + tabs if ref] + [e[3] for e in toc if len(e) == 4]
    names = [ref for ref, _ in pairs]
    if dup := sorted({r for r in names if names.count(r) > 1}):
        raise ValueError(f'reference names declared twice: {dup}')
    labels = dict(pairs)
    return REF.sub(lambda m: labels[m.group(1)].split(' ', 1)[1] if m.group(2) else labels[m.group(1)], html_text)
CODE = re.compile(r'<pre class="code" data-lang="(\w+)">(.*?)</pre>', re.S)


def plain(s):
    return html.unescape(re.sub(r'<[^>]+>', '', s)).strip()


def code_block(m):
    src = html.unescape(m.group(2)).strip('\n')
    out = highlight(src, get_lexer_by_name(m.group(1)), HtmlFormatter(nowrap=True)).rstrip('\n')
    # line numbers are real text: Paged.js drops content: attr() and CSS counters (check.py skips span.ln)
    lines = ''.join(f'<span class="ln">{n}</span>{line}\n' for n, line in enumerate(out.split('\n'), 1))
    return f'<pre class="code">{lines}</pre>'


def slug(text):
    s = unicodedata.normalize('NFD', plain(text).lower().replace('đ', 'd'))
    return re.sub(r'[^a-z0-9]+', '-', ''.join(c for c in s if not unicodedata.combining(c))).strip('-')


KEEP = re.compile(r'((?:<h[23] id="[^"]*">.*?</h[23]>\s*)+)(<(p|figure|pre|ul)\b.*?</\3>)', re.S)


def keep_headings(html_text):
    """wrap headings with the block after them: Paged.js ignores break-after: avoid but honours break-inside: avoid.
    Tables are left alone, since a table longer than a page cannot be kept whole."""
    return KEEP.sub(lambda m: f'<div class="keep">{m.group(1)}{m.group(2)}</div>', html_text)


def chapter(num, body, toc, figs, tabs):
    """num '1'..'4' chapter, 'A'.. appendix, '0' unnumbered section (MỞ ĐẦU, KẾT LUẬN)"""
    counters = {'h2': 0, 'h3': 0, 'fig': 0, 'tab': 0}
    appendix = num.isalpha()
    m1 = HEAD.search(body)
    key = slug(m1.group(4)) if m1 else 'x'

    def head(m):
        level, ref, text = int(m.group(1)), m.group(3), m.group(4)
        if num == '0':
            if level == 1:
                toc.append((1, f'c-{key}', plain(text).upper()))
                return f'<h1 id="c-{key}">{text.upper()}</h1>'
            counters['h2'] += 1
            hid = f'h-{key}-{counters["h2"]}'
            toc.append((level, hid, plain(text)))
            return f'<h{level} id="{hid}">{text}</h{level}>'
        if level == 1:
            hid, label = f'c{num}', (f'PHỤ LỤC {num}' if appendix else f'CHƯƠNG {num}')
            toc.append((1, hid, f'{label}. {plain(text).upper()}'))
            return f'<h1 id="{hid}"><span class="cn">{label}</span>{text.upper()}</h1>'
        if level == 2:
            counters['h2'] += 1
            counters['h3'] = 0
            n = f'{num}.{counters["h2"]}'
        else:
            counters['h3'] += 1
            n = f'{num}.{counters["h2"]}.{counters["h3"]}'
        hid = 'h' + n.replace('.', '-')
        toc.append((level, hid, f'{n}. {plain(text)}') + (((ref, f'Mục {n}'),) if ref else ()))
        return f'<h{level} id="{hid}">{n}. {text}</h{level}>'

    def cap(m):
        tag, ref, text = m.group(1), m.group(3), m.group(4)
        key, word, lst = ('fig', 'Hình', figs) if tag == 'figcaption' else ('tab', 'Bảng', tabs)
        counters[key] += 1
        cid = f'{key}{num}-{counters[key]}'
        label = f'{word} {num}.{counters[key]}'
        lst.append((cid, f'{label}: {plain(text)}', ref, label))
        return f'<{tag} id="{cid}">{label}: {text}</{tag}>'

    body = HEAD.sub(head, body)
    body = CAP.sub(cap, body)
    body = CODE.sub(code_block, body)
    body = keep_headings(body)
    return f'<section class="chapter{" appendix" if appendix else ""}">{body}</section>'


def toc_list(title, items, cls):
    rows = ''.join(f'<li class="{cls}{lvl}"><a href="#{hid}">{html.escape(t)}</a></li>'
                   for lvl, hid, t, *_ in items)
    return f'<section class="front"><h2 class="fh">{title}</h2><ul class="toc">{rows}</ul></section>'


def build():
    parts = sorted((HERE / 'chapters').glob('*.html'))
    cover = (HERE / 'chapters' / '00-cover.html').read_text(encoding='utf-8')
    front, body, toc, figs, tabs = [], [], [], [], []
    for p in parts:
        if p.name == '00-cover.html':
            continue
        src = p.read_text(encoding='utf-8')
        m = SECTION.fullmatch(src.strip())
        if m:
            body.append(chapter(m.group(1), m.group(2), toc, figs, tabs))
        else:  # unnumbered front matter (mở đầu, từ viết tắt) or back matter
            (front if not body else body).append(CODE.sub(code_block, src))
    lists = toc_list('MỤC LỤC', toc, 't')
    if figs:
        lists += toc_list('DANH MỤC HÌNH', [(0, i, t) for i, t, *_ in figs], 'f')
    if tabs:
        lists += toc_list('DANH MỤC BẢNG', [(0, i, t) for i, t, *_ in tabs], 'f')
    body = [resolve_refs(b, figs, tabs, toc) for b in body]
    css = (HERE / 'style.css').read_text(encoding='utf-8') + HtmlFormatter(style='friendly').get_style_defs('pre.code')
    doc = f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>Báo cáo tổng kết URD - DeepSatModels</title>
<style>{css}</style>
<script src="pagenum.js"></script>
<script>window.PagedConfig = {{ after: () => {{ urdPageNumbers(); window.__pagedDone = true; }} }};</script>
<script src="vendor/paged.polyfill.js"></script>
</head><body>
{cover}
{lists}
{''.join(front)}
{''.join(body)}
</body></html>'''
    OUT.write_text(doc, encoding='utf-8')
    print(f'{OUT.name}: {len(toc)} headings, {len(figs)} figures, {len(tabs)} tables')


def export_pdf():
    subprocess.run(['node', str(HERE / 'print.mjs'), CHROME, OUT.resolve().as_uri(), str(PDF)], check=True, timeout=1200)
    print(f'{PDF.name}: written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf', action='store_true')
    a = ap.parse_args()
    build()
    if a.pdf:
        export_pdf()
