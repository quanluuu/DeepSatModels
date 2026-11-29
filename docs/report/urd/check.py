"""Check the URD report against SPEC-urd-report.md (blank pages, captions, stretched images, code width, balance)."""
import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).parent
MAX_CODE = 80    # 9pt Consolas fits 83 characters in the code box, so no line ever wraps
PRIVATE = re.compile(r'@gmail\.com|[A-Z]:\\Users|ghp_\w{10,}|dckr_pat_|hf_\w{20,}', re.I)
FIG_CAP = re.compile(r'^Hình [A-Z0-9]+\.\d+: ')
TAB_CAP = re.compile(r'^Bảng [A-Z0-9]+\.\d+: ')


class _Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.problems, self.stack, self.text = [], [], []
        self.fig = None      # {'caption': str|None} while inside <figure>
        self.cap = None      # buffer while inside <figcaption>/<caption>
        self.table = None
        self.code = None     # buffer while inside <pre class="code">
        self.in_ln = False   # inside <span class="ln">: a line number, not code

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'figure':
            self.fig = {'caption': None}
        elif tag in ('figcaption', 'caption'):
            self.cap = []
        elif tag == 'table' and 'list' not in (a.get('class') or '').split():   # front-matter lists have a heading
            self.table = {'caption': None}
        elif tag in ('pre', 'div') and self.code is None and 'code' in (a.get('class') or '').split():
            self.code, self.code_tag, self.depth = [], tag, 0     # a listing is a div of one div.row per line
        elif tag in ('div', 'pre') and self.code is not None:
            self.depth += 1
            if a.get('class') == 'row' and self.code:
                self.code.append('\n')
        elif tag == 'span' and a.get('class') == 'ln':
            self.in_ln = True
        elif tag == 'img':
            if self.fig is None:
                self.problems.append(f'img {a.get("src")} has no figure caption')
            if 'width' in a and 'height' in a:
                self.problems.append(f'img {a.get("src")} sets width and height (stretch)')

    def handle_endtag(self, tag):
        if tag == 'span':
            self.in_ln = False
        if tag == 'figcaption' and self.cap is not None:
            if self.fig is not None:
                self.fig['caption'] = ''.join(self.cap).strip()
            self.cap = None
        elif tag == 'caption' and self.cap is not None:
            if self.table is not None:
                self.table['caption'] = ''.join(self.cap).strip()
            self.cap = None
        elif tag == 'figure' and self.fig is not None:
            if not FIG_CAP.match(self.fig['caption'] or ''):
                self.problems.append(f'figure caption not "Hình c.n: ...": {self.fig["caption"]!r}')
            self.fig = None
        elif tag == 'table' and self.table is not None:
            if not TAB_CAP.match(self.table['caption'] or ''):
                self.problems.append(f'table caption not "Bảng c.n: ...": {self.table["caption"]!r}')
            self.table = None
        elif tag in ('div', 'pre') and self.code is not None and self.depth:
            self.depth -= 1
        elif self.code is not None and tag == self.code_tag:
            for n, line in enumerate(''.join(self.code).split('\n'), 1):
                if len(line) > MAX_CODE:
                    self.problems.append(f'code line {n} longer than {MAX_CODE}: {line[:40]!r}...')
            self.code = None

    def handle_data(self, data):
        self.text.append(data)
        if self.cap is not None:
            self.cap.append(data)
        if self.code is not None and not self.in_ln:
            self.code.append(data)


def html_problems(html):
    s = _Scan()
    s.feed(html)
    text = ''.join(s.text)
    if m := PRIVATE.search(text):
        s.problems.append(f'private text: {m.group(0)!r}')
    for m in re.finditer(r'\[(?:Tên|Điền)[^\]]*\]', text):
        s.problems.append(f'unfilled placeholder: {m.group(0)}')
    return s.problems


REQUIRED_LINKS = {   # SPEC: Phụ lục links to GitHub, the product, the design and the data
    'GitHub': 'https://github.com/quanluuu/DeepSatModels',
    'product': 'https://hub.docker.com/r/quanluuu/',
    'design': 'https://www.figma.com/design/',
    'data': 'https://zenodo.org/records/5012942',
}


def link_problems(html_text):
    """required links that no appendix section carries"""
    appendix = ''.join(re.findall(r'<section class="chapter appendix">.*?</section>', html_text, re.S))
    return [f'appendix has no {kind} link ({url})' for kind, url in REQUIRED_LINKS.items()
            if f'href="{url}' not in appendix]


def page_opening(text):
    """'CHƯƠNG n' or 'KẾT LUẬN' when the page opens one; pypdf may put the page number first"""
    m = re.match(r'\s*(?:[\divxlc]+\s*\n)?\s*(CHƯƠNG \d|KẾT LUẬN)\b', text)
    return m and m.group(1)


def pdf_problems(path, min_pages=0, balance=0.4):
    from pypdf import PdfReader
    pages = PdfReader(path).pages
    problems, starts = [], {}
    if len(pages) < min_pages:
        problems.append(f'{len(pages)} pages, need at least {min_pages}')
    for i, page in enumerate(pages, 1):
        text = page.extract_text() or ''
        if len(re.sub(r'[\divxlc\s]', '', text)) < 15 and not page.images:
            problems.append(f'page {i} is blank')
        if (m := re.fullmatch(r'CHƯƠNG (\d)', page_opening(text) or '')):
            starts.setdefault(int(m.group(1)), i)
        if m := PRIVATE.search(text):
            problems.append(f'page {i} private text: {m.group(0)!r}')
    if len(starts) >= 4 and (end := _after_chapters(pages, starts)):
        nums = sorted(starts)[:4]
        bounds = [starts[n] for n in nums] + [end]
        sizes = [b - a for a, b in zip(bounds, bounds[1:])]
        mean = sum(sizes) / 4
        for n, size in zip(nums, sizes):
            if abs(size - mean) > balance * mean:
                problems.append(f'chapter {n} has {size} pages, mean {mean:.0f} (±{balance:.0%})')
    return problems


def _after_chapters(pages, starts):
    """First page after chapter 4 that opens the conclusion."""
    for i in range(max(starts.values()), len(pages)):
        if page_opening(pages[i].extract_text() or '') == 'KẾT LUẬN':
            return i + 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--html', default=HERE / 'urd.html')
    ap.add_argument('--pdf', default=HERE.parent / 'URD_DeepSatModels.pdf')
    ap.add_argument('--min-pages', type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')   # Windows console defaults to cp1252
    doc = Path(a.html).read_text(encoding='utf-8')
    problems = html_problems(doc) + link_problems(doc)
    if Path(a.pdf).exists():
        problems += pdf_problems(a.pdf, a.min_pages)
    print('\n'.join(problems) or 'OK')
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
