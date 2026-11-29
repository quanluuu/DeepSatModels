"""Self-check for docs/report/urd/check.py: the rules from SPEC-urd-report.md must catch each defect."""
import importlib.util
from pathlib import Path

from pypdf import PdfWriter

spec = importlib.util.spec_from_file_location('urd_check', Path(__file__).parents[1] / 'docs/report/urd/check.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

GOOD = '''<section class="chapter"><h1 id="c1">Chương 1</h1>
<figure><img src="a.png" style="width:80%"><figcaption>Hình 1.1: Ảnh</figcaption></figure>
<table><caption>Bảng 1.1: Bảng</caption><tr><td>1</td></tr></table>
<pre class="code">x = 1</pre></section>'''


def test_clean_html_passes():
    assert check.html_problems(GOOD) == []


def test_img_without_caption():
    assert any('caption' in p for p in check.html_problems('<p><img src="a.png"></p>'))


def test_figure_with_unnumbered_caption():
    assert check.html_problems('<figure><svg></svg><figcaption>Ảnh</figcaption></figure>')


def test_table_without_caption():
    assert check.html_problems('<table><tr><td>1</td></tr></table>')


def test_stretched_img():
    html = '<figure><img src="a.png" width="10" height="20"><figcaption>Hình 1.1: A</figcaption></figure>'
    assert any('stretch' in p for p in check.html_problems(html))


def test_long_code_line():
    assert check.html_problems('<pre class="code">' + 'x' * 80 + '</pre>') == []
    assert any('code line' in p for p in check.html_problems('<pre class="code">' + 'x' * 81 + '</pre>'))


def test_private_text():
    assert check.html_problems('<p>C:\\Users\\Admin</p>')


def test_unfilled_placeholder():
    assert any('placeholder' in p for p in check.html_problems('<p class="org">[Tên trường]</p>'))


def test_blank_page_and_min_pages(tmp_path):
    w = PdfWriter()
    w.add_blank_page(595, 842)
    pdf = tmp_path / 'a.pdf'
    w.write(pdf)
    problems = check.pdf_problems(pdf, min_pages=2)
    assert any('blank' in p for p in problems)
    assert any('pages' in p for p in problems)


def test_page_opening_skips_page_number():
    # pypdf puts the page number (margin box) before the body text
    assert check.page_opening('38\nCHƯƠNG 2\nTHIẾT KẾ') == 'CHƯƠNG 2'
    assert check.page_opening('CHƯƠNG 1\nPHÂN TÍCH') == 'CHƯƠNG 1'
    assert check.page_opening('120\nKẾT LUẬN\n...') == 'KẾT LUẬN'
    assert check.page_opening('39\n2.1. Nguyên tắc thiết kế') is None


def test_required_links_in_appendix():
    links = ('<section class="chapter appendix"><a href="https://github.com/quanluuu/DeepSatModels">g</a>'
             '<a href="https://hub.docker.com/r/quanluuu/deepsat-api">p</a>'
             '<a href="https://www.figma.com/design/5rXUrmRSR7ZuYUPyP1C54i">d</a>'
             '<a href="https://zenodo.org/records/5012942">z</a></section>')
    assert check.link_problems(links) == []
    missing = check.link_problems(links.replace('figma.com', 'example.com'))
    assert len(missing) == 1 and 'design' in missing[0]
    # a link only in a chapter does not count: the spec asks for the links in an appendix
    assert len(check.link_problems(links.replace('chapter appendix', 'chapter'))) == 4


bspec = importlib.util.spec_from_file_location('urd_build', Path(__file__).parents[1] / 'docs/report/urd/build.py')
build = importlib.util.module_from_spec(bspec)
bspec.loader.exec_module(build)


def test_numbered_chapter():
    toc = []
    out = build.chapter('1', '<h1>Phân tích</h1><h2>Bài toán</h2><figure><figcaption>Ảnh</figcaption></figure>',
                        toc, [], [])
    assert 'CHƯƠNG 1' in out and '1.1. Bài toán' in out and 'Hình 1.1: Ảnh' in out


def test_unnumbered_section():
    toc = []
    out = build.chapter('0', '<h1>Mở đầu</h1><h2>Lý do chọn đề tài</h2>', toc, [], [])
    assert 'CHƯƠNG' not in out and '>Lý do chọn đề tài<' in out
    assert toc == [(1, 'c-mo-dau', 'MỞ ĐẦU'), (2, 'h-mo-dau-1', 'Lý do chọn đề tài')]


def test_front_matter_list_table_needs_no_caption():
    assert check.html_problems('<table class="list"><tr><td>API</td></tr></table>') == []


def test_line_numbers_do_not_count_toward_code_width():
    line = '<span class="ln">12</span>' + 'x' * 80
    assert check.html_problems('<pre class="code">' + line + '</pre>') == []


def test_code_block_has_visible_line_numbers():
    out = build.code_block(build.CODE.search('<pre class="code" data-lang="python">a = 1\nb = 2</pre>'))
    assert '<span class="ln">1</span>' in out and '<span class="ln">2</span>' in out


def test_wrap_html_keeps_spans_balanced():
    parts = build.wrap_html('<span class="k">' + 'a' * 100 + '</span>', 80)
    assert len(parts) == 2
    assert parts[0] == '<span class="k">' + 'a' * 80 + '</span>'
    assert parts[1] == '<span class="k">' + 'a' * 20 + '</span>'


def test_wrap_html_counts_entities_as_one_character():
    parts = build.wrap_html('&lt;' * 90, 80)
    assert parts == ['&lt;' * 80, '&lt;' * 10]


def test_source_listing_wraps_long_lines_and_keeps_line_numbers(tmp_path):
    src = tmp_path / 'm.py'
    src.write_text('x = 1\ny = "' + 'b' * 100 + '"\n', encoding='utf-8')
    out = build.source_block('python', src.read_text(encoding='utf-8'))
    assert '<span class="ln">1</span>' in out and '<span class="ln">2</span>' in out
    assert '<span class="ln">3</span>' not in out          # the wrapped part of line 2 has no number of its own
    assert out.count('<span class="ln">↪</span>') == 1
    # one block per printed line: Paged.js mangles a single <pre> that runs over many pages
    assert out.count('<pre class="row">') == 3
    assert check.html_problems(out) == []


def test_listing_rows_are_checked_for_width():
    row = '<pre class="row"><span class="ln">1</span>' + 'x' * 81 + '</pre>'
    assert check.html_problems('<div class="code listing">' + row + '</div>')


def test_heading_kept_with_next_block():
    out = build.keep_headings('<h2 id="a">1.1. A</h2>\n<h3 id="b">1.1.1. B</h3>\n<p>text</p><p>more</p>')
    assert out.startswith('<div class="keep"><h2 id="a">') and '<p>text</p></div><p>more</p>' in out


def test_heading_before_table_is_not_wrapped():
    html = '<h2 id="a">1.1. A</h2>\n<table><caption>Bảng 1.1: T</caption></table>'
    assert build.keep_headings(html) == html


def test_named_references_resolve():
    figs, tabs = [], []
    body = build.chapter('1', '<h1>A</h1><p>Xem [[bands]] và [[curve]].</p><table><caption data-ref="x0">X</caption>'
                         '</table><table><caption data-ref="bands">Băng</caption></table>'
                         '<figure><figcaption data-ref="curve">Đường</figcaption></figure>', [], figs, tabs)
    assert 'Xem Bảng 1.2 và Hình 1.1.' in build.resolve_refs(body, figs, tabs)


def test_unknown_reference_fails():
    import pytest
    with pytest.raises(KeyError):
        build.resolve_refs('<p>[[missing]]</p>', [], [])


def test_duplicate_reference_name_fails():
    import pytest
    figs, tabs = [], []
    body = build.chapter('1', '<h1>A</h1><table><caption data-ref="x">X</caption></table>'
                         '<table><caption data-ref="x">Y</caption></table>', [], figs, tabs)
    with pytest.raises(ValueError, match='x'):
        build.resolve_refs(body, figs, tabs)


def test_named_section_reference():
    toc, figs, tabs = [], [], []
    body = build.chapter('2', '<h1>B</h1><h2>X</h2><h2>Y</h2><h3 data-ref="sched">Lịch học</h3><p>[[sched]]</p>',
                         toc, figs, tabs)
    assert '<p>Mục 2.2.1</p>' in build.resolve_refs(body, figs, tabs, toc)


def test_reference_number_only():
    toc, figs, tabs = [], [], []
    body = build.chapter('2', '<h1>B</h1><h2 data-ref="a">X</h2><p>mục [[a:n]], [[a]]</p>', toc, figs, tabs)
    assert '<p>mục 2.1, Mục 2.1</p>' in build.resolve_refs(body, figs, tabs, toc)
