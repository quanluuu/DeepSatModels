// Logical page numbers after Paged.js: cover none, front matter i, ii, ..., body 1, 2, ...
// Chrome scopes Paged.js's per-page counter-reset to one page only, so numbers are written here instead.
function urdPageNumbers() {
  const pages = [...document.querySelectorAll('.pagedjs_page')];
  const pageOf = (el) => pages.indexOf(el.closest('.pagedjs_page'));
  const first = (sel) => { const el = document.querySelector(sel); return el ? pageOf(el) : pages.length; };
  const front = first('section.front');
  const body = first('section.chapter');
  const roman = (n) => [['x', 10], ['ix', 9], ['v', 5], ['iv', 4], ['i', 1]]
    .reduce((s, [r, v]) => { while (n >= v) { s += r; n -= v; } return s; }, '');
  const label = (i) => (i < front ? '' : i < body ? roman(i - front + 1) : String(i - body + 1));

  const css = [];
  pages.forEach((p, i) => {
    css.push(`.pagedjs_page[data-page-number="${p.dataset.pageNumber}"] .pagedjs_margin-bottom-center ` +
             `.pagedjs_margin-content::after { content: "${label(i)}" !important; }`);
  });
  document.querySelectorAll('ul.toc a').forEach((a) => {
    const target = document.getElementById(a.getAttribute('href').slice(1));
    if (target) a.dataset.pn = label(pageOf(target));
  });
  css.push('ul.toc a[data-pn]::after { content: attr(data-pn) !important; }');
  const style = document.createElement('style');
  style.textContent = css.join('\n');
  document.head.appendChild(style);
}
