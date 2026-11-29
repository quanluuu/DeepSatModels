// Print urd.html to PDF after Paged.js has finished (window.__pagedDone, set in PagedConfig.after).
// --virtual-time-budget prints too early on long documents, so drive Chrome over the DevTools protocol.
// Usage: node print.mjs <chrome.exe> <file:///...urd.html> <out.pdf>   (Node >= 22: global WebSocket, fetch)
import { spawn } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const [chrome, url, out] = process.argv.slice(2);
const port = 9333;
const proc = spawn(chrome, ['--headless', '--disable-gpu', `--remote-debugging-port=${port}`,
  `--user-data-dir=${mkdtempSync(join(tmpdir(), 'urd-'))}`, 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function target() {
  for (let i = 0; i < 100; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = list.find((t) => t.type === 'page');
      if (page) return page.webSocketDebuggerUrl;
    } catch { /* chrome still starting */ }
    await sleep(200);
  }
  throw new Error('chrome did not start');
}

const ws = new WebSocket(await target());
await new Promise((r) => ws.addEventListener('open', r, { once: true }));
let id = 0;
const pending = new Map();
ws.addEventListener('message', (e) => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
});
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const n = ++id;
  pending.set(n, (m) => (m.error ? reject(new Error(`${method}: ${m.error.message}`)) : resolve(m.result)));
  ws.send(JSON.stringify({ id: n, method, params }));
});

try {
  await send('Page.enable');
  await send('Page.navigate', { url });
  const t0 = Date.now();
  for (;;) {
    const r = await send('Runtime.evaluate', { expression: 'window.__pagedDone === true', returnByValue: true });
    if (r.result.value) break;
    if (Date.now() - t0 > 15 * 60e3) throw new Error('Paged.js did not finish in 15 min');
    await sleep(1000);
  }
  const { data } = await send('Page.printToPDF', { preferCSSPageSize: true, printBackground: true,
    displayHeaderFooter: false, transferMode: 'ReturnAsBase64' });
  writeFileSync(out, Buffer.from(data, 'base64'));
  console.log(`rendered in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
} finally {
  ws.close();
  proc.kill();
}
