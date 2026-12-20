// Usage: node tools/snap.mjs [--port 8765] t1 t2 ...   -> video/stills/t_<time>.png
import { chromium } from 'playwright';
import fs from 'fs'; import path from 'path'; import { fileURLToPath } from 'url';
const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const args = process.argv.slice(2);
let port = 8765, base = null; const times = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--port') port = +args[++i]; else if (args[i] === '--url') base = args[++i]; else times.push(parseFloat(args[i]));
}
const url = base || `http://127.0.0.1:${port}/film/index.html`;
const outDir = path.join(root, 'stills'); fs.mkdirSync(outDir, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
page.on('pageerror', e => console.log('PAGEERROR', e.message));
page.on('console', m => { if (m.type() === 'error') console.log('CONSOLE', m.text()); });
await page.goto(url);
await page.waitForFunction('window.READY === true', null, { timeout: 30000 });
for (const t of times) {
  await page.evaluate(x => window.seek(x), t);
  const f = path.join(outDir, `t_${t.toFixed(2).padStart(6, '0')}.png`);
  await page.screenshot({ path: f });
  console.log(f);
}
await browser.close();
process.exit(0);
