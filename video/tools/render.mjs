// Chunked renderer: Playwright (headless Chromium) -> 4 subframes per frame -> ffmpeg tmix -> H.264 -> concat.
// Usage (from video/):  node tools/render.mjs [--workers 8] [--chunk 120] [--from 0] [--to N] [--out out/silent.mp4]
// Needs: npm i playwright, ffmpeg on PATH. Resumable: finished chunks (out/chunks/c00000.mp4) are skipped.
// Silent video only. Output: video/out/silent.mp4 (1920x1080, 60 fps, H.264 CRF 16, yuv420p, bt709).
import { chromium } from 'playwright';
import { spawn } from 'node:child_process';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf('--' + k); return i >= 0 ? argv[i + 1] : d; };
const WORKERS = +opt('workers', 8);
const CHUNK = +opt('chunk', 120);           // frames per chunk (multiple of 1)
const OUT = path.resolve(root, opt('out', 'out/silent.mp4'));
const FPS = 60, SUB = 4;
const timing = JSON.parse(fs.readFileSync(path.join(root, 'timing.json'), 'utf8'));
const TOTAL = Math.round(timing.duration * FPS);
const F0 = +opt('from', 0), F1 = Math.min(+opt('to', TOTAL), TOTAL);
const chunkDir = path.join(root, 'out', 'chunks');
const tmpDir = path.join(root, 'out', 'tmp');
fs.mkdirSync(chunkDir, { recursive: true }); fs.mkdirSync(tmpDir, { recursive: true });
fs.mkdirSync(path.dirname(OUT), { recursive: true });

const subT = i => Math.floor(i / SUB) / FPS + ((i % SUB) - 1.5) / (FPS * SUB);

// tiny static server for video/
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.woff2': 'font/woff2' };
const server = http.createServer((req, res) => {
  const p = path.join(root, decodeURIComponent(req.url.split('?')[0]));
  if (!p.startsWith(root) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(p)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
  fs.createReadStream(p).pipe(res);
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const URL_ = `http://127.0.0.1:${server.address().port}/film/index.html`;

function run(cmd, args) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    let err = ''; p.stderr.on('data', d => { err += d; if (err.length > 8000) err = err.slice(-8000); });
    p.on('close', c => c === 0 ? resolve() : reject(new Error(`${cmd} exit ${c}\n${err}`)));
  });
}

class Shooter {
  constructor(id) { this.id = id; this.browser = null; this.page = null; }
  async open() {
    await this.close();
    this.browser = await chromium.launch({ args: ['--disable-gpu', '--force-color-profile=srgb', '--hide-scrollbars'] });
    this.page = await this.browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
    await this.page.goto(URL_);
    await this.page.waitForFunction('window.READY === true', null, { timeout: 60000 });
  }
  async close() { try { if (this.browser) await this.browser.close(); } catch { } this.browser = null; this.page = null; }
  async shot(t, file) {
    for (let a = 0; a < 4; a++) {
      try {
        if (!this.page) await this.open();
        await this.page.evaluate(x => window.seek(x), t);
        await this.page.screenshot({ path: file, type: 'png' });
        return;
      } catch (e) {
        console.log(`[w${this.id}] retry ${a + 1} at t=${t.toFixed(4)}: ${String(e.message).split('\n')[0]}`);
        await this.close();
      }
    }
    throw new Error('subframe failed: ' + t);
  }
}

const chunks = [];
for (let f = F0; f < F1; f += CHUNK) chunks.push([f, Math.min(F1, f + CHUNK)]);
const name = f => 'c' + String(f).padStart(5, '0');
let next = 0, done = 0;
const t0 = Date.now();

async function worker(id) {
  const sh = new Shooter(id);
  while (true) {
    const k = next++; if (k >= chunks.length) break;
    const [a, b] = chunks[k];
    const mp4 = path.join(chunkDir, name(a) + '.mp4');
    if (fs.existsSync(mp4) && fs.statSync(mp4).size > 1000) { done++; continue; }
    const dir = path.join(tmpDir, name(a)); fs.rmSync(dir, { recursive: true, force: true }); fs.mkdirSync(dir, { recursive: true });
    let n = 1;
    for (let i = a * SUB; i < b * SUB; i++) await sh.shot(subT(i), path.join(dir, `s${String(n++).padStart(5, '0')}.png`));
    const part = mp4 + '.part.mp4';
    await run('ffmpeg', ['-y', '-v', 'error', '-framerate', String(FPS * SUB), '-i', path.join(dir, 's%05d.png'),
      '-vf', `tmix=frames=${SUB}:weights='1 1 1 1',select='eq(mod(n\\,${SUB})\\,${SUB - 1})',setpts=N/(${FPS}*TB),scale=out_color_matrix=bt709:out_range=tv,format=yuv420p`,
      '-r', String(FPS), '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-tune', 'film',
      '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-an', part]);
    fs.renameSync(part, mp4);
    fs.rmSync(dir, { recursive: true, force: true });       // delete PNG chunk as we go
    done++;
    console.log(`[w${id}] chunk ${name(a)} done (${done}/${chunks.length}) ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
  await sh.close();
}

console.log(`frames ${F0}..${F1} of ${TOTAL}, ${chunks.length} chunks, ${WORKERS} workers, duration ${timing.duration}s`);
await Promise.all(Array.from({ length: Math.min(WORKERS, chunks.length) }, (_, i) => worker(i)));

// concat (only when rendering the whole film)
if (F0 === 0 && F1 === TOTAL) {
  const list = path.join(chunkDir, 'list.txt');
  fs.writeFileSync(list, chunks.map(([a]) => `file '${path.join(chunkDir, name(a) + '.mp4').replace(/\\/g, '/')}'`).join('\n') + '\n');
  await run('ffmpeg', ['-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', list, '-c', 'copy', '-movflags', '+faststart', OUT]);
  console.log('wrote', OUT, `in ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
server.close();
process.exit(0);
