// Headless check of the web demo.
// Usage: NODE_PATH=<dir with node_modules/playwright> node tools/web_check.mjs <web dir> <out.png>
import { createRequire } from "node:module";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { mkdirSync } from "node:fs";

// ESM ignores NODE_PATH, so resolve playwright through require (which honors it).
const { chromium } = createRequire(import.meta.url)("playwright");
const webDir = resolve(process.argv[2] || "web");
const outPng = resolve(process.argv[3] || "results/demo.png");
const PORT = 8765;
const server = spawn("python3", ["-m", "http.server", String(PORT), "--directory", webDir], { stdio: "ignore" });
const kill = () => { try { server.kill("SIGKILL"); } catch (e) {} };
process.on("exit", kill);

const failures = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let summary = {};
try {
  for (let i = 0; i < 50; i++) {
    try { if ((await fetch(`http://localhost:${PORT}/`)).ok) break; } catch (e) {}
    await sleep(100);
  }
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const consoleErrors = [], pageErrors = [];
  page.on("console", (m) => { if (m.type() === "error") consoleErrors.push(m.text()); });
  page.on("pageerror", (e) => pageErrors.push(String(e)));
  page.on("requestfailed", (r) => consoleErrors.push("requestfailed: " + r.url()));
  await page.goto(`http://localhost:${PORT}/?fast=1`);
  let timedOut = false;
  try { await page.waitForFunction(() => window.__demo && window.__demo.done, null, { timeout: 120000 }); }
  catch (e) { timedOut = true; }
  await sleep(300);
  const d = await page.evaluate(() => window.__demo);
  mkdirSync(dirname(outPng), { recursive: true });
  await page.screenshot({ path: outPng });
  await browser.close();
  const trials = JSON.parse(readFileSync(resolve(webDir, "data/trials.json"), "utf8")).trials;
  const expectCorrect = trials.filter((t) => t.correct).length;
  const check = (name, ok) => { if (!ok) failures.push(name); };
  check("done_within_120s", !timedOut);
  check("no_console_errors", consoleErrors.length === 0);
  check("no_page_errors", pageErrors.length === 0);
  check("mode_onnx", d.mode === "onnx");
  check("nTrials_42", d.nTrials === 42);
  check("played_42", d.played === 42);
  check("maxProbDiff_lt_1e-3", typeof d.maxProbDiff === "number" && d.maxProbDiff >= 0 && d.maxProbDiff < 1e-3);
  check("correct_matches_json", d.correct === expectCorrect);
  summary = { ok: failures.length === 0, failures, mode: d.mode, nTrials: d.nTrials, played: d.played, correct: d.correct,
              expectedCorrect: expectCorrect, maxProbDiff: d.maxProbDiff, consoleErrors, pageErrors, png: outPng };
} catch (e) {
  failures.push("exception: " + e);
  summary = { ok: false, failures };
} finally {
  kill();
}
console.log(JSON.stringify(summary));
process.exit(summary.ok ? 0 : 1);
