import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { preview } from 'vite';

const require = createRequire(import.meta.url);
let chromium;
try {
  ({ chromium } = require('playwright-core'));
} catch {
  throw new Error('playwright-core is not installed. Run `npm install --no-save playwright-core` before invoking verify_ws_daemon.mjs.');
}

const ROOT = path.resolve(import.meta.dirname, '..');
const SHELL_DIR = path.join(ROOT, 'apps', 'shell-tauri');
const OUT_DIR = path.join(ROOT, 'verification');
fs.mkdirSync(OUT_DIR, { recursive: true });

function startRustDaemon() {
  return new Promise((resolve, reject) => {
    const binName = process.platform === 'win32' ? 'kite-cli.exe' : 'kite-cli';
    const cliExe = process.env.KITE_CLI_PATH || path.join(ROOT, 'target', 'release', binName);
    const proc = spawn(cliExe, ['serve', path.join(ROOT, 'fixtures'), '0'], {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let buf = '';
    let settled = false;
    const info = {};

    proc.stdout.on('data', (chunk) => {
      buf += chunk.toString('utf8');
      for (const line of buf.split(/\r?\n/)) {
        if (line.startsWith('URL=')) info.url = line.slice(4).trim();
        if (line.startsWith('WS_URL=')) info.wsUrl = line.slice(7).trim();
        if (line.startsWith('TOKEN=')) info.token = line.slice(6).trim();
      }
      if (!settled && info.url && info.token) {
        settled = true;
        resolve({ proc, ...info });
      }
    });
    proc.stderr.on('data', (chunk) => {
      process.stderr.write(`[kite-studiod] ${chunk}`);
    });
    proc.on('error', (err) => {
      if (!settled) { settled = true; reject(err); }
    });
    proc.on('exit', (code) => {
      if (!settled) { settled = true; reject(new Error(`kite-cli exited early (${code})`)); }
    });
    setTimeout(() => {
      if (!settled) { settled = true; reject(new Error('Timeout starting kite-studiod')); }
    }, 15000);
  });
}

async function main() {
  const daemon = await startRustDaemon();
  console.log('Started kite-studiod:', daemon.url);

  const server = await preview({
    root: SHELL_DIR,
    preview: { port: 5182, strictPort: true, host: '127.0.0.1' },
  });
  console.log('Vite preview listening on http://127.0.0.1:5182');

  const defaultChrome =
    process.platform === 'win32'
      ? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'
      : process.platform === 'darwin'
        ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
        : undefined;
  const chromePath = process.env.CHROME_PATH || defaultChrome;
  const browser = await chromium.launch({
    ...(chromePath && fs.existsSync(chromePath) ? { executablePath: chromePath } : {}),
    headless: true,
    args: ['--headless=new', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--disable-gpu-sandbox'],
  });

  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 960 } });
    const page = await context.newPage();
    page.on('console', (m) => { if (m.type() === 'error') console.error('[PAGE_ERR]', m.text()); });
    page.on('pageerror', (e) => console.error('[PAGE_EXC]', e.message));

    const url = `http://127.0.0.1:5182/?daemon=${encodeURIComponent(daemon.url)}&token=${encodeURIComponent(daemon.token)}&complex=2HYY&preset=waxy-sss&samples=96&oidn=1`;
    await page.goto(url, { waitUntil: 'domcontentloaded' });

    const deadline = Date.now() + 120_000;
    let state = null;
    while (Date.now() < deadline) {
      state = await page.evaluate(() => {
        if (window.__KITE_ERROR__) return { error: window.__KITE_ERROR__ };
        return window.__KITE_STUDIO__ ? window.__KITE_STUDIO__.getState() : null;
      });
      if (state?.error) throw new Error(`Studio error: ${state.error}`);
      if (state?.complete) break;
      await new Promise((r) => setTimeout(r, 300));
    }
    if (!state?.complete) throw new Error('Timeout waiting for WS render completion');

    // Run 3x 4 MiB WS Binary IPC bench + 24-frame 30Hz Rust pose stream!
    const ipcRuns = await page.evaluate(async () => {
      const runs = [];
      for (let i = 0; i < 3; i++) runs.push(await window.__KITE_STUDIO__.runIpcBench(4194304));
      return runs;
    });
    const poseStream = await page.evaluate(() => window.__KITE_STUDIO__.runPoseStreamTest(24));

    // Re-render final pose cleanly to 96 spp for crisp UI screenshot
    const deadline2 = Date.now() + 90_000;
    while (Date.now() < deadline2) {
      const st = await page.evaluate(() => window.__KITE_STUDIO__.getState());
      if (st?.complete) break;
      await new Promise((r) => setTimeout(r, 300));
    }
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));

    const uiShot = path.join(OUT_DIR, 'kite_studio_workbench_ui.png');
    await page.screenshot({ path: uiShot });

    const diagnostics = await page.evaluate(() => window.__KITE_STUDIO__.getDiagnostics());
    const report = {
      status: 'PASS',
      transport: state.transport,
      crossOriginIsolated: diagnostics.crossOriginIsolated,
      manifest: state.manifest,
      render2HYY: {
        triangles: state.triangles,
        geomBuildMs: state.buildMs,
        renderElapsedMs: state.renderElapsedMs,
        samples: state.samples,
      },
      wsIpc4MiBRuns: ipcRuns,
      wsPoseStream: poseStream,
      diagnostics,
    };
    fs.writeFileSync(
      path.join(OUT_DIR, 'ws_daemon_report.json'),
      JSON.stringify(report, (_k, v) => (typeof v === 'bigint' ? v.toString() : v), 2),
      'utf8'
    );
    console.log('WS_DAEMON_VERIFY_PASS:', JSON.stringify({
      transport: report.transport,
      crossOriginIsolated: report.crossOriginIsolated,
      renderMs: report.render2HYY.renderElapsedMs,
      ipc4MiBMs: ipcRuns.map((r) => Number(r.roundTripMs.toFixed(2))),
      poseReceived: poseStream.stats.receivedCount,
      poseApplied: poseStream.stats.appliedCount,
    }));
  } finally {
    await browser.close();
    server.httpServer.close();
    daemon.proc.kill();
  }
}

main().catch((err) => {
  console.error('WS_VERIFY_FATAL:', err);
  process.exit(1);
});
