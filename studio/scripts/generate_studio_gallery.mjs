import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';

const ROOT = path.resolve(import.meta.dirname, '..');
const FIXTURES_DIR = path.join(ROOT, 'fixtures');
const DIST_DIR = path.join(ROOT, 'apps', 'shell-tauri', 'dist');
const RENDERS_DIR = path.join(ROOT, 'docs', 'assets', 'renders');
const TELEMETRY_OUT =
  process.env.KITE_GALLERY_TELEMETRY_OUT ||
  path.join(os.tmpdir(), 'kite_studio_gallery_telemetry.json');

const TARGET_WIDTH = 1440;
const TARGET_HEIGHT = 1080;
const TARGET_SAMPLES = 96;

const GALLERY_TARGETS = [
  { id: 1, file: '01_2HYY_waxy_sss_gold.png', complex: '2HYY', preset: 'waxy-sss' },
  { id: 2, file: '02_2HYY_frosted_glass_metal.png', complex: '2HYY', preset: 'frosted-glass' },
  { id: 3, file: '03_2HYY_jade_sss_copper_light.png', complex: '2HYY', preset: 'jade-sss' },
  { id: 4, file: '04_2HYY_porcelain_publication.png', complex: '2HYY', preset: 'chimerax-porcelain' },
  { id: 5, file: '05_4DFR_obsidian_gold_ruby.png', complex: '4DFR', preset: 'gold-obsidian' },
  { id: 6, file: '06_3HTB_waxy_sss_gold.png', complex: '3HTB', preset: 'waxy-sss' },
];

function parseOnlyIds(argv) {
  const arg = argv.find((a) => a.startsWith('--only='));
  if (!arg) return null;
  const ids = new Set(
    arg
      .slice('--only='.length)
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isInteger(n) && n > 0)
  );
  return ids.size > 0 ? ids : null;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function resolveKiteCliBin() {
  if (process.env.KITE_CLI_BIN && fs.existsSync(process.env.KITE_CLI_BIN)) {
    return process.env.KITE_CLI_BIN;
  }
  const binName = process.platform === 'win32' ? 'kite-cli.exe' : 'kite-cli';
  const localAppData =
    process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local');
  const candidates = [
    path.join(localAppData, 'KITE-STUDIO-target', 'workspace', 'release', binName),
    path.join(localAppData, 'KITE-STUDIO-target', 'workspace', 'debug', binName),
    path.join(ROOT, 'target', 'release', binName),
    path.join(ROOT, 'target', 'debug', binName),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error(
    `kite-cli binary not found. Checked:\n${candidates.map((c) => `  - ${c}`).join('\n')}`
  );
}

function resolveChromeBin() {
  const candidates =
    process.platform === 'win32'
      ? [
          process.env.CHROME_PATH,
          'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
          'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
          'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
          'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
        ]
      : process.platform === 'darwin'
        ? [
            process.env.CHROME_PATH,
            '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
            '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
          ]
        : [
            process.env.CHROME_PATH,
            '/usr/bin/google-chrome',
            '/usr/bin/chromium',
            '/usr/bin/chromium-browser',
          ];
  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  throw new Error('Could not find Chrome or Edge binary on this machine.');
}

function startRustDaemon(cliExe) {
  if (!fs.existsSync(path.join(DIST_DIR, 'index.html'))) {
    throw new Error(
      `Frontend dist bundle not found at ${DIST_DIR}. Build apps/shell-tauri before running this script.`
    );
  }
  return new Promise((resolve, reject) => {
    const proc = spawn(
      cliExe,
      ['serve', FIXTURES_DIR, '0', '--web-dir', DIST_DIR],
      {
        cwd: ROOT,
        stdio: ['ignore', 'pipe', 'pipe'],
      }
    );
    let stdoutBuf = '';
    let settled = false;
    const info = {};

    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        try {
          proc.kill();
        } catch {}
        reject(new Error('Timeout waiting for kite-cli serve startup'));
      }
    }, 20000);

    proc.stdout.on('data', (chunk) => {
      stdoutBuf += chunk.toString('utf8');
      for (const line of stdoutBuf.split(/\r?\n/)) {
        if (line.startsWith('URL=')) info.url = line.slice(4).trim();
        else if (line.startsWith('WS_URL=')) info.wsUrl = line.slice(7).trim();
        else if (line.startsWith('TOKEN=')) info.token = line.slice(6).trim();
      }
      if (!settled && info.url && info.token) {
        settled = true;
        clearTimeout(timer);
        resolve({ proc, ...info });
      }
    });

    proc.stderr.on('data', (chunk) => {
      process.stderr.write(`[kite-studiod] ${chunk}`);
    });

    proc.on('error', (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(err);
      }
    });

    proc.on('exit', (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(new Error(`kite-cli exited unexpectedly with code ${code}`));
      }
    });
  });
}

class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.eventHandlers = new Map();
  }

  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', () => resolve(), { once: true });
      this.ws.addEventListener('error', (ev) => reject(new Error(`CDP WebSocket error: ${ev.message || 'connect failed'}`)), { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      let msg;
      try {
        msg = JSON.parse(String(ev.data));
      } catch {
        return;
      }
      if (msg.id && this.pending.has(msg.id)) {
        const entry = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        clearTimeout(entry.timer);
        if (msg.error) {
          entry.reject(new Error(`CDP ${entry.method}: ${msg.error.message} (${msg.error.code})`));
        } else {
          entry.resolve(msg.result || {});
        }
      } else if (msg.method) {
        const list = this.eventHandlers.get(msg.method);
        if (list) {
          for (const fn of list) {
            try {
              fn(msg.params || {});
            } catch {}
          }
        }
      }
    });
  }

  on(method, fn) {
    if (!this.eventHandlers.has(method)) this.eventHandlers.set(method, []);
    this.eventHandlers.get(method).push(fn);
  }

  send(method, params = {}, timeoutMs = 60000) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      const timer = setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`CDP timeout after ${timeoutMs} ms for ${method}`));
        }
      }, timeoutMs);
      this.pending.set(id, { method, resolve, reject, timer });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evaluate(expressionOrFn, { awaitPromise = true, timeoutMs = 120000 } = {}) {
    const expression =
      typeof expressionOrFn === 'function'
        ? `(${expressionOrFn.toString()})()`
        : String(expressionOrFn);
    const res = await this.send(
      'Runtime.evaluate',
      {
        expression,
        awaitPromise,
        returnByValue: true,
      },
      timeoutMs
    );
    if (res.exceptionDetails) {
      const desc =
        res.exceptionDetails.exception?.description ||
        res.exceptionDetails.text ||
        'Unknown JS evaluation exception';
      throw new Error(`Page evaluation error: ${desc}`);
    }
    return res.result ? res.result.value : undefined;
  }

  async close() {
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(new Error('CDP client closed'));
    }
    this.pending.clear();
    if (this.ws && this.ws.readyState <= WebSocket.OPEN) {
      try {
        this.ws.close();
      } catch {}
    }
  }
}

async function launchChromeWithCdp(chromeBin, { headless = true } = {}) {
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kite-gallery-chrome-'));
  const args = [
    ...(headless ? ['--headless=new'] : ['--window-position=-3200,-3200']),
    `--user-data-dir=${userDataDir}`,
    '--remote-debugging-port=0',
    '--window-size=1600,1200',
    '--force-device-scale-factor=1',
    '--high-dpi-support=1',
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--disable-gpu-sandbox',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    '--no-first-run',
    '--no-default-browser-check',
    'about:blank',
  ];

  const proc = spawn(chromeBin, args, {
    cwd: ROOT,
    stdio: ['ignore', 'ignore', 'pipe'],
  });
  let chromeStderr = '';
  proc.stderr.on('data', (d) => {
    chromeStderr += d.toString('utf8');
  });

  const activePortFile = path.join(userDataDir, 'DevToolsActivePort');
  const deadline = Date.now() + 20000;
  let debugPort = null;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`Chrome exited early (${proc.exitCode}): ${chromeStderr.slice(-1000)}`);
    }
    if (fs.existsSync(activePortFile)) {
      const txt = fs.readFileSync(activePortFile, 'utf8').trim();
      const firstLine = txt.split(/\r?\n/)[0]?.trim();
      const p = Number(firstLine);
      if (Number.isInteger(p) && p > 0) {
        debugPort = p;
        break;
      }
    }
    await sleep(100);
  }
  if (!debugPort) {
    try {
      proc.kill();
    } catch {}
    throw new Error(`Timed out reading Chrome DevToolsActivePort. stderr=${chromeStderr.slice(-1000)}`);
  }

  let targetWsUrl = null;
  const listDeadline = Date.now() + 10000;
  while (Date.now() < listDeadline) {
    try {
      const resp = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
      if (resp.ok) {
        const targets = await resp.json();
        const pageTarget =
          targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) ||
          targets.find((t) => t.webSocketDebuggerUrl);
        if (pageTarget) {
          targetWsUrl = pageTarget.webSocketDebuggerUrl;
          break;
        }
      }
    } catch {}
    await sleep(100);
  }
  if (!targetWsUrl) {
    try {
      proc.kill();
    } catch {}
    throw new Error(`No CDP page target found on port ${debugPort}`);
  }

  const cdp = new CdpClient(targetWsUrl);
  await cdp.connect();
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: TARGET_WIDTH,
    height: TARGET_HEIGHT,
    deviceScaleFactor: 1,
    mobile: false,
  });

  return {
    proc,
    cdp,
    userDataDir,
    async dispose() {
      await cdp.close();
      try {
        proc.kill();
      } catch {}
      await sleep(300);
      try {
        fs.rmSync(userDataDir, { recursive: true, force: true });
      } catch {}
    },
  };
}

function isSoftwareAdapter(adapterName) {
  const s = String(adapterName || '').toLowerCase();
  return (
    !s ||
    s.includes('swiftshader') ||
    s.includes('warp') ||
    s.includes('microsoft basic render') ||
    s.includes('llvmpipe') ||
    s.includes('software')
  );
}

function parsePngDimensions(buf) {
  const PNG_SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  if (!Buffer.isBuffer(buf) || buf.length < 24 || !buf.subarray(0, 8).equals(PNG_SIG)) {
    throw new Error('Captured buffer is not a valid PNG signature');
  }
  const ihdrTag = buf.subarray(12, 16).toString('ascii');
  if (ihdrTag !== 'IHDR') {
    throw new Error(`Expected PNG IHDR chunk, got ${ihdrTag}`);
  }
  const width = buf.readUInt32BE(16);
  const height = buf.readUInt32BE(20);
  return { width, height };
}

async function waitForStudioReady(cdp, expectedComplex, expectedPreset, timeoutMs = 180000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const st = await cdp.evaluate(() => {
      if (window.__KITE_ERROR__) return { fatalError: window.__KITE_ERROR__ };
      return window.__KITE_STUDIO__ ? window.__KITE_STUDIO__.getState() : null;
    });
    if (st?.fatalError) {
      throw new Error(`KITE Studio reported error: ${st.fatalError}`);
    }
    const oidnOk = !st?.diagnostics?.oidn?.enabled || st?.diagnostics?.oidn?.complete === true;
    const avgSamples = Number(st?.samples?.avg ?? 0);
    if (
      st &&
      st.studioReady === true &&
      st.complex === expectedComplex &&
      st.preset === expectedPreset &&
      st.stage === 'complete' &&
      st.complete === true &&
      oidnOk &&
      st.triangles > 0 &&
      avgSamples >= TARGET_SAMPLES - 0.5
    ) {
      return st;
    }
    await sleep(250);
  }
  throw new Error(`Timed out waiting for complete WebGPU+OIDN render (${expectedComplex} / ${expectedPreset})`);
}

async function captureStudioFramePng(cdp) {
  await cdp.evaluate(
    () =>
      new Promise((resolve) =>
        requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(resolve, 120)))
      )
  );

  // First try direct canvas readback (guaranteed 1440x1080 exact render buffer with preserveDrawingBuffer:true),
  // verifying non-blank opaque pixel variance before accepting it.
  const canvasProbe = await cdp.evaluate(async () => {
    const dataUrl = await new Promise((resolve) => {
      requestAnimationFrame(() => {
        try {
          resolve(window.__KITE_STUDIO__?.exportStudioPngDataUrl?.() || null);
        } catch {
          resolve(null);
        }
      });
    });
    if (!dataUrl || typeof dataUrl !== 'string' || !dataUrl.startsWith('data:image/png;base64,')) {
      return { ok: false, reason: 'missing-data-url' };
    }
    const img = new Image();
    img.src = dataUrl;
    await new Promise((res, rej) => {
      img.onload = res;
      img.onerror = rej;
    });
    const probeW = 96;
    const probeH = 72;
    const cv = document.createElement('canvas');
    cv.width = probeW;
    cv.height = probeH;
    const ctx = cv.getContext('2d');
    ctx.drawImage(img, 0, 0, probeW, probeH);
    const px = ctx.getImageData(0, 0, probeW, probeH).data;
    let minLuma = 255;
    let maxLuma = 0;
    let minAlpha = 255;
    for (let i = 0; i < px.length; i += 4) {
      const a = px[i + 3];
      if (a < minAlpha) minAlpha = a;
      const luma = 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
      if (luma < minLuma) minLuma = luma;
      if (luma > maxLuma) maxLuma = luma;
    }
    const spread = maxLuma - minLuma;
    return {
      ok: img.naturalWidth === 1440 && img.naturalHeight === 1080 && spread >= 8 && minAlpha >= 250,
      width: img.naturalWidth,
      height: img.naturalHeight,
      spread,
      minAlpha,
      dataUrl: spread >= 8 && minAlpha >= 250 ? dataUrl : null,
    };
  });

  if (canvasProbe?.ok && canvasProbe.dataUrl) {
    const b64 = canvasProbe.dataUrl.slice('data:image/png;base64,'.length);
    return { buffer: Buffer.from(b64, 'base64'), source: 'canvas.toDataURL' };
  }

  const rect = await cdp.evaluate(() => {
    const el = document.getElementById('viewport');
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { x: r.left, y: r.top, width: r.width, height: r.height };
  });
  const clip =
    rect && rect.width >= 1439 && rect.height >= 1079
      ? { x: rect.x, y: rect.y, width: TARGET_WIDTH, height: TARGET_HEIGHT, scale: 1 }
      : { x: 0, y: 0, width: TARGET_WIDTH, height: TARGET_HEIGHT, scale: 1 };

  const shot = await cdp.send('Page.captureScreenshot', {
    format: 'png',
    clip,
  });
  return { buffer: Buffer.from(shot.data, 'base64'), source: 'CDP.captureScreenshot' };
}

async function openHardwareWebgpuSession(chromeBin, launchUrl) {
  for (const headless of [true, false]) {
    console.log(`Launching Chrome (${headless ? 'headless=new' : 'offscreen windowed'})...`);
    const session = await launchChromeWithCdp(chromeBin, { headless });
    session.cdp.on('Runtime.exceptionThrown', (p) => {
      console.error('[Browser Exception]', p.exceptionDetails?.exception?.description || p.exceptionDetails?.text);
    });
    try {
      await session.cdp.send('Page.navigate', { url: launchUrl });
      const warmupState = await waitForStudioReady(session.cdp, '2HYY', 'pocket-publication', 180000);
      const adapterName = warmupState.gpu || warmupState.diagnostics?.gpu?.adapterName || '';
      console.log(
        `Warmup complete: backend=${warmupState.renderBackend}, gpu="${adapterName}", oidn=${warmupState.diagnostics?.oidn?.complete}`
      );
      if (
        warmupState.renderBackend === 'webgpu' &&
        warmupState.diagnostics?.oidn?.enabled === true &&
        !isSoftwareAdapter(adapterName)
      ) {
        return { session, warmupState };
      }
      console.warn(
        `Adapter not suitable for hardware WebGPU gallery capture (backend=${warmupState.renderBackend}, gpu="${adapterName}"). Retrying...`
      );
      await session.dispose();
    } catch (err) {
      console.warn(`Chrome launch (${headless ? 'headless=new' : 'windowed'}) failed during warmup: ${err.message}`);
      await session.dispose();
      if (!headless) throw err;
    }
  }
  throw new Error('Could not acquire a hardware WebGPU adapter + Intel OIDN session in Chrome.');
}

async function main() {
  fs.mkdirSync(RENDERS_DIR, { recursive: true });
  const cliExe = resolveKiteCliBin();
  const chromeBin = resolveChromeBin();
  console.log(`Using kite-cli: ${cliExe}`);
  console.log(`Using browser:  ${chromeBin}`);

  const daemon = await startRustDaemon(cliExe);
  console.log(`Started kite-studiod at ${daemon.url}`);

  let session = null;
  try {
    const launchUrl =
      `${daemon.url}/?daemon=${encodeURIComponent(daemon.url)}` +
      `&token=${encodeURIComponent(daemon.token)}` +
      `&tab=studio&hud=0&complex=2HYY&preset=pocket-publication` +
      `&surfaceQuality=pub&surfaceSmoothness=7` +
      `&width=${TARGET_WIDTH}&height=${TARGET_HEIGHT}&samples=${TARGET_SAMPLES}&oidn=1`;

    const opened = await openHardwareWebgpuSession(chromeBin, launchUrl);
    session = opened.session;
    const { cdp, warmupState } = { cdp: session.cdp, warmupState: opened.warmupState };

    const transport = await cdp.evaluate(() => window.__KITE_STUDIO__?.getTransportKind?.());
    if (transport !== 'ws-daemon') {
      throw new Error(`Expected transport 'ws-daemon' for Rust Connolly SES, got '${transport}'`);
    }

    const onlyIds = parseOnlyIds(process.argv.slice(2));
    const selectedTargets = onlyIds
      ? GALLERY_TARGETS.filter((t) => onlyIds.has(t.id))
      : GALLERY_TARGETS;
    if (selectedTargets.length === 0) {
      throw new Error('No gallery target IDs matched --only filter.');
    }

    let currentComplex = '2HYY';
    const results = [];

    for (const item of selectedTargets) {
      console.log(`\nRendering #${item.id}: ${item.file} (${item.complex} / ${item.preset})...`);
      if (item.complex !== currentComplex) {
        await cdp.evaluate(
          `window.__KITE_STUDIO__.setComplex(${JSON.stringify(item.complex)})`
        );
        currentComplex = item.complex;
      }

      await cdp.evaluate(
        `window.__KITE_STUDIO__.setPreset(${JSON.stringify(item.preset)}, { applyVisibility: true })`
      );

      const st = await waitForStudioReady(cdp, item.complex, item.preset, 180000);
      const { buffer, source } = await captureStudioFramePng(cdp);
      const dims = parsePngDimensions(buffer);
      if (dims.width !== TARGET_WIDTH || dims.height !== TARGET_HEIGHT) {
        throw new Error(`Expected ${TARGET_WIDTH}x${TARGET_HEIGHT} PNG for ${item.file}, got ${dims.width}x${dims.height}`);
      }

      const outPath = path.join(RENDERS_DIR, item.file);
      fs.writeFileSync(outPath, buffer);

      const sppPerSec = Number(st.samples?.samplesPerSecond ?? 0);
      const record = {
        id: item.id,
        file: item.file,
        complex: item.complex,
        preset: item.preset,
        captureSource: source,
        width: dims.width,
        height: dims.height,
        bytes: buffer.length,
        triangles: st.triangles,
        geometryBuildMs: st.buildMs,
        bvhInitMs: st.bvhInitMs,
        surfaceComputeMs: st.surfaceMetrics?.compute_ms ?? null,
        surfaceTriangles: st.surfaceMetrics?.triangle_count ?? null,
        surfaceResolutionA: st.surfaceMetrics?.grid_spacing_angstrom ?? null,
        renderElapsedMs: st.renderElapsedMs,
        sppAvg: Number((st.samples?.avg ?? 0).toFixed(1)),
        sppPerSec: Number(sppPerSec.toFixed(2)),
        oidnComplete: Boolean(st.diagnostics?.oidn?.complete),
      };
      results.push(record);
      console.log(
        `  Saved ${item.file} (${source}, ${dims.width}x${dims.height}, ${(buffer.length / 1024).toFixed(0)} KiB) · ` +
          `${record.triangles.toLocaleString()} tris · SES ${record.surfaceResolutionA?.toFixed(2) ?? '?'} A (${record.surfaceComputeMs ?? '?'} ms) · ` +
          `${(record.renderElapsedMs / 1000).toFixed(2)} s (${record.sppPerSec} spp/s)`
      );
    }

    let mergedResults = results;
    if (onlyIds && fs.existsSync(TELEMETRY_OUT)) {
      try {
        const existing = JSON.parse(fs.readFileSync(TELEMETRY_OUT, 'utf8'));
        if (Array.isArray(existing?.results)) {
          const byId = new Map(existing.results.map((r) => [r.id, r]));
          for (const r of results) byId.set(r.id, r);
          mergedResults = GALLERY_TARGETS.map((t) => byId.get(t.id)).filter(Boolean);
        }
      } catch {}
    }

    const report = {
      generatedAt: new Date().toISOString(),
      gpu: warmupState.gpu,
      transport,
      resolution: `${TARGET_WIDTH}x${TARGET_HEIGHT}`,
      targetSamples: TARGET_SAMPLES,
      oidnEnabled: true,
      surfaceQuality: 'pub',
      surfaceSmoothness: 7,
      results: mergedResults,
    };
    fs.mkdirSync(path.dirname(TELEMETRY_OUT), { recursive: true });
    fs.writeFileSync(TELEMETRY_OUT, JSON.stringify(report, null, 2), 'utf8');
    console.log(`\nTelemetry written to ${TELEMETRY_OUT}`);
  } finally {
    if (session) await session.dispose();
    try {
      daemon.proc.kill();
    } catch {}
  }
}

main().catch((err) => {
  console.error('GALLERY_GENERATE_FATAL:', err);
  process.exit(1);
});
