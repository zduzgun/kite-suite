import { execFileSync, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const BIN_DIR = path.join(ROOT, 'apps', 'shell-tauri', 'src-tauri', 'resources', 'bin');
const VINA_TAG = 'v1.2.7';
const RELEASE_BASE = `https://github.com/forlilab/AutoDock-Vina/releases/download/${VINA_TAG}/`;

export const VINA_ASSETS = Object.freeze({
  'win32-x64': {
    assetName: 'vina_1.2.7_win.exe',
    destName: 'vina.exe',
    size: 1233920,
    sha256: 'e0c4b2715e0c1a74f6e92d0f3be0328ac97542eafbc111e6b1efad897a73cce5',
  },
  'linux-x64': {
    assetName: 'vina_1.2.7_linux_x86_64',
    destName: 'vina',
    size: 4056088,
    sha256: 'f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644',
  },
  'linux-arm64': {
    assetName: 'vina_1.2.7_linux_aarch64',
    destName: 'vina',
    size: 4414616,
    sha256: 'd30c18a7d5f6f8ea9146e1cbc0aa7ade0bbb105b54ece08b4e5a7fa53edb6c62',
  },
  'darwin-arm64': {
    assetName: 'vina_1.2.7_mac_aarch64',
    destName: 'vina',
    size: 1171704,
    sha256: '823c2bbacf26d72183861322345f0a89736aca66c8e81054c66f93af5ad623f1',
  },
  'darwin-x64': {
    assetName: 'vina_1.2.7_mac_x86_64',
    destName: 'vina',
    size: 1215392,
    sha256: '9f44ccbb163223613283a75d0be53235d9e63f4da08292cb7196144f9838b7f9',
  },
});

function hashFile(filePath) {
  const hash = crypto.createHash('sha256');
  hash.update(fs.readFileSync(filePath));
  return hash.digest('hex');
}

function downloadAndVerify(spec, targetPath) {
  const url = RELEASE_BASE + spec.assetName;
  const tmpPath = `${targetPath}.download.${process.pid}`;

  const getWithRedirects = (currentUrl, redirects = 0) =>
    new Promise((resolve, reject) => {
      if (redirects > 10) {
        reject(new Error(`Too many HTTP redirects downloading ${url}`));
        return;
      }
      const req = https.get(
        currentUrl,
        { headers: { 'User-Agent': 'KITE-Studio-fetch-vina' } },
        (res) => {
          if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
            res.resume();
            const nextUrl = new URL(res.headers.location, currentUrl).toString();
            resolve(getWithRedirects(nextUrl, redirects + 1));
            return;
          }
          if (res.statusCode !== 200) {
            res.resume();
            reject(new Error(`HTTP ${res.statusCode} downloading ${currentUrl}`));
            return;
          }
          const hash = crypto.createHash('sha256');
          let byteCount = 0;
          const out = fs.createWriteStream(tmpPath);
          res.on('data', (chunk) => {
            hash.update(chunk);
            byteCount += chunk.length;
          });
          res.pipe(out);
          out.on('finish', () => {
            out.close(() => {
              const digest = hash.digest('hex');
              if (byteCount !== spec.size) {
                fs.rmSync(tmpPath, { force: true });
                reject(
                  new Error(
                    `Size mismatch for ${spec.assetName}: expected ${spec.size} bytes, got ${byteCount}`
                  )
                );
                return;
              }
              if (digest !== spec.sha256) {
                fs.rmSync(tmpPath, { force: true });
                reject(
                  new Error(
                    `SHA-256 mismatch for ${spec.assetName}: expected ${spec.sha256}, got ${digest}`
                  )
                );
                return;
              }
              resolve({ tmpPath, byteCount, digest });
            });
          });
          out.on('error', (err) => {
            fs.rmSync(tmpPath, { force: true });
            reject(err);
          });
        }
      );
      req.on('error', (err) => {
        fs.rmSync(tmpPath, { force: true });
        reject(err);
      });
    });

  return getWithRedirects(url);
}

async function fetchSingle(spec, destPath, { force = false } = {}) {
  if (!force && fs.existsSync(destPath)) {
    const stat = fs.statSync(destPath);
    if (stat.size === spec.size && hashFile(destPath) === spec.sha256) {
      if (process.platform !== 'win32') fs.chmodSync(destPath, 0o755);
      console.log(`[vina] Cached binary verified (${spec.assetName}, sha256=${spec.sha256.slice(0, 12)}...)`);
      return destPath;
    }
  }
  console.log(`[vina] Downloading ${spec.assetName} (${VINA_TAG}, Apache-2.0)...`);
  const { tmpPath, byteCount, digest } = await downloadAndVerify(spec, destPath);
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  fs.renameSync(tmpPath, destPath);
  if (process.platform !== 'win32') {
    fs.chmodSync(destPath, 0o755);
  }
  console.log(`[vina] Verified ${spec.assetName}: ${byteCount} bytes, sha256=${digest}`);
  return destPath;
}

async function fetchUniversalMacos(destPath, { force = false } = {}) {
  if (process.platform !== 'darwin') {
    throw new Error('--universal-macos is only supported on macOS hosts (requires `lipo`)');
  }
  if (!force && fs.existsSync(destPath)) {
    const fileRes = spawnSync('lipo', ['-archs', destPath], { encoding: 'utf8' });
    if (
      fileRes.status === 0 &&
      /\bx86_64\b/.test(fileRes.stdout || '') &&
      /\barm64\b/.test(fileRes.stdout || '')
    ) {
      fs.chmodSync(destPath, 0o755);
      console.log(`[vina] Existing universal macOS binary verified (${destPath})`);
      return destPath;
    }
  }

  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kite-vina-uni-'));
  try {
    const x64Path = path.join(workDir, VINA_ASSETS['darwin-x64'].assetName);
    const arm64Path = path.join(workDir, VINA_ASSETS['darwin-arm64'].assetName);
    await Promise.all([
      fetchSingle(VINA_ASSETS['darwin-x64'], x64Path, { force: true }),
      fetchSingle(VINA_ASSETS['darwin-arm64'], arm64Path, { force: true }),
    ]);
    fs.mkdirSync(path.dirname(destPath), { recursive: true });
    execFileSync('lipo', ['-create', x64Path, arm64Path, '-output', destPath], {
      stdio: 'inherit',
    });
    fs.chmodSync(destPath, 0o755);
    console.log(`[vina] Created universal macOS binary (x86_64 + arm64) at ${destPath}`);
    return destPath;
  } finally {
    fs.rmSync(workDir, { recursive: true, force: true });
  }
}

async function main() {
  const args = process.argv.slice(2);
  const force = args.includes('--force');
  const universalMacos = args.includes('--universal-macos');
  const platformIdx = args.indexOf('--platform');
  let platformKey =
    platformIdx >= 0 && args[platformIdx + 1]
      ? args[platformIdx + 1]
      : `${process.platform}-${process.arch}`;

  if (platformKey === 'win32-arm64') {
    platformKey = 'win32-x64';
  }

  fs.mkdirSync(BIN_DIR, { recursive: true });

  let destPath;
  if (universalMacos) {
    destPath = path.join(BIN_DIR, 'vina');
    await fetchUniversalMacos(destPath, { force });
  } else {
    const spec = VINA_ASSETS[platformKey];
    if (!spec) {
      throw new Error(
        `Unsupported platform "${platformKey}" for bundled AutoDock Vina ${VINA_TAG}. Supported: ${Object.keys(VINA_ASSETS).join(', ')}`
      );
    }
    destPath = path.join(BIN_DIR, spec.destName);
    await fetchSingle(spec, destPath, { force });
  }

  const verRes = spawnSync(destPath, ['--version'], { encoding: 'utf8' });
  if (verRes.status !== 0) {
    throw new Error(
      `Downloaded Vina failed --version check (status ${verRes.status}): ${verRes.stderr || verRes.stdout}`
    );
  }
  const versionLine = String(verRes.stdout || '').trim().split(/\r?\n/)[0];
  console.log(`[vina] Ready: ${versionLine} -> ${destPath}`);
}

main().catch((err) => {
  console.error('[vina] ERROR:', err.message || err);
  process.exit(1);
});
