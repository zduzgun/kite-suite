import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';

const ROOT = path.resolve(import.meta.dirname, '..');
const FIXTURES_DIR = path.join(ROOT, 'fixtures');
const DIST_DIR = path.join(ROOT, 'apps', 'shell-tauri', 'dist');
const RENDERS_DIR = path.join(ROOT, 'docs', 'assets', 'renders');
const TELEMETRY_OUT =
  process.env.KITE_BLENDER_GALLERY_TELEMETRY_OUT ||
  path.join(os.tmpdir(), 'kite_blender_gallery_telemetry.json');

const TARGET_WIDTH = 1440;
const TARGET_HEIGHT = 1080;
const TARGET_SAMPLES = 192;
const TARGET_DPI = 300;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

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

const BLENDER_GALLERY_TARGETS = [
  {
    id: 1,
    file: 'blender_01_2HYY_waxy_sss_gold.png',
    complex: '2HYY',
    presetId: 'waxy-sss',
    sceneRadius: 30,
    dofEnabled: true,
    dofBlur: 22,
    bgSpec: { mode: 'gradient', gradientTopHex: '#212e45', gradientBottomHex: '#0f1624' },
    lookRecipe: {
      schema_version: 1,
      preset_id: 'blender_waxy_sss_gold',
      components: {
        surface: {
          visible: true,
          material_id: 'soft_wax',
          color_source: 'solid',
          color_hex: '#f87c56',
          sss_method: 'RANDOM_WALK',
          sss_weight: 0.88,
          sss_depth_angstrom: 2.6,
          sss_radius: [1.30, 0.40, 0.18],
          sss_anisotropy: 0.62,
          roughness: 0.24,
          coat_weight: 0.48,
          coat_roughness: 0.10,
          bump_strength: 0.02,
          cavity_ao: 0.0,
        },
        cartoon: {
          visible: true,
          material_id: 'porcelain',
          color_source: 'solid',
          color_hex: '#f1f5f9',
          sss_method: 'RANDOM_WALK',
          sss_weight: 0.12,
          sss_depth_angstrom: 1.0,
          roughness: 0.18,
          coat_weight: 0.88,
          coat_roughness: 0.05,
          cavity_ao: 0.18,
        },
        ligand: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.11,
          anisotropic: 0.55,
          coat_weight: 0.35,
          cavity_ao: 0.12,
        },
        pocket: {
          visible: true,
          material_id: 'porcelain',
          color_source: 'scene',
          sss_weight: 0.10,
          roughness: 0.20,
          coat_weight: 0.78,
          cavity_ao: 0.16,
        },
        hbonds: {
          visible: true,
          material_id: 'glow_hbond',
          color_source: 'solid',
          color_hex: '#0ea5e9',
          emission_strength: 2.0,
        },
        metals: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.12,
        },
      },
      overrides: {
        ProteinCartoon_B: { visible: false },
        Ligand_C: { color_source: 'solid', color_hex: '#f5be48' },
        Pocket_C: { color_source: 'solid', color_hex: '#e8eef5' },
      },
      lighting: {
        rig_id: 'three_point',
        azimuth_deg: 46,
        elevation_deg: 34,
        key_intensity: 4.8,
        fill_ratio: 0.55,
        rim_intensity: 8.5,
        rim_color_hex: '#ffb07a',
        pocket_fill_intensity: 1.4,
        softness: 1.0,
        env_strength: 1.05,
        warmth: 0.14,
        pinned_to_world: false,
      },
      world: {
        bg_mode: 'gradient',
        bg_top_hex: '#212e45',
        bg_bottom_hex: '#0f1624',
        view_transform: 'AgX',
        agx_look: 'AgX - Medium High Contrast',
        exposure: 1.04,
      },
    },
  },
  {
    id: 2,
    file: 'blender_02_2HYY_frosted_glass_metal.png',
    complex: '2HYY',
    presetId: 'frosted-glass',
    sceneRadius: 30,
    dofEnabled: true,
    dofBlur: 18,
    bgSpec: { mode: 'gradient', gradientTopHex: '#1f2e47', gradientBottomHex: '#0d1524' },
    lookRecipe: {
      schema_version: 1,
      preset_id: 'blender_frosted_glass_metal',
      components: {
        surface: {
          visible: true,
          material_id: 'frosted_crystal',
          color_source: 'solid',
          color_hex: '#eef8ff',
          transmission_weight: 0.98,
          ior: 1.28,
          roughness: 0.08,
          coat_weight: 1.0,
          coat_roughness: 0.02,
          volume_density: 0.34,
          volume_color_hex: '#4ab8f7',
          bump_strength: 0.02,
          true_refraction: true,
          shell_shadow: true,
          cavity_ao: 0.0,
        },
        cartoon: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'solid',
          color_hex: '#d5e0ec',
          metallic: 0.95,
          roughness: 0.12,
          anisotropic: 0.45,
          coat_weight: 0.40,
          cavity_ao: 0.12,
        },
        ligand: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.10,
          anisotropic: 0.50,
          cavity_ao: 0.10,
        },
        pocket: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 0.78,
          roughness: 0.18,
          cavity_ao: 0.12,
        },
        hbonds: {
          visible: true,
          material_id: 'glow_hbond',
          color_source: 'solid',
          color_hex: '#38bdf8',
          emission_strength: 3.6,
        },
        metals: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.12,
        },
      },
      overrides: {
        Ligand_C: { color_source: 'solid', color_hex: '#f5b287' },
        Pocket_C: { color_source: 'solid', color_hex: '#d6e0ec' },
      },
      lighting: {
        rig_id: 'rim_backlit',
        azimuth_deg: 52,
        elevation_deg: 28,
        key_intensity: 5.0,
        fill_ratio: 0.58,
        rim_intensity: 9.0,
        rim_color_hex: '#bae6fd',
        pocket_fill_intensity: 1.8,
        softness: 0.95,
        env_strength: 1.15,
        warmth: -0.06,
        pinned_to_world: false,
      },
      world: {
        bg_mode: 'gradient',
        bg_top_hex: '#1f2e47',
        bg_bottom_hex: '#0d1524',
        view_transform: 'AgX',
        agx_look: 'AgX - Medium High Contrast',
        exposure: 1.08,
      },
    },
  },
  {
    id: 3,
    file: 'blender_03_2HYY_jade_sss_copper_light.png',
    complex: '2HYY',
    presetId: 'jade-sss',
    sceneRadius: 30,
    dofEnabled: true,
    dofBlur: 18,
    bgSpec: { mode: 'gradient', gradientTopHex: '#f8fafc', gradientBottomHex: '#eaeff6' },
    lookRecipe: {
      schema_version: 1,
      preset_id: 'blender_jade_sss_copper_light',
      components: {
        surface: {
          visible: true,
          material_id: 'soft_wax',
          color_source: 'solid',
          color_hex: '#19c487',
          sss_method: 'RANDOM_WALK',
          sss_weight: 0.86,
          sss_depth_angstrom: 2.6,
          sss_radius: [0.24, 1.18, 0.72],
          sss_anisotropy: 0.62,
          roughness: 0.16,
          coat_weight: 0.88,
          coat_roughness: 0.04,
          cavity_ao: 0.0,
        },
        cartoon: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'solid',
          color_hex: '#aebfd2',
          metallic: 0.78,
          roughness: 0.17,
          anisotropic: 0.55,
          coat_weight: 0.45,
          cavity_ao: 0.14,
        },
        ligand: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.12,
          anisotropic: 0.50,
          cavity_ao: 0.10,
        },
        pocket: {
          visible: true,
          material_id: 'porcelain',
          color_source: 'scene',
          sss_weight: 0.10,
          roughness: 0.22,
          coat_weight: 0.68,
          cavity_ao: 0.16,
        },
        hbonds: {
          visible: true,
          material_id: 'glow_hbond',
          color_source: 'solid',
          color_hex: '#0284c7',
          emission_strength: 1.6,
        },
        metals: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.14,
        },
      },
      overrides: {
        ProteinCartoon_B: { visible: false },
        Ligand_C: { color_source: 'solid', color_hex: '#df763c' },
        Pocket_C: { color_source: 'solid', color_hex: '#d2dce8' },
      },
      lighting: {
        rig_id: 'soft_studio',
        azimuth_deg: 38,
        elevation_deg: 42,
        key_intensity: 4.6,
        fill_ratio: 0.68,
        rim_intensity: 7.4,
        rim_color_hex: '#a7f3d0',
        pocket_fill_intensity: 1.2,
        softness: 1.15,
        env_strength: 1.08,
        warmth: 0.02,
        pinned_to_world: false,
      },
      world: {
        bg_mode: 'gradient',
        bg_top_hex: '#f8fafc',
        bg_bottom_hex: '#eaeff6',
        view_transform: 'AgX',
        agx_look: 'AgX - Medium High Contrast',
        exposure: 1.02,
      },
    },
  },
  {
    id: 4,
    file: 'blender_04_2HYY_porcelain_publication.png',
    complex: '2HYY',
    presetId: 'chimerax-porcelain',
    sceneRadius: 30,
    dofEnabled: false,
    dofBlur: 0,
    bgSpec: { mode: 'white', colorHex: '#ffffff' },
    lookRecipe: {
      schema_version: 1,
      preset_id: 'blender_porcelain_publication',
      components: {
        surface: {
          visible: true,
          material_id: 'ghost_shell',
          color_source: 'solid',
          color_hex: '#d2dde9',
          opacity: 0.72,
          ghost_rim_power: 2.35,
          roughness: 0.18,
          coat_weight: 0.55,
          shell_shadow: false,
        },
        cartoon: {
          visible: true,
          material_id: 'porcelain',
          color_source: 'scene',
          saturation: 1.15,
          sss_method: 'RANDOM_WALK',
          sss_weight: 0.12,
          sss_depth_angstrom: 1.0,
          roughness: 0.22,
          coat_weight: 0.85,
          coat_roughness: 0.05,
          cavity_ao: 0.26,
        },
        ligand: {
          visible: true,
          material_id: 'glossy_enamel',
          color_source: 'scene',
          saturation: 1.15,
          roughness: 0.10,
          coat_weight: 0.95,
          cavity_ao: 0.16,
        },
        pocket: {
          visible: true,
          material_id: 'porcelain',
          color_source: 'scene',
          sss_weight: 0.08,
          roughness: 0.24,
          coat_weight: 0.62,
          cavity_ao: 0.18,
        },
        hbonds: {
          visible: true,
          material_id: 'glow_hbond',
          color_source: 'solid',
          color_hex: '#0284c7',
          emission_strength: 1.8,
        },
        metals: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.16,
        },
      },
      overrides: {
        Ligand_C: { color_source: 'solid', color_hex: '#0ca065' },
        Pocket_C: { color_source: 'solid', color_hex: '#cdd8e6' },
      },
      lighting: {
        rig_id: 'soft_studio',
        azimuth_deg: 38,
        elevation_deg: 42,
        key_intensity: 4.6,
        fill_ratio: 0.68,
        rim_intensity: 2.6,
        pocket_fill_intensity: 1.0,
        softness: 1.20,
        env_strength: 1.06,
        warmth: 0.0,
        pinned_to_world: false,
      },
      world: {
        bg_mode: 'white',
        bg_color_hex: '#ffffff',
        view_transform: 'AgX',
        agx_look: 'AgX - Medium High Contrast',
        exposure: 1.00,
      },
    },
  },
  {
    id: 5,
    file: 'blender_05_2HYY_obsidian_gold_ruby.png',
    complex: '2HYY',
    presetId: 'gold-obsidian',
    sceneRadius: 30,
    dofEnabled: true,
    dofBlur: 20,
    bgSpec: { mode: 'gradient', gradientTopHex: '#1b2333', gradientBottomHex: '#0a0f18' },
    lookRecipe: {
      schema_version: 1,
      preset_id: 'blender_obsidian_gold_ruby',
      components: {
        surface: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'solid',
          color_hex: '#2a3342',
          metallic: 0.75,
          roughness: 0.20,
          anisotropic: 0.58,
          coat_weight: 0.94,
          coat_roughness: 0.05,
          bump_strength: 0.03,
          cavity_ao: 0.18,
        },
        cartoon: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'solid',
          color_hex: '#f4be44',
          metallic: 1.0,
          roughness: 0.11,
          anisotropic: 0.50,
          coat_weight: 0.35,
          cavity_ao: 0.12,
        },
        ligand: {
          visible: true,
          material_id: 'frosted_crystal',
          color_source: 'solid',
          color_hex: '#ff6e91',
          transmission_weight: 0.96,
          ior: 1.77,
          roughness: 0.04,
          coat_weight: 1.0,
          coat_roughness: 0.01,
          volume_density: 0.80,
          volume_color_hex: '#e11d48',
          emission_strength: 0.55,
          emission_color_hex: '#be123c',
          bump_strength: 0.0,
          true_refraction: true,
          cavity_ao: 0.0,
        },
        pocket: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 0.92,
          roughness: 0.16,
          cavity_ao: 0.14,
        },
        hbonds: {
          visible: true,
          material_id: 'glow_hbond',
          color_source: 'solid',
          color_hex: '#f59e0b',
          emission_strength: 2.2,
        },
        metals: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.12,
        },
      },
      overrides: {
        ProteinCartoon_B: { visible: false },
        Pocket_C: { color_source: 'solid', color_hex: '#ecc874' },
      },
      lighting: {
        rig_id: 'three_point',
        azimuth_deg: 46,
        elevation_deg: 34,
        key_intensity: 5.0,
        fill_ratio: 0.48,
        rim_intensity: 8.6,
        rim_color_hex: '#dbeafe',
        pocket_fill_intensity: 1.6,
        softness: 0.92,
        env_strength: 1.08,
        warmth: 0.16,
        pinned_to_world: false,
      },
      world: {
        bg_mode: 'gradient',
        bg_top_hex: '#1b2333',
        bg_bottom_hex: '#0a0f18',
        view_transform: 'AgX',
        agx_look: 'AgX - Medium High Contrast',
        exposure: 1.06,
      },
    },
  },
  {
    id: 6,
    file: 'blender_06_3HTB_waxy_sss_gold.png',
    complex: '3HTB',
    presetId: 'waxy-sss',
    sceneRadius: 28,
    dofEnabled: true,
    dofBlur: 24,
    bgSpec: { mode: 'gradient', gradientTopHex: '#212e45', gradientBottomHex: '#0f1624' },
    lookRecipe: {
      schema_version: 1,
      preset_id: 'blender_3htb_waxy_sss_gold',
      components: {
        surface: {
          visible: true,
          material_id: 'soft_wax',
          color_source: 'solid',
          color_hex: '#f67652',
          sss_method: 'RANDOM_WALK',
          sss_weight: 0.88,
          sss_depth_angstrom: 2.5,
          sss_radius: [1.32, 0.40, 0.18],
          sss_anisotropy: 0.64,
          roughness: 0.23,
          coat_weight: 0.48,
          coat_roughness: 0.10,
          bump_strength: 0.02,
          cavity_ao: 0.0,
        },
        cartoon: {
          visible: false,
          material_id: 'porcelain',
          color_source: 'scene',
        },
        ligand: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.11,
          anisotropic: 0.55,
          coat_weight: 0.35,
          cavity_ao: 0.10,
        },
        pocket: {
          visible: true,
          material_id: 'porcelain',
          color_source: 'scene',
          sss_method: 'RANDOM_WALK',
          sss_weight: 0.12,
          sss_depth_angstrom: 1.0,
          roughness: 0.18,
          coat_weight: 0.85,
          cavity_ao: 0.18,
        },
        hbonds: {
          visible: true,
          material_id: 'glow_hbond',
          color_source: 'solid',
          color_hex: '#0ea5e9',
          emission_strength: 2.0,
        },
        metals: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.12,
        },
      },
      overrides: {
        Ligand_C: { color_source: 'solid', color_hex: '#f5be48' },
        Pocket_C: { color_source: 'solid', color_hex: '#eef2f7' },
      },
      lighting: {
        rig_id: 'three_point',
        azimuth_deg: 46,
        elevation_deg: 34,
        key_intensity: 4.9,
        fill_ratio: 0.56,
        rim_intensity: 8.6,
        rim_color_hex: '#ffb07a',
        pocket_fill_intensity: 1.6,
        softness: 1.04,
        env_strength: 1.05,
        warmth: 0.14,
        pinned_to_world: false,
      },
      world: {
        bg_mode: 'gradient',
        bg_top_hex: '#212e45',
        bg_bottom_hex: '#0f1624',
        view_transform: 'AgX',
        agx_look: 'AgX - Medium High Contrast',
        exposure: 1.05,
      },
    },
  },
];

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
      }
    });
  }

  send(method, params = {}, timeoutMs = 300000) {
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

  async evaluate(expressionOrFn, { awaitPromise = true, timeoutMs = 300000 } = {}) {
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

async function launchChromeWithCdp(chromeBin) {
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kite-blender-chrome-'));
  const args = [
    '--headless=new',
    `--user-data-dir=${userDataDir}`,
    '--remote-debugging-port=0',
    '--window-size=1440,1080',
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--disable-gpu-sandbox',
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
      const firstLine = fs.readFileSync(activePortFile, 'utf8').trim().split(/\r?\n/)[0]?.trim();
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
    throw new Error(`Timed out reading Chrome DevToolsActivePort`);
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

  return {
    proc,
    cdp,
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

function parsePngDimensions(buf) {
  const PNG_SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  if (!Buffer.isBuffer(buf) || buf.length < 24 || !buf.subarray(0, 8).equals(PNG_SIG)) {
    throw new Error('Captured buffer is not a valid PNG signature');
  }
  return {
    width: buf.readUInt32BE(16),
    height: buf.readUInt32BE(20),
  };
}

async function waitForComplexLoaded(cdp, expectedComplex, expectedPreset, timeoutMs = 120000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const st = await cdp.evaluate(() => {
      if (window.__KITE_ERROR__) return { fatalError: window.__KITE_ERROR__ };
      return window.__KITE_STUDIO__ ? window.__KITE_STUDIO__.getState() : null;
    });
    if (st?.fatalError) {
      throw new Error(`KITE Studio error: ${st.fatalError}`);
    }
    if (
      st &&
      st.studioReady === true &&
      st.complex === expectedComplex &&
      st.preset === expectedPreset &&
      st.triangles > 0 &&
      (st.stage === 'rendering' || st.stage === 'complete')
    ) {
      return st;
    }
    await sleep(200);
  }
  throw new Error(`Timed out waiting for Studio scene ready (${expectedComplex} / ${expectedPreset})`);
}

async function main() {
  fs.mkdirSync(RENDERS_DIR, { recursive: true });
  const onlyIds = parseOnlyIds(process.argv.slice(2));
  const selectedTargets = onlyIds
    ? BLENDER_GALLERY_TARGETS.filter((t) => onlyIds.has(t.id))
    : BLENDER_GALLERY_TARGETS;
  if (selectedTargets.length === 0) {
    throw new Error('No target IDs matched --only filter.');
  }

  const cliExe = resolveKiteCliBin();
  const chromeBin = resolveChromeBin();
  console.log(`Using kite-cli: ${cliExe}`);
  console.log(`Using browser:  ${chromeBin}`);

  const daemon = await startRustDaemon(cliExe);
  console.log(`Started kite-studiod at ${daemon.url}`);

  const session = await launchChromeWithCdp(chromeBin);
  try {
    const launchUrl =
      `${daemon.url}/?daemon=${encodeURIComponent(daemon.url)}` +
      `&token=${encodeURIComponent(daemon.token)}` +
      `&tab=studio&hud=0&complex=2HYY&preset=chimerax-porcelain` +
      `&surfaceQuality=pub&surfaceSmoothness=7` +
      `&width=${TARGET_WIDTH}&height=${TARGET_HEIGHT}&samples=4&oidn=0`;

    await session.cdp.send('Page.navigate', { url: launchUrl });
    await waitForComplexLoaded(session.cdp, '2HYY', 'chimerax-porcelain', 120000);

    const transport = await session.cdp.evaluate(() => window.__KITE_STUDIO__?.getTransportKind?.());
    if (transport !== 'ws-daemon') {
      throw new Error(`Expected ws-daemon transport, got ${transport}`);
    }

    const caps = await session.cdp.evaluate(() =>
      window.__KITE_STUDIO__.refreshBlenderCapabilities(null)
    );
    if (!caps?.available) {
      throw new Error('External Blender binary was not discovered by KITE Studio.');
    }
    console.log(`Discovered Blender ${caps.version || '?'} at ${caps.resolved_path}`);

    const stageCache = new Map();
    const results = [];
    let currentBrowserComplex = '2HYY';

    for (const target of selectedTargets) {
      if (!stageCache.has(target.complex)) {
        if (target.complex !== currentBrowserComplex) {
          const basePreset = target.complex === '2HYY' ? 'chimerax-porcelain' : 'waxy-sss';
          await session.cdp.evaluate(
            `window.__KITE_STUDIO__.setComplex(${JSON.stringify(target.complex)})`
          );
          await session.cdp.evaluate(
            `window.__KITE_STUDIO__.setPreset(${JSON.stringify(basePreset)}, { applyVisibility: true })`
          );
          await waitForComplexLoaded(session.cdp, target.complex, basePreset, 120000);
          currentBrowserComplex = target.complex;
        }
        console.log(`\nStaging 0.22 A Connolly SES .glb for ${target.complex}...`);
        const staged = await session.cdp.evaluate(() =>
          window.__KITE_STUDIO__.stageCurrentBlenderScene()
        );
        console.log(`  Staged stage_id=${staged.stage_id}`);
        stageCache.set(target.complex, staged);
      }

      const staged = stageCache.get(target.complex);
      console.log(
        `\nRendering Blender #${target.id}: ${target.file} (${target.complex}, ${TARGET_WIDTH}x${TARGET_HEIGHT} @ ${TARGET_SAMPLES} spp)...`
      );

      const specPayload = {
        complexId: target.complex,
        presetId: target.lookRecipe.preset_id,
        width: TARGET_WIDTH,
        height: TARGET_HEIGHT,
        samples: TARGET_SAMPLES,
        dpi: TARGET_DPI,
        sceneRadius: target.sceneRadius,
        dofEnabled: target.dofEnabled,
        dofBlur: target.dofBlur,
        apertureBlades: 7,
        cameraSnapshot: staged.camera,
        bgSpec: target.bgSpec,
        lookRecipe: target.lookRecipe,
      };

      const renderOut = await session.cdp.evaluate(
        `window.__KITE_STUDIO__.renderBlenderGalleryShot(${JSON.stringify(staged.stage_id)}, ${JSON.stringify(specPayload)})`,
        { timeoutMs: 600000 }
      );

      const pngBuf = Buffer.from(renderOut.pngBase64, 'base64');
      const dims = parsePngDimensions(pngBuf);
      if (dims.width !== TARGET_WIDTH || dims.height !== TARGET_HEIGHT) {
        throw new Error(
          `Expected ${TARGET_WIDTH}x${TARGET_HEIGHT} PNG for ${target.file}, got ${dims.width}x${dims.height}`
        );
      }
      const outPath = path.join(RENDERS_DIR, target.file);
      fs.writeFileSync(outPath, pngBuf);

      const rec = {
        id: target.id,
        file: target.file,
        complex: target.complex,
        presetId: target.lookRecipe.preset_id,
        width: dims.width,
        height: dims.height,
        dpi: TARGET_DPI,
        samples: TARGET_SAMPLES,
        bytes: pngBuf.length,
        engineUsed: renderOut.result?.engine_used || 'CYCLES',
        blenderVersion: renderOut.result?.blender_version || caps.version,
        elapsedMs: renderOut.result?.elapsed_ms ?? 0,
      };
      results.push(rec);
      console.log(
        `  Saved ${target.file} (${dims.width}x${dims.height}, ${(pngBuf.length / 1024).toFixed(0)} KiB) · ${rec.engineUsed} · ${(rec.elapsedMs / 1000).toFixed(2)} s`
      );
    }

    let mergedResults = results;
    if (onlyIds && fs.existsSync(TELEMETRY_OUT)) {
      try {
        const existing = JSON.parse(fs.readFileSync(TELEMETRY_OUT, 'utf8'));
        if (Array.isArray(existing?.results)) {
          const byId = new Map(existing.results.map((r) => [r.id, r]));
          for (const r of results) byId.set(r.id, r);
          mergedResults = BLENDER_GALLERY_TARGETS.map((t) => byId.get(t.id)).filter(Boolean);
        }
      } catch {}
    }

    const telemetry = {
      generatedAt: new Date().toISOString(),
      blenderVersion: caps.version,
      blenderPath: caps.resolved_path,
      resolution: `${TARGET_WIDTH}x${TARGET_HEIGHT}`,
      dpi: TARGET_DPI,
      samples: TARGET_SAMPLES,
      results: mergedResults,
    };
    fs.mkdirSync(path.dirname(TELEMETRY_OUT), { recursive: true });
    fs.writeFileSync(TELEMETRY_OUT, JSON.stringify(telemetry, null, 2), 'utf8');
    console.log(`\nTelemetry written to ${TELEMETRY_OUT}`);
  } finally {
    await session.dispose();
    try {
      daemon.proc.kill();
    } catch {}
  }
}

main().catch((err) => {
  console.error('BLENDER_GALLERY_FATAL:', err);
  process.exit(1);
});
