import * as THREE from 'three';
import { TrackballControls } from 'three/examples/jsm/controls/TrackballControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  BLENDER_AGX_LOOKS,
  BLENDER_COMPONENTS,
  BLENDER_LIGHT_RIGS,
  BLENDER_MATERIALS,
  BLENDER_RESOLUTION_PRESETS,
  BLENDER_SCENE_PRESETS,
  blurToFstop,
  compositePngBytesInBrowser,
  computeBasisFromSnapshot,
  computeStudioLightsFromRecipe,
  createLookRecipeFromPreset,
  encodeUncompressedTiff,
  getBlenderMaterialDef,
  levelUpVector,
  mapRecipeToViewportMaterialProps,
  mmToPixels,
} from '@kite-studio/studio-pathtracer';
import { createDefaultViewOptics, normalizeViewOptics } from '@kite-studio/scene';

const SUPPORT_BLENDER_URL = 'https://fund.blender.org/';
const BLENDER_ORG_URL = 'https://www.blender.org/';
const BLENDER_DOWNLOAD_URL = 'https://www.blender.org/download/';
const BLENDER_INTRO_ACK_STORAGE_KEY = 'kite_studio.blender_intro_ack_v1';

function escapeHtml(text) {
  return String(text ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function formatByteSize(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function inferComponentFromName(name) {
  const low = String(name || '').toLowerCase();
  if (low.startsWith('proteinsurface') || low.includes('surface')) return 'surface';
  if (low.startsWith('proteincartoon') || low.includes('cartoon') || low.includes('ribbon')) return 'cartoon';
  if (low.startsWith('pocket')) return 'pocket';
  if (low.startsWith('crystalligand') || low.startsWith('crystalreferenceligand')) return 'crystalLigand';
  if (low.startsWith('ligand')) return 'ligand';
  if (low.startsWith('hbond') || low.includes('h-bond')) return 'hbonds';
  if (low.startsWith('metal')) return 'metals';
  return 'surface';
}

function cloneJson(obj) {
  return JSON.parse(JSON.stringify(obj));
}

function resolveBackdropCss(world, stageMat) {
  const w = world || {};
  if (w.bg_mode === 'gradient') {
    return `linear-gradient(180deg, ${w.bg_top_hex || '#1d283a'} 0%, ${w.bg_bottom_hex || '#0c111b'} 100%)`;
  }
  if (w.bg_mode === 'solid') {
    return w.bg_color_hex || '#faf7f2';
  }
  if (w.bg_mode === 'transparent') {
    if (stageMat === 'light') return '#eef2f7';
    if (stageMat === 'mid') return '#646c79';
    if (stageMat === 'checker') {
      return 'repeating-conic-gradient(#d6dde8 0% 25%, #b8c2d1 0% 50%) 50% / 20px 20px';
    }
    return 'transparent';
  }
  return '#ffffff';
}

export async function mountBlenderRenderWindow(mount, bridge) {
  if (!mount) return null;
  if (typeof document !== 'undefined') {
    document.title = 'KITE Studio — Render with Blender';
  }

  // =========================================================================
  // Single Source of Truth State (LookRecipe + Pure Blender Settings)
  // =========================================================================
  let recipe = createLookRecipeFromPreset('journal_clean');
  let selectedComponentId = 'surface';
  let blenderConfig = {
    engine: 'cycles',
    device: 'auto',
    resolutionId: 'hd_1080',
    width: 1920,
    height: 1080,
    dpi: 300,
    mmWidth: 89,
    mmHeight: 67,
    liveSamples: 4,
    finalSamples: 64,
    denoise: true,
    denoiser: 'auto',
    adaptiveSampling: true,
    adaptiveThreshold: 0.02,
    maxBounces: 12,
    transmissionBounces: 12,
    transparentBounces: 16,
    blender_bin_path: null,
  };
  try {
    const savedPath = globalThis.localStorage?.getItem('kite_studio.blender_bin_path')?.trim();
    if (savedPath) blenderConfig.blender_bin_path = savedPath;
  } catch (_) {}

  let uiDensity = 'minimal';
  try {
    const savedDensity = globalThis.localStorage?.getItem('kite_studio.blender_ui_density');
    if (savedDensity === 'maximized' || savedDensity === 'minimal') {
      uiDensity = savedDensity;
    }
  } catch (_) {}

  let activeRightTab = 'material';
  let stageMat = 'dark';
  let liveEnabled = true;
  let viewingFinalEntry = false;

  let cameraProjection = 'orthographic';
  let cameraFovDeg = 36;
  let orthoScale = 28;
  let dofEnabled = false;
  let dofBlur = 0;
  let dofFstop = 16;
  let apertureBlades = 7;
  let dofFocusPoint = null;
  let trackOrbitCenter = true;
  let pickFocusMode = false;
  let viewOptics = createDefaultViewOptics();

  let complexId = '2HYY';
  let poseLabel = 'Crystal Pose';
  let stageId = null;
  let sceneRev = 0;
  let sceneRadius = 24;
  let loadedStageId = null;
  let stagedGeometryKey = null;
  let staleAutoRefreshTimer = null;
  let hasInitialAppearanceSync = false;

  let introAcknowledged = false;
  let introModalOpen = false;
  let introModalMode = 'first_use';
  let latestCapabilities = null;

  let liveInFlight = false;
  let liveDirty = false;
  let liveTimer = null;
  let liveBlobUrl = null;
  let latestLiveEntry = null;
  let isInteracting = false;
  let lastDragLiveMs = 0;
  let autoUpdateStageRequested = false;

  let isFinalRendering = false;
  const renderHistory = [];
  let selectedHistoryId = null;
  let zoom = 1.0;
  let fitMode = true;
  let panX = 0;
  let panY = 0;
  let recompositeToken = 0;

  // =========================================================================
  // DOM Layout (Pure Blender Settings + Real-Time Viewport + Minimize/Maximize)
  // =========================================================================
  mount.innerHTML = `
    <div class="kite-mbs-shell" id="mbs-shell" data-mbs-density="${uiDensity}">
      <header class="kite-mbs-topbar">
        <div class="kite-mbs-top-left">
          <div class="kite-logo" aria-hidden="true">KS</div>
          <div class="kite-mbs-title-row">
            <span class="kite-title">KITE Studio &#8212; Render with Blender</span>
            <span class="kite-badge" id="mbs-complex-badge">2HYY</span>
            <span class="kite-badge" id="mbs-caps-badge">Detecting…</span>
          </div>
          <div class="kite-mbs-stale-banner" id="mbs-stale-banner" style="display:none">
            <span id="mbs-stale-text">Scene updated</span>
            <button id="mbs-btn-update-scene" class="kite-btn primary xs" type="button">Update Scene</button>
          </div>
        </div>

        <div class="kite-mbs-mode-tabs">
          <button id="mbs-engine-cycles" class="kite-chip sm active" type="button" data-mbs-eng="cycles">Cycles</button>
          <button id="mbs-engine-eevee" class="kite-chip sm" type="button" data-mbs-eng="eevee">EEVEE</button>
          <span class="kite-toolbar-sep" style="height:14px;"></span>
          <label class="kite-check-label" title="Stream real-time rendered Blender frames inside the viewport" style="font-size:11.5px;padding:0 4px;">
            <input id="mbs-live-toggle" type="checkbox" checked />
            <span>&#9679; Live</span>
          </label>
          <button id="mbs-btn-back-live" class="kite-chip xs active" type="button" style="display:none">&larr; Back to Live</button>
        </div>

        <div class="kite-mbs-top-right">
          <div class="kite-mbs-density-switch" role="group" aria-label="Blender settings detail">
            <button id="mbs-density-min" class="kite-chip xs${uiDensity === 'minimal' ? ' active' : ''}" type="button" title="Compact essential Blender settings">Minimize</button>
            <button id="mbs-density-max" class="kite-chip xs${uiDensity === 'maximized' ? ' active' : ''}" type="button" title="Full Blender Principled BSDF, Cycles &amp; Camera settings">Maximize</button>
          </div>
          <button id="mbs-btn-final" class="kite-btn primary sm" type="button">Render Final</button>
          <button id="mbs-btn-cancel" class="kite-btn sm" type="button" style="display:none">Cancel</button>
          <button id="mbs-top-open-blend" class="kite-btn soft sm" type="button" disabled title="Save or open generated .blend in Blender">Open .blend</button>
        </div>
      </header>

      <div class="kite-mbs-workspace">
        <aside class="kite-mbs-left">
          <section class="kite-mbs-panel-section">
            <div class="kite-card-header">
              <span class="kite-card-title">Scene Objects</span>
              <span class="kite-badge" id="mbs-comp-count">${BLENDER_COMPONENTS.length} objects</span>
            </div>
            <div class="kite-mbs-comp-list" id="mbs-comp-list">
              ${BLENDER_COMPONENTS.map((comp) => `
                <div class="kite-mbs-comp-row${comp.id === selectedComponentId ? ' active' : ''}" data-mbs-comp="${comp.id}">
                  <label class="kite-mbs-comp-vis" title="Toggle ${escapeHtml(comp.label)} visibility (viewport &amp; render)">
                    <input type="checkbox" data-mbs-vis="${comp.id}" checked />
                    <span class="kite-mbs-comp-name">${escapeHtml(comp.label)}</span>
                  </label>
                  <span class="kite-mbs-mat-pill" id="mbs-pill-${comp.id}">Matte Clay</span>
                </div>
              `).join('')}
            </div>
          </section>

          <section class="kite-mbs-panel-section kite-mbs-max-only" style="flex:1 1 auto;overflow:auto;">
            <div class="kite-card-header">
              <span class="kite-card-title">Blender Shader Sets</span>
              <span class="kite-badge accent" id="mbs-preset-badge">Journal Clean</span>
            </div>
            <div class="kite-mbs-preset-grid" id="mbs-preset-grid">
              ${BLENDER_SCENE_PRESETS.map((p) => `
                <button type="button" class="kite-mbs-preset-card${p.id === recipe.preset_id ? ' active' : ''}" data-mbs-preset="${p.id}">
                  <div class="kite-mbs-preset-title">${escapeHtml(p.label)}</div>
                  <div class="kite-mbs-preset-sub">${escapeHtml(p.subtitle)}</div>
                </button>
              `).join('')}
            </div>
          </section>
        </aside>

        <main class="kite-mbs-center">
          <div class="kite-mbs-stage mat-dark" id="mbs-stage">
            <div class="kite-mbs-viewport-wrap" id="mbs-viewport-wrap">
              <canvas id="mbs-viewport-canvas" class="kite-mbs-canvas"></canvas>
              <div class="kite-mbs-safeframe" id="mbs-safeframe">
                <div class="kite-mbs-live-backdrop" id="mbs-live-backdrop" style="opacity:0">
                  <img id="mbs-live-img" class="kite-mbs-live-img" alt="Live Blender render" draggable="false" />
                </div>
                <span class="kite-mbs-safeframe-label" id="mbs-safeframe-label">1920 × 1080 · Orthographic</span>
              </div>
              <div class="kite-mbs-live-badge" id="mbs-live-badge">Preparing Blender…</div>
              <div class="kite-mbs-float-toolbar">
                <button id="mbs-cam-sync" class="kite-chip xs" type="button" title="Sync camera from main window Mol*">Sync Mol*</button>
                <button id="mbs-cam-level" class="kite-chip xs" type="button" title="Level horizon upright">Level</button>
                <span class="kite-toolbar-sep" style="height:14px;"></span>
                <button class="kite-chip xs" type="button" data-mbs-angle="front">Front</button>
                <button class="kite-chip xs" type="button" data-mbs-angle="side">Side</button>
                <button class="kite-chip xs" type="button" data-mbs-angle="top">Top</button>
                <button class="kite-chip xs" type="button" data-mbs-angle="focus">Center</button>
                <span class="kite-toolbar-sep" style="height:14px;"></span>
                <button id="mbs-btn-pick-focus" class="kite-chip xs" type="button" title="Click geometry to set Blender Camera Focus Object">DOF Focus</button>
              </div>
            </div>

            <div class="kite-mbs-render-wrap" id="mbs-render-wrap" style="display:none">
              <div class="kite-mbs-render-box" id="mbs-render-box">
                <img id="mbs-render-img" class="kite-mbs-render-img is-fit" alt="Blender final render" draggable="false" />
              </div>
              <div class="kite-mbs-render-toolbar">
                <button id="mbs-zoom-fit" class="kite-chip xs active" type="button">Fit</button>
                <button id="mbs-zoom-100" class="kite-chip xs" type="button">100%</button>
                <button id="mbs-zoom-out" class="kite-chip xs" type="button">&minus;</button>
                <span class="kite-badge" id="mbs-zoom-val">Fit</span>
                <button id="mbs-zoom-in" class="kite-chip xs" type="button">+</button>
              </div>
            </div>

            <div class="kite-mbs-mat-toolbar">
              <span style="font-size:10.5px;color:#cbd5e1;margin-right:4px;">Canvas:</span>
              <button class="kite-chip xs active" type="button" data-mbs-mat="dark">Dark</button>
              <button class="kite-chip xs" type="button" data-mbs-mat="mid">Grey</button>
              <button class="kite-chip xs" type="button" data-mbs-mat="light">Light</button>
              <button class="kite-chip xs" type="button" data-mbs-mat="checker">Grid</button>
            </div>

            <div class="kite-mbs-progress-toast" id="mbs-progress-toast" style="display:none">
              <div class="kite-card-header" style="margin-bottom:4px;">
                <span class="kite-card-title" id="mbs-progress-title">Rendering in Blender…</span>
                <span class="kite-badge accent" id="mbs-progress-pct">0%</span>
              </div>
              <div class="kite-dock-progress-track">
                <div class="kite-dock-progress-fill" id="mbs-progress-fill" style="width:0%"></div>
              </div>
              <div class="kite-cap-info" id="mbs-progress-msg" style="margin-top:4px;">Initializing Cycles / EEVEE…</div>
            </div>
          </div>
        </main>

        <aside class="kite-mbs-right" id="mbs-right">
          <div class="kite-mbs-inspector-tabs">
            <button class="kite-mbs-itab active" type="button" data-mbs-itab="material">Material</button>
            <button class="kite-mbs-itab" type="button" data-mbs-itab="render">Render</button>
            <button class="kite-mbs-itab" type="button" data-mbs-itab="lighting">World &amp; Light</button>
            <button class="kite-mbs-itab" type="button" data-mbs-itab="camera">Camera &amp; Out</button>
          </div>

          <div class="kite-mbs-inspector-body">
            <!-- SECTION 1: BLENDER MATERIAL (Principled BSDF & Cycles Nodes) -->
            <section class="kite-mbs-ipanel active" data-mbs-ipanel="material">
              <div class="kite-card-header">
                <span class="kite-card-title" id="mbs-mat-target-title">Protein Surface</span>
                <span class="kite-badge accent" id="mbs-mat-recipe-badge">Matte Clay</span>
              </div>
              <div class="kite-mbs-swatch-grid" id="mbs-swatch-grid">
                ${BLENDER_MATERIALS.map((mat) => `
                  <button type="button" class="kite-mbs-swatch-btn" data-mbs-mat-id="${mat.id}" title="${escapeHtml(mat.label)} — ${escapeHtml(mat.subtitle)}">
                    <img src="${escapeHtml(mat.swatchUrl)}" alt="${escapeHtml(mat.label)}" onerror="this.onerror=null;this.src='${mat.swatchFallback}'" />
                    <span>${escapeHtml(mat.label)}</span>
                  </button>
                `).join('')}
              </div>

              <div class="kite-mbs-controls-group">
                <div class="kite-field">
                  <label>Base Color (Principled BSDF)</label>
                  <div class="kite-mbs-seg-row">
                    <button id="mbs-colsrc-scene" class="kite-chip sm active" type="button">Vertex Attr</button>
                    <button id="mbs-colsrc-solid" class="kite-chip sm" type="button">Custom RGB</button>
                    <input id="mbs-mat-color-hex" type="color" value="#0b63ce" title="Base Color RGB" />
                  </div>
                </div>
                <div class="kite-mbs-slider-row">
                  <div class="kite-mbs-slider-head"><span>Roughness</span><strong id="mbs-val-rough">0.78</strong></div>
                  <input id="mbs-rng-rough" type="range" min="0.02" max="1" step="0.02" value="0.78" />
                </div>
                <div class="kite-mbs-slider-row">
                  <div class="kite-mbs-slider-head"><span>Metallic</span><strong id="mbs-val-metallic">0.00</strong></div>
                  <input id="mbs-rng-metallic" type="range" min="0" max="1" step="0.05" value="0" />
                </div>
                <div class="kite-mbs-slider-row">
                  <div class="kite-mbs-slider-head"><span>Alpha (Opacity)</span><strong id="mbs-val-opac">1.00</strong></div>
                  <input id="mbs-rng-opac" type="range" min="0.05" max="1" step="0.02" value="1" />
                </div>
                <div class="kite-mbs-slider-row">
                  <div class="kite-mbs-slider-head"><span>Transmission Weight</span><strong id="mbs-val-trans">0.00</strong></div>
                  <input id="mbs-rng-trans" type="range" min="0" max="1" step="0.05" value="0" />
                </div>
                <div class="kite-mbs-slider-row">
                  <div class="kite-mbs-slider-head"><span>Subsurface Weight</span><strong id="mbs-val-sss">0.00</strong></div>
                  <input id="mbs-rng-sss" type="range" min="0" max="1" step="0.05" value="0" />
                </div>
                <div class="kite-mbs-slider-row">
                  <div class="kite-mbs-slider-head"><span>Cavity AO (Cycles)</span><strong id="mbs-val-ao">0.45</strong></div>
                  <input id="mbs-rng-ao" type="range" min="0" max="1" step="0.05" value="0.45" />
                </div>
                <div class="kite-mbs-slider-row highlight kite-mbs-max-only">
                  <div class="kite-mbs-slider-head"><span id="mbs-lbl-char">Cavity AO</span><strong id="mbs-val-char">0.45</strong></div>
                  <input id="mbs-rng-char" type="range" min="0" max="1" step="0.05" value="0.45" />
                </div>
              </div>

              <div class="kite-mbs-max-section kite-mbs-max-only">
                <div class="kite-card-title" style="margin-bottom:6px;">Principled BSDF &amp; Cycles Sockets</div>
                <div class="kite-mbs-adv-grid">
                  <label class="kite-field"><span>Saturation</span><input id="mbs-adv-sat" type="number" min="0" max="2" step="0.05" value="1" /></label>
                  <label class="kite-field"><span>IOR</span><input id="mbs-adv-ior" type="number" min="1" max="2.6" step="0.02" value="1.45" /></label>
                  <label class="kite-field"><span>Specular IOR</span><input id="mbs-adv-spec" type="number" min="0" max="1" step="0.05" value="0.5" /></label>
                  <label class="kite-field"><span>Coat Weight</span><input id="mbs-adv-coat" type="number" min="0" max="1" step="0.05" value="0" /></label>
                  <label class="kite-field"><span>Coat Rough</span><input id="mbs-adv-coat-rough" type="number" min="0.01" max="1" step="0.02" value="0.08" /></label>
                  <label class="kite-field"><span>Sheen Weight</span><input id="mbs-adv-sheen" type="number" min="0" max="1" step="0.05" value="0" /></label>
                  <label class="kite-field"><span>SSS Scale (Å)</span><input id="mbs-adv-sss-depth" type="number" min="0.05" max="12" step="0.2" value="1.8" /></label>
                  <label class="kite-field"><span>AO Dist (Å)</span><input id="mbs-adv-ao-dist" type="number" min="0.5" max="25" step="0.5" value="4.5" /></label>
                  <label class="kite-field"><span>Volume Density</span><input id="mbs-adv-vol-dens" type="number" min="0" max="2" step="0.05" value="0" /></label>
                  <label class="kite-field"><span>Volume Color</span><input id="mbs-adv-vol-col" type="color" value="#b7e4ff" /></label>
                  <label class="kite-field"><span>Noise Bump</span><input id="mbs-adv-bump" type="number" min="0" max="1" step="0.05" value="0" /></label>
                  <label class="kite-field"><span>Anisotropic</span><input id="mbs-adv-aniso" type="number" min="0" max="1" step="0.05" value="0" /></label>
                  <label class="kite-field"><span>Emission</span><input id="mbs-adv-emit" type="number" min="0" max="30" step="0.2" value="0" /></label>
                  <label class="kite-field"><span>Ghost Fresnel</span><input id="mbs-adv-rim" type="number" min="0.5" max="6" step="0.1" value="2.2" /></label>
                </div>
                <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:8px;">
                  <label class="kite-check-label"><input id="mbs-adv-shell-shadow" type="checkbox" checked /><span>Ray Visibility: Shadow</span></label>
                  <label class="kite-check-label"><input id="mbs-adv-true-refract" type="checkbox" /><span>True Glass IOR (1.45)</span></label>
                </div>
              </div>
            </section>

            <!-- SECTION 2: BLENDER RENDER & COLOR MANAGEMENT -->
            <section class="kite-mbs-ipanel" data-mbs-ipanel="render">
              <div class="kite-card-header">
                <span class="kite-card-title">Render &amp; Color Management</span>
                <span class="kite-badge" id="mbs-out-caps-badge">Auto</span>
              </div>
              <div class="kite-prep-grid">
                <div class="kite-field">
                  <label for="mbs-out-engine">Render Engine</label>
                  <select id="mbs-out-engine" class="kite-select-sm">
                    <option value="cycles">CYCLES</option>
                    <option value="eevee">BLENDER_EEVEE</option>
                  </select>
                </div>
                <div class="kite-field">
                  <label for="mbs-out-device">Cycles Device</label>
                  <select id="mbs-out-device" class="kite-select-sm">
                    <option value="auto">Auto (GPU/CPU)</option>
                    <option value="optix">GPU · OptiX RT</option>
                    <option value="cuda">GPU · CUDA</option>
                    <option value="cpu">CPU</option>
                  </select>
                </div>
                <div class="kite-field">
                  <label for="mbs-out-live-spp">Live Samples</label>
                  <input id="mbs-out-live-spp" type="number" min="1" max="64" step="1" value="4" />
                </div>
                <div class="kite-field">
                  <label for="mbs-out-final-spp">Final Samples</label>
                  <input id="mbs-out-final-spp" type="number" min="8" max="2048" step="8" value="64" />
                </div>
                <div class="kite-field">
                  <label for="mbs-vt-select">View Transform</label>
                  <select id="mbs-vt-select" class="kite-select-sm">
                    <option value="AgX" selected>AgX</option>
                    <option value="Filmic">Filmic</option>
                    <option value="Standard">Standard</option>
                  </select>
                </div>
                <div class="kite-field">
                  <label for="mbs-out-exp-num">Exposure</label>
                  <input id="mbs-out-exp-num" type="number" min="0.2" max="4" step="0.05" value="1.0" />
                </div>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:8px;">
                <label class="kite-check-label"><input id="mbs-out-denoise" type="checkbox" checked /><span>Use Denoising</span></label>
                <label class="kite-check-label"><input id="mbs-quick-transparent" type="checkbox" /><span>Film Transparent</span></label>
              </div>

              <div class="kite-mbs-max-section kite-mbs-max-only">
                <div class="kite-card-title" style="margin-bottom:6px;">Cycles Light Paths, Sampling &amp; Path</div>
                <div class="kite-mbs-adv-grid">
                  <div class="kite-field">
                    <label for="mbs-out-denoiser">Denoiser</label>
                    <select id="mbs-out-denoiser" class="kite-select-sm">
                      <option value="auto">Auto</option>
                      <option value="optix">OPTIX</option>
                      <option value="openimagedenoise">OpenImageDenoise</option>
                    </select>
                  </div>
                  <div class="kite-field">
                    <label for="mbs-agx-look">AgX Look</label>
                    <select id="mbs-agx-look" class="kite-select-sm">
                      ${BLENDER_AGX_LOOKS.map((l) => `<option value="${escapeHtml(l.id)}">${escapeHtml(l.label)}</option>`).join('')}
                    </select>
                  </div>
                  <label class="kite-field"><span>Max Bounces</span><input id="mbs-cyc-max-bounces" type="number" min="1" max="32" value="12" /></label>
                  <label class="kite-field"><span>Transmission Bounces</span><input id="mbs-cyc-trans-bounces" type="number" min="1" max="32" value="12" /></label>
                  <label class="kite-field"><span>Transparent Max</span><input id="mbs-cyc-alpha-bounces" type="number" min="1" max="32" value="16" /></label>
                  <label class="kite-field"><span>Adaptive Threshold</span><input id="mbs-cyc-adapt-thresh" type="number" min="0.001" max="0.2" step="0.005" value="0.02" /></label>
                </div>
                <label class="kite-check-label" style="margin-top:6px;">
                  <input id="mbs-cyc-adaptive" type="checkbox" checked />
                  <span>Use Adaptive Sampling</span>
                </label>
                <div class="kite-cap-info" id="mbs-out-caps-info" style="margin-top:8px;margin-bottom:4px;">Probing Blender…</div>
                <div class="kite-blender-path-row">
                  <input id="mbs-blender-path" class="kite-text-input mono" type="text" placeholder="Auto-detect blender.exe..." />
                  <button id="mbs-btn-browse-bin" class="kite-btn sm" type="button">Browse…</button>
                  <button id="mbs-btn-probe-bin" class="kite-btn sm" type="button">Probe</button>
                </div>
              </div>
            </section>

            <!-- SECTION 3: BLENDER WORLD & AREA LIGHTS -->
            <section class="kite-mbs-ipanel" data-mbs-ipanel="lighting">
              <div class="kite-card-title" style="margin-bottom:6px;">World &amp; Studio Lights</div>
              <div class="kite-mbs-rig-grid" id="mbs-rig-grid">
                ${BLENDER_LIGHT_RIGS.map((rig) => `
                  <button type="button" class="kite-chip sm${rig.id === recipe.lighting.rig_id ? ' active' : ''}" data-mbs-rig="${rig.id}" title="${escapeHtml(rig.description)}">${escapeHtml(rig.label)}</button>
                `).join('')}
              </div>
              <div class="kite-mbs-controls-group" style="margin-top:8px;">
                <div class="kite-mbs-slider-row">
                  <div class="kite-mbs-slider-head"><span>World Strength</span><strong id="mbs-val-env">1.00</strong></div>
                  <input id="mbs-rng-env" type="range" min="0.1" max="2.5" step="0.05" value="1.0" />
                </div>
                <div class="kite-prep-grid">
                  <div class="kite-field">
                    <label for="mbs-bg-mode">World Background</label>
                    <select id="mbs-bg-mode" class="kite-select-sm">
                      <option value="white">Pure White (#FFFFFF)</option>
                      <option value="solid">Solid Color</option>
                      <option value="gradient">Studio Gradient</option>
                      <option value="transparent">Transparent Alpha</option>
                    </select>
                  </div>
                  <div class="kite-field">
                    <label>BG RGB</label>
                    <div style="display:flex;gap:4px;">
                      <input id="mbs-bg-color" type="color" value="#ffffff" title="Background Color" />
                      <input id="mbs-bg-color2" type="color" value="#0c111b" title="Gradient Bottom" />
                    </div>
                  </div>
                </div>
              </div>

              <div class="kite-mbs-max-section kite-mbs-max-only">
                <div class="kite-mbs-lightball-row" style="margin-top:0;margin-bottom:8px;">
                  <div class="kite-mbs-lightball" id="mbs-lightball" title="Drag to steer Key Light">
                    <div class="kite-mbs-lightball-dot" id="mbs-lightball-dot"></div>
                  </div>
                  <div style="flex:1 1 auto;font-size:11px;color:var(--kite-text-muted);line-height:1.4;">
                    <div><strong>Area Key Light</strong></div>
                    <div id="mbs-lightball-readout">Azimuth 38° · Elev 42°</div>
                    <label class="kite-check-label" style="margin-top:4px;">
                      <input id="mbs-lights-pinned" type="checkbox" />
                      <span>Lock lights to World</span>
                    </label>
                  </div>
                </div>
                <div class="kite-mbs-controls-group">
                  <div class="kite-mbs-slider-row">
                    <div class="kite-mbs-slider-head"><span>Key Energy</span><strong id="mbs-val-key">4.8</strong></div>
                    <input id="mbs-rng-key" type="range" min="0.5" max="15" step="0.2" value="4.8" />
                  </div>
                  <div class="kite-mbs-slider-row">
                    <div class="kite-mbs-slider-head"><span>Fill Ratio</span><strong id="mbs-val-fill">0.65</strong></div>
                    <input id="mbs-rng-fill" type="range" min="0" max="1.2" step="0.05" value="0.65" />
                  </div>
                  <div class="kite-mbs-slider-row">
                    <div class="kite-mbs-slider-head"><span>Rim Energy</span><strong id="mbs-val-rim">2.4</strong></div>
                    <input id="mbs-rng-rim" type="range" min="0" max="15" step="0.2" value="2.4" />
                  </div>
                  <div class="kite-mbs-slider-row">
                    <div class="kite-mbs-slider-head"><span>Area Size (Softness)</span><strong id="mbs-val-soft">1.15</strong></div>
                    <input id="mbs-rng-soft" type="range" min="0.4" max="2.4" step="0.05" value="1.15" />
                  </div>
                  <div class="kite-mbs-slider-row">
                    <div class="kite-mbs-slider-head"><span>Light Temp (Cool ↔ Warm)</span><strong id="mbs-val-warm">0.00</strong></div>
                    <input id="mbs-rng-warm" type="range" min="-1" max="1" step="0.05" value="0" />
                  </div>
                </div>
              </div>
            </section>

            <!-- SECTION 4: BLENDER CAMERA, DOF & OUTPUT -->
            <section class="kite-mbs-ipanel" data-mbs-ipanel="camera">
              <div class="kite-card-title" style="margin-bottom:6px;">Camera &amp; Output Format</div>
              <div class="kite-field">
                <label>Lens Type</label>
                <div class="kite-mbs-seg-row">
                  <button id="mbs-proj-ortho" class="kite-chip sm active" type="button">Orthographic</button>
                  <button id="mbs-proj-persp" class="kite-chip sm" type="button">Perspective</button>
                </div>
              </div>
              <div class="kite-mbs-slider-row" style="margin-top:6px;">
                <div class="kite-mbs-slider-head"><span id="mbs-lbl-fov">Ortho Scale (Å)</span><strong id="mbs-val-fov">28 Å</strong></div>
                <input id="mbs-rng-fov" type="range" min="6" max="180" step="1" value="28" />
              </div>

              <div style="margin-top:8px;padding-top:8px;border-top:1px solid var(--kite-border);">
                <div class="kite-card-header">
                  <span class="kite-card-title">Depth of Field</span>
                  <label class="kite-check-label">
                    <input id="mbs-dof-enabled" type="checkbox" />
                    <span>Use DOF</span>
                  </label>
                </div>
                <div class="kite-mbs-slider-row">
                  <div class="kite-mbs-slider-head"><span>Aperture Blur</span><strong id="mbs-val-blur">0</strong></div>
                  <input id="mbs-rng-blur" type="range" min="0" max="100" step="1" value="0" />
                </div>
                <div class="kite-action-row kite-mbs-max-only" style="margin-top:6px;">
                  <button id="mbs-dof-pick" class="kite-btn soft sm" type="button">Pick Focus Point</button>
                  <button id="mbs-dof-ligand" class="kite-btn sm" type="button">Focus Ligand</button>
                </div>
                <div class="kite-mbs-adv-grid kite-mbs-max-only" style="margin-top:6px;">
                  <label class="kite-field"><span>F-Stop</span><input id="mbs-adv-fstop" type="number" min="0.25" max="64" step="0.1" value="16" /></label>
                  <label class="kite-field"><span>Aperture Blades</span><input id="mbs-adv-blades" type="number" min="0" max="16" step="1" value="7" /></label>
                  <label class="kite-field" style="grid-column:1 / -1;"><span>Focus Object Pos (Å)</span><input id="mbs-adv-focus-pt" class="kite-text-input mono" type="text" readonly value="Orbit target" /></label>
                </div>
                <label class="kite-check-label kite-mbs-max-only" style="margin-top:6px;">
                  <input id="mbs-dof-track-orbit" type="checkbox" checked />
                  <span>Track Orbit Target</span>
                </label>
              </div>

              <div style="margin-top:8px;padding-top:8px;border-top:1px solid var(--kite-border);">
                <div class="kite-card-header">
                  <span class="kite-card-title">Clipping Slab &amp; Depth Fog</span>
                  <div style="display:flex;gap:8px;align-items:center;">
                    <label class="kite-check-label">
                      <input id="mbs-slab-enabled" type="checkbox" />
                      <span>Slab</span>
                    </label>
                    <label class="kite-check-label">
                      <input id="mbs-fog-enabled" type="checkbox" />
                      <span>Fog</span>
                    </label>
                  </div>
                </div>
                <div class="kite-mbs-adv-grid" style="margin-top:6px;">
                  <label class="kite-field"><span>Near Slab (Å)</span><input id="mbs-slab-near" type="number" min="-180" max="175" step="0.5" value="-28" /></label>
                  <label class="kite-field"><span>Far Slab (Å)</span><input id="mbs-slab-far" type="number" min="-175" max="180" step="0.5" value="28" /></label>
                  <label class="kite-field"><span>Front Fog (%)</span><input id="mbs-fog-front" type="number" min="0" max="100" step="5" value="0" /></label>
                  <label class="kite-field"><span>Back Fog (%)</span><input id="mbs-fog-back" type="number" min="0" max="100" step="5" value="60" /></label>
                  <label class="kite-field"><span>Clear Band ±(Å)</span><input id="mbs-fog-clear" type="number" min="1" max="80" step="0.5" value="8" /></label>
                  <label class="kite-field"><span>Focus Offset (Å)</span><input id="mbs-focus-offset" type="number" min="-120" max="120" step="0.5" value="0" /></label>
                </div>
              </div>

              <div style="margin-top:8px;padding-top:8px;border-top:1px solid var(--kite-border);">
                <div class="kite-prep-grid">
                  <div class="kite-field">
                    <label for="mbs-out-res">Output Resolution</label>
                    <select id="mbs-out-res" class="kite-select-sm">
                      ${BLENDER_RESOLUTION_PRESETS.map((r) => `<option value="${r.id}">${escapeHtml(r.label)}</option>`).join('')}
                      <option value="custom_mm">Custom mm @ DPI</option>
                    </select>
                  </div>
                  <div class="kite-field">
                    <label for="mbs-out-dpi">DPI</label>
                    <input id="mbs-out-dpi" type="number" min="72" max="1200" step="50" value="300" />
                  </div>
                </div>
                <div id="mbs-custom-mm-row" class="kite-prep-grid kite-mbs-max-only" style="display:none;margin-top:6px;">
                  <label class="kite-field"><span>Width (mm)</span><input id="mbs-mm-w" type="number" min="20" max="400" value="89" /></label>
                  <label class="kite-field"><span>Height (mm)</span><input id="mbs-mm-h" type="number" min="20" max="400" value="67" /></label>
                </div>
                <div class="kite-cap-info" id="mbs-pixel-readout" style="margin-top:4px;">1920 × 1080 px · 300 DPI</div>
                <div style="display:grid;gap:6px;margin-top:8px;">
                  <button id="mbs-export-png" class="kite-btn primary sm" type="button" disabled>Save PNG (w/ DPI)</button>
                  <div style="display:flex;gap:6px;">
                    <button id="mbs-export-copy" class="kite-btn sm" type="button" style="flex:1" disabled>Copy PNG</button>
                    <button id="mbs-open-blend" class="kite-btn sm" type="button" style="flex:1" disabled>Open .blend</button>
                  </div>
                  <div class="kite-mbs-max-only" style="display:grid;gap:6px;">
                    <button id="mbs-export-tiff" class="kite-btn soft sm" type="button" disabled>Save Uncompressed TIFF</button>
                    <button id="mbs-export-exr" class="kite-btn sm" type="button">Render &amp; Save OpenEXR (32-bit)</button>
                  </div>
                </div>
              </div>
            </section>
          </div>
        </aside>
      </div>

      <footer class="kite-mbs-filmstrip-wrap">
        <div class="kite-mbs-filmstrip kite-mbs-max-only" id="mbs-filmstrip">
          <div class="kite-mbs-filmstrip-empty" id="mbs-filmstrip-empty">Render Final frames appear here — click any frame to inspect &amp; restore its Blender settings.</div>
        </div>
        <div class="kite-mbs-statusline">
          <span id="mbs-footer-left">Ready · Drag to orbit, Right/Shift-drag to pan, Wheel to zoom</span>
          <div class="kite-mbs-status-right">
            <span id="mbs-footer-ext-ver" class="kite-brw-note">External Blender</span>
            <span id="mbs-footer-custom-bridge" class="kite-badge warn" style="display:none">custom bridge</span>
            <span id="mbs-footer-right" class="kite-brw-note"></span>
            <button id="mbs-btn-about-blender" class="kite-mbs-about-link" type="button" title="About External Blender &amp; Apache-2.0 OR MIT Bridge">About Blender</button>
            <button id="mbs-btn-support-blender" class="kite-mbs-support-link" type="button" title="Support Blender Foundation (${SUPPORT_BLENDER_URL})">&#9829; Support Blender &#8599;</button>
          </div>
        </div>
      </footer>

      <div class="kite-mbs-intro-backdrop" id="mbs-intro-modal" style="display:none" role="dialog" aria-modal="true" aria-labelledby="mbs-intro-title">
        <div class="kite-mbs-intro-card">
          <div class="kite-mbs-intro-header">
            <div style="display:flex;align-items:center;gap:8px;">
              <div class="kite-logo" aria-hidden="true">KS</div>
              <div>
                <div class="kite-title" id="mbs-intro-title">Render with Blender</div>
                <div class="kite-mbs-intro-sub" id="mbs-intro-sub">First-use notice &amp; external integration</div>
              </div>
            </div>
            <span class="kite-badge" id="mbs-intro-status-pill">Checking&#8230;</span>
          </div>

          <div class="kite-mbs-intro-body" id="mbs-intro-body-text">
            <p>
              This window renders your 3D molecular scene using <strong>Blender</strong>, the free and open-source 3D creation suite developed by the Blender Foundation and its community under the GNU General Public License (GPL).
            </p>
            <p>
              KITE Studio does not bundle or modify Blender. It launches the Blender copy installed separately on your computer via an open bridge script (<code>Apache-2.0 OR MIT</code>) and exchanges declarative scene files and images. All rendered images and <code>.blend</code> files you produce are 100% your own work.
            </p>
          </div>

          <div class="kite-mbs-intro-detected" id="mbs-intro-detected-row">
            <div class="kite-mbs-intro-detected-info">
              <strong id="mbs-intro-detected-title">Detected external application</strong>
              <span class="mono" id="mbs-intro-detected-path">Checking local Blender installation&#8230;</span>
            </div>
            <div style="display:flex;gap:6px;flex-shrink:0;">
              <button id="mbs-intro-locate-btn" class="kite-btn sm" type="button">Locate Blender&#8230;</button>
              <button id="mbs-intro-download-btn" class="kite-btn soft sm" type="button" style="display:none">Download from blender.org &#8599;</button>
            </div>
          </div>

          <div class="kite-mbs-intro-links">
            <button id="mbs-intro-support-btn" class="kite-mbs-support-link" type="button" title="Support Blender Foundation (${SUPPORT_BLENDER_URL})">&#9829; Support Blender &#8599;</button>
            <button id="mbs-intro-site-btn" class="kite-mbs-about-link" type="button" title="${BLENDER_ORG_URL}">blender.org &#8599;</button>
            <button id="mbs-intro-view-script-btn" class="kite-mbs-about-link" type="button">View Bridge Script (Apache-2.0 OR MIT)</button>
          </div>

          <div class="kite-mbs-intro-script-box" id="mbs-intro-script-box" style="display:none">
            <div class="kite-mbs-intro-script-meta" id="mbs-intro-script-meta">Loading bridge script&#8230;</div>
            <pre class="kite-mbs-intro-script-pre" id="mbs-intro-script-pre"></pre>
          </div>

          <div class="kite-mbs-intro-actions">
            <span class="kite-mbs-intro-once-note" id="mbs-intro-once-note">Shown once on first use · Re-open anytime via About Blender</span>
            <div style="display:flex;gap:8px;align-items:center;">
              <button id="mbs-intro-cancel-btn" class="kite-btn sm" type="button">Cancel</button>
              <button id="mbs-intro-ok-btn" class="kite-btn primary sm" type="button">OK &#8212; Continue</button>
            </div>
          </div>

          <div class="kite-mbs-intro-trademark">
            Blender&#174; is a registered trademark of the Blender Foundation. KITE Studio is an independent project and is not affiliated with, sponsored by, or endorsed by the Blender Foundation.
          </div>
        </div>
      </div>
    </div>
  `;

  // =========================================================================
  // DOM Refs
  // =========================================================================
  const shellEl = mount.querySelector('#mbs-shell');
  const complexBadge = mount.querySelector('#mbs-complex-badge');
  const capsBadge = mount.querySelector('#mbs-caps-badge');
  const staleBanner = mount.querySelector('#mbs-stale-banner');
  const staleText = mount.querySelector('#mbs-stale-text');
  const btnUpdateScene = mount.querySelector('#mbs-btn-update-scene');

  const btnEngCycles = mount.querySelector('#mbs-engine-cycles');
  const btnEngEevee = mount.querySelector('#mbs-engine-eevee');
  const liveToggleChk = mount.querySelector('#mbs-live-toggle');
  const btnBackLive = mount.querySelector('#mbs-btn-back-live');
  const btnDensityMin = mount.querySelector('#mbs-density-min');
  const btnDensityMax = mount.querySelector('#mbs-density-max');
  const btnFinal = mount.querySelector('#mbs-btn-final');
  const btnCancel = mount.querySelector('#mbs-btn-cancel');
  const btnTopOpenBlend = mount.querySelector('#mbs-top-open-blend');

  const stageEl = mount.querySelector('#mbs-stage');
  const viewportWrap = mount.querySelector('#mbs-viewport-wrap');
  const viewportCanvas = mount.querySelector('#mbs-viewport-canvas');
  const safeFrameEl = mount.querySelector('#mbs-safeframe');
  const safeFrameLabel = mount.querySelector('#mbs-safeframe-label');
  const liveBackdropEl = mount.querySelector('#mbs-live-backdrop');
  const liveImgEl = mount.querySelector('#mbs-live-img');
  const liveBadgeEl = mount.querySelector('#mbs-live-badge');

  const renderWrap = mount.querySelector('#mbs-render-wrap');
  const renderBox = mount.querySelector('#mbs-render-box');
  const renderImg = mount.querySelector('#mbs-render-img');
  const progressToast = mount.querySelector('#mbs-progress-toast');
  const progressTitle = mount.querySelector('#mbs-progress-title');
  const progressPct = mount.querySelector('#mbs-progress-pct');
  const progressFill = mount.querySelector('#mbs-progress-fill');
  const progressMsg = mount.querySelector('#mbs-progress-msg');

  const btnCamSync = mount.querySelector('#mbs-cam-sync');
  const btnCamLevel = mount.querySelector('#mbs-cam-level');
  const btnPickFocusToolbar = mount.querySelector('#mbs-btn-pick-focus');
  const btnZoomFit = mount.querySelector('#mbs-zoom-fit');
  const btnZoom100 = mount.querySelector('#mbs-zoom-100');
  const btnZoomOut = mount.querySelector('#mbs-zoom-out');
  const btnZoomIn = mount.querySelector('#mbs-zoom-in');
  const zoomValEl = mount.querySelector('#mbs-zoom-val');

  const compListEl = mount.querySelector('#mbs-comp-list');
  const presetGridEl = mount.querySelector('#mbs-preset-grid');
  const presetBadgeEl = mount.querySelector('#mbs-preset-badge');

  // Material inspector
  const matTargetTitle = mount.querySelector('#mbs-mat-target-title');
  const matRecipeBadge = mount.querySelector('#mbs-mat-recipe-badge');
  const swatchGridEl = mount.querySelector('#mbs-swatch-grid');
  const btnColSrcScene = mount.querySelector('#mbs-colsrc-scene');
  const btnColSrcSolid = mount.querySelector('#mbs-colsrc-solid');
  const matColorHexInput = mount.querySelector('#mbs-mat-color-hex');
  const rngRough = mount.querySelector('#mbs-rng-rough');
  const valRough = mount.querySelector('#mbs-val-rough');
  const rngMetallic = mount.querySelector('#mbs-rng-metallic');
  const valMetallic = mount.querySelector('#mbs-val-metallic');
  const rngOpac = mount.querySelector('#mbs-rng-opac');
  const valOpac = mount.querySelector('#mbs-val-opac');
  const rngTrans = mount.querySelector('#mbs-rng-trans');
  const valTrans = mount.querySelector('#mbs-val-trans');
  const rngSss = mount.querySelector('#mbs-rng-sss');
  const valSss = mount.querySelector('#mbs-val-sss');
  const rngAo = mount.querySelector('#mbs-rng-ao');
  const valAo = mount.querySelector('#mbs-val-ao');
  const lblChar = mount.querySelector('#mbs-lbl-char');
  const valChar = mount.querySelector('#mbs-val-char');
  const rngChar = mount.querySelector('#mbs-rng-char');

  const advSat = mount.querySelector('#mbs-adv-sat');
  const advIor = mount.querySelector('#mbs-adv-ior');
  const advSpec = mount.querySelector('#mbs-adv-spec');
  const advCoat = mount.querySelector('#mbs-adv-coat');
  const advCoatRough = mount.querySelector('#mbs-adv-coat-rough');
  const advSheen = mount.querySelector('#mbs-adv-sheen');
  const advSssDepth = mount.querySelector('#mbs-adv-sss-depth');
  const advAoDist = mount.querySelector('#mbs-adv-ao-dist');
  const advVolDens = mount.querySelector('#mbs-adv-vol-dens');
  const advVolCol = mount.querySelector('#mbs-adv-vol-col');
  const advBump = mount.querySelector('#mbs-adv-bump');
  const advAniso = mount.querySelector('#mbs-adv-aniso');
  const advEmit = mount.querySelector('#mbs-adv-emit');
  const advRim = mount.querySelector('#mbs-adv-rim');
  const advShellShadow = mount.querySelector('#mbs-adv-shell-shadow');
  const advTrueRefract = mount.querySelector('#mbs-adv-true-refract');

  // Render & Color Management
  const outCapsBadge = mount.querySelector('#mbs-out-caps-badge');
  const outCapsInfo = mount.querySelector('#mbs-out-caps-info');
  const outEngineSelect = mount.querySelector('#mbs-out-engine');
  const outDeviceSelect = mount.querySelector('#mbs-out-device');
  const outLiveSppInput = mount.querySelector('#mbs-out-live-spp');
  const outFinalSppInput = mount.querySelector('#mbs-out-final-spp');
  const vtSelect = mount.querySelector('#mbs-vt-select');
  const outExpNum = mount.querySelector('#mbs-out-exp-num');
  const outDenoiseChk = mount.querySelector('#mbs-out-denoise');
  const quickTransparentChk = mount.querySelector('#mbs-quick-transparent');
  const outDenoiserSelect = mount.querySelector('#mbs-out-denoiser');
  const agxLookSelect = mount.querySelector('#mbs-agx-look');
  const cycMaxBounces = mount.querySelector('#mbs-cyc-max-bounces');
  const cycTransBounces = mount.querySelector('#mbs-cyc-trans-bounces');
  const cycAlphaBounces = mount.querySelector('#mbs-cyc-alpha-bounces');
  const cycAdaptThresh = mount.querySelector('#mbs-cyc-adapt-thresh');
  const cycAdaptiveChk = mount.querySelector('#mbs-cyc-adaptive');
  const outBlenderPath = mount.querySelector('#mbs-blender-path');
  const btnBrowseBin = mount.querySelector('#mbs-btn-browse-bin');
  const btnProbeBin = mount.querySelector('#mbs-btn-probe-bin');

  // World & Lights
  const rigGridEl = mount.querySelector('#mbs-rig-grid');
  const rngEnv = mount.querySelector('#mbs-rng-env');
  const valEnv = mount.querySelector('#mbs-val-env');
  const bgModeSelect = mount.querySelector('#mbs-bg-mode');
  const bgColor1 = mount.querySelector('#mbs-bg-color');
  const bgColor2 = mount.querySelector('#mbs-bg-color2');
  const lightBallEl = mount.querySelector('#mbs-lightball');
  const lightBallDot = mount.querySelector('#mbs-lightball-dot');
  const lightBallReadout = mount.querySelector('#mbs-lightball-readout');
  const lightsPinnedChk = mount.querySelector('#mbs-lights-pinned');
  const rngKey = mount.querySelector('#mbs-rng-key');
  const valKey = mount.querySelector('#mbs-val-key');
  const rngFill = mount.querySelector('#mbs-rng-fill');
  const valFill = mount.querySelector('#mbs-val-fill');
  const rngRim = mount.querySelector('#mbs-rng-rim');
  const valRim = mount.querySelector('#mbs-val-rim');
  const rngSoft = mount.querySelector('#mbs-rng-soft');
  const valSoft = mount.querySelector('#mbs-val-soft');
  const rngWarm = mount.querySelector('#mbs-rng-warm');
  const valWarm = mount.querySelector('#mbs-val-warm');

  // Camera & Output
  const btnProjOrtho = mount.querySelector('#mbs-proj-ortho');
  const btnProjPersp = mount.querySelector('#mbs-proj-persp');
  const lblFov = mount.querySelector('#mbs-lbl-fov');
  const valFov = mount.querySelector('#mbs-val-fov');
  const rngFov = mount.querySelector('#mbs-rng-fov');
  const dofEnabledChk = mount.querySelector('#mbs-dof-enabled');
  const rngBlur = mount.querySelector('#mbs-rng-blur');
  const valBlur = mount.querySelector('#mbs-val-blur');
  const btnDofPick = mount.querySelector('#mbs-dof-pick');
  const btnDofLigand = mount.querySelector('#mbs-dof-ligand');
  const advFstopInput = mount.querySelector('#mbs-adv-fstop');
  const advBladesInput = mount.querySelector('#mbs-adv-blades');
  const advFocusPtInput = mount.querySelector('#mbs-adv-focus-pt');
  const dofTrackOrbitChk = mount.querySelector('#mbs-dof-track-orbit');
  const slabEnabledChk = mount.querySelector('#mbs-slab-enabled');
  const fogEnabledChk = mount.querySelector('#mbs-fog-enabled');
  const slabNearInput = mount.querySelector('#mbs-slab-near');
  const slabFarInput = mount.querySelector('#mbs-slab-far');
  const fogFrontInput = mount.querySelector('#mbs-fog-front');
  const fogBackInput = mount.querySelector('#mbs-fog-back');
  const fogClearInput = mount.querySelector('#mbs-fog-clear');
  const focusOffsetInput = mount.querySelector('#mbs-focus-offset');
  const outResSelect = mount.querySelector('#mbs-out-res');
  const outDpiInput = mount.querySelector('#mbs-out-dpi');
  const customMmRow = mount.querySelector('#mbs-custom-mm-row');
  const mmWidthInput = mount.querySelector('#mbs-mm-w');
  const mmHeightInput = mount.querySelector('#mbs-mm-h');
  const pixelReadoutEl = mount.querySelector('#mbs-pixel-readout');
  const btnExportPng = mount.querySelector('#mbs-export-png');
  const btnExportCopy = mount.querySelector('#mbs-export-copy');
  const btnOpenBlend = mount.querySelector('#mbs-open-blend');
  const btnExportTiff = mount.querySelector('#mbs-export-tiff');
  const btnExportExr = mount.querySelector('#mbs-export-exr');

  const filmstripEl = mount.querySelector('#mbs-filmstrip');
  const filmstripEmptyEl = mount.querySelector('#mbs-filmstrip-empty');
  const footerLeft = mount.querySelector('#mbs-footer-left');
  const footerExtVer = mount.querySelector('#mbs-footer-ext-ver');
  const footerCustomBridge = mount.querySelector('#mbs-footer-custom-bridge');
  const footerRight = mount.querySelector('#mbs-footer-right');
  const btnAboutBlender = mount.querySelector('#mbs-btn-about-blender');
  const btnSupportBlender = mount.querySelector('#mbs-btn-support-blender');

  const introModalEl = mount.querySelector('#mbs-intro-modal');
  const introSubEl = mount.querySelector('#mbs-intro-sub');
  const introStatusPill = mount.querySelector('#mbs-intro-status-pill');
  const introBodyEl = mount.querySelector('#mbs-intro-body-text');
  const introDetectedTitle = mount.querySelector('#mbs-intro-detected-title');
  const introDetectedPath = mount.querySelector('#mbs-intro-detected-path');
  const introLocateBtn = mount.querySelector('#mbs-intro-locate-btn');
  const introDownloadBtn = mount.querySelector('#mbs-intro-download-btn');
  const introSupportBtn = mount.querySelector('#mbs-intro-support-btn');
  const introSiteBtn = mount.querySelector('#mbs-intro-site-btn');
  const introViewScriptBtn = mount.querySelector('#mbs-intro-view-script-btn');
  const introScriptBox = mount.querySelector('#mbs-intro-script-box');
  const introScriptMeta = mount.querySelector('#mbs-intro-script-meta');
  const introScriptPre = mount.querySelector('#mbs-intro-script-pre');
  const introOnceNote = mount.querySelector('#mbs-intro-once-note');
  const introCancelBtn = mount.querySelector('#mbs-intro-cancel-btn');
  const introOkBtn = mount.querySelector('#mbs-intro-ok-btn');

  function setFooterNote(text, isError = false) {
    if (!footerRight) return;
    footerRight.textContent = String(text || '');
    footerRight.style.color = isError ? '#b91c1c' : '#0f766e';
  }

  function applyLiveBackdropStyle() {
    if (!liveBackdropEl) return;
    liveBackdropEl.style.background = resolveBackdropCss(recipe.world, stageMat);
  }

  function showLiveOverlay(show) {
    if (!liveBackdropEl) return;
    const hasSrc = Boolean(liveImgEl?.getAttribute('src'));
    liveBackdropEl.style.opacity = show && hasSrc ? '1' : '0';
  }

  // =========================================================================
  // 60 FPS WebGL2 Trackball Interaction + Raycast Selection Overlay
  // =========================================================================
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xffffff);
  const perspCamera = new THREE.PerspectiveCamera(cameraFovDeg, 16 / 9, 0.2, 800);
  const orthoCamera = new THREE.OrthographicCamera(-20, 20, 12, -12, 0.2, 800);
  let activeCamera = cameraProjection === 'orthographic' ? orthoCamera : perspCamera;

  const renderer = new THREE.WebGLRenderer({
    canvas: viewportCanvas,
    antialias: true,
    alpha: false,
    preserveDrawingBuffer: true,
    powerPreference: 'high-performance',
  });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.0;

  const hemiLight = new THREE.HemisphereLight(0xffffff, 0xd8e2ef, 0.75);
  scene.add(hemiLight);
  const dirLights = [
    new THREE.DirectionalLight(0xffffff, 1.5),
    new THREE.DirectionalLight(0xf2f7ff, 0.85),
    new THREE.DirectionalLight(0xf8fafc, 0.65),
  ];
  dirLights.forEach((l) => {
    scene.add(l.target);
    scene.add(l);
  });

  const gltfLoader = new GLTFLoader();
  let loadedRoot = null;
  let controls = null;
  const controlsTarget = new THREE.Vector3(0, 0, 0);
  let suppressControlsChange = false;
  let needsViewportRender = true;
  let levelAnim = null;
  let pointerDownPos = null;
  let disposed = false;
  let rafId = null;

  function getActiveCameraSnapshot() {
    activeCamera.updateMatrixWorld(true);
    const upVec = new THREE.Vector3(0, 1, 0).applyQuaternion(activeCamera.quaternion).normalize();
    return {
      position: [activeCamera.position.x, activeCamera.position.y, activeCamera.position.z],
      target: [controlsTarget.x, controlsTarget.y, controlsTarget.z],
      up: [upVec.x, upVec.y, upVec.z],
      fov_deg: cameraFovDeg,
      projection: cameraProjection,
      ortho_scale: orthoScale,
    };
  }

  function updateSafeFrameOverlay() {
    if (!viewportWrap || !safeFrameEl) return { sfW: 640, sfH: 360, canvW: 640, canvH: 360 };
    const rect = viewportWrap.getBoundingClientRect();
    const canvW = Math.max(320, Math.round(rect.width || 880));
    const canvH = Math.max(240, Math.round(rect.height || 640));
    const targetAspect = Math.max(0.25, blenderConfig.width / Math.max(1, blenderConfig.height));
    const padX = Math.max(20, canvW * 0.035);
    const padY = Math.max(20, canvH * 0.035);
    const availW = Math.max(120, canvW - padX * 2);
    const availH = Math.max(120, canvH - padY * 2);

    let sfW = availW;
    let sfH = sfW / targetAspect;
    if (sfH > availH) {
      sfH = availH;
      sfW = sfH * targetAspect;
    }
    safeFrameEl.style.width = `${Math.round(sfW)}px`;
    safeFrameEl.style.height = `${Math.round(sfH)}px`;
    if (safeFrameLabel) {
      const projTxt =
        cameraProjection === 'orthographic' ? 'Orthographic' : `Perspective ${cameraFovDeg}°`;
      safeFrameLabel.textContent = `${blenderConfig.width} × ${blenderConfig.height} · ${projTxt}`;
    }
    return { sfW, sfH, canvW, canvH };
  }

  function syncViewportCameraProjection() {
    const { sfH, canvW, canvH } = updateSafeFrameOverlay();
    const canvAspect = canvW / Math.max(1, canvH);
    const heightScale = canvH / Math.max(1, sfH);

    const distNow = activeCamera.position.distanceTo(controlsTarget) || 42;
    const nearClip = viewOptics.slabEnabled
      ? Math.max(0.15, distNow + Math.min(viewOptics.slabNearOffset, viewOptics.slabFarOffset - 0.5))
      : Math.max(0.05, sceneRadius * 0.005);
    const farClip = viewOptics.slabEnabled
      ? Math.max(nearClip + 0.5, distNow + Math.max(viewOptics.slabFarOffset, viewOptics.slabNearOffset + 0.5))
      : Math.max(800, sceneRadius * 40);

    const halfTan = Math.tan(THREE.MathUtils.degToRad(cameraFovDeg) * 0.5) * heightScale;
    perspCamera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(halfTan));
    perspCamera.aspect = canvAspect;
    perspCamera.near = nearClip;
    perspCamera.far = farClip;
    perspCamera.updateProjectionMatrix();

    const effectiveHalfH = orthoScale * 0.5 * heightScale;
    orthoCamera.top = effectiveHalfH;
    orthoCamera.bottom = -effectiveHalfH;
    orthoCamera.left = -effectiveHalfH * canvAspect;
    orthoCamera.right = effectiveHalfH * canvAspect;
    orthoCamera.near = nearClip;
    orthoCamera.far = farClip;
    orthoCamera.updateProjectionMatrix();

    renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio || 1, 2));
    renderer.setSize(canvW, canvH, false);
    controls?.handleResize?.();
    needsViewportRender = true;
  }

  function bindViewportTrackball(targetVec = controlsTarget) {
    if (controls) {
      controls.dispose();
      controls = null;
    }
    const prevSuppress = suppressControlsChange;
    suppressControlsChange = true;
    try {
      activeCamera = cameraProjection === 'orthographic' ? orthoCamera : perspCamera;
      const savedPos = activeCamera.position.clone();
      const savedUp = activeCamera.up.clone();
      const tb = new TrackballControls(activeCamera, viewportCanvas);
      tb.staticMoving = true;
      tb.rotateSpeed = 2.4;
      tb.zoomSpeed = 1.2;
      tb.panSpeed = 0.8;
      tb.minDistance = 2.0;
      tb.maxDistance = 500.0;
      tb.keys = ['', '', ''];
      tb.mouseButtons = {
        LEFT: THREE.MOUSE.ROTATE,
        MIDDLE: THREE.MOUSE.PAN,
        RIGHT: THREE.MOUSE.PAN,
      };
      tb.target.copy(targetVec);
      activeCamera.up.copy(savedUp);
      activeCamera.position.copy(savedPos);
      activeCamera.lookAt(tb.target);
      tb.handleResize();
      tb.update();
      tb.addEventListener('change', () => {
        if (suppressControlsChange) return;
        controlsTarget.copy(tb.target);
        if (cameraProjection === 'orthographic' && Math.abs(orthoCamera.zoom - 1) > 1e-4) {
          orthoScale = Math.max(2, Math.min(400, orthoScale / orthoCamera.zoom));
          orthoCamera.zoom = 1;
          syncViewportCameraProjection();
          syncCameraUi();
        }
        syncViewportLightsFromCamera();
        needsViewportRender = true;
        if (isInteracting) {
          if (blenderConfig.engine === 'cycles' || !liveEnabled) {
            showLiveOverlay(false);
            if (liveBadgeEl && liveEnabled) liveBadgeEl.textContent = 'Orbiting (WebGL2)…';
          } else {
            const now = performance.now();
            if (now - lastDragLiveMs >= 115) {
              lastDragLiveMs = now;
              scheduleLiveFrame(0);
            }
          }
        } else {
          scheduleLiveFrame(blenderConfig.engine === 'eevee' ? 40 : 120);
        }
      });
      controls = tb;
    } finally {
      suppressControlsChange = prevSuppress;
    }
  }

  function applyViewportCameraSnapshot(snap) {
    if (!snap) return;
    levelAnim = null;
    const basis = computeBasisFromSnapshot({
      position: snap.position || [0, 0, 50],
      target: snap.target || [0, 0, 0],
      up: snap.up || [0, 1, 0],
      fovDeg: snap.fov_deg ?? snap.fovDeg ?? cameraFovDeg,
    });
    if (Number.isFinite(snap.fov_deg ?? snap.fovDeg)) {
      cameraFovDeg = Math.max(15, Math.min(75, Number(snap.fov_deg ?? snap.fovDeg)));
    }
    if (snap.projection) {
      cameraProjection = snap.projection === 'orthographic' ? 'orthographic' : 'perspective';
    }
    if (Number.isFinite(snap.ortho_scale) && snap.ortho_scale > 0.5) {
      orthoScale = snap.ortho_scale;
    } else if (cameraProjection === 'orthographic') {
      const dist = basis.pos.distanceTo(basis.target);
      orthoScale = Math.max(4, 2 * dist * Math.tan(THREE.MathUtils.degToRad(cameraFovDeg) * 0.5));
    }

    controlsTarget.copy(basis.target);
    [perspCamera, orthoCamera].forEach((cam) => {
      cam.position.copy(basis.pos);
      cam.up.copy(basis.up);
      cam.lookAt(basis.target);
      cam.zoom = 1;
    });
    syncViewportCameraProjection();
    bindViewportTrackball(basis.target);
    syncViewportLightsFromCamera();
    syncCameraUi();
    needsViewportRender = true;
  }

  function syncViewportLightsFromCamera() {
    const snap = getActiveCameraSnapshot();
    const camBasis = computeBasisFromSnapshot({
      position: snap.position,
      target: snap.target,
      up: snap.up,
    });
    const basisVecs = recipe.lighting.pinned_to_world
      ? { right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, 1], target: snap.target }
      : {
          right: [camBasis.right.x, camBasis.right.y, camBasis.right.z],
          up: [camBasis.up.x, camBasis.up.y, camBasis.up.z],
          forward: [camBasis.forward.x, camBasis.forward.y, camBasis.forward.z],
          target: snap.target,
        };
    const lightSpecs = computeStudioLightsFromRecipe(recipe.lighting, basisVecs, sceneRadius);
    for (let i = 0; i < Math.min(dirLights.length, lightSpecs.length); i += 1) {
      const ls = lightSpecs[i];
      const dl = dirLights[i];
      dl.position.set(...ls.position);
      dl.target.position.set(...ls.target);
      dl.color.set(ls.color_hex);
      dl.intensity = Math.max(0.2, Math.min(3.5, ls.intensity * 0.38));
      dl.target.updateMatrixWorld(true);
      dl.updateMatrixWorld(true);
    }
    hemiLight.intensity = Math.max(0.25, Math.min(1.6, recipe.lighting.env_strength * 0.72));

    const w = recipe.world;
    scene.background = new THREE.Color(
      w.bg_mode === 'transparent'
        ? '#eef2f7'
        : w.bg_mode === 'gradient'
          ? w.bg_top_hex || '#1d283a'
          : w.bg_mode === 'solid'
            ? w.bg_color_hex || '#faf7f2'
            : '#ffffff'
    );
    renderer.toneMapping =
      w.view_transform === 'Standard' ? THREE.NoToneMapping : THREE.AgXToneMapping;
    renderer.toneMappingExposure = Number(w.exposure ?? 1.0);
    applyLiveBackdropStyle();
    needsViewportRender = true;
  }

  function hasMeshForComponent(compId) {
    if (!loadedRoot) return false;
    let found = false;
    loadedRoot.traverse((obj) => {
      if (obj?.isMesh && (obj.userData?.kiteComponent || inferComponentFromName(obj.name)) === compId) {
        found = true;
      }
    });
    return found;
  }

  function applyLookRecipeToViewport() {
    if (!loadedRoot) return;
    loadedRoot.traverse((obj) => {
      if (!obj.isMesh) return;
      const compId = obj.userData?.kiteComponent || inferComponentFromName(obj.name);
      const spec = recipe.components[compId] || recipe.components.surface;
      obj.visible = Boolean(spec?.visible ?? true);
      if (!obj.visible || !obj.material) return;

      const matProps = mapRecipeToViewportMaterialProps(spec);
      const mat = obj.material;
      mat.roughness = matProps.roughness;
      mat.metalness = matProps.metalness;
      mat.clearcoat = matProps.clearcoat;
      mat.clearcoatRoughness = matProps.clearcoatRoughness;
      mat.transmission = matProps.transmission;
      mat.transparent = matProps.transparent;
      mat.opacity = matProps.opacity;
      mat.depthWrite = matProps.depthWrite;

      const useSceneCol = (spec.color_source || 'scene') === 'scene';
      if (useSceneCol) {
        if (obj.userData.kiteOrigColor) {
          mat.color.copy(obj.userData.kiteOrigColor);
        }
        mat.vertexColors = Boolean(obj.userData.kiteHasVertexColors);
      } else {
        mat.vertexColors = false;
        mat.color.set(spec.color_hex || '#0b63ce');
      }
      if (matProps.emissiveIntensity > 0) {
        mat.emissive.copy(
          spec.emission_color_hex ? new THREE.Color(spec.emission_color_hex) : mat.color
        );
        mat.emissiveIntensity = matProps.emissiveIntensity;
      } else {
        mat.emissive.set(0x000000);
        mat.emissiveIntensity = 0;
      }
      mat.needsUpdate = true;
    });
    syncViewportLightsFromCamera();
    needsViewportRender = true;
  }

  async function loadStagedGlbIntoViewport(nextStageId) {
    if (!nextStageId || nextStageId === loadedStageId) return;
    loadedStageId = nextStageId;
    autoUpdateStageRequested = false;
    try {
      const glbBytes = await bridge.getStagedBlenderGlb(nextStageId);
      const arrayBuf = glbBytes.buffer.slice(
        glbBytes.byteOffset,
        glbBytes.byteOffset + glbBytes.byteLength
      );
      const gltf = await new Promise((resolve, reject) => {
        gltfLoader.parse(arrayBuf, '', resolve, reject);
      });
      if (loadedRoot) {
        scene.remove(loadedRoot);
        loadedRoot.traverse((o) => {
          if (o.isMesh) {
            o.geometry?.dispose?.();
            if (Array.isArray(o.material)) o.material.forEach((m) => m?.dispose?.());
            else o.material?.dispose?.();
          }
        });
        loadedRoot = null;
      }
      loadedRoot = gltf.scene;
      const box = new THREE.Box3().setFromObject(loadedRoot);
      if (!box.isEmpty()) {
        const sphere = new THREE.Sphere();
        box.getBoundingSphere(sphere);
        sceneRadius = Math.max(8, Math.min(300, sphere.radius || 24));
      }

      loadedRoot.traverse((obj) => {
        if (!obj.isMesh) return;
        const compId = obj.userData?.kiteComponent || inferComponentFromName(obj.name);
        const origMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
        const origColor = origMat?.color ? origMat.color.clone() : new THREE.Color(0xd8e2ee);
        const hasVCol = Boolean(obj.geometry?.attributes?.color);
        obj.material = new THREE.MeshPhysicalMaterial({
          color: origColor,
          vertexColors: hasVCol,
          roughness: 0.35,
          metalness: 0.0,
        });
        obj.userData.kiteComponent = compId;
        obj.userData.kiteOrigColor = origColor;
        obj.userData.kiteHasVertexColors = hasVCol;
      });
      scene.add(loadedRoot);
      applyLookRecipeToViewport();
      setFooterNote(`Staged 3D GLB loaded (${nextStageId})`);
      if (liveEnabled && introAcknowledged) {
        scheduleLiveFrame(20);
      }
    } catch (err) {
      setFooterNote(`Viewport GLB warning: ${err?.message || err}`, true);
    }
  }

  // Viewport Canvas Shift+Left Pan + <4 px Raycast Pick / DOF Eyedropper
  const raycaster = new THREE.Raycaster();
  viewportCanvas.addEventListener(
    'pointerdown',
    (ev) => {
      levelAnim = null;
      isInteracting = true;
      pointerDownPos = { x: ev.clientX, y: ev.clientY, button: ev.button };
      if (controls?.mouseButtons) {
        controls.mouseButtons.LEFT = ev.shiftKey ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
      }
    },
    { capture: true }
  );

  const onDocPointerUp = (ev) => {
    const wasInteracting = isInteracting;
    isInteracting = false;
    if (controls?.mouseButtons) {
      controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
    }
    if (!pointerDownPos) return;
    const distMoved = Math.hypot(ev.clientX - pointerDownPos.x, ev.clientY - pointerDownPos.y);
    const wasLeft = pointerDownPos.button === 0;
    pointerDownPos = null;

    if (distMoved >= 4 && wasInteracting && liveEnabled) {
      scheduleLiveFrame(30);
      return;
    }
    if (!wasLeft || distMoved >= 4 || !loadedRoot) return;

    const rect = viewportCanvas.getBoundingClientRect();
    if (
      ev.clientX < rect.left ||
      ev.clientX > rect.right ||
      ev.clientY < rect.top ||
      ev.clientY > rect.bottom
    ) {
      return;
    }
    const ndc = new THREE.Vector2(
      ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1,
      -((ev.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1
    );
    raycaster.setFromCamera(ndc, activeCamera);
    const hits = raycaster.intersectObject(loadedRoot, true).filter((h) => h.object?.visible);
    if (!hits.length) return;

    const hit = hits[0];
    if (pickFocusMode) {
      dofFocusPoint = [
        Number(hit.point.x.toFixed(2)),
        Number(hit.point.y.toFixed(2)),
        Number(hit.point.z.toFixed(2)),
      ];
      trackOrbitCenter = false;
      dofEnabled = true;
      if (dofBlur < 12) dofBlur = 24;
      dofFstop = blurToFstop(dofBlur, sceneRadius);
      pickFocusMode = false;
      syncCameraUi();
      setFooterNote(
        `DOF Focus set (${dofFocusPoint[0]}, ${dofFocusPoint[1]}, ${dofFocusPoint[2]}) Å`
      );
      scheduleLiveFrame(30);
      return;
    }

    const compId = hit.object?.userData?.kiteComponent || inferComponentFromName(hit.object?.name);
    selectComponent(compId);
    if (uiDensity === 'maximized') {
      setActiveRightTab('material');
    }
  };
  document.addEventListener('pointerup', onDocPointerUp, { capture: true });

  // =========================================================================
  // UI Sync Helpers (Single Source for Minimize & Maximize)
  // =========================================================================
  function selectComponent(compId) {
    if (!recipe.components[compId]) return;
    selectedComponentId = compId;
    compListEl?.querySelectorAll('[data-mbs-comp]').forEach((row) => {
      row.classList.toggle('active', row.dataset.mbsComp === compId);
    });
    syncMaterialUi();
  }

  function syncLeftListUi() {
    BLENDER_COMPONENTS.forEach((comp) => {
      const spec = recipe.components[comp.id];
      const chk = compListEl?.querySelector(`[data-mbs-vis="${comp.id}"]`);
      const pill = mount.querySelector(`#mbs-pill-${comp.id}`);
      if (chk && spec) chk.checked = Boolean(spec.visible);
      if (pill && spec) {
        pill.textContent = getBlenderMaterialDef(spec.material_id).label;
      }
    });
  }

  function syncMaterialUi() {
    const compMeta =
      BLENDER_COMPONENTS.find((c) => c.id === selectedComponentId) || BLENDER_COMPONENTS[0];
    const spec = recipe.components[selectedComponentId];
    const matDef = getBlenderMaterialDef(spec.material_id);

    if (matTargetTitle) matTargetTitle.textContent = compMeta.label;
    if (matRecipeBadge) matRecipeBadge.textContent = matDef.label;

    swatchGridEl?.querySelectorAll('[data-mbs-mat-id]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.mbsMatId === matDef.id);
    });

    const isSceneCol = (spec.color_source || 'scene') === 'scene';
    btnColSrcScene?.classList.toggle('active', isSceneCol);
    btnColSrcSolid?.classList.toggle('active', !isSceneCol);
    if (matColorHexInput) matColorHexInput.value = spec.color_hex || '#0b63ce';

    if (rngRough) rngRough.value = String(spec.roughness ?? 0.35);
    if (valRough) valRough.textContent = Number(spec.roughness ?? 0.35).toFixed(2);
    if (rngMetallic) rngMetallic.value = String(spec.metallic ?? 0);
    if (valMetallic) valMetallic.textContent = Number(spec.metallic ?? 0).toFixed(2);
    if (rngOpac) rngOpac.value = String(spec.opacity ?? 1.0);
    if (valOpac) valOpac.textContent = Number(spec.opacity ?? 1.0).toFixed(2);
    if (rngTrans) rngTrans.value = String(spec.transmission_weight ?? 0);
    if (valTrans) valTrans.textContent = Number(spec.transmission_weight ?? 0).toFixed(2);
    if (rngSss) rngSss.value = String(spec.sss_weight ?? 0);
    if (valSss) valSss.textContent = Number(spec.sss_weight ?? 0).toFixed(2);
    if (rngAo) rngAo.value = String(spec.cavity_ao ?? 0.25);
    if (valAo) valAo.textContent = Number(spec.cavity_ao ?? 0.25).toFixed(2);

    const cKey = matDef.characterKey;
    const cVal = Number(spec[cKey] ?? matDef.defaults[cKey] ?? 0);
    if (lblChar) lblChar.textContent = matDef.characterLabel;
    if (rngChar) {
      rngChar.min = String(matDef.characterMin);
      rngChar.max = String(matDef.characterMax);
      rngChar.step = String(matDef.characterStep);
      rngChar.value = String(cVal);
    }
    if (valChar) valChar.textContent = `${cVal.toFixed(2)}${matDef.characterUnit || ''}`;

    if (advSat) advSat.value = String(spec.saturation ?? 1.0);
    if (advIor) advIor.value = String(spec.ior ?? 1.45);
    if (advSpec) advSpec.value = String(spec.specular_ior_level ?? 0.5);
    if (advCoat) advCoat.value = String(spec.coat_weight ?? 0);
    if (advCoatRough) advCoatRough.value = String(spec.coat_roughness ?? 0.08);
    if (advSheen) advSheen.value = String(spec.sheen_weight ?? 0);
    if (advSssDepth) advSssDepth.value = String(spec.sss_depth_angstrom ?? 1.8);
    if (advAoDist) advAoDist.value = String(spec.ao_distance_angstrom ?? 4.5);
    if (advVolDens) advVolDens.value = String(spec.volume_density ?? 0);
    if (advVolCol) advVolCol.value = spec.volume_color_hex || '#b7e4ff';
    if (advBump) advBump.value = String(spec.bump_strength ?? 0);
    if (advAniso) advAniso.value = String(spec.anisotropic ?? 0);
    if (advEmit) advEmit.value = String(spec.emission_strength ?? 0);
    if (advRim) advRim.value = String(spec.ghost_rim_power ?? 2.2);
    if (advShellShadow) advShellShadow.checked = Boolean(spec.shell_shadow ?? true);
    if (advTrueRefract) advTrueRefract.checked = Boolean(spec.true_refraction ?? false);
  }

  function syncRenderUi() {
    btnEngCycles?.classList.toggle('active', blenderConfig.engine === 'cycles');
    btnEngEevee?.classList.toggle('active', blenderConfig.engine === 'eevee');
    if (liveToggleChk) liveToggleChk.checked = liveEnabled;
    if (outEngineSelect) outEngineSelect.value = blenderConfig.engine;
    if (outDeviceSelect) outDeviceSelect.value = blenderConfig.device;
    if (outLiveSppInput) outLiveSppInput.value = String(blenderConfig.liveSamples);
    if (outFinalSppInput) outFinalSppInput.value = String(blenderConfig.finalSamples);
    if (outDenoiseChk) outDenoiseChk.checked = Boolean(blenderConfig.denoise);
    if (outDenoiserSelect) outDenoiserSelect.value = blenderConfig.denoiser || 'auto';
    if (cycAdaptiveChk) cycAdaptiveChk.checked = Boolean(blenderConfig.adaptiveSampling);
    if (cycAdaptThresh) cycAdaptThresh.value = String(blenderConfig.adaptiveThreshold);
    if (cycMaxBounces) cycMaxBounces.value = String(blenderConfig.maxBounces);
    if (cycTransBounces) cycTransBounces.value = String(blenderConfig.transmissionBounces);
    if (cycAlphaBounces) cycAlphaBounces.value = String(blenderConfig.transparentBounces);
    if (outBlenderPath && blenderConfig.blender_bin_path) {
      outBlenderPath.value = blenderConfig.blender_bin_path;
    }

    const w = recipe.world;
    if (vtSelect) vtSelect.value = w.view_transform || 'AgX';
    if (agxLookSelect) {
      agxLookSelect.value = w.agx_look || 'AgX - Base Contrast';
      agxLookSelect.disabled = (w.view_transform || 'AgX') !== 'AgX';
    }
    if (outExpNum) outExpNum.value = Number(w.exposure ?? 1.0).toFixed(2);
    if (quickTransparentChk) quickTransparentChk.checked = w.bg_mode === 'transparent';
  }

  function syncLightingUi() {
    const l = recipe.lighting;
    const w = recipe.world;
    rigGridEl?.querySelectorAll('[data-mbs-rig]').forEach((b) => {
      b.classList.toggle('active', b.dataset.mbsRig === l.rig_id);
    });
    if (lightBallDot) {
      const xPct = 50 + (Math.max(-85, Math.min(85, l.azimuth_deg)) / 90) * 40;
      const yPct = 50 - (Math.max(-85, Math.min(85, l.elevation_deg)) / 90) * 40;
      lightBallDot.style.left = `${xPct.toFixed(1)}%`;
      lightBallDot.style.top = `${yPct.toFixed(1)}%`;
    }
    if (lightBallReadout) {
      lightBallReadout.textContent = `Azimuth ${Math.round(l.azimuth_deg)}° · Elev ${Math.round(l.elevation_deg)}°`;
    }
    if (lightsPinnedChk) lightsPinnedChk.checked = Boolean(l.pinned_to_world);
    if (rngKey) rngKey.value = String(l.key_intensity);
    if (valKey) valKey.textContent = Number(l.key_intensity).toFixed(1);
    if (rngFill) rngFill.value = String(l.fill_ratio);
    if (valFill) valFill.textContent = Number(l.fill_ratio).toFixed(2);
    if (rngRim) rngRim.value = String(l.rim_intensity);
    if (valRim) valRim.textContent = Number(l.rim_intensity).toFixed(1);
    if (rngSoft) rngSoft.value = String(l.softness);
    if (valSoft) valSoft.textContent = Number(l.softness).toFixed(2);
    if (rngEnv) rngEnv.value = String(l.env_strength);
    if (valEnv) valEnv.textContent = Number(l.env_strength).toFixed(2);
    if (rngWarm) rngWarm.value = String(l.warmth);
    if (valWarm) valWarm.textContent = Number(l.warmth).toFixed(2);

    if (bgModeSelect) bgModeSelect.value = w.bg_mode || 'white';
    if (quickTransparentChk) quickTransparentChk.checked = w.bg_mode === 'transparent';
    if (bgColor1) {
      bgColor1.value =
        w.bg_mode === 'gradient' ? w.bg_top_hex || '#1d283a' : w.bg_color_hex || '#ffffff';
    }
    if (bgColor2) {
      bgColor2.value = w.bg_bottom_hex || '#0c111b';
      bgColor2.style.display = w.bg_mode === 'gradient' ? 'inline-block' : 'none';
    }
  }

  function syncCameraUi() {
    const isOrtho = cameraProjection === 'orthographic';
    btnProjOrtho?.classList.toggle('active', isOrtho);
    btnProjPersp?.classList.toggle('active', !isOrtho);
    if (lblFov) lblFov.textContent = isOrtho ? 'Ortho Scale (Å)' : 'Perspective FOV (°)';
    if (rngFov) {
      if (isOrtho) {
        rngFov.min = '6';
        rngFov.max = '180';
        rngFov.step = '1';
        rngFov.value = String(Math.round(orthoScale));
      } else {
        rngFov.min = '15';
        rngFov.max = '75';
        rngFov.step = '1';
        rngFov.value = String(Math.round(cameraFovDeg));
      }
    }
    if (valFov) {
      valFov.textContent = isOrtho ? `${Math.round(orthoScale)} Å` : `${Math.round(cameraFovDeg)}°`;
    }

    if (dofEnabledChk) dofEnabledChk.checked = dofEnabled && !isOrtho;
    if (rngBlur) {
      rngBlur.value = String(Math.round(dofBlur));
      rngBlur.disabled = isOrtho;
    }
    if (valBlur) valBlur.textContent = isOrtho ? 'Off (Ortho)' : String(Math.round(dofBlur));
    if (advFstopInput) advFstopInput.value = String(dofFstop);
    if (advBladesInput) advBladesInput.value = String(apertureBlades);
    if (dofTrackOrbitChk) dofTrackOrbitChk.checked = trackOrbitCenter;
    if (advFocusPtInput) {
      advFocusPtInput.value =
        !trackOrbitCenter && dofFocusPoint
          ? `${dofFocusPoint[0]}, ${dofFocusPoint[1]}, ${dofFocusPoint[2]}`
          : 'Orbit target';
    }
    if (slabEnabledChk) slabEnabledChk.checked = Boolean(viewOptics.slabEnabled);
    if (fogEnabledChk) fogEnabledChk.checked = Boolean(viewOptics.fogEnabled);
    if (slabNearInput) slabNearInput.value = String(viewOptics.slabNearOffset);
    if (slabFarInput) slabFarInput.value = String(viewOptics.slabFarOffset);
    if (fogFrontInput) fogFrontInput.value = String(Math.round(viewOptics.fogFrontIntensity * 100));
    if (fogBackInput) fogBackInput.value = String(Math.round(viewOptics.fogBackIntensity * 100));
    if (fogClearInput) fogClearInput.value = String(viewOptics.fogClearHalfWidth);
    if (focusOffsetInput) focusOffsetInput.value = String(viewOptics.focusOffset);
    btnPickFocusToolbar?.classList.toggle('active', pickFocusMode);
    btnDofPick?.classList.toggle('active', pickFocusMode);
    viewportCanvas.style.cursor = pickFocusMode ? 'crosshair' : 'grab';

    if (outResSelect) outResSelect.value = blenderConfig.resolutionId;
    if (outDpiInput) outDpiInput.value = String(blenderConfig.dpi);
    if (customMmRow) {
      customMmRow.style.display = blenderConfig.resolutionId === 'custom_mm' ? 'grid' : 'none';
    }
    if (pixelReadoutEl) {
      pixelReadoutEl.textContent = `${blenderConfig.width} × ${blenderConfig.height} px · ${blenderConfig.dpi} DPI`;
    }
    updateSafeFrameOverlay();
  }

  function setUiDensity(nextDensity) {
    uiDensity = nextDensity === 'maximized' ? 'maximized' : 'minimal';
    if (shellEl) shellEl.dataset.mbsDensity = uiDensity;
    btnDensityMin?.classList.toggle('active', uiDensity === 'minimal');
    btnDensityMax?.classList.toggle('active', uiDensity === 'maximized');
    try {
      globalThis.localStorage?.setItem('kite_studio.blender_ui_density', uiDensity);
    } catch (_) {}
    syncViewportCameraProjection();
  }

  function setActiveRightTab(tabId) {
    activeRightTab = tabId;
    mount.querySelectorAll('[data-mbs-itab]').forEach((b) => {
      b.classList.toggle('active', b.dataset.mbsItab === tabId);
    });
    mount.querySelectorAll('[data-mbs-ipanel]').forEach((p) => {
      p.classList.toggle('active', p.dataset.mbsIpanel === tabId);
    });
  }

  function activeExportEntry() {
    if (viewingFinalEntry) {
      return renderHistory.find((e) => e.renderId === selectedHistoryId) || renderHistory[0] || null;
    }
    return renderHistory.find((e) => e.renderId === selectedHistoryId) || latestLiveEntry;
  }

  function updateExportButtons() {
    const exp = activeExportEntry();
    const canExport = Boolean(exp?.rawPngBytes);
    if (btnExportPng) btnExportPng.disabled = !canExport;
    if (btnExportTiff) btnExportTiff.disabled = !canExport;
    if (btnExportCopy) btnExportCopy.disabled = !canExport;
    const blendTarget = renderHistory.find((e) => e.blendPath)?.blendPath || exp?.blendPath || null;
    if (btnOpenBlend) btnOpenBlend.disabled = !blendTarget;
    if (btnTopOpenBlend) btnTopOpenBlend.disabled = !blendTarget;
  }

  function enterFinalHistoryView(entry) {
    if (!entry) return;
    selectedHistoryId = entry.renderId;
    viewingFinalEntry = true;
    viewportWrap.style.display = 'none';
    renderWrap.style.display = 'flex';
    if (btnBackLive) btnBackLive.style.display = 'inline-flex';
    void recompositeEntry(entry);
    applyRenderZoomTransform();
    updateFilmstripUi();
    updateExportButtons();
  }

  function returnToLiveView() {
    viewingFinalEntry = false;
    viewportWrap.style.display = 'flex';
    renderWrap.style.display = 'none';
    if (btnBackLive) btnBackLive.style.display = 'none';
    syncViewportCameraProjection();
    updateExportButtons();
    if (liveEnabled) {
      showLiveOverlay(true);
      scheduleLiveFrame(20);
    } else {
      showLiveOverlay(false);
    }
  }

  function applyRenderZoomTransform() {
    if (!renderImg) return;
    if (fitMode) {
      renderImg.classList.add('is-fit');
      renderImg.style.transform = '';
      if (zoomValEl) zoomValEl.textContent = 'Fit';
    } else {
      renderImg.classList.remove('is-fit');
      renderImg.style.transform = `translate(${panX.toFixed(1)}px, ${panY.toFixed(1)}px) scale(${zoom.toFixed(4)})`;
      if (zoomValEl) zoomValEl.textContent = `${Math.round(zoom * 100)}%`;
    }
    btnZoomFit?.classList.toggle('active', fitMode);
    btnZoom100?.classList.toggle('active', !fitMode && Math.abs(zoom - 1.0) < 0.01);
  }

  function currentBgSpec() {
    const w = recipe.world;
    return {
      mode: w.bg_mode || 'white',
      colorHex: w.bg_color_hex || '#ffffff',
      gradientTopHex: w.bg_top_hex || '#1d283a',
      gradientBottomHex: w.bg_bottom_hex || '#0c111b',
    };
  }

  async function recompositeEntry(entry) {
    if (!entry?.rawPngBytes) return;
    const token = (recompositeToken += 1);
    try {
      const comp = await compositePngBytesInBrowser(entry.rawPngBytes, currentBgSpec(), {
        dpi: blenderConfig.dpi,
      });
      if (token !== recompositeToken && entry.renderId !== selectedHistoryId && entry !== latestLiveEntry) {
        return;
      }
      if (entry.previewUrl && typeof URL?.revokeObjectURL === 'function') {
        URL.revokeObjectURL(entry.previewUrl);
      }
      entry.compositedPngBytes = comp.pngBytes;
      entry.compositedRgbaBytes = comp.rgbaBytes;
      entry.compositedWidth = comp.width;
      entry.compositedHeight = comp.height;
      entry.previewUrl = URL.createObjectURL(new Blob([comp.pngBytes], { type: 'image/png' }));
      if (viewingFinalEntry && entry.renderId === selectedHistoryId && renderImg) {
        renderImg.src = entry.previewUrl;
      }
      updateFilmstripUi();
      updateExportButtons();
    } catch (err) {
      setFooterNote(`Compositing warning: ${err?.message || err}`, true);
    }
  }

  function updateFilmstripUi() {
    if (!filmstripEl) return;
    const hasEntries = renderHistory.length > 0;
    if (filmstripEmptyEl) filmstripEmptyEl.style.display = hasEntries ? 'none' : 'block';
    filmstripEl.querySelectorAll('.kite-mbs-thumb').forEach((n) => n.remove());
    renderHistory.forEach((entry) => {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = `kite-mbs-thumb${entry.renderId === selectedHistoryId && viewingFinalEntry ? ' active' : ''}`;
      const sec = ((Number(entry.elapsedMs) || 0) / 1000).toFixed(1);
      card.innerHTML = `
        <img src="${escapeHtml(entry.previewUrl || '')}" alt="Blender render thumbnail" />
        <div class="kite-mbs-thumb-meta">
          <span>Final · ${sec}s</span>
          <span>${entry.width}×${entry.height}</span>
        </div>
      `;
      card.addEventListener('click', () => {
        if (entry.lookRecipeSnapshot) {
          recipe = cloneJson(entry.lookRecipeSnapshot);
          syncLeftListUi();
          syncMaterialUi();
          syncRenderUi();
          syncLightingUi();
          applyLookRecipeToViewport();
        }
        if (entry.cameraSnapshot) {
          applyViewportCameraSnapshot(entry.cameraSnapshot);
        }
        enterFinalHistoryView(entry);
      });
      filmstripEl.appendChild(card);
    });
  }

  // =========================================================================
  // Manifest Builder & Persistent Live + Final Render Execution
  // =========================================================================
  function buildBlenderManifest({ kind = 'live', outputFormat = 'png' } = {}) {
    const isLive = kind === 'live';
    const maxDim = isLive ? (blenderConfig.engine === 'eevee' ? 512 : 576) : Math.max(blenderConfig.width, blenderConfig.height);
    const scale = isLive ? maxDim / Math.max(blenderConfig.width, blenderConfig.height) : 1;
    const reqW = isLive
      ? Math.max(192, Math.round((blenderConfig.width * scale) / 2) * 2)
      : blenderConfig.width;
    const reqH = isLive
      ? Math.max(192, Math.round((blenderConfig.height * scale) / 2) * 2)
      : blenderConfig.height;
    const samples = isLive ? blenderConfig.liveSamples : blenderConfig.finalSamples;

    const camSnap = getActiveCameraSnapshot();
    const camBasis = computeBasisFromSnapshot({
      position: camSnap.position,
      target: camSnap.target,
      up: camSnap.up,
    });
    const lightBasis = recipe.lighting.pinned_to_world
      ? { right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, 1], target: camSnap.target }
      : {
          right: [camBasis.right.x, camBasis.right.y, camBasis.right.z],
          up: [camBasis.up.x, camBasis.up.y, camBasis.up.z],
          forward: [camBasis.forward.x, camBasis.forward.y, camBasis.forward.z],
          target: camSnap.target,
        };
    const lights = computeStudioLightsFromRecipe(recipe.lighting, lightBasis, sceneRadius);

    const isOrtho = camSnap.projection === 'orthographic';
    const fstop = blurToFstop(dofBlur, sceneRadius);
    const focusPt = !trackOrbitCenter && dofFocusPoint ? dofFocusPoint : camSnap.target;
    const camDist = Math.hypot(
      camSnap.target[0] - camSnap.position[0],
      camSnap.target[1] - camSnap.position[1],
      camSnap.target[2] - camSnap.position[2]
    ) || 42;
    const nearOff = Math.min(viewOptics.slabNearOffset, viewOptics.slabFarOffset - 0.5);
    const farOff = Math.max(viewOptics.slabFarOffset, nearOff + 0.5);
    const nearDist = Math.max(0.2, camDist + nearOff);
    const farDist = Math.max(nearDist + 0.5, camDist + farOff);
    const focusDist = Math.max(0.5, camDist + viewOptics.focusOffset);

    const bgHex =
      recipe.world.bg_mode === 'gradient'
        ? recipe.world.bg_top_hex || '#1d283a'
        : recipe.world.bg_mode === 'solid'
          ? recipe.world.bg_color_hex || '#faf7f2'
          : '#ffffff';

    return {
      complex_id: complexId,
      preset_id: recipe.preset_id || 'journal_clean',
      engine: blenderConfig.engine || 'cycles',
      device: blenderConfig.device || 'auto',
      mode: 'headless_png',
      width: reqW,
      height: reqH,
      samples,
      denoise: Boolean(blenderConfig.denoise),
      transparent_bg: recipe.world.bg_mode === 'transparent',
      always_transparent_film: outputFormat === 'png',
      background_hex: bgHex,
      lighting_preset: recipe.lighting.rig_id || 'soft_studio',
      env_intensity: Number(recipe.lighting.env_strength ?? 1.0),
      exposure: Number(recipe.world.exposure ?? 1.0),
      view_transform: recipe.world.view_transform || 'AgX',
      agx_look: recipe.world.agx_look || 'AgX - Base Contrast',
      output_format: outputFormat,
      render_job_tag: kind,
      look_recipe: cloneJson(recipe),
      cycles_max_bounces: blenderConfig.maxBounces,
      cycles_transmission_bounces: blenderConfig.transmissionBounces,
      cycles_transparent_bounces: blenderConfig.transparentBounces,
      cycles_adaptive_sampling: Boolean(blenderConfig.adaptiveSampling),
      cycles_adaptive_threshold: blenderConfig.adaptiveThreshold,
      denoiser: blenderConfig.denoiser || 'auto',
      png_fast: isLive,
      camera: {
        position: camSnap.position,
        target: camSnap.target,
        up: camSnap.up,
        fov_deg: camSnap.fov_deg,
        projection: camSnap.projection,
        ortho_scale: isOrtho ? camSnap.ortho_scale : null,
        clip_start: viewOptics.slabEnabled ? nearDist : null,
        clip_end: viewOptics.slabEnabled ? farDist : null,
        dof_enabled: dofEnabled && dofBlur > 0.5 && !isOrtho,
        dof_fstop: fstop,
        dof_focus_distance: focusDist,
        dof_focus_point: focusPt,
        aperture_blades: apertureBlades,
      },
      depth_fog: {
        enabled: Boolean(viewOptics.fogEnabled),
        front_intensity: Number(viewOptics.fogFrontIntensity),
        back_intensity: Number(viewOptics.fogBackIntensity),
        focus_distance: focusDist,
        clear_half_width: Number(viewOptics.fogClearHalfWidth),
        near_distance: viewOptics.slabEnabled ? nearDist : Math.max(0.2, focusDist - viewOptics.fogClearHalfWidth - 28.0),
        far_distance: viewOptics.slabEnabled ? farDist : focusDist + viewOptics.fogClearHalfWidth + 32.0,
        color_hex: bgHex,
      },
      lights,
      blender_bin_path: blenderConfig.blender_bin_path || null,
    };
  }

  async function executeLiveFramePass() {
    if (disposed || !liveEnabled || !introAcknowledged || !stageId || isFinalRendering) {
      liveInFlight = false;
      return;
    }
    liveInFlight = true;
    liveDirty = false;
    if (liveBadgeEl && !isInteracting) {
      liveBadgeEl.textContent = `Rendering ${blenderConfig.engine.toUpperCase()}…`;
    }
    try {
      const manifest = buildBlenderManifest({ kind: 'live', outputFormat: 'png' });
      const res = await bridge.renderLiveBlenderFrame(stageId, manifest);
      if (disposed || !liveEnabled) return;
      const rawBytes = await bridge.getBlenderRenderOutput(res.render_id);
      if (disposed || !liveEnabled) return;

      const nextUrl = URL.createObjectURL(new Blob([rawBytes], { type: 'image/png' }));
      if (liveBlobUrl && typeof URL?.revokeObjectURL === 'function') {
        URL.revokeObjectURL(liveBlobUrl);
      }
      liveBlobUrl = nextUrl;
      if (liveImgEl) {
        liveImgEl.src = nextUrl;
      }
      latestLiveEntry = {
        renderId: res.render_id,
        stageId,
        tag: 'live',
        engineUsed: res.engine_used,
        elapsedMs: res.elapsed_ms,
        width: res.width,
        height: res.height,
        blendPath: res.blend_path,
        blenderPath: res.blender_path,
        rawPngBytes: rawBytes,
        lookRecipeSnapshot: cloneJson(recipe),
        cameraSnapshot: getActiveCameraSnapshot(),
      };
      applyLiveBackdropStyle();
      if (!viewingFinalEntry && (!isInteracting || blenderConfig.engine === 'eevee')) {
        showLiveOverlay(true);
      }
      if (liveBadgeEl) {
        liveBadgeEl.textContent = `● LIVE · ${res.engine_used} · ${res.elapsed_ms} ms`;
      }
      if (footerLeft) {
        footerLeft.textContent = `LIVE · ${res.engine_used} · ${res.width}×${res.height} · ${res.elapsed_ms} ms`;
      }
      updateExportButtons();
    } catch (err) {
      if (err?.code !== 'BATCH_CANCELLED') {
        if (liveBadgeEl) liveBadgeEl.textContent = 'WebGL2 Fallback';
        setFooterNote(err?.message || 'Live Blender render warning', true);
      }
    } finally {
      liveInFlight = false;
      if (liveDirty && !disposed && liveEnabled && !isFinalRendering) {
        liveDirty = false;
        void executeLiveFramePass();
      }
    }
  }

  function scheduleLiveFrame(delayMs = 80) {
    if (!liveEnabled || !introAcknowledged || !stageId || disposed) return;
    if (liveTimer) {
      clearTimeout(liveTimer);
      liveTimer = null;
    }
    const trigger = () => {
      if (liveInFlight) {
        liveDirty = true;
      } else {
        void executeLiveFramePass();
      }
    };
    if (delayMs <= 0) {
      trigger();
    } else {
      liveTimer = setTimeout(() => {
        liveTimer = null;
        trigger();
      }, delayMs);
    }
  }

  async function runFinalRenderJob({ outputFormat = 'png' } = {}) {
    if (!introAcknowledged) {
      openIntroModal('first_use', latestCapabilities);
      return null;
    }
    if (!stageId) {
      setFooterNote('No staged 3D scene yet — open from Tab 3.', true);
      return null;
    }
    if (isFinalRendering) {
      setFooterNote('Final render already running.', true);
      return null;
    }
    if (liveTimer) {
      clearTimeout(liveTimer);
      liveTimer = null;
    }

    const manifest = buildBlenderManifest({ kind: 'final', outputFormat });
    isFinalRendering = true;
    btnFinal.disabled = true;
    btnExportExr.disabled = true;
    btnCancel.style.display = 'inline-flex';
    progressToast.style.display = 'block';
    progressTitle.textContent = `Final Render · ${blenderConfig.engine.toUpperCase()} (${manifest.width}×${manifest.height} · ${manifest.samples} spp)`;
    progressPct.textContent = '20%';
    progressFill.style.width = '20%';
    progressMsg.textContent = 'Rendering on warm Blender worker…';

    try {
      const res = await bridge.renderLiveBlenderFrame(stageId, manifest);
      progressPct.textContent = '95%';
      progressFill.style.width = '95%';
      const rawBytes = await bridge.getBlenderRenderOutput(res.render_id);

      if (outputFormat === 'exr') {
        const exrName = `kite_${complexId}_${recipe.preset_id}.exr`;
        const saved = await bridge.saveExportedFile({
          filename: exrName,
          bytes: rawBytes,
          filterName: 'OpenEXR 32-bit Linear Image',
          extensions: ['exr'],
        });
        setFooterNote(
          saved?.saved && saved?.path
            ? `Saved EXR: ${saved.path}`
            : `Rendered EXR (${formatByteSize(rawBytes.byteLength)})`
        );
        return res;
      }

      const comp = await compositePngBytesInBrowser(rawBytes, currentBgSpec(), {
        dpi: blenderConfig.dpi,
      });
      const entry = {
        renderId: res.render_id,
        stageId,
        tag: 'final',
        engineUsed: res.engine_used,
        elapsedMs: res.elapsed_ms,
        width: res.width,
        height: res.height,
        blendPath: res.blend_path,
        blenderPath: res.blender_path,
        rawPngBytes: rawBytes,
        compositedPngBytes: comp.pngBytes,
        compositedRgbaBytes: comp.rgbaBytes,
        compositedWidth: comp.width,
        compositedHeight: comp.height,
        previewUrl: URL.createObjectURL(new Blob([comp.pngBytes], { type: 'image/png' })),
        lookRecipeSnapshot: cloneJson(recipe),
        cameraSnapshot: getActiveCameraSnapshot(),
      };
      renderHistory.unshift(entry);
      if (renderHistory.length > 16) {
        const evicted = renderHistory.pop();
        if (evicted?.previewUrl) URL.revokeObjectURL(evicted.previewUrl);
      }
      fitMode = true;
      zoom = 1.0;
      panX = 0;
      panY = 0;
      enterFinalHistoryView(entry);
      const sec = ((Number(res.elapsed_ms) || 0) / 1000).toFixed(2);
      if (footerLeft) {
        footerLeft.textContent = `FINAL · ${res.engine_used} · ${res.width}×${res.height} · ${sec}s`;
      }
      setFooterNote(`${entry.renderId} ready`);
      return res;
    } catch (err) {
      if (err?.code === 'BATCH_CANCELLED') {
        setFooterNote('Render cancelled');
      } else {
        setFooterNote(err?.message || 'Blender render failed', true);
      }
      return null;
    } finally {
      isFinalRendering = false;
      btnFinal.disabled = false;
      btnExportExr.disabled = false;
      btnCancel.style.display = 'none';
      progressToast.style.display = 'none';
    }
  }

  function applyCapabilitiesToUi(caps) {
    latestCapabilities = caps || null;
    if (footerCustomBridge) {
      const isCustom = caps?.bridge_script_source === 'env:KITE_BLENDER_BRIDGE_PATH';
      footerCustomBridge.style.display = isCustom ? 'inline-flex' : 'none';
    }
    if (caps?.available && caps?.resolved_path) {
      const backends = caps.bridge_probe?.gpu_backends?.map((b) => b.backend)?.join('/') || 'CPU';
      const verLabel = caps.version || 'Blender';
      if (capsBadge) {
        capsBadge.textContent = caps.bridge_probe ? `${verLabel} · ${backends}` : verLabel;
        capsBadge.className = 'kite-badge ok';
      }
      if (outCapsBadge) {
        outCapsBadge.textContent = caps.version || 'Ready';
        outCapsBadge.className = 'kite-badge ok';
      }
      if (outCapsInfo) {
        const looks = caps.bridge_probe?.agx_looks || [];
        outCapsInfo.textContent = `${caps.resolved_path} · Backends: ${backends}${looks.length ? ` · AgX (${looks.length})` : ''}`;
      }
      if (outBlenderPath && !outBlenderPath.value) {
        outBlenderPath.value = caps.resolved_path;
      }
      if (footerExtVer) {
        footerExtVer.textContent = `External ${verLabel}`;
        footerExtVer.title = caps.resolved_path;
      }
    } else {
      if (capsBadge) {
        capsBadge.textContent = 'Blender Not Found';
        capsBadge.className = 'kite-badge err';
      }
      if (outCapsBadge) {
        outCapsBadge.textContent = 'Unavailable';
        outCapsBadge.className = 'kite-badge err';
      }
      if (outCapsInfo) {
        outCapsInfo.textContent = 'Install Blender 4.2+ / 5.x or Browse to blender.exe.';
      }
      if (footerExtVer) {
        footerExtVer.textContent = 'Blender not found';
        footerExtVer.title = '';
      }
    }
    if (introModalOpen) {
      renderIntroModalContent(caps);
    }
  }

  function renderIntroModalContent(caps = latestCapabilities) {
    const isStaticUnavailable = bridge?.transportKind === 'vite-static';
    const available = Boolean(caps?.available && caps?.resolved_path) && !isStaticUnavailable;
    if (introSubEl) {
      introSubEl.textContent =
        introModalMode === 'about'
          ? 'External Blender integration & open bridge license'
          : 'First-use notice & external integration';
    }
    if (introOnceNote) {
      introOnceNote.textContent =
        introModalMode === 'about'
          ? 'KITE Studio external render bridge'
          : 'Shown once on first use · Re-open anytime via About Blender';
    }
    if (introStatusPill) {
      if (isStaticUnavailable) {
        introStatusPill.textContent = 'Browser Session';
        introStatusPill.className = 'kite-badge warn';
      } else if (available) {
        introStatusPill.textContent = caps.version || 'Blender Ready';
        introStatusPill.className = 'kite-badge ok';
      } else {
        introStatusPill.textContent = 'Not Found';
        introStatusPill.className = 'kite-badge warn';
      }
    }
    if (introDetectedTitle && introDetectedPath) {
      if (isStaticUnavailable) {
        introDetectedTitle.textContent = 'Local Blender is not available in this browser session';
        introDetectedPath.textContent =
          'Local executables cannot be launched from a static web page. Use Export .glb in Tab 3 to open the scene in Blender.';
      } else if (available) {
        introDetectedTitle.textContent = `Detected: ${caps.version || 'Blender'}`;
        introDetectedPath.textContent = caps.resolved_path;
      } else {
        introDetectedTitle.textContent = 'Blender executable not detected';
        introDetectedPath.textContent =
          'Install Blender (GPL) from blender.org or select an installed blender binary.';
      }
    }
    if (introLocateBtn) {
      introLocateBtn.style.display = isStaticUnavailable ? 'none' : 'inline-flex';
    }
    if (introDownloadBtn) {
      introDownloadBtn.style.display = !available && !isStaticUnavailable ? 'inline-flex' : 'none';
    }
    if (introCancelBtn) {
      introCancelBtn.style.display = introModalMode === 'first_use' ? 'inline-flex' : 'none';
    }
    if (introOkBtn) {
      if (introModalMode === 'about') {
        introOkBtn.textContent = 'OK';
        introOkBtn.disabled = false;
      } else if (isStaticUnavailable) {
        introOkBtn.textContent = 'OK (WebGL2 Only)';
        introOkBtn.disabled = false;
      } else if (available) {
        introOkBtn.textContent = 'OK — Continue';
        introOkBtn.disabled = false;
      } else {
        introOkBtn.textContent = 'Use WebGL2 Preview';
        introOkBtn.disabled = false;
      }
    }
    if (introBodyEl) {
      introBodyEl.style.opacity = '1';
    }
  }

  function openIntroModal(mode = 'first_use', caps = latestCapabilities) {
    introModalMode = mode;
    introModalOpen = true;
    renderIntroModalContent(caps);
    if (introModalEl) {
      introModalEl.style.display = 'flex';
    }
    queueMicrotask(() => {
      if (introOkBtn && !introOkBtn.disabled) {
        introOkBtn.focus();
      } else {
        introLocateBtn?.focus();
      }
    });
  }

  function closeIntroModal() {
    introModalOpen = false;
    if (introModalEl) {
      introModalEl.style.display = 'none';
    }
  }

  async function cancelFirstUseAndCloseWindow() {
    closeIntroModal();
    liveEnabled = false;
    if (liveToggleChk) liveToggleChk.checked = false;
    showLiveOverlay(false);
    if (typeof window !== 'undefined' && window.__TAURI_INTERNALS__) {
      try {
        const { getCurrentWindow } = await import('@tauri-apps/api/window');
        await getCurrentWindow().close();
        return;
      } catch (_) {}
    }
    if (liveBadgeEl) liveBadgeEl.textContent = 'WebGL2 Preview Only';
    setFooterNote('External Blender launch cancelled');
  }

  async function confirmIntroModal() {
    const isStaticUnavailable = bridge?.transportKind === 'vite-static';
    const hasBlender = Boolean(latestCapabilities?.available && latestCapabilities?.resolved_path) && !isStaticUnavailable;
    if (introModalMode === 'about' && (introAcknowledged || !hasBlender)) {
      closeIntroModal();
      return;
    }
    if (!hasBlender) {
      closeIntroModal();
      liveEnabled = false;
      if (liveToggleChk) liveToggleChk.checked = false;
      showLiveOverlay(false);
      if (liveBadgeEl) liveBadgeEl.textContent = 'WebGL2 Preview Only';
      setFooterNote(
        isStaticUnavailable
          ? 'WebGL2 preview mode (use Export .glb in Tab 3 for Blender)'
          : 'WebGL2 preview mode (locate Blender anytime via About Blender)'
      );
      return;
    }
    try {
      await bridge.acknowledgeBlenderIntro?.(1);
    } catch (_) {}
    try {
      globalThis.localStorage?.setItem(BLENDER_INTRO_ACK_STORAGE_KEY, '1');
    } catch (_) {}
    introAcknowledged = true;
    closeIntroModal();
    void probeCapabilities(blenderConfig.blender_bin_path || null);
    if (liveEnabled && stageId) {
      scheduleLiveFrame(15);
    }
  }

  async function probeCapabilities(overrideBin = null) {
    try {
      const targetBin = overrideBin || blenderConfig.blender_bin_path || null;
      const caps = introAcknowledged
        ? await bridge.probeBlenderBridge(targetBin)
        : await bridge.getBlenderCapabilities(targetBin);
      applyCapabilitiesToUi(caps);
      return caps;
    } catch (err) {
      setFooterNote(`Probe failed: ${err?.message || err}`, true);
      return null;
    }
  }

  async function initBlenderIntroAndCapabilities() {
    try {
      const caps = await bridge.getBlenderCapabilities(blenderConfig.blender_bin_path || null);
      applyCapabilitiesToUi(caps);
      let isAcked = Number(caps?.intro_ack_version || 0) >= 1;
      if (!isAcked && bridge?.transportKind === 'vite-static') {
        try {
          isAcked = globalThis.localStorage?.getItem(BLENDER_INTRO_ACK_STORAGE_KEY) === '1';
        } catch (_) {}
      }
      if (isAcked) {
        introAcknowledged = true;
        void probeCapabilities(blenderConfig.blender_bin_path || null);
        if (liveEnabled && stageId) {
          scheduleLiveFrame(20);
        }
      } else {
        introAcknowledged = false;
        openIntroModal('first_use', caps);
      }
    } catch (err) {
      introAcknowledged = false;
      openIntroModal('first_use', latestCapabilities);
      setFooterNote(`Discovery failed: ${err?.message || err}`, true);
    }
  }

  // =========================================================================
  // Event Bindings
  // =========================================================================
  btnDensityMin?.addEventListener('click', () => setUiDensity('minimal'));
  btnDensityMax?.addEventListener('click', () => setUiDensity('maximized'));
  mount.querySelectorAll('[data-mbs-itab]').forEach((btn) => {
    btn.addEventListener('click', () => setActiveRightTab(btn.dataset.mbsItab));
  });

  mount.querySelectorAll('[data-mbs-eng]').forEach((btn) => {
    btn.addEventListener('click', () => {
      blenderConfig.engine = btn.dataset.mbsEng === 'eevee' ? 'eevee' : 'cycles';
      if (blenderConfig.engine === 'eevee' && blenderConfig.liveSamples < 6) {
        blenderConfig.liveSamples = 8;
      } else if (blenderConfig.engine === 'cycles' && blenderConfig.liveSamples > 8) {
        blenderConfig.liveSamples = 4;
      }
      syncRenderUi();
      scheduleLiveFrame(10);
    });
  });

  liveToggleChk?.addEventListener('change', () => {
    liveEnabled = Boolean(liveToggleChk.checked);
    syncRenderUi();
    if (liveEnabled) {
      returnToLiveView();
    } else {
      showLiveOverlay(false);
      if (liveBadgeEl) liveBadgeEl.textContent = 'Live Paused (WebGL2)';
    }
  });
  btnBackLive?.addEventListener('click', returnToLiveView);

  mount.querySelectorAll('[data-mbs-mat]').forEach((btn) => {
    btn.addEventListener('click', () => {
      stageMat = btn.dataset.mbsMat || 'dark';
      stageEl.classList.remove('mat-dark', 'mat-mid', 'mat-light', 'mat-checker');
      stageEl.classList.add(`mat-${stageMat}`);
      mount.querySelectorAll('[data-mbs-mat]').forEach((b) => {
        b.classList.toggle('active', b.dataset.mbsMat === stageMat);
      });
      applyLiveBackdropStyle();
    });
  });

  btnFinal?.addEventListener('click', () => void runFinalRenderJob({ outputFormat: 'png' }));
  btnCancel?.addEventListener('click', () => void bridge.cancelBlenderRender());

  btnUpdateScene?.addEventListener('click', async () => {
    staleBanner.style.display = 'none';
    await bridge.requestBlenderStudioAction({ action: 'update_scene' });
  });

  btnCamSync?.addEventListener('click', async () => {
    await bridge.requestBlenderStudioAction({ action: 'sync_camera' });
  });

  btnCamLevel?.addEventListener('click', () => {
    const snap = getActiveCameraSnapshot();
    const targetUp = levelUpVector(snap.position, snap.target, snap.up);
    const fromUp = new THREE.Vector3(...snap.up).normalize();
    const toUp = new THREE.Vector3(...targetUp).normalize();
    levelAnim = { fromUp, toUp, startMs: performance.now(), durationMs: 250 };
  });

  mount.querySelectorAll('[data-mbs-angle]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const a = btn.dataset.mbsAngle;
      const dist = Math.max(
        12,
        activeCamera.position.distanceTo(controlsTarget) || sceneRadius * 2.2
      );
      const tgt =
        a === 'focus' ? [0, 0, 0] : [controlsTarget.x, controlsTarget.y, controlsTarget.z];
      let pos = [tgt[0], tgt[1], tgt[2] + dist];
      let up = [0, 1, 0];
      if (a === 'side') pos = [tgt[0] + dist, tgt[1], tgt[2]];
      else if (a === 'top') {
        pos = [tgt[0], tgt[1] + dist, tgt[2]];
        up = [0, 0, -1];
      }
      applyViewportCameraSnapshot({ position: pos, target: tgt, up, fov_deg: cameraFovDeg });
      scheduleLiveFrame(20);
    });
  });

  const togglePickFocus = () => {
    pickFocusMode = !pickFocusMode;
    syncCameraUi();
  };
  btnPickFocusToolbar?.addEventListener('click', togglePickFocus);
  btnDofPick?.addEventListener('click', togglePickFocus);
  btnDofLigand?.addEventListener('click', () => {
    dofFocusPoint = [0, 0, 0];
    trackOrbitCenter = false;
    dofEnabled = true;
    if (dofBlur < 12) dofBlur = 24;
    dofFstop = blurToFstop(dofBlur, sceneRadius);
    pickFocusMode = false;
    syncCameraUi();
    scheduleLiveFrame(20);
  });

  // Left Outliner visibility & component selection (with Surface self-heal!)
  compListEl?.addEventListener('click', (ev) => {
    const row = ev.target.closest('[data-mbs-comp]');
    if (!row) return;
    if (ev.target.matches('[data-mbs-vis]')) return;
    selectComponent(row.dataset.mbsComp);
  });
  compListEl?.querySelectorAll('[data-mbs-vis]').forEach((chk) => {
    chk.addEventListener('change', () => {
      const cid = chk.dataset.mbsVis;
      if (!recipe.components[cid]) return;
      recipe.components[cid].visible = Boolean(chk.checked);
      if (chk.checked && loadedRoot && !hasMeshForComponent(cid) && !autoUpdateStageRequested) {
        autoUpdateStageRequested = true;
        setFooterNote(`Fetching ${cid} geometry from scene…`);
        void bridge.requestBlenderStudioAction({ action: 'update_scene' });
      }
      applyLookRecipeToViewport();
      scheduleLiveFrame(blenderConfig.engine === 'eevee' ? 30 : 80);
    });
  });

  // Blender Shader Sets
  presetGridEl?.querySelectorAll('[data-mbs-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const pid = btn.dataset.mbsPreset;
      const preset = BLENDER_SCENE_PRESETS.find((p) => p.id === pid);
      if (!preset) return;
      const keepTransparent = recipe.world.bg_mode === 'transparent';
      recipe = createLookRecipeFromPreset(pid);
      if (keepTransparent) recipe.world.bg_mode = 'transparent';
      dofEnabled = Boolean(preset.dofEnabled);
      dofBlur = Number(preset.dofBlur) || 0;
      dofFstop = blurToFstop(dofBlur, sceneRadius);
      if (pid === 'journal_clean') {
        cameraProjection = 'orthographic';
        const d = activeCamera.position.distanceTo(controlsTarget);
        orthoScale = Math.max(4, 2 * d * Math.tan(THREE.MathUtils.degToRad(cameraFovDeg) * 0.5));
      } else {
        cameraProjection = 'perspective';
      }
      if (presetBadgeEl) presetBadgeEl.textContent = preset.label;
      presetGridEl.querySelectorAll('[data-mbs-preset]').forEach((b) => {
        b.classList.toggle('active', b.dataset.mbsPreset === pid);
      });
      syncLeftListUi();
      syncMaterialUi();
      syncRenderUi();
      syncLightingUi();
      syncViewportCameraProjection();
      bindViewportTrackball(controlsTarget);
      syncCameraUi();
      applyLookRecipeToViewport();
      scheduleLiveFrame(40);
    });
  });

  // Swatch & Principled BSDF controls
  swatchGridEl?.querySelectorAll('[data-mbs-mat-id]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const matId = btn.dataset.mbsMatId;
      const matDef = getBlenderMaterialDef(matId);
      const prev = recipe.components[selectedComponentId];
      recipe.components[selectedComponentId] = {
        ...prev,
        material_id: matDef.id,
        ...cloneJson(matDef.defaults),
      };
      syncLeftListUi();
      syncMaterialUi();
      applyLookRecipeToViewport();
      scheduleLiveFrame(blenderConfig.engine === 'eevee' ? 30 : 80);
    });
  });

  const bindCoreMaterialMutator = (el, handler) => {
    el?.addEventListener('input', () => {
      handler(el.value);
      syncMaterialUi();
      applyLookRecipeToViewport();
      if (blenderConfig.engine === 'eevee') scheduleLiveFrame(110);
    });
    el?.addEventListener('change', () => {
      handler(el.value);
      syncMaterialUi();
      applyLookRecipeToViewport();
      scheduleLiveFrame(40);
    });
  };
  btnColSrcScene?.addEventListener('click', () => {
    recipe.components[selectedComponentId].color_source = 'scene';
    syncMaterialUi();
    applyLookRecipeToViewport();
    scheduleLiveFrame(40);
  });
  btnColSrcSolid?.addEventListener('click', () => {
    recipe.components[selectedComponentId].color_source = 'solid';
    syncMaterialUi();
    applyLookRecipeToViewport();
    scheduleLiveFrame(40);
  });
  bindCoreMaterialMutator(matColorHexInput, (v) => {
    recipe.components[selectedComponentId].color_source = 'solid';
    recipe.components[selectedComponentId].color_hex = v;
  });
  bindCoreMaterialMutator(rngRough, (v) => {
    recipe.components[selectedComponentId].roughness = Number(v);
  });
  bindCoreMaterialMutator(rngMetallic, (v) => {
    recipe.components[selectedComponentId].metallic = Number(v);
  });
  bindCoreMaterialMutator(rngOpac, (v) => {
    recipe.components[selectedComponentId].opacity = Number(v);
  });
  bindCoreMaterialMutator(rngTrans, (v) => {
    recipe.components[selectedComponentId].transmission_weight = Number(v);
  });
  bindCoreMaterialMutator(rngSss, (v) => {
    recipe.components[selectedComponentId].sss_weight = Number(v);
  });
  bindCoreMaterialMutator(rngAo, (v) => {
    recipe.components[selectedComponentId].cavity_ao = Number(v);
  });
  bindCoreMaterialMutator(rngChar, (v) => {
    const matDef = getBlenderMaterialDef(recipe.components[selectedComponentId].material_id);
    recipe.components[selectedComponentId][matDef.characterKey] = Number(v);
  });

  const advBindings = [
    [advSat, 'saturation'],
    [advIor, 'ior'],
    [advSpec, 'specular_ior_level'],
    [advCoat, 'coat_weight'],
    [advCoatRough, 'coat_roughness'],
    [advSheen, 'sheen_weight'],
    [advSssDepth, 'sss_depth_angstrom'],
    [advAoDist, 'ao_distance_angstrom'],
    [advVolDens, 'volume_density'],
    [advBump, 'bump_strength'],
    [advAniso, 'anisotropic'],
    [advEmit, 'emission_strength'],
    [advRim, 'ghost_rim_power'],
  ];
  advBindings.forEach(([inputEl, key]) => {
    inputEl?.addEventListener('change', () => {
      const val = Number(inputEl.value);
      if (Number.isFinite(val)) {
        recipe.components[selectedComponentId][key] = val;
        syncMaterialUi();
        applyLookRecipeToViewport();
        scheduleLiveFrame(40);
      }
    });
  });
  advVolCol?.addEventListener('change', () => {
    recipe.components[selectedComponentId].volume_color_hex = advVolCol.value;
    scheduleLiveFrame(40);
  });
  advShellShadow?.addEventListener('change', () => {
    recipe.components[selectedComponentId].shell_shadow = Boolean(advShellShadow.checked);
    scheduleLiveFrame(40);
  });
  advTrueRefract?.addEventListener('change', () => {
    recipe.components[selectedComponentId].true_refraction = Boolean(advTrueRefract.checked);
    if (advTrueRefract.checked && recipe.components[selectedComponentId].ior < 1.2) {
      recipe.components[selectedComponentId].ior = 1.45;
      syncMaterialUi();
    }
    scheduleLiveFrame(40);
  });

  // Render & Color Management events
  outEngineSelect?.addEventListener('change', () => {
    blenderConfig.engine = outEngineSelect.value === 'eevee' ? 'eevee' : 'cycles';
    syncRenderUi();
    scheduleLiveFrame(20);
  });
  outDeviceSelect?.addEventListener('change', () => {
    blenderConfig.device = outDeviceSelect.value;
    scheduleLiveFrame(20);
  });
  outLiveSppInput?.addEventListener('change', () => {
    blenderConfig.liveSamples = Math.max(1, Math.min(64, Number(outLiveSppInput.value) || 4));
    syncRenderUi();
    scheduleLiveFrame(20);
  });
  outFinalSppInput?.addEventListener('change', () => {
    blenderConfig.finalSamples = Math.max(8, Math.min(2048, Number(outFinalSppInput.value) || 64));
  });
  vtSelect?.addEventListener('change', () => {
    recipe.world.view_transform = vtSelect.value;
    syncRenderUi();
    syncViewportLightsFromCamera();
    scheduleLiveFrame(40);
  });
  agxLookSelect?.addEventListener('change', () => {
    recipe.world.agx_look = agxLookSelect.value;
    scheduleLiveFrame(40);
  });
  outExpNum?.addEventListener('change', () => {
    const val = Math.max(0.2, Math.min(4.0, Number(outExpNum.value) || 1.0));
    recipe.world.exposure = val;
    syncRenderUi();
    syncViewportLightsFromCamera();
    scheduleLiveFrame(40);
  });
  outDenoiseChk?.addEventListener('change', () => {
    blenderConfig.denoise = Boolean(outDenoiseChk.checked);
    scheduleLiveFrame(20);
  });
  quickTransparentChk?.addEventListener('change', () => {
    recipe.world.bg_mode = quickTransparentChk.checked ? 'transparent' : 'white';
    syncLightingUi();
    syncRenderUi();
    applyLookRecipeToViewport();
    applyLiveBackdropStyle();
    if (viewingFinalEntry) {
      const sel = activeExportEntry();
      if (sel) void recompositeEntry(sel);
    }
  });
  outDenoiserSelect?.addEventListener('change', () => {
    blenderConfig.denoiser = outDenoiserSelect.value;
    scheduleLiveFrame(20);
  });
  cycAdaptiveChk?.addEventListener('change', () => {
    blenderConfig.adaptiveSampling = Boolean(cycAdaptiveChk.checked);
    scheduleLiveFrame(20);
  });
  cycAdaptThresh?.addEventListener('change', () => {
    blenderConfig.adaptiveThreshold = Math.max(0.001, Math.min(0.2, Number(cycAdaptThresh.value) || 0.02));
    scheduleLiveFrame(20);
  });
  cycMaxBounces?.addEventListener('change', () => {
    blenderConfig.maxBounces = Math.max(1, Math.min(32, Number(cycMaxBounces.value) || 12));
    scheduleLiveFrame(40);
  });
  cycTransBounces?.addEventListener('change', () => {
    blenderConfig.transmissionBounces = Math.max(1, Math.min(32, Number(cycTransBounces.value) || 12));
    scheduleLiveFrame(40);
  });
  cycAlphaBounces?.addEventListener('change', () => {
    blenderConfig.transparentBounces = Math.max(1, Math.min(32, Number(cycAlphaBounces.value) || 16));
    scheduleLiveFrame(40);
  });
  btnProbeBin?.addEventListener('click', () => {
    const val = outBlenderPath?.value?.trim() || null;
    blenderConfig.blender_bin_path = val;
    void probeCapabilities(val);
  });
  btnBrowseBin?.addEventListener('click', async () => {
    try {
      const picked = await bridge.pickBinaryFile?.('blender');
      if (picked && typeof picked === 'string' && picked.trim()) {
        blenderConfig.blender_bin_path = picked.trim();
        if (outBlenderPath) outBlenderPath.value = blenderConfig.blender_bin_path;
        globalThis.localStorage?.setItem('kite_studio.blender_bin_path', blenderConfig.blender_bin_path);
        void probeCapabilities(blenderConfig.blender_bin_path);
      }
    } catch (err) {
      setFooterNote(err?.message || 'Browse failed', true);
    }
  });

  // World & Lights
  rigGridEl?.querySelectorAll('[data-mbs-rig]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const rig = BLENDER_LIGHT_RIGS.find((r) => r.id === btn.dataset.mbsRig);
      if (!rig) return;
      recipe.lighting = {
        ...recipe.lighting,
        rig_id: rig.id,
        azimuth_deg: rig.defaultAzimuthDeg,
        elevation_deg: rig.defaultElevationDeg,
        key_intensity: rig.keyIntensity,
        fill_ratio: rig.fillRatio,
        rim_intensity: rig.rimIntensity,
        softness: rig.softness,
        env_strength: rig.envStrength,
        warmth: rig.warmth,
      };
      syncLightingUi();
      syncViewportLightsFromCamera();
      scheduleLiveFrame(40);
    });
  });

  let draggingLightBall = false;
  const updateLightBallFromPointer = (ev) => {
    const rect = lightBallEl.getBoundingClientRect();
    const nx = Math.max(-1, Math.min(1, ((ev.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 2.2));
    const ny = Math.max(-1, Math.min(1, (0.5 - (ev.clientY - rect.top) / Math.max(1, rect.height)) * 2.2));
    recipe.lighting.azimuth_deg = Math.round(nx * 85);
    recipe.lighting.elevation_deg = Math.round(ny * 85);
    syncLightingUi();
    syncViewportLightsFromCamera();
    if (blenderConfig.engine === 'eevee') scheduleLiveFrame(110);
  };
  lightBallEl?.addEventListener('pointerdown', (ev) => {
    draggingLightBall = true;
    lightBallEl.setPointerCapture?.(ev.pointerId);
    updateLightBallFromPointer(ev);
  });
  lightBallEl?.addEventListener('pointermove', (ev) => {
    if (draggingLightBall) updateLightBallFromPointer(ev);
  });
  const stopLightBall = () => {
    if (!draggingLightBall) return;
    draggingLightBall = false;
    scheduleLiveFrame(30);
  };
  lightBallEl?.addEventListener('pointerup', stopLightBall);
  lightBallEl?.addEventListener('pointercancel', stopLightBall);

  lightsPinnedChk?.addEventListener('change', () => {
    recipe.lighting.pinned_to_world = Boolean(lightsPinnedChk.checked);
    syncViewportLightsFromCamera();
    scheduleLiveFrame(40);
  });

  [
    [rngKey, 'key_intensity'],
    [rngFill, 'fill_ratio'],
    [rngRim, 'rim_intensity'],
    [rngSoft, 'softness'],
    [rngEnv, 'env_strength'],
    [rngWarm, 'warmth'],
  ].forEach(([el, key]) => {
    el?.addEventListener('input', () => {
      recipe.lighting[key] = Number(el.value);
      syncLightingUi();
      syncViewportLightsFromCamera();
      if (blenderConfig.engine === 'eevee') scheduleLiveFrame(110);
    });
    el?.addEventListener('change', () => scheduleLiveFrame(40));
  });

  const handleBgChange = () => {
    const mode = bgModeSelect.value;
    recipe.world.bg_mode = mode;
    if (mode === 'gradient') {
      recipe.world.bg_top_hex = bgColor1.value;
      recipe.world.bg_bottom_hex = bgColor2.value;
    } else if (mode === 'solid') {
      recipe.world.bg_color_hex = bgColor1.value;
    }
    syncLightingUi();
    syncRenderUi();
    applyLookRecipeToViewport();
    applyLiveBackdropStyle();
    if (viewingFinalEntry) {
      const sel = activeExportEntry();
      if (sel) void recompositeEntry(sel);
    }
  };
  bgModeSelect?.addEventListener('change', handleBgChange);
  bgColor1?.addEventListener('input', handleBgChange);
  bgColor2?.addEventListener('input', handleBgChange);

  // Camera & Output events
  btnProjOrtho?.addEventListener('click', () => {
    if (cameraProjection === 'orthographic') return;
    const dist = activeCamera.position.distanceTo(controlsTarget);
    orthoScale = Math.max(4, 2 * dist * Math.tan(THREE.MathUtils.degToRad(cameraFovDeg) * 0.5));
    cameraProjection = 'orthographic';
    orthoCamera.position.copy(perspCamera.position);
    orthoCamera.up.copy(perspCamera.up);
    orthoCamera.lookAt(controlsTarget);
    orthoCamera.zoom = 1;
    syncViewportCameraProjection();
    bindViewportTrackball(controlsTarget);
    syncCameraUi();
    scheduleLiveFrame(30);
  });
  btnProjPersp?.addEventListener('click', () => {
    if (cameraProjection === 'perspective') return;
    const dist = orthoScale / (2 * Math.tan(THREE.MathUtils.degToRad(cameraFovDeg) * 0.5));
    const forward = new THREE.Vector3().subVectors(orthoCamera.position, controlsTarget).normalize();
    perspCamera.position.copy(controlsTarget).addScaledVector(forward, dist);
    perspCamera.up.copy(orthoCamera.up);
    perspCamera.lookAt(controlsTarget);
    cameraProjection = 'perspective';
    syncViewportCameraProjection();
    bindViewportTrackball(controlsTarget);
    syncCameraUi();
    scheduleLiveFrame(30);
  });
  rngFov?.addEventListener('input', () => {
    if (cameraProjection === 'orthographic') {
      orthoScale = Math.max(4, Number(rngFov.value));
    } else {
      cameraFovDeg = Math.max(15, Math.min(75, Number(rngFov.value)));
    }
    syncViewportCameraProjection();
    syncCameraUi();
    if (blenderConfig.engine === 'eevee') scheduleLiveFrame(110);
  });
  rngFov?.addEventListener('change', () => scheduleLiveFrame(30));

  dofEnabledChk?.addEventListener('change', () => {
    dofEnabled = Boolean(dofEnabledChk.checked);
    if (dofEnabled && dofBlur < 5) dofBlur = 24;
    dofFstop = blurToFstop(dofBlur, sceneRadius);
    syncCameraUi();
    scheduleLiveFrame(30);
  });
  rngBlur?.addEventListener('input', () => {
    dofBlur = Number(rngBlur.value);
    dofEnabled = dofBlur > 0.5;
    dofFstop = blurToFstop(dofBlur, sceneRadius);
    syncCameraUi();
  });
  rngBlur?.addEventListener('change', () => scheduleLiveFrame(30));
  advFstopInput?.addEventListener('change', () => {
    dofFstop = Math.max(0.25, Math.min(64, Number(advFstopInput.value) || 4));
    scheduleLiveFrame(30);
  });
  advBladesInput?.addEventListener('change', () => {
    apertureBlades = Math.max(0, Math.min(16, Math.round(Number(advBladesInput.value) || 7)));
    scheduleLiveFrame(30);
  });
  dofTrackOrbitChk?.addEventListener('change', () => {
    trackOrbitCenter = Boolean(dofTrackOrbitChk.checked);
    if (trackOrbitCenter) dofFocusPoint = null;
    syncCameraUi();
    scheduleLiveFrame(30);
  });

  const syncSlabFogFromInputs = () => {
    viewOptics = normalizeViewOptics({
      ...viewOptics,
      slabEnabled: Boolean(slabEnabledChk?.checked),
      fogEnabled: Boolean(fogEnabledChk?.checked),
      slabNearOffset: Number(slabNearInput?.value ?? viewOptics.slabNearOffset),
      slabFarOffset: Number(slabFarInput?.value ?? viewOptics.slabFarOffset),
      fogFrontIntensity: Math.max(0, Math.min(1, Number(fogFrontInput?.value ?? 0) / 100)),
      fogBackIntensity: Math.max(0, Math.min(1, Number(fogBackInput?.value ?? 60) / 100)),
      fogClearHalfWidth: Number(fogClearInput?.value ?? viewOptics.fogClearHalfWidth),
      focusOffset: Number(focusOffsetInput?.value ?? viewOptics.focusOffset),
    });
    syncViewportCameraProjection();
    syncCameraUi();
    scheduleLiveFrame(40);
  };
  [slabEnabledChk, fogEnabledChk, slabNearInput, slabFarInput, fogFrontInput, fogBackInput, fogClearInput, focusOffsetInput].forEach((el) => {
    el?.addEventListener('change', syncSlabFogFromInputs);
  });

  const recalcResolution = () => {
    const rid = outResSelect.value;
    blenderConfig.resolutionId = rid;
    if (rid === 'custom_mm') {
      const dpi = Math.max(72, Math.min(1200, Number(outDpiInput.value) || 600));
      blenderConfig.dpi = dpi;
      blenderConfig.mmWidth = Number(mmWidthInput.value) || 89;
      blenderConfig.mmHeight = Number(mmHeightInput.value) || 67;
      blenderConfig.width = mmToPixels(blenderConfig.mmWidth, dpi);
      blenderConfig.height = mmToPixels(blenderConfig.mmHeight, dpi);
    } else {
      const preset =
        BLENDER_RESOLUTION_PRESETS.find((r) => r.id === rid) || BLENDER_RESOLUTION_PRESETS[1];
      blenderConfig.width = preset.width;
      blenderConfig.height = preset.height;
      blenderConfig.dpi = preset.dpi;
      if (outDpiInput) outDpiInput.value = String(preset.dpi);
    }
    syncCameraUi();
    syncViewportCameraProjection();
    scheduleLiveFrame(40);
  };
  outResSelect?.addEventListener('change', recalcResolution);
  mmWidthInput?.addEventListener('change', recalcResolution);
  mmHeightInput?.addEventListener('change', recalcResolution);
  outDpiInput?.addEventListener('change', () => {
    const dpi = Math.max(72, Math.min(1200, Number(outDpiInput.value) || 300));
    blenderConfig.dpi = dpi;
    if (blenderConfig.resolutionId === 'custom_mm') recalcResolution();
    else syncCameraUi();
    const exp = activeExportEntry();
    if (exp) void recompositeEntry(exp);
  });

  async function ensureCompositedForExport(entry) {
    if (!entry?.rawPngBytes) return null;
    const comp = await compositePngBytesInBrowser(entry.rawPngBytes, currentBgSpec(), {
      dpi: blenderConfig.dpi,
    });
    return comp;
  }

  btnExportPng?.addEventListener('click', async () => {
    const entry = activeExportEntry();
    const comp = await ensureCompositedForExport(entry);
    if (!comp?.pngBytes) return;
    const filename = `kite_${complexId}_${recipe.preset_id}_${blenderConfig.dpi}dpi.png`;
    try {
      const saved = await bridge.saveExportedFile({
        filename,
        bytes: comp.pngBytes,
        filterName: 'PNG Image (DPI)',
        extensions: ['png'],
      });
      setFooterNote(
        saved?.saved && saved?.path ? `Saved PNG: ${saved.path}` : 'PNG save cancelled'
      );
    } catch (err) {
      setFooterNote(err?.message || 'Save PNG failed', true);
    }
  });

  btnExportTiff?.addEventListener('click', async () => {
    const entry = activeExportEntry();
    const comp = await ensureCompositedForExport(entry);
    if (!comp?.rgbaBytes) return;
    try {
      const tiffBytes = encodeUncompressedTiff(comp.rgbaBytes, comp.width, comp.height, {
        dpi: blenderConfig.dpi,
        includeAlpha: recipe.world.bg_mode === 'transparent',
      });
      const filename = `kite_${complexId}_${recipe.preset_id}_${blenderConfig.dpi}dpi.tif`;
      const saved = await bridge.saveExportedFile({
        filename,
        bytes: tiffBytes,
        filterName: 'Baseline Uncompressed TIFF',
        extensions: ['tif', 'tiff'],
      });
      setFooterNote(
        saved?.saved && saved?.path ? `Saved TIFF: ${saved.path}` : 'TIFF save cancelled'
      );
    } catch (err) {
      setFooterNote(err?.message || 'Save TIFF failed', true);
    }
  });

  btnExportExr?.addEventListener('click', () => {
    void runFinalRenderJob({ outputFormat: 'exr' });
  });

  btnExportCopy?.addEventListener('click', async () => {
    const entry = activeExportEntry();
    const comp = await ensureCompositedForExport(entry);
    if (!comp?.pngBytes) return;
    try {
      await navigator.clipboard.write([
        new ClipboardItem({
          'image/png': new Blob([comp.pngBytes], { type: 'image/png' }),
        }),
      ]);
      setFooterNote('Copied PNG to clipboard');
    } catch (err) {
      setFooterNote(err?.message || 'Copy PNG failed', true);
    }
  });

  const handleOpenBlend = async () => {
    const blendTarget =
      renderHistory.find((e) => e.blendPath)?.blendPath || latestLiveEntry?.blendPath;
    if (!blendTarget) return;
    try {
      await bridge.openBlenderBlendFile(blendTarget, blenderConfig.blender_bin_path || null);
      setFooterNote('Opened .blend in Blender GUI');
    } catch (err) {
      setFooterNote(err?.message || 'Open .blend failed', true);
    }
  };
  btnOpenBlend?.addEventListener('click', handleOpenBlend);
  btnTopOpenBlend?.addEventListener('click', handleOpenBlend);

  btnAboutBlender?.addEventListener('click', () => {
    openIntroModal('about', latestCapabilities);
  });

  const openApprovedUrl = async (url) => {
    try {
      await bridge.openExternalUrl(url);
      setFooterNote(`Opened ${url}`);
    } catch (err) {
      setFooterNote(err?.message || 'Unable to open external link', true);
    }
  };

  btnSupportBlender?.addEventListener('click', () => void openApprovedUrl(SUPPORT_BLENDER_URL));
  introSupportBtn?.addEventListener('click', () => void openApprovedUrl(SUPPORT_BLENDER_URL));
  introSiteBtn?.addEventListener('click', () => void openApprovedUrl(BLENDER_ORG_URL));
  introDownloadBtn?.addEventListener('click', () => void openApprovedUrl(BLENDER_DOWNLOAD_URL));

  introLocateBtn?.addEventListener('click', async () => {
    try {
      const picked = await bridge.pickBinaryFile?.('blender');
      if (picked && typeof picked === 'string' && picked.trim()) {
        blenderConfig.blender_bin_path = picked.trim();
        if (outBlenderPath) outBlenderPath.value = blenderConfig.blender_bin_path;
        globalThis.localStorage?.setItem('kite_studio.blender_bin_path', blenderConfig.blender_bin_path);
        const caps = await bridge.getBlenderCapabilities(blenderConfig.blender_bin_path);
        applyCapabilitiesToUi(caps);
        renderIntroModalContent(caps);
      }
    } catch (err) {
      setFooterNote(err?.message || 'Locate Blender failed', true);
    }
  });

  introViewScriptBtn?.addEventListener('click', async () => {
    if (!introScriptBox) return;
    if (introScriptBox.style.display !== 'none') {
      introScriptBox.style.display = 'none';
      return;
    }
    introScriptBox.style.display = 'block';
    if (introScriptMeta) introScriptMeta.textContent = 'Loading bridge script…';
    if (introScriptPre) introScriptPre.textContent = '';
    try {
      const info = await bridge.getBlenderBridgeScript?.();
      if (info && info.content) {
        if (introScriptMeta) {
          introScriptMeta.textContent = `${info.spdx_license} · ${info.source} · ${info.line_count} lines · ${info.path}`;
        }
        if (introScriptPre) introScriptPre.textContent = info.content;
      } else {
        if (introScriptMeta) introScriptMeta.textContent = 'Apache-2.0 OR MIT · crates/kite-studio-core/scripts/kite_blender_bridge.py';
        if (introScriptPre) introScriptPre.textContent = 'Bridge script source preview is available when connected to desktop/daemon backend.';
      }
    } catch (err) {
      if (introScriptMeta) introScriptMeta.textContent = err?.message || 'Unable to inspect bridge script';
    }
  });

  introCancelBtn?.addEventListener('click', () => void cancelFirstUseAndCloseWindow());
  introOkBtn?.addEventListener('click', () => void confirmIntroModal());

  const onIntroKeyDown = (ev) => {
    if (!introModalOpen) return;
    if (ev.key === 'Escape') {
      ev.preventDefault();
      if (introModalMode === 'about') closeIntroModal();
      else void cancelFirstUseAndCloseWindow();
    } else if (ev.key === 'Enter') {
      const activeTag = document.activeElement?.tagName;
      if (activeTag === 'BUTTON' && document.activeElement !== introOkBtn) return;
      ev.preventDefault();
      void confirmIntroModal();
    }
  };
  document.addEventListener('keydown', onIntroKeyDown);

  // Final Render zoom/pan controls
  btnZoomFit?.addEventListener('click', () => {
    fitMode = true;
    zoom = 1.0;
    panX = 0;
    panY = 0;
    applyRenderZoomTransform();
  });
  btnZoom100?.addEventListener('click', () => {
    fitMode = false;
    zoom = 1.0;
    panX = 0;
    panY = 0;
    applyRenderZoomTransform();
  });
  btnZoomOut?.addEventListener('click', () => {
    fitMode = false;
    zoom = Math.max(0.2, zoom / 1.25);
    applyRenderZoomTransform();
  });
  btnZoomIn?.addEventListener('click', () => {
    fitMode = false;
    zoom = Math.min(8.0, zoom * 1.25);
    applyRenderZoomTransform();
  });
  renderWrap?.addEventListener(
    'wheel',
    (ev) => {
      if (!viewingFinalEntry) return;
      ev.preventDefault();
      fitMode = false;
      const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
      zoom = Math.max(0.2, Math.min(8.0, zoom * factor));
      applyRenderZoomTransform();
    },
    { passive: false }
  );

  let panRenderDragging = false;
  let panRenderStartX = 0;
  let panRenderStartY = 0;
  let panRenderOrigX = 0;
  let panRenderOrigY = 0;
  renderBox?.addEventListener('pointerdown', (ev) => {
    if (fitMode || ev.button !== 0) return;
    panRenderDragging = true;
    panRenderStartX = ev.clientX;
    panRenderStartY = ev.clientY;
    panRenderOrigX = panX;
    panRenderOrigY = panY;
    renderBox.setPointerCapture?.(ev.pointerId);
  });
  renderBox?.addEventListener('pointermove', (ev) => {
    if (panRenderDragging && !fitMode) {
      panX = panRenderOrigX + (ev.clientX - panRenderStartX);
      panY = panRenderOrigY + (ev.clientY - panRenderStartY);
      applyRenderZoomTransform();
    }
  });
  const stopRenderPan = () => {
    panRenderDragging = false;
  };
  document.addEventListener('pointerup', stopRenderPan);

  // =========================================================================
  // Cross-Window Message Handling & Lifecycle
  // =========================================================================
  function handleIncomingState(payload) {
    if (!payload || typeof payload !== 'object') return;
    const type = payload.type || payload.status || 'idle';

    if (type === 'scene_stale') {
      if (staleBanner && staleText) {
        staleText.textContent = `Main updated (${payload.complex_id || complexId}${payload.pose_label ? ` · ${payload.pose_label}` : ''})`;
        staleBanner.style.display = 'inline-flex';
      }
      let visChanged = false;
      if (payload.appearance?.components) {
        BLENDER_COMPONENTS.forEach((c) => {
          const srcVis = payload.appearance.components[c.id]?.visible;
          if (srcVis !== undefined && Boolean(srcVis) !== Boolean(recipe.components[c.id].visible)) {
            recipe.components[c.id].visible = Boolean(srcVis);
            visChanged = true;
          }
        });
      }
      if (visChanged) {
        syncLeftListUi();
        applyLookRecipeToViewport();
        if (liveEnabled) scheduleLiveFrame(40);
      }
      if (
        payload.geometry_key &&
        stagedGeometryKey &&
        payload.geometry_key !== stagedGeometryKey &&
        !isFinalRendering
      ) {
        if (staleAutoRefreshTimer) clearTimeout(staleAutoRefreshTimer);
        staleAutoRefreshTimer = setTimeout(() => {
          staleAutoRefreshTimer = null;
          if (!disposed && !isFinalRendering) {
            setFooterNote('Refreshing 3D scene from main window…');
            void bridge.requestBlenderStudioAction({ action: 'update_scene' });
          }
        }, 220);
      }
      return;
    }

    if (type === 'camera_sync' && payload.camera) {
      applyViewportCameraSnapshot(payload.camera);
      setFooterNote('Synced camera from Mol*');
      if (liveEnabled) scheduleLiveFrame(20);
      return;
    }

    if (payload.complex_id) complexId = payload.complex_id;
    if (payload.pose_label) poseLabel = payload.pose_label;
    if (complexBadge) {
      complexBadge.textContent = poseLabel ? `${complexId} · ${poseLabel}` : complexId;
    }
    if (payload.blender_bin_path && !blenderConfig.blender_bin_path) {
      blenderConfig.blender_bin_path = payload.blender_bin_path;
    }

    if (payload.appearance?.viewOptics || payload.view_optics) {
      viewOptics = normalizeViewOptics(payload.view_optics || payload.appearance?.viewOptics);
      if (typeof payload.camera?.dof_enabled === 'boolean') {
        dofEnabled = payload.camera.dof_enabled;
      }
      if (Number.isFinite(Number(payload.camera?.dof_fstop))) {
        dofFstop = Number(payload.camera.dof_fstop);
      }
    }

    if (payload.appearance?.components && (!hasInitialAppearanceSync || type === 'ready' || type === 'scene_updated')) {
      hasInitialAppearanceSync = true;
      BLENDER_COMPONENTS.forEach((c) => {
        const srcVis = payload.appearance.components[c.id]?.visible;
        if (srcVis !== undefined) recipe.components[c.id].visible = Boolean(srcVis);
      });
    }

    if (payload.stage_id) {
      stageId = payload.stage_id;
      stagedGeometryKey = payload.geometry_key || stagedGeometryKey;
      sceneRev = Number(payload.scene_rev || sceneRev + 1);
      staleBanner.style.display = 'none';
      void loadStagedGlbIntoViewport(stageId);
    }

    if (payload.camera && (type === 'ready' || !loadedRoot)) {
      applyViewportCameraSnapshot(payload.camera);
    }

    syncLeftListUi();
    syncMaterialUi();
    syncRenderUi();
    syncLightingUi();
    syncCameraUi();
    updateExportButtons();
  }

  const onWindowResize = () => syncViewportCameraProjection();
  window.addEventListener('resize', onWindowResize);

  const tick = () => {
    if (disposed) return;
    rafId = requestAnimationFrame(tick);
    if (levelAnim) {
      const elapsed = performance.now() - levelAnim.startMs;
      const rawT = levelAnim.durationMs > 0 ? Math.min(1, elapsed / levelAnim.durationMs) : 1;
      const t = rawT < 1 ? 1 - Math.pow(1 - rawT, 3) : 1;
      const up = new THREE.Vector3().lerpVectors(levelAnim.fromUp, levelAnim.toUp, t);
      const fwd = new THREE.Vector3().subVectors(activeCamera.position, controlsTarget).normalize();
      up.addScaledVector(fwd, -up.dot(fwd));
      if (up.lengthSq() < 1e-6) up.copy(levelAnim.toUp);
      else up.normalize();
      [perspCamera, orthoCamera].forEach((cam) => {
        cam.up.copy(up);
        cam.lookAt(controlsTarget);
      });
      syncViewportLightsFromCamera();
      needsViewportRender = true;
      if (t >= 1) {
        levelAnim = null;
        scheduleLiveFrame(20);
      }
    }
    controls?.update?.();
    if (needsViewportRender && !viewingFinalEntry) {
      needsViewportRender = false;
      renderer.render(scene, activeCamera);
    }
  };

  setUiDensity(uiDensity);
  bindViewportTrackball(controlsTarget);
  syncViewportCameraProjection();
  syncLeftListUi();
  syncMaterialUi();
  syncRenderUi();
  syncLightingUi();
  syncCameraUi();
  applyLiveBackdropStyle();
  updateExportButtons();
  tick();

  let unlisten = null;
  if (typeof window !== 'undefined' && window.__TAURI_INTERNALS__) {
    try {
      const { listen } = await import('@tauri-apps/api/event');
      unlisten = await listen('blender-viewer-state', (evt) => {
        handleIncomingState(evt?.payload);
      });
    } catch (_) {}
  }

  try {
    const initial = await bridge.getBlenderViewerState();
    if (initial) handleIncomingState(initial);
  } catch (_) {}

  void initBlenderIntroAndCapabilities();

  return {
    handleIncomingState,
    dispose() {
      disposed = true;
      if (rafId !== null) cancelAnimationFrame(rafId);
      if (liveTimer) clearTimeout(liveTimer);
      if (staleAutoRefreshTimer) clearTimeout(staleAutoRefreshTimer);
      window.removeEventListener('resize', onWindowResize);
      document.removeEventListener('pointerup', onDocPointerUp, { capture: true });
      document.removeEventListener('pointerup', stopRenderPan);
      document.removeEventListener('keydown', onIntroKeyDown);
      controls?.dispose();
      renderer.dispose();
      if (liveBlobUrl) URL.revokeObjectURL(liveBlobUrl);
      renderHistory.forEach((e) => {
        if (e.previewUrl) URL.revokeObjectURL(e.previewUrl);
      });
      void bridge.stopLiveBlenderWorker?.().catch(() => {});
      if (typeof unlisten === 'function') unlisten();
    },
  };
}
