import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { registerHooks } from 'node:module';

import {
  buildCombinedAffinitySvgSheet,
  computeSideViewMapping,
  createWorkbenchUI,
  renderAffinityMethodComparisonSvg,
  renderAffinityScatterSvg,
  renderDualHeadBasinSvg,
  VIEW_OPTICS_PRESETS,
  WELCOME_SCENES,
} from '../src/index.js';
import { resolveInitialTab } from '../../../apps/shell-tauri/src/startup.js';
import { createAffinityController } from '../../../apps/shell-tauri/src/controllers/affinityController.js';
import { createRevisionGuard } from '../../../apps/shell-tauri/src/controllers/revisionGuard.js';
import { buildCampaignReportHtml } from '../../../apps/shell-tauri/src/campaignReportHtml.js';

const BLENDER_CATALOG_URL = new URL('../../studio-pathtracer/src/blenderLookCatalog.js', import.meta.url).href;
const IMAGE_COMPOSITE_URL = new URL('../../studio-pathtracer/src/imageComposite.js', import.meta.url).href;
const STUDIO_PATHTRACER_BLENDER_REEXPORTS = `
  export * from ${JSON.stringify(BLENDER_CATALOG_URL)};
  export * from ${JSON.stringify(IMAGE_COMPOSITE_URL)};
  export function computeBasisFromSnapshot() {
    return { right: { x: 1, y: 0, z: 0 }, up: { x: 0, y: 1, z: 0 }, forward: { x: 0, y: 0, z: 1 } };
  }
  export function levelUpVector() {
    return [0, 1, 0];
  }
`;

const VOID_TAGS = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'param',
  'source',
  'track',
  'wbr',
]);

function toCamelCase(attrName) {
  return attrName
    .slice(5)
    .replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
}

function decodeEntities(str) {
  return str
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&Aring;/g, 'Å')
    .replace(/&rarr;/g, '→')
    .replace(/&middot;/g, '·');
}

function parseAttributes(attrText) {
  const attrs = {};
  const re = /([a-zA-Z_:][a-zA-Z0-9_.:-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(attrText)) !== null) {
    const name = m[1].toLowerCase();
    const val = m[2] ?? m[3] ?? m[4] ?? '';
    attrs[name] = decodeEntities(val);
  }
  return attrs;
}

class MockTextNode {
  constructor(text) {
    this.nodeType = 3;
    this.text = String(text);
  }
  get textContent() {
    return this.text;
  }
  toHtml() {
    return this.text;
  }
}

class MockElement {
  constructor(tagName, attrs = {}) {
    this.nodeType = 1;
    this.tagName = tagName.toLowerCase();
    this.attributes = { ...attrs };
    this.children = [];
    this.listeners = new Map();
    this.style = {};
    this._value = attrs.value !== undefined ? String(attrs.value) : '';
    this._checked = Object.prototype.hasOwnProperty.call(attrs, 'checked');
    this._disabled = Object.prototype.hasOwnProperty.call(attrs, 'disabled');
    this._syncDataset();
  }

  _syncDataset() {
    const ds = {};
    for (const [k, v] of Object.entries(this.attributes)) {
      if (k.startsWith('data-')) {
        ds[toCamelCase(k)] = v;
      }
    }
    this.dataset = new Proxy(ds, {
      set: (target, prop, val) => {
        target[prop] = String(val);
        const kebab = String(prop).replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`);
        this.attributes[`data-${kebab}`] = String(val);
        return true;
      },
    });
  }

  get id() {
    return this.attributes.id || '';
  }
  set id(v) {
    this.attributes.id = String(v);
  }

  get className() {
    return this.attributes.class || '';
  }
  set className(v) {
    this.attributes.class = String(v);
  }

  get classList() {
    const el = this;
    const getSet = () =>
      new Set(
        (el.attributes.class || '')
          .split(/\s+/)
          .map((s) => s.trim())
          .filter(Boolean)
      );
    return {
      contains(cls) {
        return getSet().has(cls);
      },
      add(...classes) {
        const s = getSet();
        for (const c of classes) s.add(c);
        el.attributes.class = Array.from(s).join(' ');
      },
      remove(...classes) {
        const s = getSet();
        for (const c of classes) s.delete(c);
        el.attributes.class = Array.from(s).join(' ');
      },
      toggle(cls, force) {
        const s = getSet();
        const shouldAdd = force !== undefined ? Boolean(force) : !s.has(cls);
        if (shouldAdd) s.add(cls);
        else s.delete(cls);
        el.attributes.class = Array.from(s).join(' ');
        return shouldAdd;
      },
    };
  }

  get value() {
    if (this.tagName === 'select') {
      if (this._value !== '') return this._value;
      const opts = this.querySelectorAll('option');
      const selected = opts.find((o) => o.hasAttribute('selected'));
      return selected ? selected.getAttribute('value') ?? selected.textContent : opts[0]?.getAttribute('value') ?? '';
    }
    return this._value;
  }
  set value(v) {
    this._value = String(v);
    this.attributes.value = this._value;
  }

  get checked() {
    return this._checked;
  }
  set checked(v) {
    this._checked = Boolean(v);
  }

  get disabled() {
    return this._disabled;
  }
  set disabled(v) {
    this._disabled = Boolean(v);
  }

  get min() {
    return this.attributes.min ?? '';
  }
  set min(v) {
    this.attributes.min = String(v);
  }

  get max() {
    return this.attributes.max ?? '';
  }
  set max(v) {
    this.attributes.max = String(v);
  }

  get title() {
    return this.attributes.title ?? '';
  }
  set title(v) {
    this.attributes.title = String(v);
  }

  getAttribute(name) {
    const key = String(name).toLowerCase();
    return Object.prototype.hasOwnProperty.call(this.attributes, key)
      ? this.attributes[key]
      : null;
  }

  hasAttribute(name) {
    return Object.prototype.hasOwnProperty.call(this.attributes, String(name).toLowerCase());
  }

  setAttribute(name, value) {
    const key = String(name).toLowerCase();
    this.attributes[key] = String(value);
    if (key.startsWith('data-')) this._syncDataset();
  }

  get textContent() {
    return this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this.children = [new MockTextNode(v)];
  }

  get innerHTML() {
    return this.children.map((c) => c.toHtml()).join('');
  }
  set innerHTML(html) {
    this.children = parseHtmlFragment(String(html));
    for (const c of this.children) {
      if (c && typeof c === 'object') c.parentNode = this;
    }
    if (this.tagName === 'select') {
      const opts = this.querySelectorAll('option');
      const selected = opts.find((o) => o.hasAttribute('selected'));
      this._value = selected
        ? selected.getAttribute('value') ?? selected.textContent
        : opts[0]?.getAttribute('value') ?? '';
    }
  }

  get nextSibling() {
    if (!this.parentNode) return null;
    const idx = this.parentNode.children.indexOf(this);
    return idx >= 0 && idx + 1 < this.parentNode.children.length
      ? this.parentNode.children[idx + 1]
      : null;
  }

  removeChild(node) {
    const idx = this.children.indexOf(node);
    if (idx >= 0) {
      this.children.splice(idx, 1);
      if (node && typeof node === 'object') node.parentNode = null;
    }
    return node;
  }

  appendChild(node) {
    if (node?.parentNode) node.parentNode.removeChild(node);
    this.children.push(node);
    if (node && typeof node === 'object') node.parentNode = this;
    return node;
  }

  insertBefore(node, refNode) {
    if (node?.parentNode) node.parentNode.removeChild(node);
    const idx = refNode ? this.children.indexOf(refNode) : -1;
    if (idx >= 0) this.children.splice(idx, 0, node);
    else this.children.push(node);
    if (node && typeof node === 'object') node.parentNode = this;
    return node;
  }

  toHtml() {
    const attrStr = Object.entries(this.attributes)
      .map(([k, v]) => (v === '' ? k : `${k}="${v}"`))
      .join(' ');
    const open = attrStr ? `<${this.tagName} ${attrStr}>` : `<${this.tagName}>`;
    if (VOID_TAGS.has(this.tagName)) return open;
    return `${open}${this.innerHTML}</${this.tagName}>`;
  }

  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }

  dispatchEvent(type, extra = {}) {
    const fns = this.listeners.get(type) || [];
    for (const fn of fns) {
      fn({ type, target: this, currentTarget: this, ...extra });
    }
  }

  click() {
    this.dispatchEvent('click');
  }

  _matchesSimpleSelector(sel) {
    let rest = sel.trim();
    if (!rest) return false;
    const tagMatch = /^([a-zA-Z][a-zA-Z0-9-]*)/.exec(rest);
    if (tagMatch) {
      if (this.tagName !== tagMatch[1].toLowerCase()) return false;
      rest = rest.slice(tagMatch[1].length);
    }
    const tokenRe = /(#[a-zA-Z0-9_-]+|\.[a-zA-Z0-9_-]+|\[[^\]]+\])/g;
    let tm;
    let consumed = 0;
    while ((tm = tokenRe.exec(rest)) !== null) {
      consumed += tm[0].length;
      const tok = tm[0];
      if (tok.startsWith('#')) {
        if (this.id !== tok.slice(1)) return false;
      } else if (tok.startsWith('.')) {
        if (!this.classList.contains(tok.slice(1))) return false;
      } else if (tok.startsWith('[')) {
        const inner = tok.slice(1, -1).trim();
        const eqIdx = inner.indexOf('=');
        if (eqIdx === -1) {
          if (!this.hasAttribute(inner)) return false;
        } else {
          const k = inner.slice(0, eqIdx).trim();
          const v = inner.slice(eqIdx + 1).trim().replace(/^['"]|['"]$/g, '');
          if (this.getAttribute(k) !== v) return false;
        }
      }
    }
    return consumed === rest.length;
  }

  querySelectorAll(selector) {
    const parts = selector.trim().split(/\s+/);
    const results = [];

    const matchDescendant = (node, partIdx) => {
      for (const child of node.children) {
        if (child.nodeType !== 1) continue;
        if (child._matchesSimpleSelector(parts[partIdx])) {
          if (partIdx === parts.length - 1) {
            results.push(child);
          } else {
            matchDescendant(child, partIdx + 1);
          }
        }
        matchDescendant(child, partIdx);
      }
    };

    matchDescendant(this, 0);
    return results;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

function parseHtmlFragment(html) {
  const root = new MockElement('div');
  const stack = [root];
  const tokenRe = /<!--[\s\S]*?-->|<\/([a-zA-Z][a-zA-Z0-9-]*)\s*>|<([a-zA-Z][a-zA-Z0-9-]*)([^>]*?)(\/?)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(html)) !== null) {
    if (m[0].startsWith('<!--')) continue;
    const parent = stack[stack.length - 1];
    if (m[1]) {
      const closing = m[1].toLowerCase();
      for (let i = stack.length - 1; i >= 1; i--) {
        if (stack[i].tagName === closing) {
          stack.length = i;
          break;
        }
      }
    } else if (m[2]) {
      const tag = m[2].toLowerCase();
      const attrs = parseAttributes(m[3] || '');
      const el = new MockElement(tag, attrs);
      el.parentNode = parent;
      parent.children.push(el);
      const selfClosing = m[4] === '/' || VOID_TAGS.has(tag);
      if (!selfClosing) {
        stack.push(el);
      }
    } else if (m[5]) {
      const tn = new MockTextNode(decodeEntities(m[5]));
      tn.parentNode = parent;
      parent.children.push(tn);
    }
  }
  // Initialize select elements' default values from selected <option>
  for (const sel of root.querySelectorAll('select')) {
    const opts = sel.querySelectorAll('option');
    const chosen = opts.find((o) => o.hasAttribute('selected'));
    sel._value = chosen
      ? chosen.getAttribute('value') ?? chosen.textContent
      : opts[0]?.getAttribute('value') ?? '';
  }
  return root.children;
}

function createMountedWorkbench(overrides = {}) {
  const mount = new MockElement('div');
  const events = {
    prepChanges: [],
    dockRuns: [],
    selectedPoses: [],
  };

  const ui = createWorkbenchUI({
    mount,
    complexes: [
      { id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' },
      { id: '3HTB', title: 'T4 Lysozyme L99A + 2-Propylphenol (3HTB)' },
    ],
    presets: [
      { id: 'studio-clay', label: 'Studio Clay' },
      { id: 'glass-pocket', label: 'Glass Pocket' },
    ],
    initialComplex: '2HYY',
    initialPreset: 'studio-clay',
    transportKind: 'tauri-ipc',
    onPrepConfigChange: (prep) => events.prepChanges.push(prep),
    onRunDocking: (spec) => events.dockRuns.push(spec),
    onSelectPose: (pose) => events.selectedPoses.push(pose),
    ...overrides,
  });

  return { mount, ui, events };
}

test('only Web Edition opens Analyze & 3D by default', () => {
  assert.equal(resolveInitialTab({ transportKind: 'vite-static' }), 'analyze');
  for (const requestedTab of ['docking', 'analyze', 'studio', 'md']) {
    assert.equal(resolveInitialTab({ transportKind: 'vite-static', requestedTab }), requestedTab);
  }
  assert.equal(resolveInitialTab({ transportKind: 'vite-static', requestedTab: 'unknown' }), 'analyze');
  assert.equal(resolveInitialTab({ transportKind: 'tauri-ipc' }), 'docking');
  assert.equal(resolveInitialTab({ transportKind: 'ws-daemon' }), 'docking');
  assert.equal(resolveInitialTab({ transportKind: 'ws-daemon', requestedTab: 'studio' }), 'studio');
  assert.equal(resolveInitialTab({ transportKind: 'tauri-ipc', selfTest: true }), 'studio');
});

test('Web Edition keeps local prep and analysis with explicit desktop requirements', () => {
  const { mount, ui } = createMountedWorkbench({ transportKind: 'vite-static', initialTab: 'analyze' });
  assert.equal(mount.querySelector('#tab-btn-analyze').getAttribute('aria-selected'), 'true');
  assert.match(mount.querySelector('#transport-badge').textContent, /Web Edition/);
  assert.equal(mount.querySelector('.kite-site-link').getAttribute('href'), '../');
  assert.ok(mount.querySelector('#btn-analyze-upload-receptor'));
  assert.ok(mount.querySelector('#btn-autobox'));
  assert.ok(mount.querySelector('#btn-blindbox'));
  assert.equal(mount.querySelector('#superpose-card').getAttribute('hidden'), '');
  assert.match(mount.querySelector('#web-docking-guide').textContent, /Local Companion Required/);
  ui.setActiveTab('md');
  assert.equal(mount.querySelector('#tab-btn-md').getAttribute('aria-selected'), 'true');
  assert.match(mount.querySelector('#web-md-guide').textContent, /Desktop App Required/);
  assert.equal(mount.querySelector('.kite-md-controls').getAttribute('hidden'), '');

  for (const transportKind of ['tauri-ipc', 'ws-daemon']) {
    const native = createMountedWorkbench({ transportKind }).mount;
    assert.equal(native.querySelector('#web-docking-guide'), null);
    assert.equal(native.querySelector('#web-md-guide'), null);
    assert.equal(native.querySelector('#superpose-card').getAttribute('hidden'), null);
  }
});

test('theme.css preserves light-mode scientific tokens and has no dark-mode overrides', async () => {
  const cssUrl = new URL('../src/styles/theme.css', import.meta.url);
  const css = await fs.readFile(cssUrl, 'utf8');

  assert.match(css, /--kite-bg:\s*#f5f7fa/i);
  assert.match(css, /--kite-surface:\s*#ffffff/i);
  assert.match(css, /--kite-border:\s*#d6dde8/i);
  assert.match(css, /--kite-text:\s*#16202e/i);
  assert.match(css, /--kite-accent:\s*#0b63ce/i);

  assert.equal(/prefers-color-scheme:\s*dark/i.test(css), false, 'Must not contain dark-mode media overrides');
  assert.equal(/\.dark\b|data-theme\s*=\s*["']dark/i.test(css), false, 'Must not contain dark-mode theme overrides');

  // Newly added M4 & Batch Screening classes reference light-mode CSS variables
  for (const cls of [
    '.kite-section-label',
    '.kite-prep-details',
    '.kite-select-sm',
    '.kite-summary-meta',
    '.kite-src-pill',
    '.kite-breakdown-pill',
    '.kite-dropzone',
    '.kite-progress-wrap',
    '.kite-progress-fill',
    '.kite-icon-btn',
    '.kite-seq-bar',
    '.kite-seq-res',
    '.kite-seq-ss',
    '.kite-measure-banner',
    '.kite-measure-manual',
    '.kite-kind-pill.dist',
    '.kite-kind-pill.angle',
    '.kite-comp-row',
    '.kite-tune-panel',
    '.kite-studio-label-layer',
  ]) {
    assert.ok(css.includes(cls), `Missing CSS class ${cls}`);
  }
});

test('Tab 1 Docking exposes external KITE Apex CLI controls, blind box, pocket export, 3-CNN diagnostics, and zero legacy fake controls', async () => {
  const wbUrl = new URL('../src/workbench.js', import.meta.url);
  const wbSource = await fs.readFile(wbUrl, 'utf8');
  assert.equal(wbSource.includes('kite-preview-scorer'), false, 'Legacy kite-preview-scorer must not appear in workbench.js');

  const { mount } = createMountedWorkbench();

  const requiredSelectors = [
    '#prep-water-mode',
    '#prep-cofactor-mode',
    '#prep-metal-mode',
    '#prep-protonation-mode',
    '#prep-flex-mode',
    '#prep-flex-residues',
    '#prep-lig-strip-h',
    '#prep-lig-charges',
    '#prep-lig-torsion',
    '#btn-blindbox',
    '#btn-export-box-json',
    '#btn-export-config-txt',
    '#dock-discovered-bin',
    '#dock-kite-bin-path',
    '#btn-apex-doctor',
    '#btn-apex-calibrate',
    '#btn-apex-cite',
    '#btn-apex-licenses',
    '#apex-diag-details',
    '#dock-ligand-select',
    '#dock-pipeline-select',
    '#dock-profile-chips',
    '#dock-active-generators',
    '#dock-modes-input',
    '#dock-all-poses-chk',
    '#dock-device-select',
    '#dock-resources-select',
    '#dock-pocket-format',
    '#dock-timeout-input',
    '#dock-use-calibration',
    '#dock-prepared-details',
    '#dock-env-details',
    '#btn-apex-score',
    '#btn-apex-score-ref',
    '#btn-apex-type-raw',
    '#btn-apex-verify-scores',
    '#dock-run-meta',
    '#dock-poses-table',
    '#dock-pose-breakdown',
    '#dock-artifacts-bar',
    '#btn-upload-receptor',
    '#input-receptor-file',
    '#btn-upload-ligands',
    '#input-ligand-files',
    '#btn-clear-ligands',
    '#ligand-lib-badge',
    '#dropzone-files',
    '#ligand-lib-table',
    '#ligand-select-all',
    '#ligand-lib-tbody',
    '#btn-run-batch',
    '#btn-cancel-batch',
    '#batch-jobs-select',
    '#batch-progress-wrap',
    '#batch-progress-fill',
    '#batch-status-text',
    '#btn-export-csv',
    '#btn-export-xlsx',
    '#batch-results-table',
    '#batch-results-tbody',
  ];

  for (const sel of requiredSelectors) {
    assert.ok(mount.querySelector(sel), `Expected element ${sel} to exist in Tab 1 UI`);
  }

  for (const legacySel of [
    '#eng-kite3',
    '#dock-scoring-fn',
    '#score-term-vdw',
    '[data-dock-profile="custom"]',
    '#dock-exec-profile',
  ]) {
    assert.equal(mount.querySelector(legacySel), null, `Legacy fake control ${legacySel} must be removed`);
  }

  const modesInput = mount.querySelector('#dock-modes-input');
  assert.equal(modesInput.max, '500', '#dock-modes-input max must be 500');
  assert.equal(modesInput.min, '1');
  assert.equal(modesInput.value, '10');
});

test('Prep controls, external KITE Apex CLI config, blind box, diagnostics, capabilities, and 3-CNN results render end-to-end', () => {
  const extraEvents = {
    blindBoxes: [],
    exportedPockets: [],
    doctorReqs: [],
    calibrateReqs: [],
    citeReqs: [],
    licenseReqs: [],
    scoreReqs: [],
    typeRawReqs: [],
    verifyReqs: [],
    downloadedArtifacts: [],
  };
  const { mount, ui, events } = createMountedWorkbench({
    onBlindGridBox: (pad) => extraEvents.blindBoxes.push(pad),
    onExportPocketFile: (info) => extraEvents.exportedPockets.push(info),
    onApexDoctor: (req) => extraEvents.doctorReqs.push(req),
    onApexCalibrate: (req) => extraEvents.calibrateReqs.push(req),
    onApexCite: (req) => extraEvents.citeReqs.push(req),
    onApexLicenses: (req) => extraEvents.licenseReqs.push(req),
    onApexScore: (req) => extraEvents.scoreReqs.push(req),
    onApexTypeRaw: (req) => extraEvents.typeRawReqs.push(req),
    onApexVerifyScores: (req) => extraEvents.verifyReqs.push(req),
    onDownloadArtifact: (art) => extraEvents.downloadedArtifacts.push(art),
  });

  // Capabilities banner & discovered binary list
  ui.setDockingCapabilities({
    detected_cpu_cores: 16,
    kite_bin_path_env_set: false,
    resolved_kite_bin_path: 'D:\\kite\\bin\\windows\\kite.exe',
    binary_version: 'kite3-product 1.0.0-alpha.5.standalone.3',
    calibration_available: true,
    discovered_binaries: [
      { path: 'D:\\kite\\bin\\windows\\kite.exe', version: 'kite3-product 1.0.0', source: 'preferred_product_bin' },
    ],
    profiles_detail: [
      { id: 'hop', label: 'Hop', engines: ['kite3'], is_default: false },
      { id: 'cruise', label: 'Cruise', engines: ['qvina2', 'kite_ga'], is_default: true },
      { id: 'soar', label: 'Soar', engines: ['kite3', 'qvina2', 'kite_ga'], is_default: false },
      { id: 'apex', label: 'Apex', engines: ['kite3', 'qvina2', 'gnina', 'kite_ga'], is_default: false },
    ],
  });
  const capText = mount.querySelector('#dock-cap-info').textContent;
  assert.match(capText, /16 CPUs/);
  assert.match(capText, /Calib: ready/);
  assert.match(capText, /1\.0\.0-alpha\.5/);

  // Blind box & pocket file exports
  mount.querySelector('#btn-blindbox').click();
  assert.equal(extraEvents.blindBoxes.length, 1);
  mount.querySelector('#btn-export-box-json').click();
  mount.querySelector('#btn-export-config-txt').click();
  assert.equal(extraEvents.exportedPockets.length, 2);
  assert.ok(JSON.parse(extraEvents.exportedPockets[0].content).center_A);
  assert.match(extraEvents.exportedPockets[1].content, /center_x =/);

  // Prep config getters/setters and onPrepConfigChange event
  ui.setPrepConfig({
    water_retention: 'retain_bridging',
    cofactor_retention: 'retain_pocket_only',
    metal_retention: 'retain_passive',
    protonation_mode: 'acidic_ph55',
    flexible_side_chains: {
      mode: 'explicit_residues',
      residues: ['A:25', 'B:82'],
    },
    ligand: {
      strip_explicit_h: false,
      assign_partial_charges: true,
      allow_torsion_sampling: false,
    },
  });

  assert.equal(mount.querySelector('#prep-flex-residues').disabled, false);
  const prepCfg = ui.getPrepConfig();
  assert.equal(prepCfg.water_retention, 'retain_bridging');
  assert.deepEqual(prepCfg.flexible_side_chains, {
    mode: 'explicit_residues',
    residues: ['A:25', 'B:82'],
    max_residues: 4,
  });

  // Changing a prep control triggers onPrepConfigChange
  const waterSelect = mount.querySelector('#prep-water-mode');
  waterSelect.value = 'retain_all';
  waterSelect.dispatchEvent('change');
  assert.equal(events.prepChanges.length, 1);
  assert.equal(events.prepChanges[0].water_retention, 'retain_all');

  // Mode chip updates active generators cleanly
  mount.querySelector('[data-dock-profile="cruise"]').click();
  let dockCfg = ui.getDockingConfig();
  assert.equal(dockCfg.profile, 'cruise');
  assert.equal(mount.querySelector('#dock-active-generators').textContent, 'qvina2 + kite_ga');

  // Switching pipeline updates active generators display
  const pipeSel = mount.querySelector('#dock-pipeline-select');
  pipeSel.value = 'dock_native';
  pipeSel.dispatchEvent('change');
  assert.equal(mount.querySelector('#dock-active-generators').textContent, 'kite3 (physical)');
  pipeSel.value = 'dock';
  pipeSel.dispatchEvent('change');

  // setDockingConfig + getDockingSpec propagation
  ui.setDockingConfig({
    pipeline: 'dock',
    num_modes: 120,
    export_all_poses: false,
    seed: 9001,
    profile: 'soar',
    runtime: {
      resources_pct: 60,
      compute_device: 'cuda',
      use_calibration: true,
      ort_dylib_path: 'C:\\ort\\onnxruntime.dll',
    },
    execution: {
      kite_bin_path: 'D:\\kite\\bin',
      pocket_format: 'config_txt',
    },
  });

  const spec = ui.getDockingSpec();
  assert.equal(spec.complex_id, '2HYY');
  assert.equal(spec.num_modes, 120);
  assert.equal(spec.seed, 9001);
  assert.equal(spec.profile, 'soar');
  assert.equal(spec.runtime.resources_pct, 60);
  assert.equal(spec.runtime.compute_device, 'cuda');
  assert.equal(spec.runtime.use_calibration, true);
  assert.equal(spec.runtime.ort_dylib_path, 'C:\\ort\\onnxruntime.dll');
  assert.equal(spec.execution.kite_bin_path, 'D:\\kite\\bin');
  assert.equal(spec.execution.pocket_format, 'config_txt');

  // Utility & diagnostic callbacks
  mount.querySelector('#btn-apex-doctor').click();
  mount.querySelector('#btn-apex-calibrate').click();
  mount.querySelector('#btn-apex-cite').click();
  mount.querySelector('#btn-apex-licenses').click();
  assert.equal(extraEvents.doctorReqs.length, 1);
  assert.equal(extraEvents.calibrateReqs.length, 1);
  assert.equal(extraEvents.citeReqs.length, 1);
  assert.equal(extraEvents.licenseReqs.length, 1);

  ui.setApexDiagnostic('Doctor (kite doctor)', 'cnn_smoke_passed: true');
  assert.equal(mount.querySelector('#apex-diag-output').textContent, 'cnn_smoke_passed: true');

  mount.querySelector('#btn-apex-score').click();
  mount.querySelector('#btn-apex-score-ref').click();
  mount.querySelector('#btn-apex-type-raw').click();
  mount.querySelector('#btn-apex-verify-scores').click();
  assert.equal(extraEvents.scoreReqs.length, 2);
  assert.equal(extraEvents.scoreReqs[0].mode, 'score');
  assert.equal(extraEvents.scoreReqs[1].mode, 'score_reference');
  assert.equal(extraEvents.typeRawReqs.length, 1);
  assert.equal(extraEvents.verifyReqs.length, 1);

  // Clicking Run KITE Apex Docking emits full spec
  mount.querySelector('#btn-run-docking').click();
  assert.equal(events.dockRuns.length, 1);
  assert.equal(events.dockRuns[0].num_modes, 120);
  assert.equal(events.dockRuns[0].execution.kite_bin_path, 'D:\\kite\\bin');

  // Results rendering: CNN / pK / Native columns, 3-CNN sub-model pills, fallback warning, artifacts bar
  ui.setDockingResult({
    complex_id: '2HYY',
    engine_mode: 'kite-apex:soar',
    binary_version: 'kite3-product 1.0.0-alpha.5.standalone.3',
    compute_backend: 'cpu (8 CPU workers)',
    cuda_fallback_reason: 'CUDA EP not loaded',
    search_seconds: 2.4,
    cnn_seconds: 0.7,
    candidate_pool_size: 45,
    pool_counts_by_engine: { kite3: 15, qvina2: 15, kite_ga: 15 },
    poses: [
      {
        pose_id: 1,
        source_engine: 'KITE3',
        cnn_score: 0.9142,
        cnn_affinity_pk: 7.82,
        native_score: -10.85,
        affinity_kcal: -10.85,
        rmsd_lb: 0.0,
        rmsd_ub: 0.0,
        ligand_efficiency: 0.24,
        hbond_count: 3,
        model_scores: [0.91, 0.92, 0.912],
        model_affinities_pk: [7.8, 7.9, 7.76],
      },
      {
        pose_id: 2,
        source_engine: 'KITE-GA',
        cnn_score: 0.805,
        cnn_affinity_pk: 6.41,
        native_score: -9.9,
        affinity_kcal: -9.9,
        rmsd_lb: 1.2,
        rmsd_ub: 2.1,
        ligand_efficiency: 0.22,
        hbond_count: 2,
        model_scores: [0.8, 0.81, 0.805],
        model_affinities_pk: [6.4, 6.5, 6.33],
      },
    ],
    artifacts: {
      poses_sdf: 'MOCK SDF',
      results_csv: 'rank,cnn_score\n',
      run_json: '{"status":"complete"}',
    },
  });

  assert.equal(mount.querySelector('#dock-engine-badge').textContent, 'kite-apex:soar');
  assert.match(mount.querySelector('#dock-run-meta').textContent, /search 2\.40s/);
  assert.match(mount.querySelector('#dock-fallback-banner').textContent, /CUDA EP not loaded/);

  const tableHtml = mount.querySelector('#dock-poses-table').innerHTML;
  assert.ok(tableHtml.includes('>CNN<'), 'Table header must include CNN column');
  assert.ok(tableHtml.includes('0.914'), 'Pose 1 must display CNN score');
  assert.ok(tableHtml.includes('7.82'), 'Pose 1 must display pK');
  assert.ok(tableHtml.includes('>K3<'), 'Pose 1 must render K3 source badge');

  const breakdownHtml = mount.querySelector('#dock-pose-breakdown').innerHTML;
  assert.match(breakdownHtml, /dense_1_3/);
  assert.match(breakdownHtml, /PT_KD_3/);
  assert.match(breakdownHtml, /crossdock_KD_4/);

  // Download artifact pill click
  const sdfPill = mount.querySelector('[data-artifact-key="poses_sdf"]');
  assert.ok(sdfPill);
  sdfPill.click();
  assert.equal(extraEvents.downloadedArtifacts.length, 1);
  assert.equal(extraEvents.downloadedArtifacts[0].filename, 'poses.sdf');

  // Selecting pose #2 updates breakdown & emits onSelectPose
  const pose2Row = mount.querySelector('tr[data-pose-id="2"]');
  assert.ok(pose2Row);
  pose2Row.click();
  assert.equal(events.selectedPoses.length, 1);
  assert.equal(events.selectedPoses[0].pose_id, 2);
  assert.match(mount.querySelector('#dock-pose-breakdown').innerHTML, /0\.800/);
});

test('setDockingConfig preserves prep.flexible_side_chains.max_residues and execution.protocol/timeout_secs', () => {
  const { ui } = createMountedWorkbench();

  ui.setDockingConfig({
    prep: {
      flexible_side_chains: {
        max_residues: 6,
      },
    },
    execution: {
      protocol: 'kite_cli',
      timeout_secs: 45,
    },
  });

  const cfg = ui.getDockingConfig();
  assert.equal(cfg.prep.flexible_side_chains.max_residues, 6);
  assert.equal(cfg.execution.protocol, 'kite_cli');
  assert.equal(cfg.execution.timeout_secs, 45);

  const spec = ui.getDockingSpec();
  assert.equal(spec.prep.flexible_side_chains.max_residues, 6);
  assert.equal(spec.execution.protocol, 'kite_cli');
  assert.equal(spec.execution.timeout_secs, 45);
});

test('main.js window.__KITE_STUDIO__.runDocking({ profile: "hop" }) forwards hop preset instead of custom', async (t) => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevSetInterval = globalThis.setInterval;
  const activeIntervals = [];

  const mountPlaceholder = null;
  void mountPlaceholder;
  const appMount = new MockElement('div');
  appMount.id = 'app';
  const capturedSpecs = [];

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        specifier === '@kite-studio/ui/theme.css' ||
        specifier === '@kite-studio/viewer-molstar' ||
        specifier === '@kite-studio/studio-pathtracer'
      ) {
        return { shortCircuit: true, url: `kite-mock:///${specifier}` };
      }
      if (specifier === '@kite-studio/bridge') {
        const bridgeUrl = new URL('../../bridge/src/index.js', import.meta.url).href;
        return { shortCircuit: true, url: `kite-bridge-spy:///${encodeURIComponent(bridgeUrl)}` };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (url === 'kite-mock:///@kite-studio/ui/theme.css') {
        return { shortCircuit: true, format: 'module', source: 'export default "";' };
      }
      if (url === 'kite-mock:///@kite-studio/viewer-molstar') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export class MolstarViewer {
              async init() {}
              async loadPdbText() { return { ligandCentroid: [13, 22, 5.5] }; }
              async setGridBox() {}
              async applyPoseCoords() {}
              async setRepresentations() {}
              async applySceneAppearance() {}
              async setLigandSurfaceMesh() { return true; }
              async clearLigandSurfaceMesh() { return true; }
              setResidueLabels() { return 0; }
              focusLigand() { return true; }
              focusResidue() { return true; }
              highlightResidue() { return true; }
              clearHighlight() {}
              focusAtoms() { return true; }
              setMeasurementMode() {}
              setCallbacks() {}
              setMeasurements() {}
              resize() {}
              getStats() { return { fps: 60 }; }
            }
          `,
        };
      }
      if (url === 'kite-mock:///@kite-studio/studio-pathtracer') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            ${STUDIO_PATHTRACER_BLENDER_REEXPORTS}
            export const COMPLEX_CONFIGS = {
              '2HYY': { title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligandRes: 'STI' },
              '3HTB': { title: 'T4 Lysozyme L99A + 2-Propylphenol (3HTB)', ligandRes: 'JZ4' },
            };
            export const PRESET_DEFINITIONS = [
              { id: 'active-scene', label: '0. Active Scene (Exact View)' },
              { id: 'waxy-sss', label: 'Waxy SSS' },
            ];
            export class StudioEngine {
              async init() {}
              async setComplexFromPdb() {}
              async setSceneAppearance() {}
              async setPreset() {}
              setOverlayLabels() {}
              setLabelLayer() {}
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              async applyCameraSnapshot(s) { return s; }
              resize() {}
              getState() { return { stage: 'standby', complete: false }; }
              getDiagnostics() { return { gpu: null, oidn: null, deviceLostCount: 0 }; }
            }
          `,
        };
      }
      if (url.startsWith('kite-bridge-spy:///')) {
        const realHref = decodeURIComponent(url.slice('kite-bridge-spy:///'.length));
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            import * as realBridge from ${JSON.stringify(realHref)};
            export * from ${JSON.stringify(realHref)};
            export function createKiteBridge(options) {
              const b = realBridge.createKiteBridge(options);
              b.runDockingJob = async (spec, { onProgress } = {}) => {
                const norm = realBridge.normalizeDockingSpec(spec);
                realBridge.validateDockingSpecClient(norm);
                globalThis.__KITE_TEST_CAPTURED_SPECS__.push(norm);
                onProgress?.({ percent: 25, stage: 'KITE3 search', elapsed_ms: 120, detail: null });
                onProgress?.({ percent: 100, stage: 'Complete', elapsed_ms: 480, detail: null });
                return {
                  run_id: 7,
                  complex_id: norm.complex_id,
                  ligand_id: norm.ligand_id ?? null,
                  engine_mode: 'kite-apex:' + norm.profile,
                  pipeline: norm.pipeline,
                  grid_box: norm.grid_box,
                  ligand_centroid: [13, 22, 5.5],
                  profile: norm.profile,
                  compute_backend: 'cpu',
                  binary_version: 'kite3-product 1.0.0-alpha.5.standalone.3',
                  cnn_device: 'cpu',
                  active_engines: ['kite3'],
                  top1_cnn_score: 0.912,
                  top1_cnn_affinity_pk: 7.45,
                  poses: [
                    {
                      pose_id: 1,
                      source_engine: 'kite3',
                      cnn_score: 0.912,
                      cnn_affinity_pk: 7.45,
                      native_score: -10.2,
                      affinity_kcal: -10.2,
                      rmsd_lb: 0.0,
                      rmsd_ub: 0.0,
                      ligand_efficiency: 0.23,
                      hbond_count: 1,
                      coords_centered: new Array(45 * 3).fill(0),
                    },
                  ],
                };
              };
              return b;
            }
          `,
        };
      }
      return nextLoad(url, context);
    },
  });

  globalThis.__KITE_TEST_CAPTURED_SPECS__ = capturedSpecs;
  globalThis.window = {
    location: { search: '', origin: 'http://localhost:5180' },
    crossOriginIsolated: false,
    addEventListener() {},
  };
  globalThis.document = {
    getElementById(id) {
      return id === 'app' ? appMount : null;
    },
  };
  globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  globalThis.setInterval = (...args) => {
    const id = prevSetInterval(...args);
    if (id && typeof id.unref === 'function') id.unref();
    activeIntervals.push(id);
    return id;
  };

  t.after(() => {
    hooks.deregister();
    for (const id of activeIntervals) clearInterval(id);
    globalThis.setInterval = prevSetInterval;
    delete globalThis.__KITE_TEST_CAPTURED_SPECS__;
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
  });

  const mainUrl = new URL('../../../apps/shell-tauri/src/main.js', import.meta.url).href;
  await import(mainUrl);

  const deadline = Date.now() + 5000;
  while (!globalThis.window.__KITE_STUDIO__ && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 15));
  }
  assert.ok(globalThis.window.__KITE_STUDIO__, 'window.__KITE_STUDIO__ should initialize');
  assert.equal(globalThis.window.__KITE_STUDIO__.getDockingConfig().profile, 'apex');

  const result = await globalThis.window.__KITE_STUDIO__.runDocking({ profile: 'hop' });
  assert.equal(capturedSpecs.length, 1);
  const forwarded = capturedSpecs[0];
  assert.equal(forwarded.profile, 'hop');
  assert.deepEqual(forwarded.search, {
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: false,
    gnina_physics_search: false,
    kite_ga_chemplp: false,
  });
  assert.equal(result.profile, 'hop');
  assert.deepEqual(result.active_engines, ['kite3']);
});

test('Tab 1 Local Receptor & Ligand Library, Dropzone, Batch Screening, Selection, and CSV/XLSX Export callbacks work', async () => {
  const events = {
    uploadedReceptors: [],
    uploadedLigands: [],
    removedLigands: [],
    clearedCount: 0,
    batchRuns: 0,
    batchCancels: 0,
    selectedBatchLigands: [],
    exportCsvCount: 0,
    exportXlsxCount: 0,
  };

  const { mount, ui } = createMountedWorkbench({
    onUploadReceptor: (info) => events.uploadedReceptors.push(info),
    onUploadLigands: (files) => events.uploadedLigands.push(files),
    onRemoveLigand: (id) => events.removedLigands.push(id),
    onClearLigands: () => events.clearedCount++,
    onRunBatchDocking: () => events.batchRuns++,
    onCancelBatchDocking: () => events.batchCancels++,
    onSelectBatchLigand: (row) => events.selectedBatchLigands.push(row),
    onExportBatchCsv: () => events.exportCsvCount++,
    onExportBatchXlsx: () => events.exportXlsxCount++,
  });

  // Dropzone routes .cif to onUploadReceptor and .sdf to onUploadLigands
  const dropzone = mount.querySelector('#dropzone-files');
  await dropzone.listeners.get('drop')[0]({
    preventDefault() {},
    dataTransfer: {
      files: [
        { name: 'target.cif', text: async () => 'data_TARGET\n' },
        { name: 'screen.sdf', text: async () => 'Lig1\n$$$$' },
      ],
    },
  });
  assert.equal(events.uploadedReceptors.length, 1);
  assert.equal(events.uploadedReceptors[0].filename, 'target.cif');
  assert.equal(events.uploadedLigands.length, 1);
  assert.equal(events.uploadedLigands[0][0].filename, 'screen.sdf');

  // setComplexOptions updates select options and active value
  ui.setComplexOptions(
    [
      { id: '2HYY', title: '2HYY' },
      { id: 'TARGET', title: 'target.cif (MMCIF)' },
    ],
    'TARGET'
  );
  assert.equal(mount.querySelector('#complex-select').value, 'TARGET');

  // setLigandLibrary populates table, auto-selects items, updates Screen Library (N)
  ui.setLigandLibrary([
    {
      ligand_id: 'lig_1',
      name: 'HitOne',
      source_file: 'screen.sdf',
      format: 'sdf',
      heavy_atom_count: 14,
      rotatable_bonds: 3,
      molecular_weight: 210.25,
    },
    {
      ligand_id: 'lig_2',
      name: 'HitTwo',
      source_file: 'extra.mol2',
      format: 'mol2',
      heavy_atom_count: 18,
      rotatable_bonds: 5,
      molecular_weight: 265.4,
    },
  ]);

  assert.equal(mount.querySelector('#ligand-lib-badge').textContent, '2 ligands');
  assert.deepEqual(ui.getSelectedLigandIds(), ['lig_1', 'lig_2']);
  assert.equal(mount.querySelector('#btn-run-batch').textContent, 'Screen Library (2)');
  assert.equal(mount.querySelector('#btn-run-batch').disabled, false);
  assert.equal(mount.querySelector('#btn-clear-ligands').disabled, false);

  // Uncheck lig_2 -> getSelectedLigandIds returns ['lig_1'] and Screen Library (1)
  const cb2 = mount.querySelector('[data-ligand-select="lig_2"]');
  assert.ok(cb2);
  cb2.checked = false;
  cb2.dispatchEvent('change');
  assert.deepEqual(ui.getSelectedLigandIds(), ['lig_1']);
  assert.equal(mount.querySelector('#btn-run-batch').textContent, 'Screen Library (1)');

  // Remove button & Clear button callbacks
  mount.querySelector('[data-ligand-remove="lig_1"]').click();
  assert.deepEqual(events.removedLigands, ['lig_1']);
  mount.querySelector('#btn-clear-ligands').click();
  assert.equal(events.clearedCount, 1);

  // Batch busy, progress, report, row click, and exports
  mount.querySelector('#btn-run-batch').click();
  assert.equal(events.batchRuns, 1);

  ui.setBatchBusy(true);
  assert.equal(mount.querySelector('#btn-cancel-batch').disabled, false);
  mount.querySelector('#btn-cancel-batch').click();
  assert.equal(events.batchCancels, 1);

  ui.setBatchProgress({
    batch_id: 'batch_test_1',
    status: 'running',
    total_ligands: 2,
    completed_ligands: 1,
    failed_ligands: 0,
    current_ligand_name: 'HitTwo',
    elapsed_ms: 15,
  });
  assert.equal(mount.querySelector('#batch-progress-fill').style.width, '50%');
  assert.match(mount.querySelector('#batch-status-text').textContent, /1\/2/);

  ui.setBatchBusy(false);
  ui.setBatchReport({
    batch_id: 'batch_test_1',
    complex_id: 'TARGET',
    status: 'completed',
    engine_mode: 'kite-apex-static:apex',
    total_ligands: 2,
    completed_ligands: 2,
    failed_ligands: 0,
    elapsed_ms: 34,
    results: [
      {
        rank: 1,
        ligand_id: 'lig_1',
        ligand_name: 'HitOne',
        source_file: 'screen.sdf',
        format: 'sdf',
        status: 'completed',
        best_affinity_kcal: -9.45,
        best_ligand_efficiency: 0.32,
        best_hbond_count: 2,
        best_source_engine: 'KITE3',
        poses: [],
      },
      {
        rank: 2,
        ligand_id: 'lig_2',
        ligand_name: 'HitTwo',
        source_file: 'extra.mol2',
        format: 'mol2',
        status: 'completed',
        best_affinity_kcal: -8.1,
        best_ligand_efficiency: 0.25,
        best_hbond_count: 1,
        best_source_engine: 'KITE-GA',
        poses: [],
      },
    ],
  });

  assert.equal(mount.querySelector('#batch-progress-fill').style.width, '100%');
  assert.equal(mount.querySelector('#btn-export-csv').disabled, false);
  assert.equal(mount.querySelector('#btn-export-xlsx').disabled, false);

  const row2 = mount.querySelector('tr[data-batch-ligand-id="lig_2"]');
  assert.ok(row2);
  row2.click();
  assert.equal(events.selectedBatchLigands.length, 1);
  assert.equal(events.selectedBatchLigands[0].ligand_id, 'lig_2');

  mount.querySelector('#btn-export-csv').click();
  mount.querySelector('#btn-export-xlsx').click();
  assert.equal(events.exportCsvCount, 1);
  assert.equal(events.exportXlsxCount, 1);
});

test('main.js window.__KITE_STUDIO__ supports receptor/ligand upload, batch screening, and CSV/XLSX export', async (t) => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevSetInterval = globalThis.setInterval;
  const activeIntervals = [];
  const mountPlaceholder = null;
  void mountPlaceholder;
  const appMount = new MockElement('div');
  appMount.id = 'app';
  const applyPoseCalls = [];

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        specifier === '@kite-studio/ui/theme.css' ||
        specifier === '@kite-studio/viewer-molstar' ||
        specifier === '@kite-studio/studio-pathtracer'
      ) {
        return { shortCircuit: true, url: `kite-mock-batch:///${specifier}` };
      }
      if (specifier === '@kite-studio/bridge') {
        const bridgeUrl = new URL('../../bridge/src/index.js', import.meta.url).href;
        return { shortCircuit: true, url: `kite-bridge-batch-spy:///${encodeURIComponent(bridgeUrl)}` };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (url.startsWith('kite-bridge-batch-spy:///')) {
        const realHref = decodeURIComponent(url.slice('kite-bridge-batch-spy:///'.length));
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            import * as realBridge from ${JSON.stringify(realHref)};
            export * from ${JSON.stringify(realHref)};
            export function createKiteBridge(options) {
              const b = realBridge.createKiteBridge(options);
              b.runBatchDocking = async (spec, opts = {}) => {
                const norm = realBridge.normalizeBatchDockingSpec(spec);
                realBridge.validateBatchDockingSpecClient(norm);
                const report = {
                  batch_id: 'batch_mock_1',
                  complex_id: norm.complex_id,
                  status: 'completed',
                  engine_mode: 'kite-apex:' + norm.profile,
                  total_ligands: norm.ligand_ids.length,
                  completed_ligands: norm.ligand_ids.length,
                  failed_ligands: 0,
                  elapsed_ms: 15,
                  ligand_centroid: [10, 20, 30],
                  results: norm.ligand_ids.map((lid, idx) => ({
                    rank: idx + 1,
                    ligand_id: lid,
                    ligand_name: 'DemoLig',
                    source_file: 'lib.sdf',
                    format: 'sdf',
                    status: 'completed',
                    heavy_atom_count: 2,
                    rotatable_bonds: 0,
                    molecular_weight: 28.01,
                    best_affinity_kcal: -7.5,
                    best_cnn_score: 0.88,
                    best_cnn_affinity_pk: 6.9,
                    best_native_score: -7.5,
                    best_ligand_efficiency: 0.45,
                    best_hbond_count: 1,
                    best_source_engine: 'kite3',
                    pose_count: 1,
                    elapsed_ms: 10,
                    poses: [
                      {
                        pose_id: 1,
                        cnn_score: 0.88,
                        cnn_affinity_pk: 6.9,
                        native_score: -7.5,
                        affinity_kcal: -7.5,
                        rmsd_lb: 0,
                        rmsd_ub: 0,
                        ligand_efficiency: 0.45,
                        hbond_count: 1,
                        source_engine: 'kite3',
                        coords_centered: [0, 0, 0, 1.4, 0, 0],
                      },
                    ],
                  })),
                };
                b.transport._batchReports.set('batch_mock_1', report);
                opts.onProgress?.({ batch_id: 'batch_mock_1', status: 'completed', total_ligands: report.total_ligands, completed_ligands: report.completed_ligands, failed_ligands: 0 });
                return report;
              };
              return b;
            }
          `,
        };
      }
      if (url === 'kite-mock-batch:///@kite-studio/ui/theme.css') {
        return { shortCircuit: true, format: 'module', source: 'export default "";' };
      }
      if (url === 'kite-mock-batch:///@kite-studio/viewer-molstar') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export class MolstarViewer {
              async init() {}
              async loadPdbText() { return { ligandCentroid: [10, 20, 30] }; }
              async setGridBox() {}
              async applyPoseCoords(coords, centroid, topology) {
                globalThis.__KITE_BATCH_POSE_CALLS__.push({ coords, centroid, topology });
                return true;
              }
              async setRepresentations() {}
              async applySceneAppearance() {}
              async setLigandSurfaceMesh() { return true; }
              async clearLigandSurfaceMesh() { return true; }
              setResidueLabels() { return 0; }
              focusLigand() { return true; }
              focusResidue() { return true; }
              highlightResidue() { return true; }
              clearHighlight() {}
              focusAtoms() { return true; }
              setMeasurementMode() {}
              setCallbacks() {}
              setMeasurements() {}
              resize() {}
              getStats() { return { fps: 60 }; }
            }
          `,
        };
      }
      if (url === 'kite-mock-batch:///@kite-studio/studio-pathtracer') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            ${STUDIO_PATHTRACER_BLENDER_REEXPORTS}
            export const COMPLEX_CONFIGS = {
              '2HYY': { title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligandRes: 'STI' },
              '3HTB': { title: 'T4 Lysozyme L99A + 2-Propylphenol (3HTB)', ligandRes: 'JZ4' },
            };
            export const PRESET_DEFINITIONS = [
              { id: 'active-scene', label: '0. Active Scene (Exact View)' },
              { id: 'waxy-sss', label: 'Waxy SSS' },
            ];
            export class StudioEngine {
              async init() {}
              async setComplexFromPdb() {}
              async setSceneAppearance() {}
              async setPreset() {}
              setOverlayLabels() {}
              setLabelLayer() {}
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              async applyCameraSnapshot(s) { return s; }
              resize() {}
              getState() { return { stage: 'standby', complete: false }; }
              getDiagnostics() { return { gpu: null, oidn: null, deviceLostCount: 0 }; }
            }
          `,
        };
      }
      return nextLoad(url, context);
    },
  });

  globalThis.__KITE_BATCH_POSE_CALLS__ = applyPoseCalls;
  globalThis.window = {
    location: { search: '', origin: 'http://localhost:5180' },
    crossOriginIsolated: false,
    addEventListener() {},
  };
  globalThis.document = {
    getElementById(id) {
      return id === 'app' ? appMount : null;
    },
  };
  globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  globalThis.setInterval = (...args) => {
    const id = prevSetInterval(...args);
    if (id && typeof id.unref === 'function') id.unref();
    activeIntervals.push(id);
    return id;
  };

  t.after(() => {
    hooks.deregister();
    for (const id of activeIntervals) clearInterval(id);
    globalThis.setInterval = prevSetInterval;
    delete globalThis.__KITE_BATCH_POSE_CALLS__;
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
  });

  const mainUrl = new URL('../../../apps/shell-tauri/src/main.js?batch_test=1', import.meta.url).href;
  await import(mainUrl);

  const deadline = Date.now() + 5000;
  while (!globalThis.window.__KITE_STUDIO__ && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 15));
  }
  const api = globalThis.window.__KITE_STUDIO__;
  assert.ok(api, 'window.__KITE_STUDIO__ should initialize');

  await api.switchTab('docking');
  const rec = await api.uploadReceptor({
    filename: 'my_apo.pdb',
    content: [
      'ATOM      1  N   ALA A   1      10.000  20.000  30.000  1.00 20.00           N',
      'ATOM      2  CA  ALA A   1      11.200  20.500  30.200  1.00 20.00           C',
      'END',
    ].join('\n'),
  });
  assert.equal(rec.summary.id, 'MY_APO');

  const up = await api.uploadLigands([
    {
      filename: 'lib.sdf',
      content: [
        'DemoLig',
        '  KITE',
        '',
        '  2  1  0  0  0  0  0  0  0  0999 V2000',
        '    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0',
        '    1.4000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0',
        '  1  2  1  0  0  0  0',
        'M  END',
        '$$$$',
      ].join('\n'),
    },
  ]);
  assert.equal(up.added.length, 1);

  const blindBox = await api.runBlindBox(4.0);
  assert.ok(blindBox.size.every((s) => s >= 12 && s <= 200));

  const report = await api.runBatchDocking({ num_modes: 2, parallel_jobs: 2 });
  assert.equal(report.status, 'completed');
  assert.equal(report.results.length, 1);
  assert.equal(report.results[0].best_cnn_score, 0.88);
  assert.ok(applyPoseCalls.length >= 1);
  assert.ok(applyPoseCalls[applyPoseCalls.length - 1].topology?.atoms?.length === 2);

  const csv = await api.exportBatchResults('csv');
  assert.ok(csv.filename.endsWith('.csv'));
  assert.ok(new TextDecoder().decode(csv.bytes).includes('Best CNN Score'));
  const xlsx = await api.exportBatchResults('xlsx');
  assert.deepEqual(Array.from(xlsx.bytes.slice(0, 4)), [0x50, 0x4b, 0x03, 0x04]);
});

test('Tab 2 Analyze & 3D sequence strip bar, filters, hover/select sync, and visibility work end-to-end', () => {
  const events = {
    hovered: [],
    selected: [],
  };

  const { mount, ui } = createMountedWorkbench({
    onHoverSequenceResidue: (res) => events.hovered.push(res),
    onSelectSequenceResidue: (res) => events.selected.push(res),
  });

  const requiredSelectors = [
    '#sequence-strip-bar',
    '#seq-chain-select',
    '#btn-seq-pocket-only',
    '#seq-search-input',
    '#seq-status-badge',
    '#btn-seq-toggle',
    '#sequence-residues',
    '#btn-measure-off',
    '#btn-measure-dist',
    '#btn-measure-angle',
    '#btn-measure-clear',
    '#measure-pending-banner',
    '#measure-manual-row',
    '#measure-atom-a',
    '#measure-atom-b',
    '#measure-atom-c',
    '#btn-measure-add',
    '#measurements-table',
    '#measurements-tbody',
  ];
  for (const sel of requiredSelectors) {
    assert.ok(mount.querySelector(sel), `Expected element ${sel} to exist in Tab 2 UI`);
  }

  const seqBar = mount.querySelector('#sequence-strip-bar');
  assert.equal(seqBar.classList.contains('visible'), false, 'Sequence strip hidden in docking tab');

  ui.setActiveTab('analyze');
  assert.equal(seqBar.classList.contains('visible'), true, 'Sequence strip visible in analyze tab');
  ui.setActiveTab('studio');
  assert.equal(seqBar.classList.contains('visible'), false, 'Sequence strip hidden in studio tab');
  ui.setActiveTab('md');
  assert.equal(seqBar.classList.contains('visible'), false, 'Sequence strip hidden in md tab');
  ui.setActiveTab('analyze');

  const sampleReport = {
    complex_id: '2HYY',
    total_residues: 4,
    pocket_residue_count: 2,
    chains: [
      {
        chain_id: 'A',
        residue_count: 2,
        residues: [
          { chain: 'A', res_seq: 1, ins_code: '', res_name: 'PRO', code1: 'P', ss: 'coil', is_pocket: false, atom_count: 7, ca_coords: [1, 2, 3] },
          { chain: 'A', res_seq: 25, ins_code: '', res_name: 'ASP', code1: 'D', ss: 'sheet', is_pocket: true, atom_count: 8, ca_coords: [12, 22, 5] },
        ],
      },
      {
        chain_id: 'B',
        residue_count: 2,
        residues: [
          { chain: 'B', res_seq: 50, ins_code: '', res_name: 'ILE', code1: 'I', ss: 'helix', is_pocket: true, atom_count: 8, ca_coords: [14, 21, 6] },
          { chain: 'B', res_seq: 80, ins_code: '', res_name: 'THR', code1: 'T', ss: 'coil', is_pocket: false, atom_count: 7, ca_coords: [18, 25, 9] },
        ],
      },
    ],
    selectable_atoms: [
      { atom_key: 'receptor:A:25:OD1', label: 'ASP A:25.OD1', source: 'receptor', chain: 'A', res_seq: 25, res_name: 'ASP', atom_name: 'OD1', elem: 'O', coords: [12, 22, 5] },
      { atom_key: 'ligand:A:600:O29', label: 'STI A:600.O29', source: 'ligand', chain: 'A', res_seq: 600, res_name: 'STI', atom_name: 'O29', elem: 'O', coords: [14.74, 22, 5] },
      { atom_key: 'receptor:B:50:N', label: 'ILE B:50.N', source: 'receptor', chain: 'B', res_seq: 50, res_name: 'ILE', atom_name: 'N', elem: 'N', coords: [14.74, 24.5, 5] },
    ],
  };

  ui.setSequenceReport(sampleReport);
  assert.equal(mount.querySelector('#seq-status-badge').textContent, '4 res · 2 pocket');
  assert.equal(mount.querySelectorAll('.kite-seq-res').length, 4);

  const aspBtn = mount.querySelector('[data-seq-key="A:25"]');
  assert.ok(aspBtn);
  assert.ok(aspBtn.classList.contains('ss-sheet'));
  assert.ok(aspBtn.classList.contains('pocket'));

  // Hover & click sequence residue callbacks
  aspBtn.dispatchEvent('mouseenter');
  assert.equal(events.hovered.length, 1);
  assert.equal(events.hovered[0].res_seq, 25);
  assert.equal(mount.querySelector('#seq-status-badge').textContent, 'ASP A:25');
  aspBtn.dispatchEvent('mouseleave');
  assert.equal(events.hovered.length, 2);
  assert.equal(events.hovered[1], null);

  aspBtn.click();
  assert.equal(events.selected.length, 1);
  assert.equal(events.selected[0].res_name, 'ASP');
  assert.ok(aspBtn.classList.contains('active'));

  // External 3D sync via setActiveSequenceResidue
  ui.setActiveSequenceResidue('B', 50, { hovered: true });
  assert.equal(mount.querySelector('#seq-status-badge').textContent, 'ILE B:50');
  assert.ok(mount.querySelector('[data-seq-key="B:50"]').classList.contains('hovered'));
  ui.setActiveSequenceResidue(null, null, { hovered: true });
  assert.equal(mount.querySelector('#seq-status-badge').textContent, 'ASP A:25');

  // Chain filter
  const chainSelect = mount.querySelector('#seq-chain-select');
  chainSelect.value = 'B';
  chainSelect.dispatchEvent('change');
  assert.equal(mount.querySelectorAll('.kite-seq-res').length, 2);

  chainSelect.value = 'ALL';
  chainSelect.dispatchEvent('change');
  assert.equal(mount.querySelectorAll('.kite-seq-res').length, 4);

  // Pocket only filter
  mount.querySelector('#btn-seq-pocket-only').click();
  assert.equal(mount.querySelectorAll('.kite-seq-res').length, 2);

  // Search filter
  const searchInput = mount.querySelector('#seq-search-input');
  searchInput.value = 'ASP';
  searchInput.dispatchEvent('input');
  assert.equal(mount.querySelectorAll('.kite-seq-res').length, 1);
  assert.ok(mount.querySelector('[data-seq-key="A:25"]'));

  // Collapse toggle
  mount.querySelector('#btn-seq-toggle').click();
  assert.ok(seqBar.classList.contains('collapsed'));
  assert.equal(mount.querySelector('#btn-seq-toggle').textContent, 'Show');
});

test('Tab 2 Geometry Measurements mode switching, manual add, table actions, and clear callbacks work', () => {
  const events = {
    modes: [],
    manualAdds: [],
    focused: [],
    removed: [],
    cleared: 0,
  };

  const { mount, ui } = createMountedWorkbench({
    onMeasurementModeChange: (m) => events.modes.push(m),
    onAddManualMeasurement: (req) => events.manualAdds.push(req),
    onFocusMeasurement: (m) => events.focused.push(m),
    onRemoveMeasurement: (id) => events.removed.push(id),
    onClearMeasurements: () => events.cleared++,
  });

  ui.setSequenceReport({
    complex_id: '2HYY',
    total_residues: 2,
    pocket_residue_count: 1,
    chains: [
      {
        chain_id: 'A',
        residue_count: 2,
        residues: [
          { chain: 'A', res_seq: 25, ins_code: '', res_name: 'ASP', code1: 'D', ss: 'sheet', is_pocket: true, atom_count: 8 },
          { chain: 'A', res_seq: 27, ins_code: '', res_name: 'GLY', code1: 'G', ss: 'coil', is_pocket: false, atom_count: 4 },
        ],
      },
    ],
    selectable_atoms: [
      { atom_key: 'receptor:A:25:OD1', label: 'ASP A:25.OD1', source: 'receptor', chain: 'A', res_seq: 25, res_name: 'ASP', atom_name: 'OD1', elem: 'O', coords: [0, 0, 0] },
      { atom_key: 'ligand:A:600:O29', label: 'STI A:600.O29', source: 'ligand', chain: 'A', res_seq: 600, res_name: 'STI', atom_name: 'O29', elem: 'O', coords: [2.74, 0, 0] },
      { atom_key: 'receptor:A:27:CA', label: 'GLY A:27.CA', source: 'receptor', chain: 'A', res_seq: 27, res_name: 'GLY', atom_name: 'CA', elem: 'C', coords: [2.74, 2.0, 0] },
    ],
  });

  const atomC = mount.querySelector('#measure-atom-c');
  assert.equal(atomC.disabled, true);
  assert.equal(atomC.style.display, 'none');

  mount.querySelector('#btn-measure-dist').click();
  assert.deepEqual(events.modes, ['distance']);
  assert.equal(atomC.disabled, true);
  assert.equal(mount.querySelector('#measure-pending-banner').textContent, 'Select 2 atoms in 3D or pick below');

  ui.setPendingMeasurementAtoms([
    { res_name: 'ASP', chain: 'A', res_seq: 25, atom_name: 'OD1' },
  ]);
  assert.match(mount.querySelector('#measure-pending-banner').textContent, /Picked: ASP A:25\.OD1 -> select 2nd atom/);

  mount.querySelector('#btn-measure-add').click();
  assert.equal(events.manualAdds.length, 1);
  assert.equal(events.manualAdds[0].kind, 'distance');
  assert.equal(events.manualAdds[0].atomKeys.length, 2);

  mount.querySelector('#btn-measure-angle').click();
  assert.deepEqual(events.modes, ['distance', 'angle']);
  assert.equal(atomC.disabled, false);
  assert.equal(atomC.style.display, '');

  mount.querySelector('#btn-measure-add').click();
  assert.equal(events.manualAdds.length, 2);
  assert.equal(events.manualAdds[1].kind, 'angle');
  assert.equal(events.manualAdds[1].atomKeys.length, 3);

  ui.setMeasurements([
    {
      measurement_id: 'm1',
      kind: 'distance',
      value: 2.74,
      unit: 'Å',
      label: 'ASP A:25.OD1 ↔ STI A:600.O29',
      atoms: [
        { label: 'ASP A:25.OD1', source: 'receptor', chain: 'A', res_seq: 25, res_name: 'ASP', atom_name: 'OD1', elem: 'O', coords: [0, 0, 0] },
        { label: 'STI A:600.O29', source: 'ligand', chain: 'A', res_seq: 600, res_name: 'STI', atom_name: 'O29', elem: 'O', coords: [2.74, 0, 0] },
      ],
    },
    {
      measurement_id: 'm2',
      kind: 'angle',
      value: 109.5,
      unit: '°',
      label: 'ASP A:25.OD1 – STI A:600.O29 – GLY A:27.CA',
      atoms: [
        { label: 'ASP A:25.OD1', source: 'receptor', chain: 'A', res_seq: 25, res_name: 'ASP', atom_name: 'OD1', elem: 'O', coords: [0, 0, 0] },
        { label: 'STI A:600.O29', source: 'ligand', chain: 'A', res_seq: 600, res_name: 'STI', atom_name: 'O29', elem: 'O', coords: [2.74, 0, 0] },
        { label: 'GLY A:27.CA', source: 'receptor', chain: 'A', res_seq: 27, res_name: 'GLY', atom_name: 'CA', elem: 'C', coords: [2.74, 2.0, 0] },
      ],
    },
  ]);

  const tbodyHtml = mount.querySelector('#measurements-tbody').innerHTML;
  assert.ok(tbodyHtml.includes('2.74 Å'));
  assert.ok(tbodyHtml.includes('109.5°'));

  mount.querySelector('[data-measure-focus="m1"]').click();
  assert.equal(events.focused.length, 1);
  assert.equal(events.focused[0].measurement_id, 'm1');

  mount.querySelector('[data-measure-remove="m1"]').click();
  assert.deepEqual(events.removed, ['m1']);

  mount.querySelector('#btn-measure-clear').click();
  assert.equal(events.cleared, 1);
});

test('main.js window.__KITE_STUDIO__ integrates getSequence, setMeasurementMode, measureGeometry, focusSequenceResidue, and clearMeasurements', async (t) => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevSetInterval = globalThis.setInterval;
  const activeIntervals = [];
  const mountPlaceholder = null;
  void mountPlaceholder;
  const appMount = new MockElement('div');
  appMount.id = 'app';
  const molstarEvents = {
    modes: [],
    measurements: [],
    focusedResidues: [],
    residueLabels: [],
    studioScenes: [],
    studioOverlays: [],
    callbacks: null,
  };

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        specifier === '@kite-studio/ui/theme.css' ||
        specifier === '@kite-studio/viewer-molstar' ||
        specifier === '@kite-studio/studio-pathtracer'
      ) {
        return { shortCircuit: true, url: `kite-mock-analyze:///${specifier}` };
      }
      if (specifier === '@kite-studio/bridge') {
        const bridgeUrl = new URL('../../bridge/src/index.js', import.meta.url).href;
        return { shortCircuit: true, url: `kite-bridge-analyze:///${encodeURIComponent(bridgeUrl)}` };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (url === 'kite-mock-analyze:///@kite-studio/ui/theme.css') {
        return { shortCircuit: true, format: 'module', source: 'export default "";' };
      }
      if (url === 'kite-mock-analyze:///@kite-studio/viewer-molstar') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export class MolstarViewer {
              async init() {}
              async loadPdbText() { return { ligandCentroid: [10, 20, 30] }; }
              async setGridBox() {}
              async applyPoseCoords() {}
              async setRepresentations(r) {
                globalThis.__KITE_ANALYZE_EVENTS__.repCalls = globalThis.__KITE_ANALYZE_EVENTS__.repCalls || [];
                globalThis.__KITE_ANALYZE_EVENTS__.repCalls.push(r);
                return r;
              }
              async applySceneAppearance(a) {
                globalThis.__KITE_ANALYZE_EVENTS__.molstarAppearances = globalThis.__KITE_ANALYZE_EVENTS__.molstarAppearances || [];
                globalThis.__KITE_ANALYZE_EVENTS__.molstarAppearances.push(a);
                return true;
              }
              setResidueLabels(labels, cfg) {
                globalThis.__KITE_ANALYZE_EVENTS__.residueLabels.push({ labels, cfg });
                return labels.length;
              }
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              focusLigand() { return true; }
              focusResidue(chain, resSeq) {
                globalThis.__KITE_ANALYZE_EVENTS__.focusedResidues.push({ chain, resSeq });
                return true;
              }
              highlightResidue() { return true; }
              clearHighlight() {}
              focusAtoms() { return true; }
              setMeasurementMode(mode) { globalThis.__KITE_ANALYZE_EVENTS__.modes.push(mode); }
              setCallbacks(cbs) { globalThis.__KITE_ANALYZE_EVENTS__.callbacks = cbs; }
              setMeasurements(list) { globalThis.__KITE_ANALYZE_EVENTS__.measurements.push(list); }
              resize() {}
              getStats() { return { fps: 60 }; }
            }
          `,
        };
      }
      if (url === 'kite-mock-analyze:///@kite-studio/studio-pathtracer') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            ${STUDIO_PATHTRACER_BLENDER_REEXPORTS}
            export const COMPLEX_CONFIGS = {
              '2HYY': { title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligandRes: 'STI' },
            };
            export const PRESET_DEFINITIONS = [
              { id: 'active-scene', label: '0. Active Scene (Exact View)' },
              { id: 'waxy-sss', label: 'Waxy SSS' },
            ];
            export class StudioEngine {
              async init({ labelLayer } = {}) {
                globalThis.__KITE_ANALYZE_EVENTS__.studioLabelLayer = labelLayer;
              }
              async setComplexFromPdb(id, payload, opts) {
                globalThis.__KITE_ANALYZE_EVENTS__.studioScenes.push({ id, opts });
              }
              async setSceneAppearance(app) {
                globalThis.__KITE_ANALYZE_EVENTS__.studioScenes.push({ setAppearance: app });
              }
              async setPreset() {}
              setOverlayLabels(spec) {
                globalThis.__KITE_ANALYZE_EVENTS__.studioOverlays.push(spec);
              }
              setLabelLayer() {}
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              async applyCameraSnapshot(s) { return s; }
              getLigandCentroid() { return [0, 0, 0]; }
              resize() {}
              getState() { return { stage: 'standby', complete: false }; }
              getDiagnostics() { return { gpu: null, oidn: null, deviceLostCount: 0 }; }
            }
          `,
        };
      }
      if (url.startsWith('kite-bridge-analyze:///')) {
        const realHref = decodeURIComponent(url.slice('kite-bridge-analyze:///'.length));
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            import * as realBridge from ${JSON.stringify(realHref)};
            export * from ${JSON.stringify(realHref)};
            export function createKiteBridge(options) {
              const b = realBridge.createKiteBridge(options);
              if (typeof b.getComplexSequence !== 'function') {
                b.getComplexSequence = async (id) => ({
                  complex_id: id,
                  total_residues: 2,
                  pocket_residue_count: 1,
                  chains: [{
                    chain_id: 'A',
                    residue_count: 2,
                    residues: [
                      { chain: 'A', res_seq: 25, ins_code: '', res_name: 'ASP', code1: 'D', ss: 'sheet', is_pocket: true, atom_count: 8, ca_coords: [1, 2, 3] },
                      { chain: 'A', res_seq: 26, ins_code: '', res_name: 'THR', code1: 'T', ss: 'coil', is_pocket: false, atom_count: 7, ca_coords: [4, 5, 6] },
                    ],
                  }],
                  selectable_atoms: [
                    { atom_key: 'receptor:A:25:OD1', label: 'ASP A:25.OD1', source: 'receptor', chain: 'A', res_seq: 25, res_name: 'ASP', atom_name: 'OD1', elem: 'O', coords: [0, 0, 0] },
                    { atom_key: 'receptor:A:26:OG1', label: 'THR A:26.OG1', source: 'receptor', chain: 'A', res_seq: 26, res_name: 'THR', atom_name: 'OG1', elem: 'O', coords: [3.0, 0, 0] },
                  ],
                });
              }
              if (typeof b.measureGeometry !== 'function') {
                let seq = 1;
                b.measureGeometry = async (req) => ({
                  measurement_id: 'm_' + (seq++),
                  kind: req.kind,
                  value: req.kind === 'angle' ? 90.0 : 3.0,
                  unit: req.kind === 'angle' ? '°' : 'Å',
                  label: (req.atoms || []).map((a) => a.res_name + ' ' + a.chain + ':' + a.res_seq + '.' + a.atom_name).join(' ↔ '),
                  atoms: (req.atoms || []).map((a) => ({ ...a, label: a.atom_name, elem: 'C', coords: a.coords_override || [0, 0, 0] })),
                });
              }
              return b;
            }
          `,
        };
      }
      return nextLoad(url, context);
    },
  });

  globalThis.__KITE_ANALYZE_EVENTS__ = molstarEvents;
  globalThis.window = {
    location: { search: '', origin: 'http://localhost:5180' },
    crossOriginIsolated: false,
    addEventListener() {},
  };
  globalThis.document = {
    getElementById(id) {
      return id === 'app' ? appMount : null;
    },
  };
  globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  globalThis.setInterval = (...args) => {
    const id = prevSetInterval(...args);
    if (id && typeof id.unref === 'function') id.unref();
    activeIntervals.push(id);
    return id;
  };

  t.after(() => {
    hooks.deregister();
    for (const id of activeIntervals) clearInterval(id);
    globalThis.setInterval = prevSetInterval;
    delete globalThis.__KITE_ANALYZE_EVENTS__;
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
  });

  const mainUrl = new URL('../../../apps/shell-tauri/src/main.js?analyze_test=1', import.meta.url).href;
  await import(mainUrl);

  const deadline = Date.now() + 5000;
  while (!globalThis.window.__KITE_STUDIO__ && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 15));
  }
  const api = globalThis.window.__KITE_STUDIO__;
  assert.ok(api, 'window.__KITE_STUDIO__ should initialize');

  await api.switchTab('analyze');
  const seq = api.getSequence();
  assert.ok(seq && Array.isArray(seq.chains) && seq.chains.length > 0, 'getSequence returns extracted sequence');

  api.focusSequenceResidue(seq.chains[0].chain_id, seq.chains[0].residues[0].res_seq);
  assert.equal(molstarEvents.focusedResidues.length, 1);

  assert.equal(api.setMeasurementMode('distance'), 'distance');
  assert.ok(molstarEvents.modes.includes('distance'));

  // Simulate 2-atom pick from Mol* 3D callbacks
  await molstarEvents.callbacks.onPickAtom({
    source: 'receptor',
    chain: 'A',
    resSeq: 25,
    resName: 'ASP',
    atomName: 'OD1',
    coords: [0, 0, 0],
  });
  await molstarEvents.callbacks.onPickAtom({
    source: 'receptor',
    chain: 'A',
    resSeq: 26,
    resName: 'THR',
    atomName: 'OG1',
    coords: [3, 0, 0],
  });
  assert.ok(api.getMeasurements().length >= 1, '3D atom picks create measurement');

  const manualRes = await api.measureGeometry({
    kind: 'distance',
    atoms: [
      { source: 'receptor', chain: 'A', res_seq: 25, atom_name: 'OD1', res_name: 'ASP', coords_override: [0, 0, 0] },
      { source: 'receptor', chain: 'A', res_seq: 26, atom_name: 'OG1', res_name: 'THR', coords_override: [3, 0, 0] },
    ],
  });
  assert.ok(manualRes && manualRes.measurement_id);
  assert.ok(api.getMeasurements().length >= 2);

  api.clearMeasurements();
  assert.equal(api.getMeasurements().length, 0);

  // Residue labeling (default Met318-style on real 2HYY pocket), view shortcut (Pocket Focus), and WYSIWYG Studio handoff
  api.setResidueLabelConfig({ scope: 'pocket' });
  const pocketLabelTexts = api.getResidueLabels().map((l) => l.text);
  assert.ok(pocketLabelTexts.length > 0 && pocketLabelTexts.includes('Met318'));
  assert.ok(pocketLabelTexts.every((t) => /^[A-Z][a-z]{2}-?\d+$/.test(t)));
  assert.ok(molstarEvents.residueLabels.some((r) => r.labels.some((l) => l.text === 'Met318')));
  api.setResidueLabelConfig({ format: 'code1_num' });
  const shortLabelTexts = api.getResidueLabels().map((l) => l.text);
  assert.ok(shortLabelTexts.includes('M318'));
  assert.ok(shortLabelTexts.every((t) => /^[A-Z]-?\d+$/.test(t)));

  await api.applyViewShortcut('pocket-focus');
  const pocketState = api.getSceneAppearance();
  assert.equal(pocketState.components.cartoon.visible, false);
  assert.equal(pocketState.components.surface.visible, false);
  assert.equal(pocketState.components.pocket.visible, true);
  assert.equal(pocketState.components.ligand.visible, true);
  assert.equal(pocketState.components.hbonds.visible, true);

  await api.setSceneAppearance({
    ...pocketState,
    background: 'white',
    components: {
      ...pocketState.components,
      pocket: { ...pocketState.components.pocket, material: 'brushed-metal', roughness: 0.25 },
    },
  });
  await api.sendToStudio();
  assert.ok(molstarEvents.studioScenes.length >= 1);
  const lastStudioOpts = molstarEvents.studioScenes[0]?.opts;
  assert.equal(lastStudioOpts.sceneAppearance.components.cartoon.visible, false);
  assert.equal(lastStudioOpts.sceneAppearance.components.pocket.material, 'brushed-metal');
  assert.ok(molstarEvents.studioOverlays.some((o) => o.residueLabels?.some((l) => l.text === 'M318')));

  const exported2dSvg = api.exportDiagram2dSvg();
  assert.ok(exported2dSvg.includes('<svg ') && exported2dSvg.includes('Dist: Å'));
  assert.ok(!exported2dSvg.includes('kite-d2-leg-filter'), 'window.__KITE_STUDIO__.exportDiagram2dSvg strips interactive legend buttons');
});

test('Tab 2 Residue Labels controls, view shortcuts, and Tab 3 Per-Component Textures UI emit synchronized state', () => {
  const events = {
    viewShortcuts: [],
    labelConfigs: [],
    appearances: [],
    presets: [],
  };

  const { mount, ui } = createMountedWorkbench({
    presets: [
      { id: 'active-scene', label: '0. Active Scene (Exact View)' },
      { id: 'waxy-sss', label: '3. Waxy Organic SSS + Gold Metal' },
    ],
    initialPreset: 'active-scene',
    onViewShortcut: (id) => events.viewShortcuts.push(id),
    onResidueLabelConfigChange: (cfg) => events.labelConfigs.push(cfg),
    onSceneAppearanceChange: (app) => events.appearances.push(app),
    onPresetChange: (p, opts) => events.presets.push({ p, opts }),
  });

  // Tab 2: Quick views & 6 component toggles
  assert.ok(mount.querySelector('#btn-view-pocket-focus'));
  assert.ok(mount.querySelector('#rep-ligand'));
  assert.ok(mount.querySelector('#rep-hbonds'));
  assert.ok(mount.querySelector('#rep-metals'));
  mount.querySelector('#btn-view-pocket-focus').click();
  assert.deepEqual(events.viewShortcuts, ['pocket-focus']);

  // Tab 2: Residue Labels UI (default title3_num = Asp18, custom template toggle, pinning)
  assert.equal(mount.querySelector('#res-label-format').value, 'title3_num');
  assert.equal(mount.querySelector('#res-label-custom-wrap').style.display, 'none');
  mount.querySelector('#btn-rlabel-pocket').click();
  assert.equal(events.labelConfigs.at(-1).scope, 'pocket');

  mount.querySelector('#res-label-format').value = 'custom';
  mount.querySelector('#res-label-format').dispatchEvent('change');
  assert.equal(mount.querySelector('#res-label-custom-wrap').style.display, 'block');

  // Pin active residue from sequence strip
  ui.setSequenceReport({
    chains: [{
      chain_id: 'A',
      residue_count: 1,
      residues: [{ chain: 'A', res_seq: 18, ins_code: '', res_name: 'ASP', code1: 'D', ss: 'coil', is_pocket: true, ca_coords: [1, 2, 3] }],
    }],
    selectable_atoms: [],
  });
  mount.querySelector('[data-seq-key="A:18"]').click();
  mount.querySelector('#btn-rlabel-pin-selected').click();
  assert.deepEqual(events.labelConfigs.at(-1).pinnedKeys, ['A:18']);

  // Tab 3: Per-component material ("doku") selector, Tune panel sliders, and preset override flag
  const matSel = mount.querySelector('[data-comp-mat="ligand"]');
  assert.ok(matSel);
  assert.equal(matSel.querySelectorAll('option').length, 12);
  matSel.value = 'frosted-glass';
  matSel.dispatchEvent('change');
  assert.equal(events.appearances.at(-1).components.ligand.material, 'frosted-glass');
  assert.equal(mount.querySelector('#comp-tune-title').textContent.includes('Ligand'), true);

  mount.querySelector('#comp-tune-roughness').value = '0.12';
  mount.querySelector('#comp-tune-roughness').dispatchEvent('change');
  assert.equal(events.appearances.at(-1).components.ligand.roughness, 0.12);

  // Toggling surface visibility in Tab 3 mirrors Tab 2 surface chip
  const surfVis = mount.querySelector('[data-comp-vis="surface"]');
  surfVis.checked = true;
  surfVis.dispatchEvent('change');
  assert.equal(mount.querySelector('#rep-surface').classList.contains('active'), true);

  // Clicking preset without override passes applyVisibility: false
  mount.querySelector('[data-preset="waxy-sss"]').click();
  assert.deepEqual(events.presets.at(-1), { p: 'waxy-sss', opts: { applyVisibility: false } });

  // Changing top Lighting stays pinned when switching contextual material sub-presets inside Tune
  const lightSel = mount.querySelector('#studio-lighting-select');
  const tuneSubSel = mount.querySelector('#comp-tune-subpreset-select');
  assert.ok(lightSel && tuneSubSel);
  lightSel.value = 'sculpted-studio';
  lightSel.dispatchEvent('change');
  assert.equal(events.appearances.at(-1).lighting, 'sculpted-studio');

  // Tuning Protein Cartoon (Satin Studio) shows 6 real-world Satin finishes & preserves Chain palette when Apply tint is unchecked
  mount.querySelector('[data-comp-tune="cartoon"]').click();
  assert.equal(mount.querySelector('#comp-tune-title').textContent.includes('Satin Studio'), true);
  assert.equal(mount.querySelectorAll('#comp-tune-subpreset-chips [data-mat-subpreset]').length, 6);
  assert.equal(mount.querySelector('#comp-tune-apply-color').checked, false);
  const prevCartoonColor = events.appearances.at(-1).components.cartoon.color;
  mount.querySelector('#comp-tune-subpreset-chips [data-mat-subpreset="silk-ribbon-satin"]').click();
  assert.equal(events.appearances.at(-1).components.cartoon.subPresetId, 'silk-ribbon-satin');
  assert.equal(events.appearances.at(-1).components.cartoon.color, prevCartoonColor);
  assert.equal(events.appearances.at(-1).lighting, 'sculpted-studio');
  assert.equal(lightSel.value, 'sculpted-studio');

  // Tuning Molecular Surface (Organic Waxy SSS) shows all 10 SSS presets directly in Tune & preserves Lighting
  mount.querySelector('[data-comp-tune="surface"]').click();
  assert.equal(mount.querySelector('#comp-tune-title').textContent.includes('Organic Waxy SSS'), true);
  assert.equal(mount.querySelectorAll('#comp-tune-subpreset-chips [data-mat-subpreset]').length, 10);
  assert.equal(mount.querySelector('#comp-tune-apply-color').checked, true);
  tuneSubSel.value = 'translucent-honey-gel';
  tuneSubSel.dispatchEvent('change');
  assert.equal(events.appearances.at(-1).sssPresetId, 'translucent-honey-gel');
  assert.equal(events.appearances.at(-1).components.surface.subPresetId, 'translucent-honey-gel');
  assert.equal(events.appearances.at(-1).lighting, 'sculpted-studio');
  assert.equal(lightSel.value, 'sculpted-studio');

  mount.querySelector('#comp-tune-subpreset-chips [data-mat-subpreset="glazed-ivory-porcelain"]').click();
  assert.equal(events.appearances.at(-1).sssPresetId, 'glazed-ivory-porcelain');
  assert.equal(events.appearances.at(-1).lighting, 'sculpted-studio');
  assert.equal(lightSel.value, 'sculpted-studio');

  // Shadow Strength slider updates shadowStrength and disables when Cast Shadows is unchecked
  const shadowSlider = mount.querySelector('#studio-shadow-strength');
  const shadowCb = mount.querySelector('#studio-cast-shadows');
  assert.ok(shadowSlider && shadowCb);
  shadowSlider.value = '0.85';
  shadowSlider.dispatchEvent('change');
  assert.equal(events.appearances.at(-1).shadowStrength, 0.85);
  assert.equal(mount.querySelector('#studio-shadow-strength-val').textContent, '85%');
  shadowCb.checked = false;
  shadowCb.dispatchEvent('change');
  assert.equal(shadowSlider.disabled, true);
  shadowCb.checked = true;
  shadowCb.dispatchEvent('change');
  assert.equal(shadowSlider.disabled, false);

  // Glass material exposes IOR + Glass Optics (Fresnel Falloff, Transmission, Volume/Thin-Wall, Dispersion) inside Tune
  const surfMatSel = mount.querySelector('[data-comp-mat="surface"]');
  surfMatSel.value = 'frosted-glass';
  surfMatSel.dispatchEvent('change');
  const iorField = mount.querySelector('#comp-tune-ior-field');
  const iorSlider = mount.querySelector('#comp-tune-ior');
  const glassOpticsBox = mount.querySelector('#comp-tune-glass-optics');
  assert.equal(iorField.style.display, 'flex');
  assert.equal(glassOpticsBox.style.display, 'block');
  mount.querySelector('#comp-tune-subpreset-chips [data-mat-subpreset="optical-ice-crystal"]').click();
  assert.equal(events.appearances.at(-1).components.surface.roughness, 0.02);
  assert.equal(events.appearances.at(-1).components.surface.opacity, 1.0);
  assert.equal(events.appearances.at(-1).components.surface.materialProfile.ior, 1.31);
  const fresnelSlider = mount.querySelector('#comp-tune-fresnel');
  fresnelSlider.value = '0.94';
  fresnelSlider.dispatchEvent('change');
  assert.equal(events.appearances.at(-1).components.surface.materialProfile.fresnelFalloff, 0.94);
  iorSlider.value = '1.80';
  iorSlider.dispatchEvent('change');
  assert.equal(events.appearances.at(-1).components.surface.materialProfile.ior, 1.8);
});

test('Tab 2 2D Pocket Diagram V1 renders flat 2D chemistry, Off/Polar/All, layers, 85 mm, and contact pinning', () => {
  const events = {
    selectedResidues: [],
    themes: [],
    contactClicks: [],
    waterClicks: [],
  };
  const { mount, ui } = createMountedWorkbench({
    onSelectSequenceResidue: (res) => events.selectedResidues.push(res),
    onDiagram2dThemeChange: (themeId) => events.themes.push(themeId),
    onDiagram2dContactClick: (c) => events.contactClicks.push(c),
    onDiagram2dWaterClick: (w) => events.waterClicks.push(w),
  });

  const sampleReport = {
    complex_id: '2HYY',
    ligand_res: 'STI',
    ligand_name: 'Imatinib',
    total_estimated_dg_kcal: -11.4,
    ligand_bounds: [-2.0, -1.5, 2.0, 1.5],
    diagram_bounds: [-6.0, -5.0, 6.0, 5.0],
    ligand_atoms: [
      { index: 0, atom_name: 'C1', elem: 'C', label: '', x: -1.0, y: 0.0, z_depth: 0.1, formal_charge: 0, solvent_exposure: 0.1, in_ring: true, is_aromatic: true, degree: 2 },
      { index: 1, atom_name: 'O2', elem: 'O', label: 'OH', x: 1.2, y: 0.1, z_depth: 0.0, formal_charge: 0, solvent_exposure: 0.68, in_ring: false, is_aromatic: false, degree: 1 },
    ],
    ligand_bonds: [
      { a: 0, b: 1, order: 'single', in_ring: false, is_wedge: false },
    ],
    ligand_rings: [],
    residues: [
      {
        key: 'A:25', chain: 'A', res_seq: 25, ins_code: '', res_name: 'ASP', code1: 'D',
        res_class: 'acidic', is_backbone_contact: false,
        ca_x: 3.8, ca_y: 2.2, tip_x: 2.5, tip_y: 1.1,
        tip_label: 'O', tip_elem: 'O', tip_charge: -1, angle_rad: 0.45,
        estimated_dg_kcal: -3.2, min_distance_angstrom: 2.74,
      },
      {
        key: 'B:50', chain: 'B', res_seq: 50, ins_code: '', res_name: 'ILE', code1: 'I',
        res_class: 'hydrophobic', is_backbone_contact: false,
        ca_x: -3.8, ca_y: -2.0, tip_x: -2.5, tip_y: -1.1,
        tip_label: 'C', tip_elem: 'C', tip_charge: 0, angle_rad: -2.6,
        estimated_dg_kcal: -1.2, min_distance_angstrom: 3.62,
      },
    ],
    contacts: [
      {
        id: 'hb_0', kind: 'hydrogen_bond', residue_key: 'A:25', chain: 'A', res_seq: 25,
        res_name: 'ASP', protein_atom: 'OD1', ligand_atom: 'O2', ligand_atom_index: 1,
        ligand_ring_index: null, target_x: 1.2, target_y: 0.1, donor_is_ligand: true,
        distance_angstrom: 2.74, estimated_dg_kcal: -3.2,
        protein_coords_3d: [1.0, 2.0, 3.0], ligand_coords_3d: [0.2, 0.4, 0.6],
      },
      {
        id: 'hy_0', kind: 'hydrophobic', residue_key: 'B:50', chain: 'B', res_seq: 50,
        res_name: 'ILE', protein_atom: 'CD1', ligand_atom: 'C1', ligand_atom_index: 0,
        ligand_ring_index: null, target_x: -1.0, target_y: 0.0, donor_is_ligand: null,
        distance_angstrom: 3.62, estimated_dg_kcal: -1.2,
        protein_coords_3d: [-1.0, -2.0, -3.0], ligand_coords_3d: [-0.2, -0.4, -0.6],
      },
    ],
    ribbon_segments: [
      { chain: 'A', chain_index: 0, residue_keys: ['A:25'], start_res_seq: 25, end_res_seq: 25 },
      { chain: 'B', chain_index: 1, residue_keys: ['B:50'], start_res_seq: 50, end_res_seq: 50 },
    ],
    sequence_gaps: [],
    residue_links: [
      {
        id: 'rl_sb_0',
        kind: 'salt_bridge',
        from_residue_key: 'A:25',
        to_residue_key: 'B:50',
        from_atom: 'OD2',
        to_atom: 'CD1',
        distance_angstrom: 2.82,
        is_backbone: false,
      },
    ],
    hidden_partner_count: 5,
    water_bridges: [
      {
        key: 'B:308',
        chain: 'B',
        res_seq: 308,
        x: 0.5,
        y: 2.9,
        angle_rad: 1.4,
        ligand_contacts: [
          { ligand_atom: 'O2', ligand_atom_index: 1, target_x: 1.2, target_y: 0.1, distance_angstrom: 2.68 },
        ],
        protein_contacts: [],
        coords_3d: [0.4, 2.0, -1.1],
      },
    ],
  };

  ui.setDiagram2dReport(sampleReport);
  assert.equal(mount.querySelector('#diagram-2d-badge').textContent, '2 res (+5) · Contact Score 11.4');
  assert.equal(mount.querySelector('.kite-d2-dist-btn[data-d2-dist="off"]').textContent, 'Off');
  assert.equal(mount.querySelector('.kite-d2-dist-btn[data-d2-dist="polar"]').textContent, 'Polar');
  assert.equal(mount.querySelector('.kite-d2-dist-btn[data-d2-dist="all"]').textContent, 'All');
  assert.equal(mount.querySelector('#diagram-2d-layers-menu summary').textContent, 'Layers ▾');
  assert.ok(mount.innerHTML.includes('Backbone ribbon') && mount.innerHTML.includes('Pocket links') && mount.innerHTML.includes('Solvent halo'));
  const sideHost = mount.querySelector('#diagram-2d-host');
  assert.ok(sideHost.innerHTML.includes('kd2-side-lc'));
  assert.ok(sideHost.innerHTML.includes('Asp25 (A)'));
  assert.ok(sideHost.innerHTML.includes('>2.7<'), 'Default Polar mode renders frameless 1-decimal distance');
  assert.ok(!sideHost.innerHTML.includes('>3.6<'), 'Default Polar mode hides vdW distance');
  assert.ok(!sideHost.innerHTML.includes('kite-d2-reslink"'), 'Pocket links hidden by default');
  assert.ok(sideHost.innerHTML.includes('kite-d2-water-node'), 'Bridging water rendered by default');

  // Switch across all 5 Nature/Cell themes
  for (const themeId of ['cell-botanical', 'science-powder', 'goodsell-ink', 'okabe-ito', 'nature-mineral']) {
    const btn = mount.querySelector(`.kite-d2-theme-btn[data-d2-theme="${themeId}"]`);
    assert.ok(btn, `Expected theme button ${themeId}`);
    btn.click();
    assert.equal(ui.getDiagram2dTheme(), themeId);
    assert.equal(events.themes.at(-1), themeId);
  }
  assert.equal(mount.querySelector('#diagram-2d-host').innerHTML.includes('#ffffff'), true);

  // Sync label format (Asp25 (A) -> ASP25 (A))
  const resFmt = mount.querySelector('#res-label-format');
  resFmt.value = 'upper3_num';
  resFmt.dispatchEvent('change');
  assert.ok(mount.querySelector('#diagram-2d-host').innerHTML.includes('ASP25 (A)'));

  // Distance switcher: Off hides >2.7<, then clicking a contact edge pins it & emits 3D focus callback
  mount.querySelector('.kite-d2-dist-btn[data-d2-dist="off"]').click();
  assert.ok(!mount.querySelector('#diagram-2d-host').innerHTML.includes('>2.7<'));
  const hbContact = mount.querySelector('#diagram-2d-host .kite-d2-contact');
  assert.ok(hbContact);
  hbContact.click();
  assert.equal(events.contactClicks.length, 1);
  assert.deepEqual(events.contactClicks[0].proteinCoords3d, [1, 2, 3]);
  assert.deepEqual(events.contactClicks[0].ligandCoords3d, [0.2, 0.4, 0.6]);
  assert.ok(mount.querySelector('#diagram-2d-host').innerHTML.includes('>2.7<'), 'Clicked contact stays pinned in off mode');

  // Layer checkboxes & 85 mm preview toggle
  const layerLinksChk = mount.querySelector('#diagram-2d-layer-links');
  layerLinksChk.checked = true;
  layerLinksChk.dispatchEvent('change');
  assert.ok(mount.querySelector('#diagram-2d-host').innerHTML.includes('kite-d2-reslink"'));

  const layerSolventChk = mount.querySelector('#diagram-2d-layer-solvent');
  layerSolventChk.checked = true;
  layerSolventChk.dispatchEvent('change');
  assert.ok(mount.querySelector('#diagram-2d-host').innerHTML.includes('data-itype="solvent"'));

  const layerRibbonChk = mount.querySelector('#diagram-2d-layer-ribbon');
  layerRibbonChk.checked = false;
  layerRibbonChk.dispatchEvent('change');
  assert.equal(mount.querySelector('#diagram-2d-dock-layer-ribbon').checked, false);

  mount.querySelector('#btn-diagram-2d-print85').click();
  assert.equal(mount.querySelector('#diagram-2d-host').classList.contains('is-print-85mm'), true);

  // Export SVG strips interactive legend class
  const exportSvg = ui.getDiagram2dSvg('kd2-export', { isExport: true });
  assert.ok(exportSvg.includes('kd2-export-lc'));
  assert.ok(!exportSvg.includes('kite-d2-leg-filter'));

  // Expand 2D dock & verify distinct SVG gradient prefix (`kd2-dock-lc` vs `kd2-side-lc`)
  assert.equal(mount.querySelector('#diagram-2d-dock').style.display, 'none');
  mount.querySelector('#btn-diagram-2d-expand').click();
  assert.equal(mount.querySelector('#diagram-2d-dock').style.display, 'flex');
  assert.ok(mount.querySelector('#diagram-2d-dock-host').innerHTML.includes('kd2-dock-lc'));
  assert.ok(!mount.querySelector('#diagram-2d-dock-host').innerHTML.includes('kd2-side-lc'));

  // Click water node & residue node inside expanded 2D dock -> emits Mol* focus callbacks
  const wNode = mount.querySelector('#diagram-2d-dock-host .kite-d2-water-node');
  assert.ok(wNode);
  wNode.click();
  assert.equal(events.waterClicks.length, 1);

  const resNode = mount.querySelector('#diagram-2d-dock-host .kite-d2-res-node');
  assert.ok(resNode);
  resNode.click();
  assert.deepEqual(events.selectedResidues.at(-1), {
    chain: 'A',
    res_seq: 25,
    res_name: 'ASP',
  });
});

test('Tab 2 Structural Alignment (Superpose) card renders controls, metrics, sorted residue pairs, style toggles, and export callbacks', () => {
  const events = {
    runs: [],
    cleared: 0,
    exported: 0,
    styles: [],
    focusedPairs: [],
  };
  const { mount, ui } = createMountedWorkbench({
    initialComplex: '3HTB',
    initialTab: 'analyze',
    complexes: [
      { id: '3HTB', title: 'T4 Lysozyme (3HTB)' },
      { id: '2HYY', title: 'Human ABL1 Kinase (2HYY)' },
    ],
    onRunSuperpose: (req) => events.runs.push(req),
    onClearSuperpose: () => { events.cleared += 1; },
    onSuperposeStyleChange: (st) => events.styles.push(st),
    onExportAlignedPdb: () => { events.exported += 1; },
    onFocusSuperposePair: (pair) => events.focusedPairs.push(pair),
  });

  assert.equal(mount.querySelector('#superpose-ref-label').textContent, '3HTB');
  assert.equal(mount.querySelector('#superpose-mobile-select').value, '2HYY');

  mount.querySelector('#superpose-mode-select').value = 'pocket_5a';
  mount.querySelector('#superpose-ref-chain').value = 'A';
  mount.querySelector('#superpose-mob-chain').value = 'B';
  mount.querySelector('#superpose-prune-cutoff').value = '2.5';
  mount.querySelector('#btn-superpose-run').click();

  assert.equal(events.runs.length, 1);
  assert.deepEqual(events.runs[0], {
    reference_id: '3HTB',
    mobile_id: '2HYY',
    reference_chain: 'A',
    mobile_chain: 'B',
    mode: 'pocket_5a',
    iterative_prune: true,
    prune_cutoff_angstrom: 2.5,
  });

  ui.setSuperposeResult({
    reference_id: '3HTB',
    mobile_id: '2HYY',
    reference_chain: 'A',
    mobile_chain: 'B',
    mode: 'pocket_5a',
    rmsd_angstrom: 1.42,
    all_pairs_rmsd_angstrom: 2.15,
    tm_score: 0.642,
    seq_identity_pct: 28.5,
    aligned_residues: 2,
    pruned_residues: 1,
    fitted_atom_pairs: 1,
    pairs: [
      {
        ref_chain: 'A',
        ref_res_seq: 118,
        ref_res_name: 'LEU',
        mob_chain: 'B',
        mob_res_seq: 25,
        mob_res_name: 'ASP',
        ca_distance_angstrom: 0.95,
        included_in_fit: true,
      },
      {
        ref_chain: 'A',
        ref_res_seq: 99,
        ref_res_name: 'LEU',
        mob_chain: 'B',
        mob_res_seq: 48,
        mob_res_name: 'GLY',
        ca_distance_angstrom: 3.85,
        included_in_fit: false,
      },
    ],
    aligned_pdb_text: 'ATOM      1  CA  ASP B  25      10.000  20.000   5.000  1.00 20.00           C  \nEND\n',
    warnings: [],
  });

  assert.equal(mount.querySelector('#superpose-badge').textContent, '1.42 Å');
  assert.equal(mount.querySelector('#btn-superpose-clear').disabled, false);
  assert.equal(mount.querySelector('#btn-superpose-export-pdb').disabled, false);
  assert.equal(mount.querySelector('#superpose-overlay-controls').style.display, 'flex');

  // Highest Δ sort puts 3.85 Å pruned residue first
  const tbodyEl = mount.querySelector('#superpose-pairs-tbody');
  assert.ok(tbodyEl.innerHTML.indexOf('3.85') < tbodyEl.innerHTML.indexOf('0.95'));
  const firstRow = mount.querySelector('[data-superpose-idx="0"]');
  assert.ok(firstRow.classList.contains('kite-superpose-pruned-row'));
  firstRow.click();
  assert.equal(events.focusedPairs.length, 1);
  assert.equal(events.focusedPairs[0].ref_res_seq, 99);

  // Toggle back to sequence order -> 0.95 Å (seq 118) comes first
  mount.querySelector('#superpose-sort-dev').click();
  assert.ok(tbodyEl.innerHTML.indexOf('0.95') < tbodyEl.innerHTML.indexOf('3.85'));

  // Overlay opacity & visibility controls + export + clear
  const opacitySlider = mount.querySelector('#superpose-overlay-opacity');
  opacitySlider.value = '0.6';
  opacitySlider.dispatchEvent('input');
  assert.equal(events.styles.at(-1).opacity, 0.6);

  mount.querySelector('#btn-superpose-export-pdb').click();
  assert.equal(events.exported, 1);

  mount.querySelector('#btn-superpose-clear').click();
  assert.equal(events.cleared, 1);
  ui.clearSuperposeResult();
  assert.equal(mount.querySelector('#btn-superpose-clear').disabled, true);
  assert.equal(mount.querySelector('#superpose-overlay-controls').style.display, 'none');
});

test('main.js window.__KITE_STUDIO__ integrates superposeComplexes, overlay updates, and clearSuperposeOverlay', async (t) => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevSetInterval = globalThis.setInterval;
  const activeIntervals = [];
  const mountPlaceholder = null;
  void mountPlaceholder;
  const appMount = new MockElement('div');
  appMount.id = 'app';
  const events = {
    superposeCalls: [],
    molstarOverlays: [],
    molstarCleared: 0,
    focusedResidues: [],
  };

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        specifier === '@kite-studio/ui/theme.css' ||
        specifier === '@kite-studio/viewer-molstar' ||
        specifier === '@kite-studio/studio-pathtracer'
      ) {
        return { shortCircuit: true, url: `kite-mock-sup:///${specifier}` };
      }
      if (specifier === '@kite-studio/bridge') {
        const bridgeUrl = new URL('../../bridge/src/index.js', import.meta.url).href;
        return { shortCircuit: true, url: `kite-bridge-sup:///${encodeURIComponent(bridgeUrl)}` };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (url === 'kite-mock-sup:///@kite-studio/ui/theme.css') {
        return { shortCircuit: true, format: 'module', source: 'export default "";' };
      }
      if (url === 'kite-mock-sup:///@kite-studio/viewer-molstar') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export class MolstarViewer {
              async init() {}
              async loadPdbText() { return { ligandCentroid: [10, 20, 30] }; }
              async setGridBox() {}
              async applyPoseCoords() {}
              async setRepresentations(r) { return r; }
              async applySceneAppearance() { return true; }
              setResidueLabels() { return 0; }
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              focusLigand() { return true; }
              focusResidue(chain, resSeq) {
                globalThis.__KITE_SUP_EVENTS__.focusedResidues.push({ chain, resSeq });
                return true;
              }
              highlightResidue() { return true; }
              clearHighlight() {}
              focusAtoms() { return true; }
              setMeasurementMode() {}
              setCallbacks() {}
              setMeasurements() {}
              async setSuperposeOverlay(pdbText, opts) {
                globalThis.__KITE_SUP_EVENTS__.molstarOverlays.push({ pdbText, opts });
                return true;
              }
              async setSuperposeOverlayStyle(style) {
                globalThis.__KITE_SUP_EVENTS__.molstarOverlays.push({ styleOnly: style });
                return style;
              }
              async clearSuperposeOverlay() {
                globalThis.__KITE_SUP_EVENTS__.molstarCleared += 1;
                return true;
              }
              resize() {}
              getStats() { return { fps: 60 }; }
            }
          `,
        };
      }
      if (url === 'kite-mock-sup:///@kite-studio/studio-pathtracer') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            ${STUDIO_PATHTRACER_BLENDER_REEXPORTS}
            export const COMPLEX_CONFIGS = {
              '2HYY': { title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligandRes: 'STI' },
              '3HTB': { title: 'T4 Lysozyme L99A + JZ4 (3HTB)', ligandRes: 'JZ4' },
            };
            export const PRESET_DEFINITIONS = [
              { id: 'active-scene', label: '0. Active Scene (Exact View)' },
              { id: 'waxy-sss', label: 'Waxy SSS' },
            ];
            export class StudioEngine {
              async init() {}
              async setComplexFromPdb() {}
              async loadPdbText() {}
              async applyPoseCoords() {}
              async setSceneAppearance() {}
              async setPreset() {}
              setOverlayLabels() {}
              setLabelLayer() {}
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              async applyCameraSnapshot(s) { return s; }
              getLigandCentroid() { return [0, 0, 0]; }
              resize() {}
              getState() { return { stage: 'complete', complete: true, triangles: 100, diagnostics: {} }; }
              getDiagnostics() { return { gpu: null, oidn: null, deviceLostCount: 0 }; }
            }
          `,
        };
      }
      if (url.startsWith('kite-bridge-sup:///')) {
        const realUrl = decodeURIComponent(url.slice('kite-bridge-sup:///'.length));
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            import * as realBridge from ${JSON.stringify(realUrl)};
            export * from ${JSON.stringify(realUrl)};
            export function createKiteBridge() {
              const bridge = realBridge.createKiteBridge();
              bridge.superposeComplexes = async (req) => {
                globalThis.__KITE_SUP_EVENTS__.superposeCalls.push(req);
                return {
                  reference_id: req.reference_id,
                  mobile_id: req.mobile_id,
                  reference_chain: 'A',
                  mobile_chain: 'A',
                  mode: req.mode,
                  rmsd_angstrom: 0.42,
                  all_pairs_rmsd_angstrom: 0.42,
                  tm_score: 0.991,
                  seq_identity_pct: 100.0,
                  aligned_residues: 100,
                  pruned_residues: 0,
                  fitted_atom_pairs: 100,
                  pairs: [],
                  aligned_pdb_text: 'ATOM      1  CA  ALA A   1      10.000  20.000  30.000  1.00 20.00           C  \\nEND\\n',
                  warnings: [],
                };
              };
              return bridge;
            }
          `,
        };
      }
      return nextLoad(url, context);
    },
  });

  t.after(() => {
    hooks.deregister();
    for (const id of activeIntervals) clearInterval(id);
    globalThis.setInterval = prevSetInterval;
    delete globalThis.__KITE_SUP_EVENTS__;
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
  });

  globalThis.__KITE_SUP_EVENTS__ = events;
  const fakeWindow = {
    location: { search: '?tab=analyze&complex=3HTB', origin: 'http://localhost:5180' },
    crossOriginIsolated: false,
    addEventListener: () => {},
    devicePixelRatio: 1,
    requestAnimationFrame: (cb) => { void cb; return 1; },
    cancelAnimationFrame: () => {},
  };
  globalThis.window = fakeWindow;
  globalThis.document = {
    getElementById: (id) => (id === 'app' ? appMount : null),
  };
  globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  globalThis.setInterval = (...args) => {
    const id = prevSetInterval(...args);
    if (id && typeof id.unref === 'function') id.unref();
    activeIntervals.push(id);
    return id;
  };

  await import(`../../../apps/shell-tauri/src/main.js?test=${Date.now()}_sup`);
  for (let i = 0; i < 40 && !fakeWindow.__KITE_STUDIO__?.getComplexSequence; i++) {
    await new Promise((r) => setTimeout(r, 15));
  }

  const res = await fakeWindow.__KITE_STUDIO__.superposeComplexes({
    mobile_id: '2HYY',
    mode: 'ca_sequence',
  });
  assert.equal(res.rmsd_angstrom, 0.42);
  assert.equal(events.superposeCalls.length, 1);
  assert.equal(events.superposeCalls[0].reference_id, '3HTB');
  assert.equal(events.molstarOverlays.length, 1);
  assert.ok(events.molstarOverlays[0].pdbText.includes('ALA A   1'));
  assert.equal(appMount.querySelector('#superpose-badge').textContent, '0.42 Å');

  await fakeWindow.__KITE_STUDIO__.clearSuperposeOverlay();
  assert.equal(events.molstarCleared, 1);
  assert.equal(fakeWindow.__KITE_STUDIO__.getSuperposeResult(), null);
  assert.equal(appMount.querySelector('#superpose-badge').textContent, 'Idle');
});

test('Tab 1 docking live progress panel renders stage transitions, monotonic percent, CUDA fallback detail, and cleans up', () => {
  const { mount, ui } = createMountedWorkbench({ initialComplex: '3HTB', initialTab: 'docking' });
  const panel = mount.querySelector('#dock-progress-panel');
  assert.notEqual(panel.style.display, 'block');

  ui.setDockingBusy(true);
  assert.equal(panel.style.display, 'block');
  assert.equal(mount.querySelector('#dock-progress-pct').textContent, '0%');
  assert.equal(mount.querySelector('#dock-progress-stage').textContent, 'Starting KITE Apex CLI...');

  ui.setDockingProgress({ percent: 38, stage: 'Scoring poses with three CNNs', elapsed_ms: 1500, detail: null });
  assert.equal(mount.querySelector('#dock-progress-pct').textContent, '38%');
  assert.equal(mount.querySelector('#dock-progress-fill').style.width, '38%');
  assert.equal(mount.querySelector('#dock-progress-elapsed').textContent, '1.5s');

  // Monotonic clamp prevents percent regression
  ui.setDockingProgress({ percent: 12, stage: 'Ranking poses', elapsed_ms: 2100, detail: 'CUDA unavailable. Scoring on CPU.' });
  assert.equal(mount.querySelector('#dock-progress-pct').textContent, '38%');
  assert.equal(mount.querySelector('#dock-progress-note').style.display, 'block');
  assert.ok(mount.querySelector('#dock-progress-note').textContent.includes('CUDA unavailable'));

  ui.setDockingProgress({ percent: 100, stage: 'Complete', elapsed_ms: 3200, detail: null });
  ui.setDockingBusy(false);
  assert.equal(mount.querySelector('#dock-progress-pct').textContent, '100%');
  const stepsHtml = mount.querySelector('#dock-progress-steps').innerHTML;
  assert.ok(stepsHtml.includes('Scoring poses with three CNNs'));
  assert.ok(stepsHtml.includes('Ranking poses'));
  assert.ok(stepsHtml.includes('Complete'));

  ui.setDockingProgress(null);
  assert.equal(panel.style.display, 'none');
});

test('Tab 2 2D Pocket Diagram SVG export invokes artifact handler and Expanded Dock supports vertical drag-resize, 85 mm unlock, and dblclick toggle', async () => {
  const downloads = [];
  let cancelNext = false;
  const { mount, ui } = createMountedWorkbench({
    initialComplex: '2HYY',
    initialTab: 'analyze',
    onDownloadArtifact: async (payload) => {
      downloads.push(payload);
      if (cancelNext) {
        return { saved: false, cancelled: true, path: null, bytes_written: 0 };
      }
      return {
        saved: true,
        cancelled: false,
        path: `C:\\Exports\\${payload.filename}`,
        bytes_written: payload.bytes?.byteLength || 0,
      };
    },
  });

  ui.setDiagram2dReport({
    complex_id: '2HYY',
    ligand_res: 'STI',
    ligand_name: 'Imatinib',
    total_estimated_dg_kcal: -10.8,
    diagram_bounds: [-6, -5, 6, 5],
    ligand_atoms: [
      { index: 0, atom_name: 'C1', elem: 'C', label: '', x: 0, y: 0, z_depth: 0, formal_charge: 0, solvent_exposure: 0.2, in_ring: false, is_aromatic: false, degree: 1 },
      { index: 1, atom_name: 'O1', elem: 'O', label: 'OH', x: 1.2, y: 0.2, z_depth: 0, formal_charge: 0, solvent_exposure: 0.4, in_ring: false, is_aromatic: false, degree: 1 },
    ],
    ligand_bonds: [{ a: 0, b: 1, order: 'single', in_ring: false, is_wedge: false }],
    ligand_rings: [],
    residues: [],
    contacts: [],
    ribbon_segments: [],
    sequence_gaps: [],
    residue_links: [],
    hidden_partner_count: 0,
    water_bridges: [],
  });

  const dock = mount.querySelector('#diagram-2d-dock');
  const dockHost = mount.querySelector('#diagram-2d-dock-host');
  const resizer = mount.querySelector('#diagram-2d-dock-resizer');
  assert.ok(dock && dockHost && resizer);

  mount.querySelector('#btn-diagram-2d-expand').click();
  assert.equal(dock.style.display, 'flex');
  assert.equal(dock.style.height, '360px');

  // Enable 85 mm compact preview first, then drag upward to verify enlarge + auto-unlock
  mount.querySelector('#btn-diagram-2d-dock-print85').click();
  assert.equal(dockHost.classList.contains('is-print-85mm'), true);

  resizer.dispatchEvent('pointerdown', { button: 0, clientY: 500 });
  mount.dispatchEvent('pointermove', { clientY: 320 });
  mount.dispatchEvent('pointerup', { clientY: 320 });

  assert.equal(dock.style.height, '540px');
  assert.equal(dockHost.classList.contains('is-print-85mm'), false);
  assert.equal(mount.querySelector('#btn-diagram-2d-dock-print85').getAttribute('aria-pressed'), 'false');

  // Keyboard resize ArrowUp / ArrowDown
  resizer.dispatchEvent('keydown', { key: 'ArrowUp' });
  assert.equal(dock.style.height, '572px');
  resizer.dispatchEvent('keydown', { key: 'ArrowDown' });
  assert.equal(dock.style.height, '540px');

  // Double-click resets when already expanded, then expands again on second double-click
  resizer.dispatchEvent('dblclick');
  assert.equal(dock.style.height, '360px');
  resizer.dispatchEvent('dblclick');
  assert.equal(dock.style.height, '576px');

  // Export .svg from expanded dock and sidebar
  mount.querySelector('#btn-diagram-2d-dock-svg').click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(downloads.length, 1);
  assert.equal(downloads[0].filename, '2HYY_nature-mineral_2d.svg');
  assert.deepEqual(downloads[0].extensions, ['svg']);
  assert.ok(downloads[0].bytes instanceof Uint8Array);
  const svgOut = new TextDecoder().decode(downloads[0].bytes);
  assert.ok(svgOut.includes('width="820" height="356"'));
  assert.equal(mount.querySelector('#diagram-2d-dock-status').textContent, 'Saved 2HYY_nature-mineral_2d.svg');

  cancelNext = true;
  mount.querySelector('#btn-diagram-2d-svg').click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(downloads.length, 2);
  assert.equal(mount.querySelector('#diagram-2d-status').textContent, 'Export cancelled.');
  assert.equal(mount.querySelector('#diagram-2d-dock-status').textContent, 'Export cancelled.');
});

test('Tab 2 Molecular Surface mode, probe radius, SASA exposure colormode, and SASA readout metrics update cleanly', () => {
  const sceneChanges = [];
  const { mount, ui } = createMountedWorkbench({
    initialComplex: '2HYY',
    initialTab: 'analyze',
    onSceneAppearanceChange: (app) => sceneChanges.push(app),
  });

  const modeSel = mount.querySelector('#surface-mode-select');
  const qualSel = mount.querySelector('#surface-quality-select');
  const probeInput = mount.querySelector('#surface-probe-input');
  const smoothInput = mount.querySelector('#surface-smooth-input');
  const smoothVal = mount.querySelector('#surface-smooth-val');
  const readout = mount.querySelector('#surface-sasa-readout');
  assert.ok(modeSel, 'Missing #surface-mode-select');
  assert.ok(qualSel, 'Missing #surface-quality-select');
  assert.ok(probeInput, 'Missing #surface-probe-input');
  assert.ok(smoothInput && smoothVal, 'Missing #surface-smooth-input');
  assert.ok(readout, 'Missing #surface-sasa-readout');
  assert.equal(modeSel.value, 'ses');
  assert.equal(qualSel.value, 'high');
  assert.equal(smoothInput.value, '6');
  assert.equal(probeInput.disabled, false);

  // Switch surface quality to Publication and Smoothness to 9 from Tab 2 -> emits and syncs
  qualSel.value = 'pub';
  qualSel.dispatchEvent('change');
  assert.equal(sceneChanges.at(-1).surfaceQuality, 'pub');
  smoothInput.value = '9';
  smoothInput.dispatchEvent('change');
  assert.equal(sceneChanges.at(-1).surfaceSmoothness, 9);
  assert.equal(smoothVal.textContent, '9');

  // Switch to vdW mode -> disables probe radius input in both Tab 2 and Tab 3
  modeSel.value = 'vdw';
  modeSel.dispatchEvent('change');
  assert.equal(sceneChanges.at(-1).surfaceMode, 'vdw');
  assert.equal(probeInput.disabled, true);

  // Switch back to SES and update probe radius
  modeSel.value = 'ses';
  modeSel.dispatchEvent('change');
  assert.equal(probeInput.disabled, false);
  probeInput.value = '1.6';
  probeInput.dispatchEvent('change');
  assert.equal(sceneChanges.at(-1).surfaceMode, 'ses');
  assert.equal(sceneChanges.at(-1).surfaceProbeRadius, 1.6);

  // Surface tune panel shows SASA Exposure colormode AND Resolution/Smoothness section only for surface
  const geomPanel = mount.querySelector('#comp-tune-surface-geom');
  assert.ok(geomPanel, 'Missing #comp-tune-surface-geom');
  assert.equal(geomPanel.style.display, 'none', 'Surface geometry controls hidden for pocket component');

  mount.querySelector('[data-comp-tune="surface"]').click();
  assert.equal(geomPanel.style.display, 'block', 'Surface geometry controls visible in Tab 3 when tuning surface');
  const studioQual = mount.querySelector('#studio-surface-quality');
  const studioSmooth = mount.querySelector('#studio-surface-smooth');
  const studioSmoothVal = mount.querySelector('#studio-surface-smooth-val');
  assert.equal(studioQual.value, 'pub', 'Tab 3 Resolution stays synced with Tab 2');
  assert.equal(studioSmooth.value, '9', 'Tab 3 Smoothness stays synced with Tab 2');

  studioQual.value = 'ultra';
  studioQual.dispatchEvent('change');
  studioSmooth.value = '4';
  studioSmooth.dispatchEvent('change');
  assert.equal(qualSel.value, 'ultra', 'Tab 2 Resolution syncs from Tab 3');
  assert.equal(smoothInput.value, '4', 'Tab 2 Smoothness syncs from Tab 3');

  // Cartoon Resolution & Smoothness controls stay synchronized between Tab 2 and Tab 3 Tune panel
  const cartQualSel = mount.querySelector('#cartoon-quality-select');
  const cartSmoothIn = mount.querySelector('#cartoon-smooth-input');
  const cartGeomPanel = mount.querySelector('#comp-tune-cartoon-geom');
  const studioCartQual = mount.querySelector('#studio-cartoon-quality');
  const studioCartSmooth = mount.querySelector('#studio-cartoon-smooth');
  assert.ok(cartQualSel && cartSmoothIn && cartGeomPanel && studioCartQual && studioCartSmooth, 'Missing Cartoon geometry controls');
  assert.equal(cartGeomPanel.style.display, 'none', 'Cartoon geometry controls hidden when tuning surface');
  mount.querySelector('[data-comp-tune="cartoon"]').click();
  assert.equal(cartGeomPanel.style.display, 'block', 'Cartoon geometry controls visible when tuning cartoon');
  cartQualSel.value = 'pub';
  cartQualSel.dispatchEvent('change');
  cartSmoothIn.value = '9';
  cartSmoothIn.dispatchEvent('change');
  assert.equal(sceneChanges.at(-1).cartoonQuality, 'pub');
  assert.equal(sceneChanges.at(-1).cartoonSmoothness, 9);
  assert.equal(studioCartQual.value, 'pub', 'Tab 3 Cartoon Resolution syncs from Tab 2');
  assert.equal(studioCartSmooth.value, '9', 'Tab 3 Cartoon Smoothness syncs from Tab 2');
  studioCartQual.value = 'fast';
  studioCartQual.dispatchEvent('change');
  studioCartSmooth.value = '2';
  studioCartSmooth.dispatchEvent('change');
  assert.equal(cartQualSel.value, 'fast', 'Tab 2 Cartoon Resolution syncs from Tab 3');
  assert.equal(cartSmoothIn.value, '2', 'Tab 2 Cartoon Smoothness syncs from Tab 3');

  // 5-mode Ligand Style controls across Tab 1, Tab 2, and Tab 3 stay mutually synchronized
  const dockLigSel = mount.querySelector('#dock-ligand-style-select');
  const ligSurfWrap = mount.querySelector('#ligand-surface-controls');
  const ligSurfMode = mount.querySelector('#ligand-surface-mode');
  const ligSurfColor = mount.querySelector('#ligand-surface-colormode');
  const ligSurfOpacity = mount.querySelector('#ligand-surface-opacity');
  const ligSurfOpacityVal = mount.querySelector('#ligand-surface-opacity-val');
  const tuneLigGeom = mount.querySelector('#comp-tune-ligand-geom');
  const studioLigSel = mount.querySelector('#studio-ligand-style');
  const studioLigSurfMode = mount.querySelector('#studio-ligand-surface-mode');
  assert.ok(dockLigSel && ligSurfWrap && ligSurfMode && ligSurfColor && ligSurfOpacity && tuneLigGeom && studioLigSel);
  assert.equal(dockLigSel.value, 'ball-and-stick');
  assert.equal(ligSurfWrap.style.display, 'none');
  assert.equal(tuneLigGeom.style.display, 'none');

  // Switch via Tab 2 chip to 'surface' -> reveals #ligand-surface-controls and updates Tab 1 & Tab 3
  mount.querySelector('[data-ligand-style="surface"]').click();
  assert.equal(sceneChanges.at(-1).ligandStyle, 'surface');
  assert.equal(dockLigSel.value, 'surface');
  assert.equal(studioLigSel.value, 'surface');
  assert.equal(ligSurfWrap.style.display, 'grid');

  // Tuning Ligand shows #comp-tune-ligand-geom in Tab 3
  mount.querySelector('[data-comp-tune="ligand"]').click();
  assert.equal(tuneLigGeom.style.display, 'block');
  assert.equal(studioLigSurfMode.disabled, false);

  // Changing ligand surface controls updates appearance cleanly across tabs
  ligSurfMode.value = 'vdw';
  ligSurfMode.dispatchEvent('change');
  ligSurfColor.value = 'uniform';
  ligSurfColor.dispatchEvent('change');
  ligSurfOpacity.value = '0.45';
  ligSurfOpacity.dispatchEvent('change');
  assert.equal(sceneChanges.at(-1).ligandSurfaceMode, 'vdw');
  assert.equal(sceneChanges.at(-1).ligandSurfaceColorMode, 'uniform');
  assert.equal(sceneChanges.at(-1).ligandSurfaceOpacity, 0.45);
  assert.equal(ligSurfOpacityVal.textContent, '45%');
  assert.equal(studioLigSurfMode.value, 'vdw');

  // Switching via Tab 1 dropdown to 'sticks' hides surface envelope controls & disables Tab 3 envelope options
  dockLigSel.value = 'sticks';
  dockLigSel.dispatchEvent('change');
  assert.equal(sceneChanges.at(-1).ligandStyle, 'sticks');
  assert.equal(ligSurfWrap.style.display, 'none');
  assert.equal(studioLigSurfMode.disabled, true);
  assert.equal(studioSmoothVal.textContent, '4');

  mount.querySelector('[data-comp-tune="surface"]').click();
  const colormodeHtml = mount.querySelector('#comp-tune-colormode').innerHTML;
  assert.ok(colormodeHtml.includes('value="sasa"'), 'Missing sasa value in surface tune colormode');
  assert.ok(colormodeHtml.includes('SASA Exposure'), 'Missing SASA Exposure label');

  // setSurfaceMetrics renders ok state for 0 clashes and warn state for >0 clashes on both readouts
  ui.setSurfaceMetrics({
    mode: 'ses',
    probe_radius_angstrom: 1.4,
    total_sasa_angstrom2: 9123.4,
    buried_sasa_angstrom2: 642.1,
    min_ligand_clearance_angstrom: 0.84,
    clashing_ligand_atoms: 0,
    triangle_count: 142000,
  });
  const studioReadout = mount.querySelector('#studio-surface-readout');
  assert.ok(readout.classList.contains('ok'));
  assert.ok(readout.textContent.includes('SES 1.4 Å'));
  assert.ok(readout.textContent.includes('SASA 9123 Å²'));
  assert.ok(readout.textContent.includes('ΔSASA 642 Å²'));
  assert.ok(readout.textContent.includes('0.84 Å (0 clash)'));
  assert.ok(readout.textContent.includes('142k tris'));
  assert.equal(studioReadout.textContent, readout.textContent);

  ui.setSurfaceMetrics({
    mode: 'sas',
    probe_radius_angstrom: 1.4,
    total_sasa_angstrom2: 9500,
    buried_sasa_angstrom2: 500,
    min_ligand_clearance_angstrom: -0.25,
    clashing_ligand_atoms: 2,
  });
  assert.ok(readout.classList.contains('warn'));
  assert.ok(readout.textContent.includes('2 clash'));
});

test('Tab 4 MD Analysis UI renders session loader, analytics KPIs, interactive SVG charts, resizer, CSV/SVG export, and Studio handoff', async () => {
  const events = {
    openSessions: [],
    closeCount: 0,
    analyzes: [],
    seeks: [],
    playToggles: [],
    playbackSettings: [],
    exports: [],
    focusedResidues: [],
    studioSnapshots: [],
    analyzeSnapshots: [],
    downloads: [],
  };

  const { mount, ui } = createMountedWorkbench({
    initialComplex: '2HYY',
    initialTab: 'md',
    onMdPickFile: async () => null,
    onMdOpenSession: (req) => events.openSessions.push(req),
    onMdCloseSession: () => { events.closeCount += 1; },
    onMdAnalyze: (req) => events.analyzes.push(req),
    onMdSeekFrame: (idx) => events.seeks.push(idx),
    onMdPlayToggle: (playing) => events.playToggles.push(playing),
    onMdPlaybackSettingsChange: (opts) => events.playbackSettings.push(opts),
    onMdExportCsv: (kind) => events.exports.push(kind),
    onMdFocusResidue: (res) => events.focusedResidues.push(res),
    onMdSnapshotToStudio: (idx) => events.studioSnapshots.push(idx),
    onMdSnapshotToAnalyze: (idx) => events.analyzeSnapshots.push(idx),
    onDownloadArtifact: async (payload) => {
      events.downloads.push(payload);
      return { saved: true, cancelled: false, path: `C:\\Exports\\${payload.filename}` };
    },
  });

  // Tab 4 shares Mol* viewport while keeping Sequence strip hidden and showing #md-workbench-dock
  assert.equal(mount.querySelector('#pane-molstar').classList.contains('active'), true);
  assert.equal(mount.querySelector('#panel-md').classList.contains('active'), true);
  assert.equal(mount.querySelector('#pane-md').classList.contains('active'), false);
  assert.equal(mount.querySelector('#md-workbench-dock').style.display, 'flex');
  assert.equal(mount.querySelector('#sequence-strip-bar').classList.contains('visible'), false);

  // Open trajectory via path inputs
  mount.querySelector('#md-topo-path').value = 'C:\\md\\complex.gro';
  mount.querySelector('#md-traj-path').value = 'C:\\md\\traj.xtc';
  mount.querySelector('#md-ligand-res-input').value = 'STI';
  mount.querySelector('#btn-md-open').click();
  assert.equal(events.openSessions.length, 1);
  assert.deepEqual(events.openSessions[0], {
    topology_path: 'C:\\md\\complex.gro',
    trajectory_path: 'C:\\md\\traj.xtc',
    strip_solvent: true,
    ligand_res: 'STI',
  });

  ui.setMdSession({
    session_id: 'md_ui_1',
    title: 'complex.gro',
    total_atoms: 1200,
    solute_atoms: 420,
    protein_atoms: 390,
    ligand_atoms: 29,
    metal_atoms: 1,
    solvent_stripped: true,
    frame_count: 4,
    start_time_ps: 0,
    end_time_ps: 3000,
    dt_ps: 1000,
    has_box: true,
    chain_ids: ['A'],
    ligand_res: 'STI',
    metal_labels: ['ZN:Z:201'],
  });
  assert.equal(mount.querySelector('#md-session-badge').textContent, '4 frames');
  assert.ok(mount.querySelector('#md-session-meta').textContent.includes('420 solute atoms'));
  assert.equal(mount.querySelector('#btn-md-analyze').disabled, false);

  ui.setMdFrameState({
    frameIndex: 1,
    totalFrames: 4,
    timePs: 1000,
    rmsdAngstrom: 1.12,
    rgAngstrom: 16.3,
    playing: false,
  });
  assert.ok(mount.querySelector('#md-frame-readout').textContent.includes('Frame 2 / 4'));
  assert.ok(mount.querySelector('#md-frame-readout').textContent.includes('1000.0 ps'));

  // Run analytics button reads inputs
  mount.querySelector('#btn-md-analyze').click();
  assert.equal(events.analyzes.length, 1);
  assert.equal(events.analyzes[0].session_id, 'md_ui_1');
  assert.equal(events.analyzes[0].align_mode, 'backbone');

  ui.setMdAnalysisReport({
    session_id: 'md_ui_1',
    align_mode: 'backbone',
    reference_frame: 0,
    analyzed_frames: 4,
    total_frames: 4,
    stride: 1,
    mean_backbone_rmsd_angstrom: 1.15,
    max_backbone_rmsd_angstrom: 1.85,
    mean_ligand_rmsd_angstrom: 0.72,
    max_ligand_rmsd_angstrom: 1.1,
    mean_rg_angstrom: 16.4,
    mean_sasa_angstrom2: 8420,
    mean_buried_sasa_angstrom2: 520,
    compute_ms: 14,
    frames: [
      { frame_index: 0, step: 0, time_ps: 0, backbone_rmsd_angstrom: 0, ligand_rmsd_angstrom: 0, rg_angstrom: 16.2, total_sasa_angstrom2: 8380, buried_sasa_angstrom2: 510, hbond_count: 1, metal_coord_count: 4 },
      { frame_index: 1, step: 500, time_ps: 1000, backbone_rmsd_angstrom: 1.12, ligand_rmsd_angstrom: 0.65, rg_angstrom: 16.3, total_sasa_angstrom2: 8410, buried_sasa_angstrom2: 525, hbond_count: 1, metal_coord_count: 4 },
      { frame_index: 2, step: 1000, time_ps: 2000, backbone_rmsd_angstrom: 1.65, ligand_rmsd_angstrom: 1.1, rg_angstrom: 16.6, total_sasa_angstrom2: 8490, buried_sasa_angstrom2: 530, hbond_count: 1, metal_coord_count: 4 },
      { frame_index: 3, step: 1500, time_ps: 3000, backbone_rmsd_angstrom: 1.85, ligand_rmsd_angstrom: 0.9, rg_angstrom: 16.5, total_sasa_angstrom2: 8400, buried_sasa_angstrom2: 515, hbond_count: 1, metal_coord_count: 4 },
    ],
    rmsf: [
      { chain: 'A', res_seq: 10, res_name: 'HIS', code1: 'H', rmsf_angstrom: 0.42, is_pocket: true },
      { chain: 'A', res_seq: 11, res_name: 'CYS', code1: 'C', rmsf_angstrom: 0.95, is_pocket: false },
    ],
    hbonds: [
      { protein_chain: 'A', protein_res_seq: 10, protein_res_name: 'HIS', protein_atom: 'NE2', partner_label: 'STI:A:600', partner_atom: 'O29', is_ligand_contact: true, occupancy_pct: 95, mean_distance_angstrom: 2.8, active_frames: 4, total_frames: 4 },
    ],
    metals: [
      { metal_label: 'ZN:Z:201', element: 'ZN', mean_coord_number: 4.0, coord_numbers: [4, 4, 4, 4], donors: [{ donor_label: 'CYS A:11', donor_atom: 'SG', occupancy_pct: 100, mean_distance_angstrom: 2.31, min_distance_angstrom: 2.25, max_distance_angstrom: 2.4 }] },
    ],
  });

  assert.equal(mount.querySelector('#md-kpi-bb').textContent, '1.15 / 1.85 Å');
  assert.equal(mount.querySelector('#md-kpi-lig').textContent, '0.72 Å');
  assert.equal(mount.querySelector('#md-kpi-rg').textContent, '16.40 Å');
  assert.equal(mount.querySelector('#md-kpi-sasa').textContent, '8420 / 520 Å²');
  assert.equal(mount.querySelector('#md-kpi-hb').textContent, '95%');
  assert.equal(mount.querySelector('#md-kpi-metal').textContent, '4.0 (ZN)');

  // VMD-style playback controls: smooth range, step stride, and 24..60 fps presets
  const smoothInput = mount.querySelector('#md-smooth-input');
  const smoothValue = mount.querySelector('#md-smooth-value');
  const stepSelect = mount.querySelector('#md-step-select');
  const fpsSelect = mount.querySelector('#md-fps-select');
  assert.ok(smoothInput && smoothValue && stepSelect && fpsSelect);
  assert.equal(smoothInput.value, '0');
  assert.equal(stepSelect.value, '1');
  assert.equal(fpsSelect.value, '24');
  assert.ok(mount.querySelector('#md-fps-select option[value="60"]'));

  // In-place SVG cursor move during playback without rebuilding chart DOM
  const svgBefore = mount.querySelector('#md-chart-host svg');
  const cursorBefore = mount.querySelector('#md-chart-host line[data-md-cursor="true"]');
  assert.ok(svgBefore && cursorBefore);
  const x1Before = cursorBefore.getAttribute('x1');
  const hitFrame3Cx = mount
    .querySelector('#md-chart-host .kite-md-hit-col[data-md-frame="3"]')
    ?.getAttribute('data-md-cx');
  assert.ok(hitFrame3Cx);
  ui.setMdFrameState({
    frameIndex: 3,
    totalFrames: 4,
    timePs: 3000,
    rmsdAngstrom: 1.85,
    rgAngstrom: 16.5,
    playing: false,
  });
  assert.equal(mount.querySelector('#md-chart-host svg'), svgBefore);
  assert.equal(cursorBefore.getAttribute('x1'), hitFrame3Cx);
  assert.notEqual(cursorBefore.getAttribute('x1'), x1Before);

  // Restore frameIndex 1 before Studio snapshot check below (also tests reverse cursor move)
  ui.setMdFrameState({
    frameIndex: 1,
    totalFrames: 4,
    timePs: 1000,
    rmsdAngstrom: 1.12,
    rgAngstrom: 16.3,
    playing: false,
  });
  assert.equal(cursorBefore.getAttribute('x1'), x1Before);

  smoothInput.value = '5';
  smoothInput.dispatchEvent('input');
  assert.equal(smoothValue.textContent, '5');
  assert.equal(events.playbackSettings.at(-1)?.smoothWindow, 5);

  stepSelect.value = '5';
  stepSelect.dispatchEvent('change');
  fpsSelect.value = '60';
  fpsSelect.dispatchEvent('change');
  assert.equal(events.playbackSettings.at(-1)?.step, 5);
  assert.equal(events.playbackSettings.at(-1)?.fps, 60);

  // Interactive SVG frame seek on RMSD chart
  const hitFrame2 = mount.querySelector('#md-chart-host [data-md-frame="2"]');
  assert.ok(hitFrame2);
  hitFrame2.click();
  assert.deepEqual(events.seeks, [2]);

  // Switch charts to RMSF, Rg+SASA, Contacts and test residue click-to-focus
  mount.querySelector('.kite-md-chart-tab[data-md-chart="rmsf"]').click();
  assert.ok(mount.querySelector('#md-chart-host').innerHTML.includes('data-md-chart="rmsf"'));
  mount.querySelector('#md-chart-host [data-md-res="A:10"]').click();
  assert.deepEqual(events.focusedResidues.at(-1), { chain: 'A', res_seq: 10, key: 'A:10' });

  mount.querySelector('.kite-md-chart-tab[data-md-chart="rg_sasa"]').click();
  assert.ok(mount.querySelector('#md-chart-host').innerHTML.includes('data-md-chart="rg_sasa"'));
  mount.querySelector('.kite-md-chart-tab[data-md-chart="contacts"]').click();
  assert.ok(mount.querySelector('#md-chart-host').innerHTML.includes('data-md-chart="contacts"'));

  // Sidebar table row & metal donor chip focus callbacks
  mount.querySelector('#md-hbonds-tbody tr[data-md-res="A:10"]').click();
  assert.equal(events.focusedResidues.length, 2);
  mount.querySelector('#md-metals-list button[data-md-res="A:11"]').click();
  assert.deepEqual(events.focusedResidues.at(-1), { chain: 'A', res_seq: 11, key: 'A:11' });

  // MD dock vertical resizer drag, keyboard, and dblclick toggle
  const mdDock = mount.querySelector('#md-workbench-dock');
  const mdResizer = mount.querySelector('#md-dock-resizer');
  assert.equal(mdDock.style.height, '280px');
  mdResizer.dispatchEvent('pointerdown', { button: 0, clientY: 500 });
  mount.dispatchEvent('pointermove', { clientY: 420 });
  mount.dispatchEvent('pointerup', { clientY: 420 });
  assert.equal(mdDock.style.height, '360px');
  mdResizer.dispatchEvent('keydown', { key: 'ArrowUp' });
  assert.equal(mdDock.style.height, '392px');
  mdResizer.dispatchEvent('keydown', { key: 'ArrowDown' });
  assert.equal(mdDock.style.height, '360px');
  mdResizer.dispatchEvent('dblclick');
  assert.ok(parseInt(mdDock.style.height, 10) >= 400);
  mdResizer.dispatchEvent('dblclick');
  assert.equal(mdDock.style.height, '280px');

  // Exports & Studio handoff
  mount.querySelector('#btn-md-export-ts').click();
  mount.querySelector('#btn-md-export-rmsf').click();
  mount.querySelector('#btn-md-export-hbonds').click();
  mount.querySelector('#btn-md-export-metals').click();
  assert.deepEqual(events.exports, ['time_series', 'rmsf', 'hbonds', 'metals']);

  mount.querySelector('#btn-md-export-chart-svg').click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(events.downloads.length, 1);
  assert.ok(events.downloads[0].filename.endsWith('_contacts.svg'));

  mount.querySelector('#btn-md-play').click();
  assert.deepEqual(events.playToggles, [true]);

  mount.querySelector('#btn-md-send-studio').click();
  mount.querySelector('#btn-md-open-analyze').click();
  assert.deepEqual(events.studioSnapshots, [1]);
  assert.deepEqual(events.analyzeSnapshots, [1]);

  mount.querySelector('#btn-md-close').click();
  assert.equal(events.closeCount, 1);
});

test('main.js window.__KITE_STUDIO__ integrates Tab 4 MD session lifecycle, frame seeking, analysis, and Mol* restore on tab switch', async (t) => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevSetInterval = globalThis.setInterval;
  const activeIntervals = [];
  const mountPlaceholder = null;
  void mountPlaceholder;
  const appMount = new MockElement('div');
  appMount.id = 'app';
  const events = {
    molstarLoads: [],
    molstarMdLoads: [],
    molstarMdFrames: [],
    closedSessions: [],
  };

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        specifier === '@kite-studio/ui/theme.css' ||
        specifier === '@kite-studio/viewer-molstar' ||
        specifier === '@kite-studio/studio-pathtracer'
      ) {
        return { shortCircuit: true, url: `kite-mock-md:///${specifier}` };
      }
      if (specifier === '@kite-studio/bridge') {
        const bridgeUrl = new URL('../../bridge/src/index.js', import.meta.url).href;
        return { shortCircuit: true, url: `kite-bridge-md:///${encodeURIComponent(bridgeUrl)}` };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (url === 'kite-mock-md:///@kite-studio/ui/theme.css') {
        return { shortCircuit: true, format: 'module', source: 'export default "";' };
      }
      if (url === 'kite-mock-md:///@kite-studio/viewer-molstar') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export class MolstarViewer {
              async init() {}
              async loadPdbText(_pdb, meta) {
                globalThis.__KITE_MD_EVENTS__.molstarLoads.push(meta?.complexId || 'COMPLEX');
                return { ligandCentroid: [10, 20, 30] };
              }
              async loadMdTopologyPdb(_pdb, meta) {
                globalThis.__KITE_MD_EVENTS__.molstarMdLoads.push(meta);
                return { complexId: meta?.complexId || 'MD', mdActive: true, atomCount: meta?.atomCount || 3 };
              }
              async applyMdFrame(payload) {
                globalThis.__KITE_MD_EVENTS__.molstarMdFrames.push({ frameIndex: payload.frameIndex, timePs: payload.timePs, len: payload.coords?.length || 0 });
                return true;
              }
              async setGridBox() {}
              async applyPoseCoords() {}
              async setRepresentations(r) { return r; }
              async applySceneAppearance() { return true; }
              setResidueLabels() { return 0; }
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              focusLigand() { return true; }
              focusResidue() { return true; }
              highlightResidue() { return true; }
              clearHighlight() {}
              focusAtoms() { return true; }
              setMeasurementMode() {}
              setCallbacks() {}
              setMeasurements() {}
              resize() {}
              getStats() { return { fps: 60 }; }
            }
          `,
        };
      }
      if (url === 'kite-mock-md:///@kite-studio/studio-pathtracer') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            ${STUDIO_PATHTRACER_BLENDER_REEXPORTS}
            export const COMPLEX_CONFIGS = {
              '2HYY': { title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligandRes: 'STI' },
              '3HTB': { title: 'T4 Lysozyme L99A + JZ4 (3HTB)', ligandRes: 'JZ4' },
            };
            export const PRESET_DEFINITIONS = [
              { id: 'active-scene', label: '0. Active Scene (Exact View)' },
              { id: 'waxy-sss', label: 'Waxy SSS' },
            ];
            export class StudioEngine {
              async init() {}
              async setComplexFromPdb() {}
              async loadPdbText() {}
              async applyPoseCoords() {}
              async setSceneAppearance() {}
              async setPreset() {}
              setOverlayLabels() {}
              setLabelLayer() {}
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              async applyCameraSnapshot(s) { return s; }
              getLigandCentroid() { return [0, 0, 0]; }
              resize() {}
              getState() { return { stage: 'complete', complete: true, triangles: 100, diagnostics: {} }; }
              getDiagnostics() { return { gpu: null, oidn: null, deviceLostCount: 0 }; }
            }
          `,
        };
      }
      if (url.startsWith('kite-bridge-md:///')) {
        const realUrl = decodeURIComponent(url.slice('kite-bridge-md:///'.length));
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            import * as realBridge from ${JSON.stringify(realUrl)};
            export * from ${JSON.stringify(realUrl)};
            export function createKiteBridge() {
              const bridge = realBridge.createKiteBridge();
              Object.defineProperty(bridge, 'transportKind', { value: 'ws-daemon' });
              bridge.openMdSession = async (req) => ({
                session_id: 'md_live_1',
                title: 'demo.xtc',
                topology_format: 'gro',
                trajectory_format: 'xtc',
                total_atoms: 10,
                solute_atoms: 3,
                protein_atoms: 2,
                ligand_atoms: 1,
                metal_atoms: 0,
                solvent_stripped: Boolean(req.strip_solvent ?? true),
                frame_count: 3,
                start_time_ps: 0,
                end_time_ps: 20,
                dt_ps: 10,
                has_box: true,
                chain_ids: ['A'],
                ligand_res: 'LIG',
                metal_labels: [],
              });
              bridge.getMdTopologyPdb = async () => 'ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\\nEND\\n';
              bridge.getMdFrame = async (_id, idx) => ({
                frameIndex: idx,
                totalFrames: 3,
                step: idx * 500,
                timePs: idx * 10,
                atomCount: 3,
                rmsdAngstrom: idx * 0.4,
                rgAngstrom: 14.5 + idx * 0.1,
                coords: new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9]),
              });
              bridge.analyzeMdTrajectory = async (req) => ({
                session_id: req.session_id,
                align_mode: req.align_mode || 'backbone',
                reference_frame: 0,
                analyzed_frames: 3,
                total_frames: 3,
                stride: 1,
                mean_backbone_rmsd_angstrom: 0.4,
                max_backbone_rmsd_angstrom: 0.8,
                mean_ligand_rmsd_angstrom: 0.25,
                max_ligand_rmsd_angstrom: 0.45,
                mean_rg_angstrom: 14.6,
                mean_sasa_angstrom2: 1200,
                mean_buried_sasa_angstrom2: 110,
                compute_ms: 5,
                frames: [
                  { frame_index: 0, step: 0, time_ps: 0, backbone_rmsd_angstrom: 0, ligand_rmsd_angstrom: 0, rg_angstrom: 14.5, total_sasa_angstrom2: 1190, buried_sasa_angstrom2: 100, hbond_count: 1, metal_coord_count: 0 },
                  { frame_index: 1, step: 500, time_ps: 10, backbone_rmsd_angstrom: 0.4, ligand_rmsd_angstrom: 0.2, rg_angstrom: 14.6, total_sasa_angstrom2: 1200, buried_sasa_angstrom2: 110, hbond_count: 1, metal_coord_count: 0 },
                  { frame_index: 2, step: 1000, time_ps: 20, backbone_rmsd_angstrom: 0.8, ligand_rmsd_angstrom: 0.45, rg_angstrom: 14.7, total_sasa_angstrom2: 1210, buried_sasa_angstrom2: 120, hbond_count: 1, metal_coord_count: 0 },
                ],
                rmsf: [{ chain: 'A', res_seq: 1, res_name: 'ALA', code1: 'A', rmsf_angstrom: 0.3, is_pocket: true }],
                hbonds: [],
                metals: [],
              });
              bridge.closeMdSession = async (id) => {
                globalThis.__KITE_MD_EVENTS__.closedSessions.push(id);
                return true;
              };
              return bridge;
            }
          `,
        };
      }
      return nextLoad(url, context);
    },
  });

  t.after(() => {
    hooks.deregister();
    for (const id of activeIntervals) clearInterval(id);
    globalThis.setInterval = prevSetInterval;
    delete globalThis.__KITE_MD_EVENTS__;
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
  });

  globalThis.__KITE_MD_EVENTS__ = events;
  const fakeWindow = {
    location: { search: '?tab=md&complex=2HYY', origin: 'http://localhost:5180' },
    crossOriginIsolated: false,
    addEventListener: () => {},
    devicePixelRatio: 1,
    requestAnimationFrame: (cb) => { void cb; return 1; },
    cancelAnimationFrame: () => {},
  };
  globalThis.window = fakeWindow;
  globalThis.document = {
    getElementById: (id) => (id === 'app' ? appMount : null),
  };
  globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  globalThis.setInterval = (...args) => {
    const id = prevSetInterval(...args);
    if (id && typeof id.unref === 'function') id.unref();
    activeIntervals.push(id);
    return id;
  };

  await import(`../../../apps/shell-tauri/src/main.js?test=${Date.now()}_md`);
  for (let i = 0; i < 40 && !fakeWindow.__KITE_STUDIO__?.openMdSession; i++) {
    await new Promise((r) => setTimeout(r, 15));
  }

  const api = fakeWindow.__KITE_STUDIO__;
  assert.equal(typeof api.openMdSession, 'function');

  const summary = await api.openMdSession({ topology_path: 'demo.gro', trajectory_path: 'demo.xtc' });
  assert.equal(summary.session_id, 'md_live_1');
  assert.equal(api.getMdSession().session_id, 'md_live_1');
  assert.equal(events.molstarMdLoads.length, 1);
  assert.equal(events.molstarMdFrames.at(-1).frameIndex, 0);

  await api.seekMdFrame(2);
  assert.equal(events.molstarMdFrames.at(-1).frameIndex, 2);
  assert.equal(events.molstarMdFrames.at(-1).timePs, 20);

  const report = await api.analyzeMdTrajectory();
  assert.equal(report.analyzed_frames, 3);
  assert.equal(api.getMdReport().session_id, 'md_live_1');

  // Switching to docking restores crystal complex in Mol*, returning to md restores MD trajectory + frame 2
  const loadsBeforeDock = events.molstarLoads.length;
  appMount.querySelector('#tab-btn-docking').click();
  await new Promise((r) => setTimeout(r, 30));
  assert.ok(events.molstarLoads.length > loadsBeforeDock, 'Switching back to docking restores complex in Mol*');

  const mdLoadsBeforeReturn = events.molstarMdLoads.length;
  appMount.querySelector('#tab-btn-md').click();
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(events.molstarMdLoads.length, mdLoadsBeforeReturn + 1);
  assert.equal(events.molstarMdFrames.at(-1).frameIndex, 2);

  await api.closeMdSession();
  assert.deepEqual(events.closedSessions, ['md_live_1']);
  assert.equal(api.getMdSession(), null);
  assert.equal(api.getMdReport(), null);
});

test('Tab 1 Docking exposes AutoDock Vina v1.2.7 controls, capabilities auto-selection, config emission, and poses.pdbqt artifact', () => {
  const { mount, ui, events } = createMountedWorkbench();

  const pipeSel = mount.querySelector('#dock-pipeline-select');
  const vinaControls = mount.querySelector('#dock-vina-controls');
  const vinaScoringSel = mount.querySelector('#dock-vina-scoring-select');
  const exhInput = mount.querySelector('#dock-exhaustiveness-input');
  const vinaBinInput = mount.querySelector('#dock-vina-bin-path');
  const btnRunDock = mount.querySelector('#btn-run-docking');

  assert.ok(pipeSel && vinaControls && vinaScoringSel && exhInput && vinaBinInput);
  assert.match(pipeSel.innerHTML, /value="vina"/);
  assert.equal(vinaControls.style.display, 'none');

  // Auto-select Vina only when no KITE Apex binary is present and Vina is discovered
  ui.setDockingCapabilities({
    detected_cpu_cores: 8,
    resolved_kite_bin_path: null,
    resolved_vina_bin_path: 'D:\\kite\\resources\\bin\\vina.exe',
    vina_binary_version: 'AutoDock Vina v1.2.7',
    discovered_binaries: [],
    discovered_vina_binaries: [
      {
        path: 'D:\\kite\\resources\\bin\\vina.exe',
        version: 'AutoDock Vina v1.2.7',
        source: 'bundled_resource_bin',
      },
    ],
  });

  assert.equal(pipeSel.value, 'vina');
  assert.equal(vinaControls.style.display, 'block');
  assert.equal(btnRunDock.textContent, 'Run AutoDock Vina');
  assert.match(mount.querySelector('#dock-cap-info').textContent, /AutoDock Vina v1\.2\.7/);
  assert.equal(mount.querySelector('#dock-active-generators').textContent, 'AutoDock Vina (vina · exh 8)');

  // Adjust Vina scoring, exhaustiveness, and binary override and verify emitted spec
  vinaScoringSel.value = 'vinardo';
  vinaScoringSel.dispatchEvent('change');
  exhInput.value = '16';
  exhInput.dispatchEvent('change');
  vinaBinInput.value = 'C:\\custom\\vina.exe';

  assert.equal(mount.querySelector('#dock-active-generators').textContent, 'AutoDock Vina (vinardo · exh 16)');

  btnRunDock.click();
  assert.equal(events.dockRuns.length, 1);
  assert.equal(events.dockRuns[0].pipeline, 'vina');
  assert.equal(events.dockRuns[0].scoring.scoring_function, 'vinardo');
  assert.equal(events.dockRuns[0].exhaustiveness, 16);
  assert.equal(events.dockRuns[0].execution.vina_bin_path, 'C:\\custom\\vina.exe');

  // Busy state + Vinardo badge + poses.pdbqt artifact pill
  ui.setDockingBusy(true);
  assert.equal(btnRunDock.textContent, 'Running AutoDock Vina...');
  ui.setDockingBusy(false);

  ui.setDockingResult({
    complex_id: '3HTB',
    engine_mode: 'vina:vinardo',
    binary_version: 'AutoDock Vina v1.2.7',
    compute_backend: 'cpu (8 Vina threads)',
    poses: [
      {
        pose_id: 1,
        affinity_kcal: -7.12,
        rmsd_lb: 0.0,
        rmsd_ub: 0.0,
        ligand_efficiency: 0.593,
        hbond_count: 1,
        coords_centered: [0, 0, 0],
        source_engine: 'vinardo',
        engine_rank: 1,
        consensus_score: -7.12,
      },
    ],
    artifacts: {
      poses_sdf: 'MDL...',
      poses_pdbqt: 'MODEL 1\nREMARK VINA RESULT: -7.120 0.000 0.000\nENDMDL\n',
    },
  });

  const artifactsText = mount.querySelector('#dock-artifacts-bar').textContent;
  assert.match(artifactsText, /poses\.sdf/);
  assert.match(artifactsText, /poses\.pdbqt/);
  assert.match(mount.querySelector('#dock-poses-tbody').textContent, /VR/);
});

test('Tab 1 Docking 4-engine switcher chips, Browse pickers, and setDockingResult(null) badge preservation', async () => {
  const pickedKinds = [];
  const pathChanges = [];
  const { mount, ui } = createMountedWorkbench({
    onPickBinaryFile: async (kind) => {
      pickedKinds.push(kind);
      return kind === 'vina' ? 'D:\\bins\\vina.exe' : 'D:\\bins\\kite.exe';
    },
    onBinaryPathChange: (kind, p) => pathChanges.push({ kind, path: p }),
  });

  const engineChips = mount.querySelector('#dock-engine-chips');
  const pipeSel = mount.querySelector('#dock-pipeline-select');
  const btnRunDock = mount.querySelector('#btn-run-docking');
  const badgeEl = mount.querySelector('#dock-engine-badge');
  assert.ok(engineChips && pipeSel && btnRunDock && badgeEl);

  const chipFor = (pipeline) => mount.querySelector(`[data-dock-pipeline="${pipeline}"]`);
  assert.ok(chipFor('dock') && chipFor('dock_native') && chipFor('gnina_original') && chipFor('vina'));

  chipFor('dock_native').click();
  assert.equal(pipeSel.value, 'dock_native');
  assert.equal(btnRunDock.textContent, 'Run KITE Native Search');
  assert.equal(chipFor('dock_native').classList.contains('active'), true);

  chipFor('gnina_original').click();
  assert.equal(pipeSel.value, 'gnina_original');
  assert.equal(btnRunDock.textContent, 'Run GNINA v1.3.3 Original');

  chipFor('vina').click();
  assert.equal(pipeSel.value, 'vina');
  assert.equal(btnRunDock.textContent, 'Run AutoDock Vina');

  chipFor('dock').click();
  assert.equal(pipeSel.value, 'dock');
  assert.equal(btnRunDock.textContent, 'Run KITE Apex Docking');

  // Browse buttons populate override inputs and fire persistence callbacks
  mount.querySelector('#btn-browse-kite-bin').click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(mount.querySelector('#dock-kite-bin-path').value, 'D:\\bins\\kite.exe');

  chipFor('vina').click();
  mount.querySelector('#btn-browse-vina-bin').click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(mount.querySelector('#dock-vina-bin-path').value, 'D:\\bins\\vina.exe');
  assert.deepEqual(pickedKinds, ['kite', 'vina']);
  assert.deepEqual(pathChanges, [
    { kind: 'kite', path: 'D:\\bins\\kite.exe' },
    { kind: 'vina', path: 'D:\\bins\\vina.exe' },
  ]);

  // setDockingResult(null) syncs active engine badge rather than showing stale 'External CLI'
  ui.setDockingCapabilities({
    detected_cpu_cores: 8,
    resolved_kite_bin_path: null,
    resolved_vina_bin_path: 'D:\\bins\\vina.exe',
    vina_binary_version: 'AutoDock Vina v1.2.7',
    discovered_binaries: [],
    discovered_vina_binaries: [],
  });
  ui.setDockingResult(null);
  assert.equal(badgeEl.textContent, 'AutoDock Vina v1.2.7');
  assert.notEqual(badgeEl.textContent, 'External CLI');
});

test('Tab 3 Studio HUD switches cleanly between WebGPU OIDN and WebGL2 PBR Fallback diagnostics', () => {
  const { mount, ui } = createMountedWorkbench();
  const oidnBadge = mount.querySelector('#oidn-badge');
  const pill = mount.querySelector('#viewport-pill');
  const sppEl = mount.querySelector('#diag-spp');
  const storageEl = mount.querySelector('#diag-storage');
  const featuresRow = mount.querySelector('#webgpu-features-row');

  ui.updateEngineState({
    renderBackend: 'webgl2',
    fallbackReason: 'WebGPU API (navigator.gpu) is unavailable in this browser/WebView.',
    complex: '2HYY',
    preset: 'active-scene',
    stage: 'complete',
    complete: true,
    triangles: 48210,
    buildMs: 120,
    bvhInitMs: 0,
    renderElapsedMs: 38,
    samples: null,
    targetSamples: 96,
    diagnostics: {
      renderBackend: 'webgl2',
      fallbackReason: 'WebGPU API (navigator.gpu) is unavailable in this browser/WebView.',
      gpu: {
        adapterName: 'Mesa Intel UHD (WebGL2 Fallback)',
        vendor: 'Intel',
        architecture: 'WebGL2 Raster PBR',
        limits: {
          maxStorageBufferBindingSize: 0,
          maxComputeWorkgroupStorageSize: 0,
          maxTextureDimension2D: 8192,
        },
        crossOriginIsolated: false,
      },
      oidn: { supported: false, enabled: false, complete: false, running: false, progress: 0, error: null },
      deviceLostCount: 0,
    },
  });

  assert.equal(oidnBadge.textContent, 'WebGL2 Fallback');
  assert.equal(oidnBadge.className, 'kite-badge warn');
  assert.match(pill.textContent, /WEBGL2 PBR \(NO WEBGPU\)/);
  assert.doesNotMatch(pill.textContent, /COMPLETE \(OIDN\)/);
  assert.equal(sppEl.textContent, 'WebGL2 PBR (1-pass)');
  assert.equal(storageEl.textContent, 'N/A (WebGL2)');
  assert.match(featuresRow.textContent, /WebGL2 Fallback/);

  ui.updateEngineState({
    renderBackend: 'webgpu',
    complex: '2HYY',
    preset: 'active-scene',
    stage: 'complete',
    complete: true,
    triangles: 48210,
    buildMs: 120,
    bvhInitMs: 95,
    renderElapsedMs: 4200,
    samples: { avg: 96, samplesPerSecond: 24.5 },
    targetSamples: 96,
    diagnostics: {
      renderBackend: 'webgpu',
      gpu: {
        adapterName: 'RTX 4070',
        vendor: 'nvidia',
        architecture: 'ada',
        hasShaderF16: true,
        hasSubgroups: true,
        hasTimestampQuery: true,
        limits: {
          maxStorageBufferBindingSize: 134217728,
          maxComputeWorkgroupStorageSize: 32768,
          maxTextureDimension2D: 16384,
        },
        crossOriginIsolated: false,
      },
      oidn: { supported: true, enabled: true, complete: true, running: false, progress: 1, error: null },
      deviceLostCount: 0,
    },
  });

  assert.equal(oidnBadge.textContent, 'OIDN Complete');
  assert.match(pill.textContent, /COMPLETE \(OIDN\)/);
  assert.match(sppEl.textContent, /96\.0\/96/);
});

test('Tab 3 WebGPU browser handoff panel shows for Tauri WebGL2 fallback and launches URL cleanly', async () => {
  let browserLaunchCalls = 0;
  const { mount, ui } = createMountedWorkbench({
    transportKind: 'tauri-ipc',
    onOpenStudioInBrowser: () => {
      browserLaunchCalls += 1;
    },
  });

  const box = mount.querySelector('#studio-browser-handoff-box');
  const btn = mount.querySelector('#btn-open-browser-studio');
  const urlRow = mount.querySelector('#studio-browser-url-row');
  const urlInput = mount.querySelector('#studio-browser-url-input');
  const statusEl = mount.querySelector('#studio-browser-status');
  assert.ok(box && btn && urlRow && urlInput && statusEl);
  assert.notEqual(box.style.display, 'block');
  assert.match(box.getAttribute('style') || '', /display:\s*none/);

  ui.updateEngineState({
    renderBackend: 'webgl2',
    fallbackReason: 'WebGPU API unavailable',
    complex: '2HYY',
    preset: 'active-scene',
    stage: 'complete',
    complete: true,
    triangles: 42000,
    buildMs: 80,
    bvhInitMs: 0,
    renderElapsedMs: 25,
    samples: null,
    targetSamples: 96,
    diagnostics: {
      renderBackend: 'webgl2',
      gpu: {
        adapterName: 'llvmpipe (WebGL2 Fallback)',
        vendor: 'Mesa',
        architecture: 'WebGL2 Software PBR',
        limits: { maxTextureDimension2D: 8192 },
        crossOriginIsolated: false,
      },
      oidn: { supported: false, enabled: false, complete: false, running: false, progress: 0 },
      deviceLostCount: 0,
    },
  });
  assert.equal(box.style.display, 'block');

  btn.click();
  assert.equal(browserLaunchCalls, 1);

  ui.setBrowserStudioLaunch({
    url: 'http://127.0.0.1:47821/?tab=studio&handoff=1&complex=2HYY&daemon=http%3A%2F%2F127.0.0.1%3A47821&token=abc',
    launched: true,
    launched_browser: 'Google Chrome (Windows)',
  });
  assert.equal(urlRow.style.display, 'block');
  assert.match(urlInput.value, /tab=studio&handoff=1/);
  assert.match(statusEl.textContent, /Google Chrome \(Windows\)/);

  // Hidden when native WebGPU is active
  ui.updateEngineState({
    renderBackend: 'webgpu',
    complex: '2HYY',
    preset: 'active-scene',
    stage: 'complete',
    complete: true,
    triangles: 42000,
    buildMs: 80,
    bvhInitMs: 90,
    renderElapsedMs: 3200,
    samples: { avg: 96, samplesPerSecond: 30 },
    targetSamples: 96,
    diagnostics: {
      renderBackend: 'webgpu',
      gpu: {
        adapterName: 'RTX 4070',
        vendor: 'nvidia',
        architecture: 'ada',
        hasShaderF16: true,
        hasSubgroups: true,
        hasTimestampQuery: true,
        limits: {
          maxStorageBufferBindingSize: 134217728,
          maxComputeWorkgroupStorageSize: 32768,
          maxTextureDimension2D: 16384,
        },
        crossOriginIsolated: false,
      },
      oidn: { supported: true, enabled: true, complete: true, running: false, progress: 1 },
      deviceLostCount: 0,
    },
  });
  assert.equal(box.style.display, 'none');
});

test('Tab 3 streamlines to Blender Render Studio launcher + Level camera control and hides in Web Edition', async () => {
  const launchedModes = [];
  let detectCalls = 0;
  let openStudioCalls = 0;
  let levelCalls = 0;

  const { mount, ui } = createMountedWorkbench({
    transportKind: 'tauri-ipc',
    onDetectBlender: () => {
      detectCalls += 1;
    },
    onOpenBlenderStudio: () => {
      openStudioCalls += 1;
    },
    onRunBlenderRender: (mode) => {
      launchedModes.push(mode);
    },
    onLevelStudioCamera: () => {
      levelCalls += 1;
    },
  });

  const btnLevel = mount.querySelector('#btn-level-studio-camera');
  assert.ok(btnLevel, 'Level camera button should exist in Tab 3');
  btnLevel.click();
  assert.equal(levelCalls, 1);

  const card = mount.querySelector('#blender-bridge-card');
  const statusBadge = mount.querySelector('#blender-status-badge');
  const pathInfo = mount.querySelector('#blender-path-info');
  const btnDetect = mount.querySelector('#btn-detect-blender');
  const btnOpenStudio = mount.querySelector('#btn-open-blender-studio');
  const btnViewport = mount.querySelector('#btn-blender-open-viewport');
  const progressBox = mount.querySelector('#blender-progress-box');
  const progressStage = mount.querySelector('#blender-progress-stage');
  const progressPct = mount.querySelector('#blender-progress-pct');

  assert.ok(card && statusBadge && pathInfo && btnDetect && btnOpenStudio && btnViewport);
  assert.equal(card.hasAttribute('hidden'), false);
  assert.match(card.textContent, /Render with Blender/i);
  assert.equal(card.textContent.includes('Blender Studio'), false);
  // Cluttered Tab 3 sub-controls moved into KITE Render with Blender window
  assert.equal(mount.querySelector('#blender-samples-input'), null);

  ui.setBlenderCapabilities({
    available: true,
    resolved_path: 'C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe',
    version: 'Blender 5.3.1',
    candidates: [],
    env_override_set: false,
  });
  assert.equal(statusBadge.textContent, 'Blender 5.3.1');
  assert.equal(statusBadge.className, 'kite-badge ok');
  assert.match(pathInfo.textContent, /Blender 5\.3/);

  const updatedCfg = ui.setBlenderConfig({
    blender_bin_path: 'C:\\Custom\\blender.exe',
  });
  assert.equal(updatedCfg.blender_bin_path, 'C:\\Custom\\blender.exe');

  btnDetect.click();
  btnOpenStudio.click();
  btnViewport.click();
  assert.equal(detectCalls, 1);
  assert.equal(openStudioCalls, 1);
  assert.deepEqual(launchedModes, ['open_viewport']);

  ui.setBlenderRunning(true, 'mini_studio');
  assert.equal(btnOpenStudio.disabled, true);
  assert.equal(progressBox.style.display, 'block');

  ui.setBlenderProgress({
    stage: 'exporting',
    percent: 45,
    message: 'Staging .glb for Blender Studio...',
  });
  assert.equal(progressStage.textContent, 'Staging .glb for Blender Studio...');
  assert.equal(progressPct.textContent, '45%');

  ui.setBlenderRunning(false);
  assert.equal(btnOpenStudio.disabled, false);
  assert.equal(progressBox.style.display, 'none');

  // Hidden in Web Edition
  const webEnv = createMountedWorkbench({ transportKind: 'vite-static' });
  const webCard = webEnv.mount.querySelector('#blender-bridge-card');
  assert.equal(webCard.hasAttribute('hidden'), true);
});

test('Topbar AI Bridge button defaults OFF, fires toggle callback, updates status badge, and hides in Web Edition', () => {
  const toggledValues = [];
  const { mount, ui } = createMountedWorkbench({
    onToggleAiBridge: (next) => {
      toggledValues.push(next);
    },
  });

  const btn = mount.querySelector('#btn-ai-bridge');
  assert.ok(btn, 'Topbar #btn-ai-bridge button should exist in desktop mode');
  assert.equal(btn.hasAttribute('hidden'), false);
  assert.equal(btn.getAttribute('aria-pressed'), 'false');
  assert.equal(btn.textContent.trim(), 'AI Bridge: OFF');

  btn.click();
  assert.deepEqual(toggledValues, [true]);

  ui.setAiBridgeBadge({ enabled: true, connected: false });
  assert.equal(btn.getAttribute('aria-pressed'), 'true');
  assert.equal(btn.textContent.trim(), 'AI Bridge: Connecting');
  assert.ok(btn.className.includes('active'));

  ui.setAiBridgeBadge({ enabled: true, connected: true });
  assert.equal(btn.textContent.trim(), 'AI Bridge: ON');
  assert.ok(btn.className.includes('connected'));

  ui.setAiBridgeBadge({ enabled: true, connected: true, activeTool: 'apply_view' });
  assert.equal(btn.textContent.trim(), 'AI: apply_view');
  assert.ok(btn.className.includes('busy'));

  btn.click();
  assert.deepEqual(toggledValues, [true, false]);

  ui.setAiBridgeBadge({ enabled: false, connected: false });
  assert.equal(btn.getAttribute('aria-pressed'), 'false');
  assert.equal(btn.textContent.trim(), 'AI Bridge: OFF');

  const webEnv = createMountedWorkbench({ transportKind: 'vite-static' });
  const webBtn = webEnv.mount.querySelector('#btn-ai-bridge');
  assert.ok(webBtn);
  assert.equal(webBtn.hasAttribute('hidden'), true);
});

test('Tab 1 redocking comparison bar, dual-color legend, crystal RMSD display, and Crystal Overlay toggle work end-to-end', () => {
  const overlayToggles = [];
  const { mount, ui, events } = createMountedWorkbench({
    onToggleCrystalOverlay: (visible) => {
      overlayToggles.push(visible);
    },
  });

  const redockBar = mount.querySelector('#dock-redock-bar');
  const redockRmsdBadge = mount.querySelector('#dock-redock-rmsd');
  const btnToggleOverlay = mount.querySelector('#btn-toggle-crystal-overlay');
  const btnAnalyzeOverlay = mount.querySelector('#btn-analyze-crystal-overlay');
  const analyzeBadge = mount.querySelector('#analyze-pose-badge');
  const legendEl = mount.querySelector('#molstar-legend');

  assert.ok(redockBar);
  assert.equal(redockBar.style.display, 'none');
  assert.equal(btnAnalyzeOverlay.style.display, 'none');

  // 1. Redocking result displays Crystal Ref + Redocked #1 + RMSD 0.58 A across Tab 1, Tab 2, and Legend
  ui.setDockingResult({
    run_id: 42,
    complex_id: '2HYY',
    ligand_id: null,
    is_redocking: true,
    crystal_ligand_res: 'STI',
    best_crystal_rmsd_angstrom: 0.58,
    engine_mode: 'vina:vina',
    binary_version: 'AutoDock Vina v1.2.7',
    compute_backend: 'cpu (8 Vina threads)',
    poses: [
      {
        pose_id: 1,
        source_engine: 'vina',
        affinity_kcal: -11.4,
        native_score: -11.4,
        rmsd_lb: 0.0,
        rmsd_ub: 0.0,
        crystal_rmsd_angstrom: 0.58,
        crystal_rmsd_raw_angstrom: 1.42,
        ligand_efficiency: 0.308,
        hbond_count: 5,
      },
      {
        pose_id: 2,
        source_engine: 'vina',
        affinity_kcal: -10.1,
        native_score: -10.1,
        rmsd_lb: 2.3,
        rmsd_ub: 3.1,
        crystal_rmsd_angstrom: 2.65,
        crystal_rmsd_raw_angstrom: 2.9,
        ligand_efficiency: 0.273,
        hbond_count: 3,
      },
    ],
  });

  assert.equal(redockBar.style.display, 'flex');
  assert.equal(btnAnalyzeOverlay.style.display, 'inline-flex');
  assert.equal(mount.querySelector('#dock-redock-crystal-label').textContent, 'Crystal STI');
  assert.equal(mount.querySelector('#dock-redock-pose-label').textContent, 'Redocked #1');
  assert.equal(redockRmsdBadge.textContent, 'RMSD 0.58 Å');
  assert.equal(redockRmsdBadge.className, 'kite-badge ok');
  assert.match(mount.querySelector('#dock-poses-tbody').innerHTML, /0\.58 Å/);
  assert.match(mount.querySelector('#dock-pose-breakdown').innerHTML, /Crystal RMSD.*0\.58 Å/);
  assert.match(analyzeBadge.textContent, /Pose #1 .*RMSD 0\.58 Å/);
  assert.match(legendEl.innerHTML, /#d97706/);
  assert.match(legendEl.innerHTML, /#10b981/);
  assert.match(legendEl.innerHTML, /Crystal STI/);
  assert.match(legendEl.innerHTML, /Redocked #1/);
  assert.match(legendEl.innerHTML, /RMSD 0\.58 Å/);

  // 2. Selecting Pose #2 updates RMSD badge and pose breakdown
  const pose2Row = mount.querySelector('tr[data-pose-id="2"]');
  pose2Row.click();
  assert.equal(events.selectedPoses.length, 1);
  assert.equal(redockRmsdBadge.textContent, 'RMSD 2.65 Å');
  assert.equal(redockRmsdBadge.className, 'kite-badge accent');
  assert.equal(mount.querySelector('#dock-redock-pose-label').textContent, 'Redocked #2');
  assert.match(analyzeBadge.textContent, /Pose #2 .*RMSD 2\.65 Å/);

  // 3. Toggling Crystal Overlay independently hides Crystal STI while keeping Redocked #2 visible
  btnToggleOverlay.click();
  assert.deepEqual(overlayToggles, [false]);
  assert.equal(btnToggleOverlay.getAttribute('aria-pressed'), 'false');
  assert.equal(btnAnalyzeOverlay.getAttribute('aria-pressed'), 'false');
  assert.doesNotMatch(legendEl.innerHTML, /#d97706/);
  assert.doesNotMatch(legendEl.innerHTML, /Crystal STI/);
  assert.match(legendEl.innerHTML, /#10b981/);
  assert.match(legendEl.innerHTML, /Redocked #2/);

  btnAnalyzeOverlay.click();
  assert.deepEqual(overlayToggles, [false, true]);
  assert.equal(btnToggleOverlay.getAttribute('aria-pressed'), 'true');
  assert.match(legendEl.innerHTML, /#d97706/);
  assert.match(legendEl.innerHTML, /Crystal STI/);
  assert.match(legendEl.innerHTML, /#10b981/);

  // 4. External library ligand docking hides redocking bar and falls back to rmsd_lb
  ui.setDockingResult({
    run_id: 43,
    complex_id: '2HYY',
    ligand_id: 'lig_01',
    is_redocking: false,
    engine_mode: 'vina:vina',
    poses: [
      {
        pose_id: 1,
        source_engine: 'vina',
        affinity_kcal: -8.5,
        rmsd_lb: 0.0,
        rmsd_ub: 0.0,
        ligand_efficiency: 0.28,
        hbond_count: 2,
      },
    ],
  });
  assert.equal(redockBar.style.display, 'none');
  assert.equal(btnAnalyzeOverlay.style.display, 'none');
  assert.doesNotMatch(mount.querySelector('#dock-poses-tbody').textContent, /0\.58 Å/);
  assert.doesNotMatch(legendEl.innerHTML, /Crystal STI/);
});

test('Tab 2 & Tab 3 independent Crystal vs Redocked ligand controls, styling, and Analysis Target work end-to-end', () => {
  const repChanges = [];
  const sceneChanges = [];
  const targetSelections = [];
  const { mount, ui } = createMountedWorkbench({
    onRepresentationChange: (reps) => repChanges.push(reps),
    onSceneAppearanceChange: (app) => sceneChanges.push(app),
    onSelectAnalyzeLigandTarget: (target) => targetSelections.push(target),
  });

  assert.equal(mount.querySelector('#comp-mat-badge').textContent, '7 layers');
  assert.equal(mount.querySelector('#analyze-ligand-target-bar').style.display, 'none');
  assert.equal(mount.querySelector('#rep-crystal-ligand').style.display, 'none');
  assert.equal(mount.querySelector('#analyze-crystal-appearance').style.display, 'none');

  ui.setDockingResult({
    run_id: 77,
    complex_id: '2HYY',
    ligand_id: null,
    is_redocking: true,
    crystal_ligand_res: 'STI',
    best_crystal_rmsd_angstrom: 0.45,
    poses: [
      {
        pose_id: 1,
        source_engine: 'vina',
        affinity_kcal: -10.5,
        crystal_rmsd_angstrom: 0.45,
        hbond_count: 6,
      },
    ],
  });

  assert.equal(mount.querySelector('#analyze-ligand-target-bar').style.display, 'flex');
  assert.equal(mount.querySelector('#rep-crystal-ligand').style.display, 'inline-flex');
  assert.equal(mount.querySelector('#analyze-crystal-appearance').style.display, 'block');
  assert.equal(mount.querySelector('#rep-ligand').textContent, 'Redocked Ligand');
  assert.equal(mount.querySelector('#btn-analyze-target-crystal').textContent, 'Crystal STI');

  // Toggle Redocked Ligand OFF -> Crystal Ligand remains ON
  mount.querySelector('#rep-ligand').click();
  assert.equal(repChanges.at(-1).ligand, false);
  assert.equal(repChanges.at(-1).crystalLigand, true);

  // Customize Redocked Ligand texture/color independently
  const ligMatSel = mount.querySelector('#analyze-ligand-material');
  ligMatSel.value = 'polished-metal';
  ligMatSel.dispatchEvent('change');
  const ligColMode = mount.querySelector('#analyze-ligand-colormode');
  ligColMode.value = 'uniform';
  ligColMode.dispatchEvent('change');
  const ligColInp = mount.querySelector('#analyze-ligand-color');
  ligColInp.value = '#2563eb';
  ligColInp.dispatchEvent('input');

  assert.equal(sceneChanges.at(-1).components.ligand.material, 'polished-metal');
  assert.equal(sceneChanges.at(-1).components.ligand.colorMode, 'uniform');
  assert.equal(sceneChanges.at(-1).components.ligand.color, '#2563eb');
  assert.equal(mount.querySelector('#dock-pose-color').value, '#2563eb');
  assert.equal(sceneChanges.at(-1).components.crystalLigand.color, '#d97706');

  // Customize Crystal Reference style/texture/color independently
  const crystStyleSel = mount.querySelector('#analyze-crystal-style');
  crystStyleSel.value = 'ball-and-stick';
  crystStyleSel.dispatchEvent('change');
  const crystMatSel = mount.querySelector('#analyze-crystal-material');
  crystMatSel.value = 'matte-clay';
  crystMatSel.dispatchEvent('change');
  const crystColMode = mount.querySelector('#analyze-crystal-colormode');
  crystColMode.value = 'cpk';
  crystColMode.dispatchEvent('change');
  const crystColInp = mount.querySelector('#analyze-crystal-color');
  crystColInp.value = '#f59e0b';
  crystColInp.dispatchEvent('input');

  const lastApp = sceneChanges.at(-1);
  assert.equal(lastApp.crystalLigandStyle, 'ball-and-stick');
  assert.equal(lastApp.components.crystalLigand.material, 'matte-clay');
  assert.equal(lastApp.components.crystalLigand.colorMode, 'cpk');
  assert.equal(lastApp.components.crystalLigand.color, '#f59e0b');
  assert.equal(mount.querySelector('#dock-crystal-color').value, '#f59e0b');
  assert.equal(mount.querySelector('[data-comp-mat="crystalLigand"]').value, 'matte-clay');

  // Tab 3 Tune crystalLigand syncs back to Tab 2 style dropdown
  mount.querySelector('[data-comp-tune="crystalLigand"]').click();
  assert.equal(mount.querySelector('#comp-tune-crystal-geom').style.display, 'block');
  const studioCrystStyle = mount.querySelector('#studio-crystal-ligand-style');
  studioCrystStyle.value = 'spacefill';
  studioCrystStyle.dispatchEvent('change');
  assert.equal(mount.querySelector('#analyze-crystal-style').value, 'spacefill');

  // Analysis Target switcher
  mount.querySelector('#btn-analyze-target-crystal').click();
  mount.querySelector('#btn-analyze-target-pose').click();
  assert.deepEqual(targetSelections, ['crystal', 'pose']);
});

test('main.js window.__KITE_STUDIO__ forwards dual Crystal Overlay options for redocking vs library ligands', async (t) => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevSetInterval = globalThis.setInterval;
  const activeIntervals = [];

  const appMount = new MockElement('div');
  appMount.id = 'app';
  const poseCalls = [];
  const overlayToggleCalls = [];

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        specifier === '@kite-studio/ui/theme.css' ||
        specifier === '@kite-studio/viewer-molstar' ||
        specifier === '@kite-studio/studio-pathtracer'
      ) {
        return { shortCircuit: true, url: `kite-redock-mock:///${specifier}` };
      }
      if (specifier === '@kite-studio/bridge') {
        const bridgeUrl = new URL('../../bridge/src/index.js', import.meta.url).href;
        return { shortCircuit: true, url: `kite-redock-bridge:///${encodeURIComponent(bridgeUrl)}` };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (url === 'kite-redock-mock:///@kite-studio/ui/theme.css') {
        return { shortCircuit: true, format: 'module', source: 'export default "";' };
      }
      if (url === 'kite-redock-mock:///@kite-studio/viewer-molstar') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export class MolstarViewer {
              async init() {}
              async loadPdbText() { return { ligandCentroid: [13, 22, 5.5] }; }
              async setGridBox() {}
              async applyPoseCoords(coords, centroid, topology, poseOptions) {
                globalThis.__KITE_REDOCK_POSE_CALLS__.push({ coords, centroid, topology, poseOptions });
                return true;
              }
              async setShowCrystalReference(v) {
                globalThis.__KITE_REDOCK_TOGGLE_CALLS__.push(v);
                return true;
              }
              async setRepresentations() {}
              async applySceneAppearance() {}
              async setLigandSurfaceMesh() { return true; }
              async clearLigandSurfaceMesh() { return true; }
              setResidueLabels() { return 0; }
              focusLigand() { return true; }
              focusResidue() { return true; }
              highlightResidue() { return true; }
              clearHighlight() {}
              focusAtoms() { return true; }
              setMeasurementMode() {}
              setCallbacks() {}
              setMeasurements() {}
              resize() {}
              getStats() { return { fps: 60 }; }
            }
          `,
        };
      }
      if (url === 'kite-redock-mock:///@kite-studio/studio-pathtracer') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            ${STUDIO_PATHTRACER_BLENDER_REEXPORTS}
            export const COMPLEX_CONFIGS = {
              '2HYY': { title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligandRes: 'STI' },
            };
            export const PRESET_DEFINITIONS = [{ id: 'active-scene', label: '0. Active Scene' }];
            export class StudioEngine {
              async init() {}
              async setComplexFromPdb() {}
              async setSceneAppearance() {}
              async setPreset() {}
              async setLigandPoseStatic() {}
              async setShowCrystalReference() {}
              setOverlayLabels() {}
              setLabelLayer() {}
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              async applyCameraSnapshot(s) { return s; }
              resize() {}
              getState() { return { stage: 'standby', complete: false }; }
              getDiagnostics() { return { gpu: null, oidn: null, deviceLostCount: 0 }; }
            }
          `,
        };
      }
      if (url.startsWith('kite-redock-bridge:///')) {
        const realHref = decodeURIComponent(url.slice('kite-redock-bridge:///'.length));
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            import * as realBridge from ${JSON.stringify(realHref)};
            export * from ${JSON.stringify(realHref)};
            export function createKiteBridge(options) {
              const b = realBridge.createKiteBridge(options);
              b.runDockingJob = async (spec) => {
                const isRedock = !spec.ligand_id;
                return {
                  run_id: isRedock ? 11 : 12,
                  complex_id: spec.complex_id,
                  ligand_id: spec.ligand_id ?? null,
                  is_redocking: isRedock,
                  crystal_ligand_res: isRedock ? 'STI' : null,
                  best_crystal_rmsd_angstrom: isRedock ? 0.64 : null,
                  engine_mode: 'vina:vina',
                  pipeline: spec.pipeline,
                  grid_box: spec.grid_box,
                  ligand_centroid: [14.2514, 15.2825, 17.6323],
                  poses: [{
                    pose_id: 1,
                    source_engine: 'vina',
                    affinity_kcal: -10.8,
                    rmsd_lb: 0.0,
                    rmsd_ub: 0.0,
                    crystal_rmsd_angstrom: isRedock ? 0.64 : null,
                    crystal_rmsd_raw_angstrom: isRedock ? 1.52 : null,
                    ligand_efficiency: 0.29,
                    hbond_count: 4,
                    coords_centered: isRedock ? new Array(37 * 3).fill(0) : [0, 0, 0, 1.4, 0, 0],
                  }],
                };
              };
              return b;
            }
          `,
        };
      }
      return nextLoad(url, context);
    },
  });

  globalThis.__KITE_REDOCK_POSE_CALLS__ = poseCalls;
  globalThis.__KITE_REDOCK_TOGGLE_CALLS__ = overlayToggleCalls;
  globalThis.window = {
    location: { search: '', origin: 'http://localhost:5181' },
    crossOriginIsolated: false,
    addEventListener() {},
  };
  globalThis.document = {
    getElementById(id) {
      return id === 'app' ? appMount : null;
    },
  };
  globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  globalThis.setInterval = (...args) => {
    const id = prevSetInterval(...args);
    if (id && typeof id.unref === 'function') id.unref();
    activeIntervals.push(id);
    return id;
  };

  t.after(() => {
    hooks.deregister();
    for (const id of activeIntervals) clearInterval(id);
    globalThis.setInterval = prevSetInterval;
    delete globalThis.__KITE_REDOCK_POSE_CALLS__;
    delete globalThis.__KITE_REDOCK_TOGGLE_CALLS__;
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
  });

  const mainUrl = `${new URL('../../../apps/shell-tauri/src/main.js', import.meta.url).href}?redockTest=1`;
  await import(mainUrl);

  const deadline = Date.now() + 5000;
  while (!globalThis.window.__KITE_STUDIO__ && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 15));
  }

  const api = globalThis.window.__KITE_STUDIO__;
  assert.ok(api);

  // 1. Bound crystal redocking -> showCrystalReference=true + crystalRmsd=0.64 + auto-sticks
  assert.equal(appMount.querySelector('#dock-ligand-style-select').value, 'ball-and-stick');
  await api.runDocking({ pipeline: 'vina', ligand_id: null });
  assert.equal(poseCalls.length, 1);
  assert.equal(poseCalls[0].poseOptions.showCrystalReference, true);
  assert.equal(poseCalls[0].poseOptions.crystalRmsd, 0.64);
  assert.equal(appMount.querySelector('#dock-ligand-style-select').value, 'sticks');
  assert.match(appMount.querySelector('#molstar-pill').textContent, /RMSD 0\.64 Å/);

  // 2. Toggle overlay OFF -> ON, switch Analysis Target, and verify dual-ligand API
  await api.setCrystalOverlayVisible(false);
  await api.setCrystalOverlayVisible(true);
  assert.deepEqual(overlayToggleCalls, [false, true]);
  assert.ok(api.getSequence()?.selectable_atoms?.some((a) => a.source === 'crystal_ligand'));
  await api.setAnalyzeLigandTarget('crystal');
  assert.equal(api.getAnalyzeLigandTarget(), 'crystal');
  assert.equal(appMount.querySelector('#btn-analyze-target-crystal').classList.contains('active'), true);
  await api.setAnalyzeLigandTarget('pose');
  assert.equal(api.getAnalyzeLigandTarget(), 'pose');
  await api.setRepresentations({
    ligand: false,
    crystalLigand: true,
    crystalLigandStyle: 'spacefill',
    crystalLigandColor: '#2563eb',
    crystalLigandMaterial: 'polished-metal',
  });
  const dualApp = api.getSceneAppearance();
  assert.equal(dualApp.components.ligand.visible, false);
  assert.equal(dualApp.components.crystalLigand.visible, true);
  assert.equal(dualApp.crystalLigandStyle, 'spacefill');
  assert.equal(dualApp.components.crystalLigand.color, '#2563eb');
  assert.equal(dualApp.components.crystalLigand.material, 'polished-metal');
  assert.equal(appMount.querySelector('#analyze-crystal-style').value, 'spacefill');
  await api.setRepresentations({ ligand: true });

  // 3. External library ligand docking -> showCrystalReference=false + crystalRmsd=null
  const up = await api.uploadLigands([
    {
      filename: 'ext_lib.sdf',
      content: [
        'ExtLig',
        '  KITE',
        '',
        '  2  1  0  0  0  0  0  0  0  0999 V2000',
        '    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0',
        '    1.4000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0',
        '  1  2  1  0  0  0  0',
        'M  END',
        '$$$$',
      ].join('\n'),
    },
  ]);
  const extLigId = up.added[0].ligand_id;
  await api.runDocking({ pipeline: 'vina', ligand_id: extLigId });
  assert.equal(poseCalls.length, 2);
  assert.equal(poseCalls[1].poseOptions.showCrystalReference, false);
  assert.equal(poseCalls[1].poseOptions.crystalRmsd, null);
});

test('Tab 1 Apex+ preset, Boltz-2 Affinity controls, hybrid anchor badge, and 1-click rescore work', () => {
  let rescorePayload = null;
  const { mount, ui } = createMountedWorkbench({
    onRunApexRescore: (req) => {
      rescorePayload = req;
    },
  });

  ui.setDockingCapabilities({
    detected_cpu_cores: 16,
    resolved_kite_bin_path: 'C:\\tools\\kite.exe',
    binary_version: '1.0.0',
    supports_apex_plus: true,
    supports_boltz2_affinity: true,
    supports_universal_rescore: true,
    resolved_affinity_bin_path: 'C:\\tools\\kite_affinity.exe',
    affinity_binary_version: '2.0.0',
    discovered_binaries: [{ path: 'C:\\tools\\kite.exe', version: '1.0.0', source: 'path' }],
  });

  const tierText = mount.querySelector('#dock-tier-badges').textContent;
  assert.match(tierText, /Affinity GPU: 2\.0\.0/);
  assert.match(tierText, /Apex\+ \+ Boltz-2/);

  const apexPlusBtn = mount.querySelector('[data-dock-profile="apex_plus"]');
  assert.ok(apexPlusBtn);
  apexPlusBtn.click();

  assert.equal(mount.querySelector('#dock-affinity-enabled').checked, true);
  assert.match(mount.querySelector('#dock-active-generators').textContent, /kite2/);

  const msaSel = mount.querySelector('#dock-affinity-msa-mode');
  msaSel.value = 'auto_mmseqs2';
  msaSel.dispatchEvent('change');
  assert.equal(mount.querySelector('#dock-affinity-msa-network-warn').style.display, 'block');

  msaSel.value = 'local_a3m';
  msaSel.dispatchEvent('change');
  assert.equal(mount.querySelector('#dock-affinity-a3m-row').style.display, 'block');

  const cfg = ui.getDockingConfig();
  assert.equal(cfg.profile, 'apex_plus');
  assert.equal(cfg.affinity.enabled, true);
  assert.equal(cfg.affinity.msa_mode, 'local_a3m');

  ui.setDockingResult({
    run_id: 7,
    complex_id: '2HYY',
    engine_mode: 'kite-apex+:hybrid',
    hybrid_extra_pose_count: 1,
    boltz2_affinity: {
      affinity_mode: 'hybrid',
      gpu_device: 'cuda:0',
      n_poses_scored: 11,
      msa_source: 'query_only',
      hybrid_s_rank: 0.912,
      hybrid_pk: 8.65,
      best_p_bind: 0.94,
      warnings: [],
    },
    poses: [
      ...Array.from({ length: 10 }, (_, idx) => ({
        pose_id: idx + 1,
        source_engine: 'KITE3',
        cnn_score: 0.9 - idx * 0.02,
        cnn_affinity_pk: 8.1,
        native_score: -10.2,
        affinity_kcal: -10.2,
        rmsd_lb: idx * 0.4,
        hbond_count: 3,
        coords_centered: [0, 0, 0],
        origin: 'exported_top_n',
      })),
      {
        pose_id: 11,
        source_engine: 'KITE2',
        cnn_score: 0.85,
        cnn_affinity_pk: 8.65,
        native_score: -11.4,
        affinity_kcal: -11.4,
        rmsd_lb: 2.1,
        hbond_count: 4,
        coords_centered: [0, 0, 0],
        origin: 'appended_hybrid_candidate',
        boltz2_affinity: {
          affinity_rank: 1,
          input_pose_rank: 11,
          s_rank: 0.912,
          y_hat_log10_um: -2.65,
          est_pk: 8.65,
          p_bind: 0.94,
          in_anchor_basin: true,
        },
      },
    ],
  });

  assert.equal(mount.querySelector('#dock-poses-badge').textContent, '10 poses + 1 hybrid anchor');
  assert.match(mount.querySelector('#dock-boltz2-summary').textContent, /Hybrid pK/);
  assert.match(mount.querySelector('#dock-boltz2-summary').textContent, /8\.650/);

  const rescoreBtn = mount.querySelector('#btn-dock-boltz2-rescore');
  assert.equal(rescoreBtn.disabled, false);
  rescoreBtn.click();
  assert.ok(rescorePayload?.affinity?.enabled);
});

test('Tab 1 Stage B Rescore Top-N, Affinity CSV export, and Tab 2 Comparative Pose & IFP Explorer work', async () => {
  let topNReq = null;
  let affinityCsvClicked = 0;
  const focused = [];
  const { mount, ui } = createMountedWorkbench({
    onRunBatchRescoreTop: (req) => {
      topNReq = req;
    },
    onExportBatchAffinityCsv: () => {
      affinityCsvClicked += 1;
    },
    onSelectSequenceResidue: (res) => {
      focused.push(res);
    },
  });

  ui.setBatchReport({
    batch_id: 'batch_stage_b',
    complex_id: '2HYY',
    status: 'completed',
    total_ligands: 1,
    completed_ligands: 1,
    failed_ligands: 0,
    boltz2_affinity_enabled: true,
    results: [
      {
        rank: 1,
        ligand_id: 'lig_1',
        ligand_name: 'STI',
        status: 'completed',
        best_cnn_score: 0.92,
        best_cnn_affinity_pk: 8.2,
        best_affinity_kcal: -11.1,
        best_source_engine: 'KITE3',
        boltz2_affinity_rank: 1,
        boltz2_hybrid_pk: 8.75,
      },
    ],
  });

  mount.querySelector('#batch-rescore-top-n').value = '5';
  mount.querySelector('#btn-batch-rescore-top').click();
  assert.equal(topNReq.batch_id, 'batch_stage_b');
  assert.equal(topNReq.top_n_ligands, 5);
  assert.equal(topNReq.affinity.enabled, true);

  mount.querySelector('#btn-export-affinity-csv').click();
  assert.equal(affinityCsvClicked, 1);
  assert.match(mount.querySelector('#batch-results-tbody').textContent, /B2 8\.75/);

  ui.setPoseComparisonReport({
    complex_id: '2HYY',
    run_id: 7,
    cutoff_schema: 'kite-ifp-v2',
    candidates: [
      {
        candidate_index: 0,
        label: 'Crystal Reference',
        roles: ['crystal_reference'],
        is_crystal: true,
        source_engine: 'Crystal',
        crystal_rmsd_angstrom: 0,
        total_contacts: 3,
      },
      {
        candidate_index: 1,
        label: 'CNN Top-1',
        roles: ['cnn_top1', 'boltz2_top1'],
        pose_id: 1,
        is_crystal: false,
        source_engine: 'KITE3',
        crystal_rmsd_angstrom: 0.58,
        cnn_score: 0.93,
        est_pk: 8.75,
        total_contacts: 3,
      },
    ],
    pairwise: [
      { cand_a: 0, cand_b: 0, sym_rmsd_angstrom: 0, ifp_tanimoto: 1, shared_contacts: 2, unique_a: 0, unique_b: 0 },
      { cand_a: 0, cand_b: 1, sym_rmsd_angstrom: 0.58, ifp_tanimoto: 1, shared_contacts: 2, unique_a: 0, unique_b: 0 },
      { cand_a: 1, cand_b: 0, sym_rmsd_angstrom: 0.58, ifp_tanimoto: 1, shared_contacts: 2, unique_a: 0, unique_b: 0 },
      { cand_a: 1, cand_b: 1, sym_rmsd_angstrom: 0, ifp_tanimoto: 1, shared_contacts: 2, unique_a: 0, unique_b: 0 },
    ],
    residue_matrix: [
      {
        chain: 'A',
        res_seq: 25,
        ins_code: ' ',
        res_name: 'ASP',
        cells: [['HydrogenBond'], ['HydrogenBond']],
        is_conserved: true,
      },
    ],
  });

  assert.match(mount.querySelector('#pose-compare-schema-badge').textContent, /kite-ifp-v2 · 2 poses/);
  assert.match(mount.querySelector('#pose-compare-pairwise-table').textContent, /0\.58Å \/ 1\.00/);
  const row = mount.querySelector('.kite-ifp-row');
  assert.ok(row);
  row.click();
  assert.deepEqual(focused, [{ chain: 'A', res_seq: 25 }]);
});

test('main.js openMdSession open-then-close preserves prior MD session if opening fails and exposes comparePoses', async (t) => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevSetInterval = globalThis.setInterval;
  const activeIntervals = [];

  const appMount = new MockElement('div');
  appMount.id = 'app';
  const closed = [];
  let openAttempts = 0;

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        specifier === '@kite-studio/ui/theme.css' ||
        specifier === '@kite-studio/viewer-molstar' ||
        specifier === '@kite-studio/studio-pathtracer'
      ) {
        return { shortCircuit: true, url: `kite-mdcmp-mock:///${specifier}` };
      }
      if (specifier === '@kite-studio/bridge') {
        const bridgeUrl = new URL('../../bridge/src/index.js', import.meta.url).href;
        return { shortCircuit: true, url: `kite-mdcmp-bridge:///${encodeURIComponent(bridgeUrl)}` };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (url === 'kite-mdcmp-mock:///@kite-studio/ui/theme.css') {
        return { shortCircuit: true, format: 'module', source: 'export default "";' };
      }
      if (url === 'kite-mdcmp-mock:///@kite-studio/viewer-molstar') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export class MolstarViewer {
              async init() {}
              async loadPdbText() { return { ligandCentroid: [13, 22, 5.5] }; }
              async loadMdTopologyPdb(_pdb, meta) {
                return { complexId: meta?.complexId || 'MD', mdActive: true, atomCount: meta?.atomCount || 1 };
              }
              async applyMdFrame() { return true; }
              async setGridBox() {}
              async applyPoseCoords() { return true; }
              async setShowCrystalReference() { return true; }
              async setRepresentations() {}
              async applySceneAppearance() {}
              async setLigandSurfaceMesh() { return true; }
              async clearLigandSurfaceMesh() { return true; }
              setResidueLabels() { return 0; }
              focusLigand() { return true; }
              focusResidue() { return true; }
              highlightResidue() { return true; }
              clearHighlight() {}
              focusAtoms() { return true; }
              setMeasurementMode() {}
              setCallbacks() {}
              setMeasurements() {}
              resize() {}
              getStats() { return { fps: 60 }; }
            }
          `,
        };
      }
      if (url === 'kite-mdcmp-mock:///@kite-studio/studio-pathtracer') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            ${STUDIO_PATHTRACER_BLENDER_REEXPORTS}
            export const COMPLEX_CONFIGS = {
              '2HYY': { title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligandRes: 'STI' },
            };
            export const PRESET_DEFINITIONS = [{ id: 'active-scene', label: '0. Active Scene' }];
            export class StudioEngine {
              async init() {}
              async setComplexFromPdb() {}
              async setSceneAppearance() {}
              async setPreset() {}
              async setLigandPoseStatic() {}
              async setShowCrystalReference() {}
              setOverlayLabels() {}
              setLabelLayer() {}
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              async applyCameraSnapshot(s) { return s; }
              resize() {}
              getState() { return { stage: 'standby', complete: false }; }
              getDiagnostics() { return { gpu: null, oidn: null, deviceLostCount: 0 }; }
            }
          `,
        };
      }
      if (url.startsWith('kite-mdcmp-bridge:///')) {
        const realHref = decodeURIComponent(url.slice('kite-mdcmp-bridge:///'.length));
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            import * as realBridge from ${JSON.stringify(realHref)};
            export * from ${JSON.stringify(realHref)};
            export function createKiteBridge(options) {
              const b = realBridge.createKiteBridge(options);
              b.transport.openMdSession = async (req) => {
                globalThis.__KITE_MDCMP_STATE__.attempts += 1;
                if (globalThis.__KITE_MDCMP_STATE__.attempts === 1) {
                  return { session_id: 'md_first', topology_path: req.topology_path, frame_count: 2, atom_count: 1, dt_ps: 10 };
                }
                throw new Error('bad xtc');
              };
              b.transport.closeMdSession = async (sid) => {
                globalThis.__KITE_MDCMP_STATE__.closed.push(sid);
                return true;
              };
              b.transport.getMdTopologyPdb = async () => 'ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\\nEND\\n';
              b.transport.getMdFrame = async () => ({ coords: new Float32Array([0, 0, 0]), timePs: 0, rmsdAngstrom: 0, rgAngstrom: 0 });
              return b;
            }
          `,
        };
      }
      return nextLoad(url, context);
    },
  });

  globalThis.__KITE_MDCMP_STATE__ = { attempts: 0, closed };
  globalThis.window = {
    location: { search: '', origin: 'http://localhost:5181' },
    crossOriginIsolated: false,
    addEventListener() {},
  };
  globalThis.document = {
    getElementById(id) {
      return id === 'app' ? appMount : null;
    },
  };
  globalThis.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  globalThis.setInterval = (...args) => {
    const id = prevSetInterval(...args);
    if (id && typeof id.unref === 'function') id.unref();
    activeIntervals.push(id);
    return id;
  };

  t.after(() => {
    hooks.deregister();
    for (const id of activeIntervals) clearInterval(id);
    globalThis.setInterval = prevSetInterval;
    delete globalThis.__KITE_MDCMP_STATE__;
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
  });

  const mainUrl = `${new URL('../../../apps/shell-tauri/src/main.js', import.meta.url).href}?mdCmpTest=1`;
  await import(mainUrl);

  const deadline = Date.now() + 5000;
  while (!globalThis.window.__KITE_STUDIO__ && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 15));
  }

  const api = globalThis.window.__KITE_STUDIO__;
  assert.ok(api);

  await api.openMdSession({ topology_path: 'ok.gro' });
  assert.equal(api.getMdSession().session_id, 'md_first');

  await assert.rejects(() => api.openMdSession({ topology_path: 'broken.gro' }), /bad xtc/);
  assert.deepEqual(closed, [], 'Old MD session must NOT be closed if opening the new one fails');
  assert.equal(api.getMdSession().session_id, 'md_first');

  const cmp = await api.comparePoses();
  assert.equal(cmp.cutoff_schema, 'kite-ifp-v2');
  assert.equal(api.getPoseComparisonReport().complex_id, '2HYY');
  assert.match(appMount.querySelector('#pose-compare-schema-badge').textContent, /kite-ifp-v2 · 1 poses/);
});

test('createAffinityController prevents batch string run_id, run leakage on poses_file, and supports revisionGuard invalidation', async () => {
  const calls = [];
  let activeDockRes = {
    run_id: 'batch_0001_deadbeef',
    batch_id: 'batch_0001_deadbeef',
    ligand_id: 'lig_1',
    poses: [
      { pose_id: 1, source_engine: 'vina', coords_centered: [1, 2, 3, 4, 5, 6] },
      { pose_id: 2, source_engine: 'vina', coords_centered: [2, 3, 4, 5, 6, 7] },
    ],
  };
  let activeLigId = 'lig_1';
  const ctl = createAffinityController({
    bridge: {
      async runApexRescore(req) { calls.push({ kind: 'rescore', req }); return { ok: true }; },
      async runBatchRescoreTop(req) { calls.push({ kind: 'batch_rescore', req }); return { ok: true }; },
      async comparePoses(req) { calls.push({ kind: 'compare', req }); return { ok: true }; },
    },
    getComplexId: () => '2HYY',
    getDockingConfig: () => ({ affinity: { mode: 'hybrid' }, execution: { kite_bin_path: 'C:\\kite\\kite.exe' } }),
    getDockingResult: () => activeDockRes,
    getBatchId: () => 'batch_0001_deadbeef',
    getActiveLigandId: () => activeLigId,
  });

  await ctl.comparePoses();
  assert.equal(calls[0].req.run_id, null);
  assert.equal(calls[0].req.ligand_id, 'lig_1');
  assert.equal(calls[0].req.candidates.length, 2);
  assert.equal(calls[0].req.candidates[0].role, 'Top-1');

  activeDockRes = { run_id: 99, ligand_id: null, poses: [] };
  await ctl.runApexRescore({ poses_file: { filename: 'u.sdf', content: 'SDF' } });
  assert.equal(calls[1].req.run_id, null);
  assert.equal(calls[1].req.ligand_id, null);
  assert.ok(calls[1].req.poses_file);

  const guard = createRevisionGuard();
  const r1 = guard.next();
  assert.equal(guard.isCurrent(r1), true);
  guard.invalidate();
  assert.equal(guard.isCurrent(r1), false);
});

test('Faz 4.1 UI renders .kiteproj controls, RunManifest SHA-256 digests, drift warnings, and desktopOnly gating', async () => {
  const desktopMount = new MockElement('div');
  const events = { save: [], open: [], auditRequests: 0 };

  const desktopUi = createWorkbenchUI({
    mount: desktopMount,
    complexes: [{ id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' }],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'docking',
    transportKind: 'tauri-ipc',
    onSaveProject: (opts) => events.save.push(opts),
    onOpenProject: (file) => events.open.push(file),
    onRequestProjectAudit: () => {
      events.auditRequests += 1;
    },
  });

  const toolbarDesktop = desktopMount.querySelector('.kite-project-toolbar');
  const modalDesktop = desktopMount.querySelector('#project-audit-modal');
  assert.ok(toolbarDesktop);
  assert.equal(toolbarDesktop.hasAttribute('hidden'), false);
  assert.equal(modalDesktop.style.display, 'none');

  // Topbar Audit button opens modal and fires audit callback
  desktopMount.querySelector('#btn-project-audit').click();
  assert.equal(events.auditRequests, 1);
  assert.equal(modalDesktop.style.display, 'flex');

  // Updating form fields feeds onSaveProject callback
  desktopMount.querySelector('#project-title-input').value = '2HYY Apex+ Bundle';
  desktopMount.querySelector('#project-notes-input').value = 'Validated seed 42';
  desktopMount.querySelector('#project-md-policy').value = 'external_ref_only';
  desktopMount.querySelector('#btn-modal-save-project').click();
  assert.deepEqual(events.save, [
    {
      title: '2HYY Apex+ Bundle',
      notes: 'Validated seed 42',
      md_trajectory_policy: 'external_ref_only',
    },
  ]);

  // Desktop Open button delegates to native picker (null)
  desktopMount.querySelector('#btn-open-project').click();
  assert.deepEqual(events.open, [null]);

  // Populate full RunManifest + ProjectIntegrityReport with drift warnings
  desktopUi.setProjectAuditSnapshot({
    active_project: {
      project_id: 'proj_test_01',
      title: '2HYY Apex+ Bundle',
      schema_version: 'kiteproj-v1',
      manifest_sha256: 'a1'.repeat(32),
      blobs: [{ sha256: 'b2'.repeat(32), bytes: 4096, kind: 'receptor' }],
    },
    integrity: {
      verified: true,
      manifest_sha256_ok: true,
      verified_blob_count: 1,
      tampered_blobs: [],
      fixture_drift_warnings: [],
      binary_drift_warnings: ['Run #3 docking binary SHA-256 differs from current host.'],
      missing_external_trajectories: ['traj.xtc not found locally; loaded detached cached report.'],
    },
    run_manifests: [
      {
        run_id: 3,
        complex_id: '2HYY',
        ligand_id: 'STI',
        pipeline: 'dock',
        profile: 'apex_plus',
        effective_seed: 42,
        reproducibility_grade: 'gpu_stochastic_seeded',
        receptor_sha256: 'c3'.repeat(32),
        ligand_sha256: 'd4'.repeat(32),
        prep_sha256: 'e5'.repeat(32),
        grid_box_sha256: 'f6'.repeat(32),
        output_poses_sha256: '07'.repeat(32),
        binaries: [
          {
            role: 'docking',
            binary_path: 'C:\\kite\\kite.exe',
            binary_version: 'kite3-1.0.0',
            sha256: '88'.repeat(32),
            host_os: 'windows',
            host_arch: 'x86_64',
            gpu_device: 'RTX 4070',
          },
        ],
      },
    ],
    uploaded_receptors: 1,
    ligands: 2,
    batch_reports: 1,
    md_sessions: 1,
    provenance_entries: 4,
  });

  assert.equal(
    desktopMount.querySelector('#project-integrity-badge').textContent,
    'Verified (Drift Warnings)'
  );
  assert.match(desktopMount.querySelector('#project-integrity-body').textContent, /Host Binary Drift/);
  assert.match(
    desktopMount.querySelector('#project-integrity-body').textContent,
    /Detached External MD Trajectories/
  );
  assert.match(
    desktopMount.querySelector('#project-run-manifests-list').textContent,
    /GPU Stochastic Seeded/
  );
  assert.match(
    desktopMount.querySelector('#project-run-manifests-list').textContent,
    /c3c3c3c3c3c3/
  );
  assert.match(
    desktopMount.querySelector('#project-run-manifests-list').textContent,
    /RTX 4070/
  );

  desktopMount.querySelector('#btn-close-project-modal').click();
  assert.equal(modalDesktop.style.display, 'none');

  // Web Edition hides desktopOnly .kiteproj controls & modal
  const webMount = new MockElement('div');
  createWorkbenchUI({
    mount: webMount,
    complexes: [{ id: '2HYY', title: '2HYY' }],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'docking',
    transportKind: 'vite-static',
  });
  assert.equal(webMount.querySelector('.kite-project-toolbar').hasAttribute('hidden'), true);
  assert.equal(webMount.querySelector('#project-audit-modal').hasAttribute('hidden'), true);
});

test('Tab 5 Affinity workbench panel, 4-mode workflow switcher, benchmark dock KPIs, and pure-SVG charts', () => {
  const mount = new MockElement('div');
  const apexPlusPayloads = [];
  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' }],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'docking',
    transportKind: 'tauri-ipc',
    onTab5RunApexPlus: (payload) => apexPlusPayloads.push(payload),
  });

  const tabBtn = mount.querySelector('#tab-btn-affinity');
  const panelAff = mount.querySelector('#panel-affinity');
  const dockEl = mount.querySelector('#affinity-workbench-dock');
  const paneMolstar = mount.querySelector('#pane-molstar');
  assert.ok(tabBtn);
  assert.ok(panelAff);
  assert.ok(dockEl);
  assert.ok(mount.querySelector('#aff5-gpu-card'));
  assert.ok(mount.querySelector('#aff5-mode-card'));
  assert.ok(mount.querySelector('#aff5-validation-card'));

  ui.setActiveTab('affinity');
  assert.equal(tabBtn.classList.contains('active'), true);
  assert.notEqual(panelAff.style.display, 'none');
  assert.notEqual(dockEl.style.display, 'none');
  assert.notEqual(paneMolstar.style.display, 'none');

  const subpaneIds = {
    universal_rescore: '#aff5-pane-universal_rescore',
    kite2_diffusion: '#aff5-pane-kite2_diffusion',
    external_docker: '#aff5-pane-external_docker',
    apex_plus: '#aff5-pane-apex_plus',
  };
  for (const mode of Object.keys(subpaneIds)) {
    ui.setTab5WorkflowMode(mode);
    for (const [k, sel] of Object.entries(subpaneIds)) {
      const pane = mount.querySelector(sel);
      assert.ok(pane, `missing ${sel}`);
      assert.equal(pane.style.display, k === mode ? 'block' : 'none');
    }
  }

  const sampleReport = {
    matched_count: 3,
    total_candidates: 3,
    total_experimental: 3,
    source_label: '5Q0D Sample',
    primary_method_id: 'hybrid_pk',
    methods: [
      {
        method_id: 'hybrid_pk',
        label: 'Boltz-2 Hybrid pK',
        higher_is_better: true,
        unit: 'pK',
        n_matched: 3,
        spearman_rho: 0.901,
        pearson_r: 0.923,
        kendall_tau_b: 0.851,
        rmse_pk: 0.342,
        mae_pk: 0.281,
        roc_auc: 0.947,
        ef_5_pct: 1.5,
        ef_10_pct: 1.2,
      },
      {
        method_id: 'cnn_affinity_pk',
        label: '3-CNN pK',
        higher_is_better: true,
        unit: 'pK',
        n_matched: 3,
        spearman_rho: 0.612,
        pearson_r: 0.644,
        kendall_tau_b: 0.5,
        rmse_pk: 0.88,
        mae_pk: 0.72,
        roc_auc: 0.78,
        ef_5_pct: 1.0,
        ef_10_pct: 1.0,
      },
    ],
    points: [
      {
        compound_id: 'LIG1',
        ligand_id: 'LIG1',
        run_id: 1,
        pose_id: 1,
        experimental_pk: 8.5,
        hybrid_pk: 8.2,
        cnn_affinity_pk: 7.4,
        hybrid_s_rank: 3.1,
        binder_probability: 0.94,
        head1: -2.1,
        head2: -2.3,
        prob1: 0.92,
        prob2: 0.96,
        rmsd_to_anchor_a: 1.2,
      },
      {
        compound_id: 'LIG2',
        ligand_id: 'LIG2',
        run_id: 2,
        pose_id: 1,
        experimental_pk: 7.2,
        hybrid_pk: 7.0,
        cnn_affinity_pk: 6.9,
        hybrid_s_rank: 1.4,
        binder_probability: 0.81,
        head1: -1.1,
        head2: -1.3,
        prob1: 0.79,
        prob2: 0.83,
        rmsd_to_anchor_a: 1.6,
      },
      {
        compound_id: 'LIG3',
        ligand_id: 'LIG3',
        run_id: 3,
        pose_id: 1,
        experimental_pk: 5.4,
        hybrid_pk: 5.7,
        cnn_affinity_pk: 6.2,
        hybrid_s_rank: -0.4,
        binder_probability: 0.35,
        head1: 0.5,
        head2: 0.7,
        prob1: 0.31,
        prob2: 0.39,
        rmsd_to_anchor_a: 2.8,
      },
    ],
  };

  ui.setTab5ValidationReport(sampleReport);
  assert.equal(mount.querySelector('#aff5-kpi-n').textContent, '3');
  assert.equal(mount.querySelector('#aff5-kpi-rho').textContent, '0.901');
  assert.equal(mount.querySelector('#aff5-kpi-r').textContent, '0.923');
  assert.equal(mount.querySelector('#aff5-kpi-rmse').textContent, '0.342');
  const rows = mount.querySelector('#aff5-telemetry-tbody').querySelectorAll('tr');
  assert.equal(rows.length, 3);

  const scatterSvg = renderAffinityScatterSvg(sampleReport);
  const compSvg = renderAffinityMethodComparisonSvg(sampleReport);
  const dualSvg = renderDualHeadBasinSvg(sampleReport.points);
  const sheetSvg = buildCombinedAffinitySvgSheet(sampleReport, sampleReport.points);

  assert.match(scatterSvg, /<svg[^>]*data-aff-chart="scatter"/);
  assert.match(compSvg, /<svg[^>]*data-aff-chart="comparison"/);
  assert.match(dualSvg, /<svg[^>]*data-aff-chart="dualhead"/);
  assert.match(sheetSvg, /<svg[^>]*width="1180"/);

  const profSel = mount.querySelector('#aff5-apex-profile');
  const genBadge = mount.querySelector('#aff5-active-generators');
  const runApexBtn = mount.querySelector('#btn-aff5-run-apex');
  assert.ok(profSel);
  assert.ok(genBadge);
  assert.ok(runApexBtn);

  profSel.value = 'hop';
  profSel.dispatchEvent('change');
  assert.equal(genBadge.textContent, 'kite_ga');
  runApexBtn.click();

  profSel.value = 'dock_native';
  profSel.dispatchEvent('change');
  assert.equal(genBadge.textContent, 'kite3 (physical)');
  runApexBtn.click();

  assert.equal(apexPlusPayloads.length, 2);
  assert.equal(apexPlusPayloads[0].pipeline, 'dock');
  assert.equal(apexPlusPayloads[0].profile, 'hop');
  assert.equal(apexPlusPayloads[1].pipeline, 'dock_native');
  assert.equal(apexPlusPayloads[1].profile, 'apex');

  const affProgressPanel = mount.querySelector('#aff5-progress-panel');
  const affProgressPct = mount.querySelector('#aff5-progress-pct');
  const affProgressFill = mount.querySelector('#aff5-progress-fill');
  const affProgressStage = mount.querySelector('#aff5-progress-stage');
  const affProgressSteps = mount.querySelector('#aff5-progress-steps');
  const affRunStatusBadge = mount.querySelector('#aff5-run-status-badge');

  ui.setTab5Busy(true, 'Starting KITE3 Native + Affinity...', { action: 'apex' });
  assert.equal(runApexBtn.disabled, true);
  assert.equal(affProgressPanel.style.display, 'block');
  assert.equal(affProgressPct.textContent, '0%');
  assert.match(runApexBtn.textContent, /^0% ·/);

  ui.setTab5Progress({ percent: 48, stage: 'QuickVina 2 and GNINA search', elapsed_ms: 4200 });
  assert.equal(affProgressPct.textContent, '48%');
  assert.equal(affProgressFill.style.width, '48%');
  assert.equal(affProgressStage.textContent, 'QuickVina 2 and GNINA search');
  assert.match(runApexBtn.textContent, /^48% · QuickVina 2 and GNINA/);
  assert.match(runApexBtn.textContent, /\(4\.2s\)$/);

  ui.setTab5Progress({
    percent: 86,
    stage: 'Running Boltz-2 GPU Affinity inference',
    elapsed_ms: 9800,
  });
  assert.equal(affProgressPct.textContent, '86%');
  assert.equal(affProgressSteps.querySelectorAll('.kite-dock-progress-step').length, 2);

  ui.setTab5Busy(false);
  assert.equal(runApexBtn.disabled, false);
  assert.equal(runApexBtn.textContent, 'Run KITE3 Native + Boltz-2 Affinity');
  assert.equal(affProgressPct.textContent, '100%');
  assert.match(affRunStatusBadge.textContent, /^Complete ·/);
});

test('Welcome overlay renders scientific docking pocket scene, empty complex placeholder, and leukemia/lysozyme sample launch', () => {
  const mount = new MockElement('div');
  const changed = [];
  const openedProjects = [];
  const ui = createWorkbenchUI({
    mount,
    complexes: [
      { id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' },
      { id: '3HTB', title: 'T4 Lysozyme L99A/M102Q (3HTB)' },
      { id: '4DFR', title: 'E. coli DHFR + Methotrexate (4DFR)' },
    ],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'docking',
    transportKind: 'tauri-ipc',
    onComplexChange: (id) => changed.push(id),
    onOpenProject: () => openedProjects.push(true),
  });

  const overlay = mount.querySelector('#kite-welcome-overlay');
  assert.ok(overlay);
  assert.equal(ui.isWelcomeVisible(), false);
  assert.equal(overlay.classList.contains('is-paused'), true);
  assert.deepEqual(
    ui.getWelcomeScenes().map((s) => s.id),
    ['antigravity']
  );
  assert.equal(ui.getWelcomeScene(), 'antigravity');
  assert.equal(overlay.querySelector('#kite-welcome-switcher'), null);
  assert.equal(overlay.querySelector('#kite-welcome-scene-caption'), null);
  assert.ok(overlay.querySelector('svg.ag-scene'));
  assert.ok(overlay.querySelector('svg .kite-svg-kite-group'));

  const artEl = mount.querySelector('#kite-welcome-art');
  const assertSceneSemantics = (markup, id) => {
    const styleMatch = markup.match(/<style>([\s\S]*?)<\/style>/);
    assert.ok(styleMatch, `${id} should include a <style> block`);
    assert.equal(/[<>]/.test(styleMatch[1]), false, `${id} <style> must not contain < or >`);
    for (const token of [
      'KITE3',
      'GNINA',
      'KITE-GA',
      'VINA',
      'Boltz-2',
      'pK',
      'kite-bridle-3pt',
      'data-bridle-targets="VINA,KITE3,GNINA"',
      'ABL1',
      'Met318',
      'Thr315',
      'Asp381',
      'agx-s1-line',
      'agx-s2-bridle',
      'agx-s3-cnn',
      'agx-s4-stem',
      'agx-s5-tail',
    ]) {
      assert.ok(markup.includes(token), `${id} should render "${token}"`);
    }
    for (const excluded of [
      'PROPOFOL',
      'KETAMINE',
      'SILDENAFIL',
      'CODEINE',
    ]) {
      assert.equal(markup.includes(excluded), false, `${id} should exclude non-pocket token "${excluded}"`);
    }
    assert.equal(markup.includes('#141e2c'), false, `${id} should use light scientific vector artwork instead of dark #141e2c fill`);
  };
  for (const scene of WELCOME_SCENES) {
    assertSceneSemantics(scene.svg, scene.id);
    assert.ok(scene.svg.includes('kite-svg-kite-group'), `${scene.id} should preserve kite group hook`);
  }

  ui.setComplexOptions(
    [
      { id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' },
      { id: '3HTB', title: 'T4 Lysozyme L99A/M102Q (3HTB)' },
      { id: '4DFR', title: 'E. coli DHFR + Methotrexate (4DFR)' },
    ],
    ''
  );
  const selectEl = mount.querySelector('#complex-select');
  assert.equal(selectEl.value, '');
  assert.equal(selectEl.children[0].value, '');

  ui.setWelcomeVisible(true);
  assert.equal(ui.isWelcomeVisible(), true);
  assert.equal(overlay.classList.contains('is-paused'), false);
  assert.equal(mount.querySelector('#prep-status-badge').textContent, 'Standby');
  assertSceneSemantics(artEl.innerHTML, 'antigravity-rendered');

  const welcomeSampleIds = mount
    .querySelectorAll('[data-welcome-sample]')
    .map((el) => el.getAttribute('data-welcome-sample'));
  assert.deepEqual(welcomeSampleIds, ['2HYY', '3HTB', '4DFR']);
  assert.ok(mount.querySelector('[data-welcome-sample="2HYY"]'));
  assert.ok(mount.querySelector('[data-welcome-sample="3HTB"]'));
  assert.ok(mount.querySelector('[data-welcome-sample="4DFR"]'));

  mount.querySelector('#btn-welcome-open-project').click();
  assert.equal(openedProjects.length, 1);

  mount.querySelector('[data-welcome-sample="2HYY"]').click();
  assert.deepEqual(changed, ['2HYY']);

  ui.setWelcomeVisible(false);
  assert.equal(ui.isWelcomeVisible(), false);
  assert.equal(overlay.classList.contains('is-paused'), true);
});

test('Tab 2 & Tab 3 View, Slice & Depth Fog cards and Side View HUD sync two-way', () => {
  const mapping = computeSideViewMapping(320, 180, {
    camDist: 42,
    nearOffset: -10,
    farOffset: 10,
    points: [
      [-8, 6],
      [0, 0],
      [12, -5],
    ],
  });
  const xNeg = mapping.zToX(-10);
  const xZero = mapping.zToX(0);
  const xPos = mapping.zToX(10);
  assert.ok(xNeg < xZero && xZero < xPos, 'zToX must map depth monotonically');
  assert.ok(Math.abs(mapping.xToZ(xNeg) - -10) < 1e-6);
  assert.ok(Math.abs(mapping.xToZ(xPos) - 10) < 1e-6);
  assert.ok(mapping.yToPy(6) < mapping.yToPy(0));

  const mount = new MockElement('div');
  let currentOptics = null;
  const opticsChanges = [];
  let autoPocketCount = 0;
  const sideViewToggles = [];

  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' }],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'analyze',
    transportKind: 'tauri-ipc',
    onViewOpticsChange: (nextVo) => {
      currentOptics = nextVo;
      opticsChanges.push(nextVo);
      ui.setViewOptics(nextVo);
    },
    onAutoPocketSlab: () => {
      autoPocketCount += 1;
    },
    onToggleSideView: (evt) => {
      sideViewToggles.push(evt);
    },
  });

  assert.ok(mount.querySelector('#analyze-view-optics-card'));
  assert.ok(mount.querySelector('#studio-view-optics-card'));
  assert.ok(mount.querySelector('#btn-molstar-sideview'));
  assert.ok(mount.querySelector('#btn-studio-sideview'));
  assert.ok(VIEW_OPTICS_PRESETS.some((p) => p.id === 'tomography-ct'));

  const ctBtn = mount.querySelector('#analyze-vopt-presets [data-vopt-preset="tomography-ct"]');
  assert.ok(ctBtn);
  ctBtn.click();

  assert.equal(currentOptics?.slabEnabled, true);
  assert.equal(currentOptics?.slabNearOffset, -4);
  assert.equal(currentOptics?.slabFarOffset, 4);
  assert.equal(currentOptics?.fogEnabled, true);
  assert.equal(mount.querySelector('#studio-vopt-slab-enabled').checked, true);
  assert.equal(mount.querySelector('#studio-vopt-fog-enabled').checked, true);
  assert.equal(mount.querySelector('#studio-vopt-badge').textContent, '2 active');

  const studioSliceSelect = mount.querySelector('#studio-vopt-slice-mode');
  studioSliceSelect.value = 'view-slab';
  studioSliceSelect.dispatchEvent('change');
  assert.equal(currentOptics?.sliceMode, 'view-slab');
  assert.equal(mount.querySelector('#analyze-vopt-slice-mode').value, 'view-slab');
  assert.equal(mount.querySelector('#studio-vopt-slice-thick').disabled, false);

  const orthoBtn = mount.querySelector('#analyze-view-optics-card [data-vopt-proj="orthographic"]');
  orthoBtn.click();
  assert.equal(currentOptics?.projection, 'orthographic');
  assert.equal(mount.querySelector('#studio-vopt-ortho-row').style.display, 'grid');
  assert.equal(mount.querySelector('#studio-vopt-fov-row').style.display, 'none');

  mount.querySelector('#analyze-vopt-autopocket').click();
  assert.equal(autoPocketCount, 1);

  assert.equal(ui.getSideViewVisible('molstar'), false);
  mount.querySelector('#btn-molstar-sideview').click();
  assert.deepEqual(sideViewToggles, [{ visible: true, pane: 'molstar' }]);
  assert.equal(ui.getSideViewVisible('molstar'), true);
  assert.equal(mount.querySelector('#btn-molstar-sideview').getAttribute('aria-pressed'), 'true');
  assert.equal(mount.querySelector('#analyze-vopt-sideview-btn').getAttribute('aria-pressed'), 'true');

  ui.setSideViewProfile({ camDist: 38, nearOffset: -6, farOffset: 6, points: [[0, 0]] }, 'molstar');
  ui.setSideViewVisible(false, 'molstar');
  assert.equal(ui.getSideViewVisible('molstar'), false);

  mount.querySelector('#analyze-vopt-reset').click();
  assert.equal(currentOptics?.projection, 'perspective');
  assert.equal(currentOptics?.slabEnabled, false);
  assert.equal(currentOptics?.fogEnabled, false);
  assert.equal(currentOptics?.sliceMode, 'none');
  assert.ok(opticsChanges.length >= 4);
});

test('Tab 2 persistent multi-residue selection, Shift+Click range, per-residue overrides, and HalogenBond/PiStacking filters', () => {
  const mount = new MockElement('div');
  const selections = [];
  const overridesEvents = [];
  const focusCalls = [];
  let labelCfg = null;

  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' }],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'analyze',
    transportKind: 'tauri-ipc',
    onResidueSelectionChange: (keys) => selections.push([...keys]),
    onResidueOverridesChange: (ov) => overridesEvents.push(ov),
    onFocusResidues: (keys) => focusCalls.push([...keys]),
    onResidueLabelConfigChange: (cfg) => {
      labelCfg = cfg;
    },
  });

  const seqReport = {
    complex_id: '2HYY',
    total_residues: 4,
    pocket_residue_count: 2,
    chains: [
      {
        chain_id: 'A',
        residue_count: 4,
        residues: [
          { chain: 'A', res_seq: 25, ins_code: '', res_name: 'ASP', code1: 'D', ss: 'sheet', is_pocket: true, atom_count: 8, ca_coords: [10, 20, 5] },
          { chain: 'A', res_seq: 27, ins_code: '', res_name: 'GLY', code1: 'G', ss: 'coil', is_pocket: true, atom_count: 4, ca_coords: [12, 21, 5] },
          { chain: 'A', res_seq: 28, ins_code: '', res_name: 'ALA', code1: 'A', ss: 'coil', is_pocket: false, atom_count: 5, ca_coords: [15, 22, 5] },
          { chain: 'A', res_seq: 29, ins_code: '', res_name: 'VAL', code1: 'V', ss: 'helix', is_pocket: false, atom_count: 7, ca_coords: [18, 23, 5] },
        ],
      },
    ],
    selectable_atoms: [],
  };
  ui.setSequenceReport(seqReport);

  ui.setInteractions([
    { chain: 'A', res_seq: 25, res_name: 'ASP', protein_atom: 'OD1', ligand_atom: 'O2', distance_angstrom: 2.65, kind: 'HydrogenBond' },
    { chain: 'A', res_seq: 27, res_name: 'GLY', protein_atom: 'O', ligand_atom: 'CL1', distance_angstrom: 3.12, kind: 'HalogenBond' },
    { chain: 'A', res_seq: 29, res_name: 'VAL', protein_atom: 'CG1', ligand_atom: 'C14', distance_angstrom: 4.10, kind: 'PiStacking' },
  ]);

  assert.ok(mount.querySelector('#residue-selection-card'));
  assert.equal(mount.querySelector('#interactions-count-badge').textContent, '3 / 3 contacts');
  assert.ok(mount.querySelector('#interactions-tbody .kite-kind-pill.halogen'));
  assert.ok(mount.querySelector('#interactions-tbody .kite-kind-pill.pi'));
  const xbFilterBtn = mount.querySelector('.kite-chip[data-ifilter="HalogenBond"]');
  assert.ok(xbFilterBtn);
  xbFilterBtn.click();
  assert.equal(mount.querySelector('#interactions-count-badge').textContent, '1 / 3 contacts');
  assert.equal(mount.querySelectorAll('#interactions-tbody tr').length, 1);
  const piFilterBtn = mount.querySelector('.kite-chip[data-ifilter="PiStacking"]');
  assert.ok(piFilterBtn);
  piFilterBtn.click();
  assert.equal(mount.querySelector('#interactions-count-badge').textContent, '1 / 3 contacts');
  assert.equal(mount.querySelectorAll('#interactions-tbody tr').length, 1);

  // Persistent multi-select accumulation across sequence strip clicks
  const btn25 = mount.querySelector('[data-seq-key="A:25"]');
  const btn27 = mount.querySelector('[data-seq-key="A:27"]');
  const btn29 = mount.querySelector('[data-seq-key="A:29"]');
  assert.ok(btn25 && btn27 && btn29);

  btn25.click();
  assert.deepEqual(ui.getSelectedResidues(), ['A:25']);
  btn27.click();
  assert.deepEqual(ui.getSelectedResidues(), ['A:25', 'A:27']);
  assert.equal(mount.querySelector('#res-sel-count-badge').textContent, '2 selected');
  assert.equal(mount.querySelector('#seq-status-badge').textContent, 'GLY A:27 (+1)');

  // Shift+Click range from A:27 to A:29 adds A:28 and A:29
  btn29.dispatchEvent('click', { shiftKey: true });
  assert.deepEqual(ui.getSelectedResidues(), ['A:25', 'A:27', 'A:28', 'A:29']);

  // Clear and select just A:25 for action buttons
  mount.querySelector('#btn-res-quick-clear').click();
  assert.deepEqual(ui.getSelectedResidues(), []);
  btn25.click();

  mount.querySelector('#btn-res-sticks-on').click();
  assert.ok(overridesEvents.at(-1).sticks.includes('A:25'));
  assert.ok(mount.querySelector('[data-seq-key="A:25"]').classList.contains('has-sticks'));

  mount.querySelector('#btn-res-hide').click();
  assert.ok(overridesEvents.at(-1).hidden.includes('A:25'));
  assert.ok(mount.querySelector('[data-seq-key="A:25"]').classList.contains('is-hidden'));

  // Swatch coloring
  const firstSwatch = mount.querySelector('[data-res-color-swatch]');
  assert.ok(firstSwatch);
  firstSwatch.click();
  assert.equal(overridesEvents.at(-1).colors['A:25'], firstSwatch.dataset.resColorSwatch);

  // Pin label & Focus
  mount.querySelector('#btn-res-pin-label').click();
  assert.ok(labelCfg?.pinnedKeys.includes('A:25'));
  mount.querySelector('#btn-res-focus').click();
  assert.deepEqual(focusCalls, [['A:25']]);

  // Isolate (+Ligand) hides everything except A:25
  mount.querySelector('#btn-res-isolate').click();
  assert.deepEqual(overridesEvents.at(-1).hidden, ['A:27', 'A:28', 'A:29']);

  // Show All restores hidden residues
  mount.querySelector('#btn-res-show-all').click();
  assert.deepEqual(overridesEvents.at(-1).hidden, []);
  assert.ok(selections.length >= 4);
});

test('Apo receptor auto-targets uploaded library ligands so primary Run Docking button supports both batch and single-ligand runs', () => {
  const mount = new MockElement('div');
  const singleRuns = [];
  let batchRuns = 0;

  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '6ULB_RECEPTOR', title: '6ULB_RECEPTOR' }],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '6ULB_RECEPTOR',
    initialPreset: 'active-scene',
    initialTab: 'docking',
    transportKind: 'tauri-ipc',
    onRunDocking: (req) => singleRuns.push(req),
    onRunBatchDocking: () => {
      batchRuns += 1;
    },
  });

  // Switch engine to KITE Native (dock_native)
  mount.querySelector('[data-dock-pipeline="dock_native"]').click();
  const ligSel = mount.querySelector('#dock-ligand-select');
  const btnRun = mount.querySelector('#btn-run-docking');
  assert.ok(ligSel && btnRun);

  // Mark receptor as apo (0 bound crystal ligand atoms) and upload 2 library ligands
  ui.setReceptorPrep({
    protein_atoms: 1333,
    ligand_atoms: 0,
    water_count: 0,
    metal_cofactors: [],
    warnings: [],
  });
  ui.setLigandLibrary([
    { ligand_id: 'P000413', name: 'P000413', format: 'sdf', heavy_atom_count: 24, rotatable_bonds: 1, molecular_weight: 300.2 },
    { ligand_id: 'P000414', name: 'P000414', format: 'sdf', heavy_atom_count: 20, rotatable_bonds: 0, molecular_weight: 248.2 },
  ]);

  // With 2 selected ligands on an apo receptor, Target Ligand auto-picks batch mode and primary Run button triggers batch screening
  assert.equal(ligSel.value, '__selected_library_batch__');
  assert.equal(btnRun.textContent, 'Run KITE Native Search (2 ligands)');
  assert.equal(ui.getDockingConfig().ligand_id, null); // sentinel must never leak into DockingSpec
  btnRun.click();
  assert.equal(batchRuns, 1);
  assert.equal(singleRuns.length, 0);

  // Selecting an individual ligand in Target Ligand routes primary Run button to single-ligand docking
  ligSel.value = 'P000414';
  ligSel.dispatchEvent('change');
  assert.equal(btnRun.textContent, 'Run KITE Native Search');
  btnRun.click();
  assert.equal(singleRuns.length, 1);
  assert.equal(singleRuns[0].ligand_id, 'P000414');
  assert.equal(singleRuns[0].pipeline, 'dock_native');

  // When only 1 ligand remains checked after removing/deselecting, auto-target resolves cleanly to that ligand
  ui.setLigandLibrary([
    { ligand_id: 'P000413', name: 'P000413', format: 'sdf', heavy_atom_count: 24, rotatable_bonds: 1, molecular_weight: 300.2 },
  ]);
  assert.equal(ligSel.value, 'P000413');
  btnRun.click();
  assert.equal(singleRuns.length, 2);
  assert.equal(singleRuns[1].ligand_id, 'P000413');
});

test('Tab 1 Multi-Protein Matrix mode: target pockets, selectivity heatmap, and clickable cell inspection', () => {
  const mount = new MockElement('div');
  const multiRuns = [];
  const editedBoxes = [];
  const clickedCells = [];
  let cancelCount = 0;
  let csvExports = 0;
  let xlsxExports = 0;

  const ui = createWorkbenchUI({
    mount,
    complexes: [
      { id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' },
      { id: '3HTB', title: 'T4 Lysozyme (3HTB)' },
      { id: '4DFR', title: 'E. coli DHFR + Methotrexate (4DFR)' },
    ],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'docking',
    transportKind: 'tauri-ipc',
    onRunMultiProteinBatch: (targets) => multiRuns.push(targets),
    onCancelMultiProteinBatch: () => {
      cancelCount += 1;
    },
    onExportMultiProteinCsv: () => {
      csvExports += 1;
    },
    onExportMultiProteinXlsx: () => {
      xlsxExports += 1;
    },
    onEditMultiProteinTargetBox: (cid) => editedBoxes.push(cid),
    onSelectMultiProteinCell: (cell) => clickedCells.push(cell),
  });

  // Switch Batch Virtual Screening card into Multi-Protein Matrix mode
  const btnMulti = mount.querySelector('#btn-batch-mode-multi');
  const paneSingle = mount.querySelector('#batch-single-pane');
  const paneMulti = mount.querySelector('#batch-multi-pane');
  const btnRunMatrix = mount.querySelector('#btn-run-multi-batch');
  const btnClearTargets = mount.querySelector('#btn-multi-clear-receptors');
  assert.ok(btnMulti && paneSingle && paneMulti && btnRunMatrix && btnClearTargets);
  btnMulti.click();
  assert.equal(ui.getBatchScreeningMode(), 'multi');
  assert.equal(paneSingle.style.display, 'none');
  assert.equal(paneMulti.style.display, '');

  // Built-in quick examples (2HYY, 3HTB, 4DFR) are NOT pre-populated in Multi-Protein Matrix
  assert.equal(mount.querySelector('#multi-target-count-badge').textContent, '0 proteins');
  assert.equal(btnClearTargets.disabled, true);
  assert.equal(btnRunMatrix.disabled, true);
  assert.equal(btnRunMatrix.textContent, 'Screen Matrix (0×0)');
  assert.match(mount.querySelector('#multi-targets-tbody').innerHTML, /No target proteins added/);

  // Upload 3 user proteins -> auto-added to Multi-Protein Matrix (while 2HYY/3HTB/4DFR stay excluded)
  ui.setComplexOptions(
    [
      { id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' },
      { id: '3HTB', title: 'T4 Lysozyme (3HTB)' },
      { id: '4DFR', title: 'E. coli DHFR + Methotrexate (4DFR)' },
      { id: 'PROT1', title: 'Kinase 1 (PROT1)' },
      { id: 'PROT2', title: 'Kinase 2 (PROT2)' },
      { id: 'PROT3', title: 'Kinase 3 (PROT3)' },
    ],
    'PROT1'
  );
  assert.equal(mount.querySelector('#multi-target-count-badge').textContent, '3 proteins');
  assert.equal(btnClearTargets.disabled, false);
  assert.equal(mount.querySelector('[data-multi-target-row="2HYY"]'), null);
  assert.equal(mount.querySelector('[data-multi-target-row="3HTB"]'), null);
  assert.equal(mount.querySelector('[data-multi-target-row="4DFR"]'), null);

  // Load 2 ligands -> 3 user proteins × 2 ligands
  ui.setLigandLibrary([
    { ligand_id: 'L1', name: 'Lead_A', format: 'sdf', heavy_atom_count: 20, rotatable_bonds: 2, molecular_weight: 280.1 },
    { ligand_id: 'L2', name: 'Lead_B', format: 'sdf', heavy_atom_count: 22, rotatable_bonds: 3, molecular_weight: 312.4 },
  ]);
  assert.equal(btnRunMatrix.disabled, false);
  assert.equal(btnRunMatrix.textContent, 'Screen Matrix (3×2)');

  // Edit pocket box on PROT2 -> sets mode to custom and fires callback
  const btnEditProt2 = mount.querySelector('[data-multi-target-edit="PROT2"]');
  assert.ok(btnEditProt2);
  btnEditProt2.click();
  assert.deepEqual(editedBoxes, ['PROT2']);

  ui.setMultiProteinTargetBoxes(
    new Map([
      ['PROT2', { center: [12, 8, 4], size: [24, 22, 20], padding_angstrom: 4.0, box_mode: 'custom' }],
    ]),
    { updatedComplexId: 'PROT2' }
  );

  // Set PROT3 to blind mode and run matrix
  const modeSel3 = mount.querySelector('[data-multi-target-mode="PROT3"]');
  assert.ok(modeSel3);
  modeSel3.value = 'blind';
  modeSel3.dispatchEvent('change');

  btnRunMatrix.click();
  assert.equal(multiRuns.length, 1);
  assert.equal(multiRuns[0].length, 3);
  assert.equal(multiRuns[0][0].complex_id, 'PROT1');
  assert.equal(multiRuns[0][0].box_mode, 'auto');
  assert.equal(multiRuns[0][1].complex_id, 'PROT2');
  assert.equal(multiRuns[0][1].box_mode, 'custom');
  assert.deepEqual(multiRuns[0][1].grid_box.size, [24, 22, 20]);
  assert.equal(multiRuns[0][2].complex_id, 'PROT3');
  assert.equal(multiRuns[0][2].box_mode, 'blind');

  // Remove a single protein via row × button, clear all via Clear, and re-add explicitly
  const btnRemoveProt3 = mount.querySelector('[data-multi-target-remove="PROT3"]');
  assert.ok(btnRemoveProt3);
  btnRemoveProt3.click();
  assert.equal(mount.querySelector('#multi-target-count-badge').textContent, '2 proteins');
  assert.equal(btnRunMatrix.textContent, 'Screen Matrix (2×2)');
  assert.equal(mount.querySelector('[data-multi-target-row="PROT3"]'), null);

  btnClearTargets.click();
  assert.equal(mount.querySelector('#multi-target-count-badge').textContent, '0 proteins');
  assert.equal(btnClearTargets.disabled, true);
  assert.equal(btnRunMatrix.disabled, true);

  ui.addMultiProteinTarget('PROT1');
  assert.equal(mount.querySelector('#multi-target-count-badge').textContent, '1 protein');
  assert.equal(btnRunMatrix.textContent, 'Screen Matrix (1×2)');

  // Busy + Progress + Cancel
  ui.setMultiProteinBusy(true);
  assert.equal(mount.querySelector('#btn-cancel-multi-batch').disabled, false);
  mount.querySelector('#btn-cancel-multi-batch').click();
  assert.equal(cancelCount, 1);
  ui.setMultiProteinProgress({
    matrix_id: 'matrix_test_1',
    status: 'running',
    total_targets: 3,
    completed_targets: 1,
    current_target_index: 1,
    current_complex_id: '3HTB',
    total_pairs: 6,
    completed_pairs: 3,
    failed_pairs: 0,
    current_ligand_name: 'Lead_A',
    elapsed_ms: 120,
  });
  assert.equal(mount.querySelector('#multi-progress-fill').style.width, '50%');

  // Render completed selectivity matrix + click a heatmap cell + trigger CSV/XLSX exports
  ui.setMultiProteinBusy(false);
  ui.setMultiProteinReport({
    matrix_id: 'matrix_test_1',
    status: 'completed',
    engine_mode: 'vina',
    total_targets: 2,
    completed_targets: 2,
    total_ligands: 2,
    total_pairs: 4,
    completed_pairs: 4,
    failed_pairs: 0,
    elapsed_ms: 350,
    targets: [
      {
        complex_id: '2HYY',
        batch_id: 'b_2hyy',
        status: 'completed',
        box_source: 'auto_ligand',
        results: [
          { ligand_id: 'L1', ligand_name: 'Lead_A', status: 'completed', best_affinity_kcal: -10.1, poses: [{ pose_id: 1, affinity_kcal: -10.1 }] },
          { ligand_id: 'L2', ligand_name: 'Lead_B', status: 'completed', best_affinity_kcal: -7.5, poses: [{ pose_id: 1, affinity_kcal: -7.5 }] },
        ],
      },
      {
        complex_id: '3HTB',
        batch_id: 'b_3htb',
        status: 'completed',
        box_source: 'custom',
        results: [
          { ligand_id: 'L1', ligand_name: 'Lead_A', status: 'completed', best_affinity_kcal: -8.3, poses: [{ pose_id: 1, affinity_kcal: -8.3 }] },
          { ligand_id: 'L2', ligand_name: 'Lead_B', status: 'completed', best_affinity_kcal: -9.4, poses: [{ pose_id: 1, affinity_kcal: -9.4 }] },
        ],
      },
    ],
    matrix_rows: [
      {
        ligand_id: 'L1',
        ligand_name: 'Lead_A',
        best_complex_id: '2HYY',
        best_affinity_kcal: -10.1,
        selectivity_delta_kcal: 1.8,
        cells: [
          { complex_id: '2HYY', ligand_id: 'L1', status: 'completed', best_affinity_kcal: -10.1, best_hbond_count: 3 },
          { complex_id: '3HTB', ligand_id: 'L1', status: 'completed', best_affinity_kcal: -8.3, best_hbond_count: 1 },
        ],
      },
      {
        ligand_id: 'L2',
        ligand_name: 'Lead_B',
        best_complex_id: '3HTB',
        best_affinity_kcal: -9.4,
        selectivity_delta_kcal: 1.9,
        cells: [
          { complex_id: '2HYY', ligand_id: 'L2', status: 'completed', best_affinity_kcal: -7.5, best_hbond_count: 1 },
          { complex_id: '3HTB', ligand_id: 'L2', status: 'completed', best_affinity_kcal: -9.4, best_hbond_count: 2 },
        ],
      },
    ],
  });

  const matrixHtml = mount.querySelector('#multi-matrix-tbody').innerHTML;
  assert.match(matrixHtml, /\+1\.80/);
  assert.match(matrixHtml, /-10\.10/);
  assert.match(matrixHtml, /-9\.40/);

  const cell3htbL2 = mount.querySelector('[data-matrix-complex="3HTB"][data-matrix-ligand="L2"]');
  assert.ok(cell3htbL2);
  cell3htbL2.click();
  assert.equal(clickedCells.length, 1);
  assert.equal(clickedCells[0].complexId, '3HTB');
  assert.equal(clickedCells[0].ligandId, 'L2');
  assert.equal(clickedCells[0].ligandResult.best_affinity_kcal, -9.4);

  mount.querySelector('#btn-export-multi-csv').click();
  mount.querySelector('#btn-export-multi-xlsx').click();
  assert.equal(csvExports, 1);
  assert.equal(xlsxExports, 1);
});

test('Tab 1 Single/Batch top workflow switcher declutters panel and exposes precision batch engine tuning', () => {
  const mount = new MockElement('div');
  const ui = createWorkbenchUI({
    mount,
    complexes: [
      { id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' },
      { id: '3HTB', title: 'T4 Lysozyme (3HTB)' },
      { id: '4DFR', title: 'E. coli DHFR + Methotrexate (4DFR)' },
    ],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'docking',
    transportKind: 'tauri-ipc',
  });

  // Starts in Single Docking mode: clean inputs, hidden ligand library table & hidden batch card
  assert.equal(ui.getDockWorkflowMode(), 'single');
  assert.equal(mount.querySelector('#dock-single-ligand-row').style.display, '');
  assert.equal(mount.querySelector('#ligand-lib-table-wrap').style.display, 'none');
  assert.equal(mount.querySelector('#dock-single-run-wrap').style.display, '');
  assert.equal(mount.querySelector('#card-dock-batch').style.display, 'none');
  assert.equal(mount.querySelector('#dock-batch-tuning-wrap').style.display, 'none');

  // Switch to Batch Docking via top mode button
  mount.querySelector('#btn-dock-mode-batch').click();
  assert.equal(ui.getDockWorkflowMode(), 'batch');
  assert.equal(mount.querySelector('#dock-single-ligand-row').style.display, 'none');
  assert.equal(mount.querySelector('#ligand-lib-table-wrap').style.display, '');
  assert.equal(mount.querySelector('#dock-single-run-wrap').style.display, 'none');
  assert.equal(mount.querySelector('#card-dock-batch').style.display, '');
  assert.equal(mount.querySelector('#dock-batch-tuning-wrap').style.display, '');

  // Engine fine-tuning in Batch mode updates live Batch Plan preview + config payload
  const planEl = mount.querySelector('#dock-batch-engine-summary');
  mount.querySelector('[data-dock-profile="soar"]').click();
  const devSel = mount.querySelector('#dock-device-select');
  devSel.value = 'cuda';
  devSel.dispatchEvent('change');
  const resSel = mount.querySelector('#dock-resources-select');
  resSel.value = '100';
  resSel.dispatchEvent('change');
  assert.match(planEl.textContent, /KITE Apex \(soar\)/);
  assert.match(planEl.textContent, /CUDA/);
  assert.match(planEl.textContent, /100% CPU/);

  // Switch engine to Vina 1.2.7: Vinardo + exhaustiveness 16 + 4 jobs × 4 CPUs/job
  mount.querySelector('[data-dock-pipeline="vina"]').click();
  const sfSel = mount.querySelector('#dock-vina-scoring-select');
  sfSel.value = 'vinardo';
  sfSel.dispatchEvent('change');
  const exhIn = mount.querySelector('#dock-exhaustiveness-input');
  exhIn.value = '16';
  exhIn.dispatchEvent('change');
  const thrSel = mount.querySelector('#dock-threads-select');
  thrSel.value = '4';
  thrSel.dispatchEvent('change');
  const jobsSel = mount.querySelector('#batch-jobs-select');
  jobsSel.value = '4';
  jobsSel.dispatchEvent('change');
  assert.equal(ui.getDockingConfig().runtime.threads, 4);
  assert.equal(ui.getBatchParallelJobs(), 4);
  assert.match(planEl.textContent, /Vina 1\.2\.7 \(Vinardo\)/);
  assert.match(planEl.textContent, /exh 16/);
  assert.match(planEl.textContent, /4 jobs × 4 CPUs\/job/);

  // Switch engine to GNINA v1.3.3 Original
  mount.querySelector('[data-dock-pipeline="gnina_original"]').click();
  assert.match(planEl.textContent, /GNINA v1\.3\.3 Original/);

  // GridBox 1-line summary updates and openGridBoxEditor opens details
  ui.setGridBox({ center: [11.5, 22.0, 5.5], size: [24.0, 20.0, 18.0], padding_angstrom: 4.0 });
  assert.match(mount.querySelector('#gridbox-summary-line').textContent, /11\.5, 22\.0, 5\.5/);
  assert.match(mount.querySelector('#gridbox-summary-line').textContent, /24\.0 × 20\.0 × 18\.0/);
  ui.openGridBoxEditor();
  assert.equal(mount.querySelector('#gridbox-coords-details').open, true);

  // Switch back to Single Docking cleanly
  mount.querySelector('#btn-dock-mode-single').click();
  assert.equal(ui.getDockWorkflowMode(), 'single');
  assert.equal(mount.querySelector('#card-dock-batch').style.display, 'none');
  assert.equal(mount.querySelector('#dock-single-run-wrap').style.display, '');
});

test('Draggable left inspector resizer and per-protein ligand selection with single/subset/all protein runs', () => {
  const mount = new MockElement('div');
  const multiRuns = [];
  const resizeEvents = [];

  // Minimal window event bus for testing mouse drag in Node headless environment
  const winListeners = new Map();
  const prevWindow = globalThis.window;
  globalThis.window = {
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      winListeners.get(type)?.delete(fn);
    },
    dispatchEvent(ev) {
      for (const fn of Array.from(winListeners.get(ev.type) || [])) fn(ev);
    },
  };

  try {
    const ui = createWorkbenchUI({
      mount,
      complexes: [
        { id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' },
        { id: '3HTB', title: 'T4 Lysozyme (3HTB)' },
        { id: '4DFR', title: 'E. coli DHFR + Methotrexate (4DFR)' },
        { id: 'PROT_A', title: 'Target A (PROT_A)' },
        { id: 'PROT_B', title: 'Target B (PROT_B)' },
      ],
      presets: [{ id: 'active-scene', label: '0. Active Scene' }],
      initialComplex: 'PROT_A',
      initialPreset: 'active-scene',
      initialTab: 'docking',
      transportKind: 'tauri-ipc',
      onRunMultiProteinBatch: (targets) => multiRuns.push(targets),
      onLayoutResize: (w) => resizeEvents.push(w),
    });

    // 1. Mouse-draggable left inspector panel resizer
    const inspector = mount.querySelector('#kite-inspector');
    const resizer = mount.querySelector('#kite-inspector-resizer');
    assert.ok(inspector && resizer);
    assert.equal(ui.getInspectorWidth(), 376);

    resizer.dispatchEvent('mousedown', { button: 0, clientX: 376, preventDefault() {} });
    globalThis.window.dispatchEvent({ type: 'mousemove', clientX: 520 });
    globalThis.window.dispatchEvent({ type: 'mouseup' });
    assert.equal(ui.getInspectorWidth(), 520);
    assert.equal(inspector.style.width, '520px');
    assert.equal(resizer.getAttribute('aria-valuenow'), '520');
    assert.ok(resizeEvents.includes(520));

    // Clamp bounds (min 280, max 760) + double-click reset + keyboard arrows
    assert.equal(ui.setInspectorWidth(120), 280);
    assert.equal(ui.setInspectorWidth(9999), 760);
    resizer.dispatchEvent('dblclick');
    assert.equal(ui.getInspectorWidth(), 376);
    resizer.dispatchEvent('keydown', { key: 'ArrowRight', preventDefault() {} });
    assert.equal(ui.getInspectorWidth(), 400);
    resizer.dispatchEvent('keydown', { key: 'ArrowLeft', preventDefault() {} });
    assert.equal(ui.getInspectorWidth(), 376);

    // 2. Per-protein custom ligand assignment & flexible single/dual execution
    mount.querySelector('#btn-dock-mode-batch').click();
    mount.querySelector('#btn-batch-mode-multi').click();
    ui.setLigandLibrary([
      { ligand_id: 'L1', name: 'Lead_1', format: 'sdf', heavy_atom_count: 18, rotatable_bonds: 2, molecular_weight: 260.0 },
      { ligand_id: 'L2', name: 'Lead_2', format: 'sdf', heavy_atom_count: 20, rotatable_bonds: 3, molecular_weight: 295.0 },
      { ligand_id: 'L3', name: 'Lead_3', format: 'sdf', heavy_atom_count: 22, rotatable_bonds: 4, molecular_weight: 330.0 },
    ]);

    const btnRunMatrix = mount.querySelector('#btn-run-multi-batch');
    assert.equal(btnRunMatrix.textContent, 'Screen Matrix (2×3)');

    // Assign custom subset [L1] ONLY to PROT_A while PROT_B inherits all 3 shared ligands
    const btnLigA = mount.querySelector('[data-multi-target-ligands="PROT_A"]');
    assert.ok(btnLigA);
    assert.equal(btnLigA.textContent, 'All (3)');
    btnLigA.click();
    assert.equal(mount.querySelector('#multi-target-ligand-picker').style.display, '');

    mount.querySelector('#btn-multi-lig-select-none').click();
    assert.equal(btnRunMatrix.disabled, true); // PROT_A currently has 0 custom ligands

    const cbL1 = mount.querySelector('[data-multi-lig-item="L1"]');
    assert.ok(cbL1);
    cbL1.checked = true;
    cbL1.dispatchEvent('change');

    assert.equal(mount.querySelector('[data-multi-target-ligands="PROT_A"]').textContent, '1/3');
    assert.equal(mount.querySelector('[data-multi-target-ligands="PROT_B"]').textContent, 'All (3)');
    assert.equal(btnRunMatrix.disabled, false);
    assert.equal(btnRunMatrix.textContent, 'Screen Matrix (2 · 4 pairs)');

    // Run ONLY PROT_A via per-row ▶ button (carries custom ['L1'])
    mount.querySelector('[data-multi-target-run="PROT_A"]').click();
    assert.equal(multiRuns.length, 1);
    assert.equal(multiRuns[0].length, 1);
    assert.equal(multiRuns[0][0].complex_id, 'PROT_A');
    assert.deepEqual(multiRuns[0][0].ligand_ids, ['L1']);

    // Run ONLY PROT_B via per-row ▶ button (inherits shared library, no custom ligand_ids)
    mount.querySelector('[data-multi-target-run="PROT_B"]').click();
    assert.equal(multiRuns.length, 2);
    assert.equal(multiRuns[1].length, 1);
    assert.equal(multiRuns[1][0].complex_id, 'PROT_B');
    assert.equal(multiRuns[1][0].ligand_ids, undefined);

    // Run BOTH checked proteins via Screen Matrix -> PROT_A gets ['L1'], PROT_B inherits shared
    btnRunMatrix.click();
    assert.equal(multiRuns.length, 3);
    assert.equal(multiRuns[2].length, 2);
    assert.deepEqual(multiRuns[2][0].ligand_ids, ['L1']);
    assert.equal(multiRuns[2][1].ligand_ids, undefined);

    // Uncheck PROT_B -> main Screen Matrix runs ONLY PROT_A (1 pair)
    const cbProtB = mount.querySelector('[data-multi-target-select="PROT_B"]');
    cbProtB.checked = false;
    cbProtB.dispatchEvent('change');
    assert.equal(btnRunMatrix.textContent, 'Screen Matrix (1 · 1 pair)');
    btnRunMatrix.click();
    assert.equal(multiRuns.length, 4);
    assert.equal(multiRuns[3].length, 1);
    assert.equal(multiRuns[3][0].complex_id, 'PROT_A');

    // Reset PROT_A back to Shared library + re-check PROT_B -> Screen Matrix (2×3)
    cbProtB.checked = true;
    cbProtB.dispatchEvent('change');
    mount.querySelector('#btn-multi-lig-mode-shared').click();
    assert.equal(mount.querySelector('[data-multi-target-ligands="PROT_A"]').textContent, 'All (3)');
    assert.equal(btnRunMatrix.textContent, 'Screen Matrix (2×3)');
  } finally {
    globalThis.window = prevWindow;
  }
});

test('Multi-Protein Batch Setup Wizard (4 steps), inline ligand import bar, apo gate, and N/A vs ERR matrix cells', async () => {
  const mount = new MockElement('div');
  const launchedRuns = [];
  const exportedFiles = [];
  const bundleExports = [];
  const openedFolders = [];

  const ui = createWorkbenchUI({
    mount,
    complexes: [
      { id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligand_atom_count: 37 },
      { id: '3HTB', title: 'T4 Lysozyme (3HTB)', ligand_atom_count: 9 },
      { id: '4DFR', title: 'E. coli DHFR + Methotrexate (4DFR)', ligand_atom_count: 33 },
    ],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'docking',
    transportKind: 'tauri-ipc',
    onRunMultiProteinBatch: (targets, extra) => launchedRuns.push({ targets, extra }),
    onDownloadArtifact: (payload) => exportedFiles.push(payload),
    onPickCampaignOutputDir: async () => 'D:/KITE_Results',
    onExportCampaignBundle: (opts) => bundleExports.push(opts),
    onOpenOutputFolder: (dir) => openedFolders.push(dir),
  });

  // Switch to Batch Docking -> Setup Wizard button visible even with 0 user proteins
  mount.querySelector('#btn-dock-mode-batch').click();
  const btnOpenWiz = mount.querySelector('#btn-open-batch-wizard');
  assert.ok(btnOpenWiz);
  assert.equal(mount.querySelector('#batch-wizard-launch-row').style.display, '');

  // 1) Inline ligand import bar rules:
  // With 0 proteins, importing ligands does NOT pop up the assign bar
  const ligItemsA = [
    { ligand_id: 'L1', name: 'Comp_1', source_file: 'kinase_a.sdf', format: 'sdf', heavy_atom_count: 18, rotatable_bonds: 2, molecular_weight: 260.0 },
    { ligand_id: 'L2', name: 'Comp_2', source_file: 'kinase_a.sdf', format: 'sdf', heavy_atom_count: 20, rotatable_bonds: 3, molecular_weight: 295.0 },
  ];
  ui.setLigandLibrary(ligItemsA);
  ui.notifyLigandsImported({ addedItems: ligItemsA, sourceFiles: ['kinase_a.sdf'] });
  assert.equal(mount.querySelector('#ligand-import-assign-bar').style.display, 'none');

  // Upload 3 user proteins (2 holo + 1 apo)
  ui.setComplexOptions(
    [
      { id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligand_atom_count: 37 },
      { id: '3HTB', title: 'T4 Lysozyme (3HTB)', ligand_atom_count: 9 },
      { id: '4DFR', title: 'E. coli DHFR + Methotrexate (4DFR)', ligand_atom_count: 33 },
      { id: 'HOLO_A', title: 'Holo Kinase A', ligand_atom_count: 28 },
      { id: 'HOLO_B', title: 'Holo Kinase B', ligand_atom_count: 31 },
      { id: 'APO_C', title: 'Apo Off-Target C', ligand_atom_count: 0 },
    ],
    'HOLO_A'
  );

  // Import second ligand batch with 3 proteins loaded -> non-blocking inline bar opens with Unassigned default (Apply disabled!)
  const ligItemsB = [
    { ligand_id: 'L3', name: 'Ctrl_1', source_file: 'controls.sdf', format: 'sdf', heavy_atom_count: 15, rotatable_bonds: 1, molecular_weight: 215.0 },
  ];
  ui.setLigandLibrary([...ligItemsA, ...ligItemsB]);
  ui.notifyLigandsImported({ addedItems: ligItemsB, sourceFiles: ['controls.sdf'] });
  const assignBar = mount.querySelector('#ligand-import-assign-bar');
  const btnApplyImport = mount.querySelector('#btn-import-assign-apply');
  assert.equal(assignBar.style.display, '');
  assert.equal(btnApplyImport.disabled, true); // Safe Option A: never silently pre-selects All

  // Click "Active: HOLO_A" quick chip and Apply -> assigns controls set to HOLO_A and closes bar
  mount.querySelector('[data-imp-quick="active"]').click();
  assert.equal(btnApplyImport.disabled, false);
  btnApplyImport.click();
  assert.equal(assignBar.style.display, 'none');

  // 2) Open 4-Step Non-Modal Setup Wizard -> widens inspector (>= 460px) & activates wizard class
  assert.equal(ui.getInspectorWidth(), 376);
  btnOpenWiz.click();
  assert.equal(ui.isBatchWizardOpen(), true);
  assert.ok(ui.getInspectorWidth() >= 460);
  assert.equal(mount.querySelector('#panel-docking').classList.contains('wizard-active'), true);

  // Step 1: Create Protein Group "Kinases" and toggle HOLO_A + HOLO_B into it
  const grpInput = mount.querySelector('#wiz-new-group-name');
  grpInput.value = 'Kinases';
  mount.querySelector('#btn-wiz-create-group').click();
  assert.equal(mount.querySelector('#wiz-groups-count').textContent, '1 group');
  const grpCard = mount.querySelector('[data-wiz-grp-id]');
  const grpId = grpCard.dataset.wizGrpId;
  mount.querySelector(`[data-wiz-grp-toggle="${grpId}::HOLO_A"]`).click();
  mount.querySelector(`[data-wiz-grp-toggle="${grpId}::HOLO_B"]`).click();

  // Step 2: Pockets -> APO_C on Auto triggers apo_unconfirmed blocker until user clicks Confirm Blind Mode
  mount.querySelector('#btn-wiz-next').click();
  assert.match(mount.querySelector('#wiz-step2-pockets').innerHTML, /Apo — Confirm Box/);
  const btnConfirmBlind = mount.querySelector('[data-wiz2-confirm-blind="APO_C"]');
  assert.ok(btnConfirmBlind);
  btnConfirmBlind.click();
  await Promise.resolve();
  assert.doesNotMatch(mount.querySelector('#wiz-step2-pockets').innerHTML, /Apo — Confirm Box/);

  // Step 3: Ligands & Mapping -> All × All assigns both sets to all 3 targets (3 × 3 = 9 pairs)
  mount.querySelector('#btn-wiz-next').click();
  mount.querySelector('#btn-wiz-map-all').click();
  await Promise.resolve();
  assert.match(mount.querySelector('#wiz-footer-summary').textContent, /3 targets · 2 sets · 9 pairs/);

  // Step 4: Engine & Preflight -> live #card-dock-engine mounted directly in Step 4 with Apex+, components, & Boltz-2 scorer!
  mount.querySelector('#btn-wiz-next').click();
  await Promise.resolve();
  const step4Slot = mount.querySelector('#wiz-step4-engine-slot');
  const engineCard = mount.querySelector('#card-dock-engine');
  assert.equal(engineCard.parentNode, step4Slot);
  assert.equal(engineCard.classList.contains('in-wizard-step4'), true);

  // Switch engines live inside Step 4 without throwing: KITE Native -> Vina (+ Vinardo) -> KITE Apex -> Apex+ & Boltz-2
  mount.querySelector('[data-dock-pipeline="dock_native"]').click();
  assert.equal(mount.querySelector('#btn-dock-scorer-base').textContent, 'KITE3 Physical');
  mount.querySelector('[data-dock-pipeline="vina"]').click();
  assert.equal(mount.querySelector('#btn-dock-scorer-vinardo').style.display, '');
  mount.querySelector('#btn-dock-scorer-vinardo').click();
  assert.equal(mount.querySelector('#dock-vina-scoring-select').value, 'vinardo');
  mount.querySelector('[data-dock-pipeline="dock"]').click();
  assert.equal(mount.querySelector('#btn-dock-scorer-base').textContent, '3-CNN Ensemble');

  // Click KITE2 (Apex+) component chip -> selects Apex+ preset, activates all 5 components & auto-enables Boltz-2 Hybrid!
  mount.querySelector('[data-dock-comp="kite2"]').click();
  assert.equal(mount.querySelector('[data-dock-profile="apex_plus"]').classList.contains('active'), true);
  assert.equal(mount.querySelector('[data-dock-comp="kite2"]').classList.contains('active'), true);
  assert.equal(mount.querySelector('#dock-affinity-enabled').checked, true);
  assert.equal(mount.querySelector('#btn-dock-scorer-boltz-hybrid').classList.contains('active'), true);

  // Switch Boltz-2 mode to Standard -> back to 3-CNN only -> back to Boltz-2 Hybrid
  mount.querySelector('#btn-dock-scorer-boltz-std').click();
  assert.equal(mount.querySelector('#dock-affinity-mode').value, 'standard');
  assert.equal(mount.querySelector('#btn-dock-scorer-boltz-std').classList.contains('active'), true);
  mount.querySelector('#btn-dock-scorer-base').click();
  assert.equal(mount.querySelector('#dock-affinity-enabled').checked, false);
  mount.querySelector('#btn-dock-scorer-boltz-hybrid').click();
  assert.equal(mount.querySelector('#dock-affinity-enabled').checked, true);
  assert.equal(mount.querySelector('#dock-affinity-mode').value, 'hybrid');

  // Step 4 Output Folder & Deliverables presets, Browse picker, and checkboxes
  assert.equal(mount.querySelector('#wiz-out-enabled').checked, true);
  assert.equal(mount.querySelector('#wiz-out-pdb').checked, true);
  assert.equal(mount.querySelector('#wiz-out-sdf').checked, true);
  assert.equal(mount.querySelector('#wiz-out-2d-svg').checked, true);
  assert.equal(mount.querySelector('#wiz-out-3d-molstar').checked, true);
  assert.equal(mount.querySelector('#wiz-out-3d-clay').checked, true);
  assert.equal(mount.querySelector('#wiz-out-3d-labels').checked, true);
  mount.querySelector('[data-wiz-out-preset="full_archive"]').click();
  assert.equal(mount.querySelector('#wiz-out-all-sdf').checked, true);
  assert.equal(mount.querySelector('#wiz-out-2d-png').checked, true);
  assert.equal(mount.querySelector('#wiz-out-3d-studio').checked, true);
  assert.equal(mount.querySelector('#wiz-out-3d-glb').checked, true);
  assert.equal(mount.querySelector('#wiz-out-kiteproj').checked, true);
  mount.querySelector('[data-wiz-out-preset="data_struct"]').click();
  assert.equal(mount.querySelector('#wiz-out-2d-svg').checked, false);
  assert.equal(mount.querySelector('#wiz-out-3d-molstar').checked, false);
  assert.equal(mount.querySelector('#wiz-out-pdb').checked, true);
  mount.querySelector('[data-wiz-out-preset="publication"]').click();
  assert.equal(mount.querySelector('#wiz-out-2d-svg').checked, true);
  assert.equal(mount.querySelector('#wiz-out-3d-molstar').checked, true);
  assert.equal(mount.querySelector('#wiz-out-3d-clay').checked, true);
  assert.equal(mount.querySelector('#wiz-out-3d-labels').checked, true);
  assert.equal(mount.querySelector('#wiz-out-html').checked, true);
  mount.querySelector('#btn-wiz-out-browse').click();
  await Promise.resolve();
  assert.equal(mount.querySelector('#wiz-out-dir').value, 'D:/KITE_Results');

  const btnLaunch = mount.querySelector('#btn-wiz-launch');
  assert.equal(btnLaunch.disabled, false);
  assert.match(btnLaunch.textContent, /9 pairs/);

  // Export .kitecampaign.json template -> persists full output deliverable config
  mount.querySelector('#btn-wizard-export-json').click();
  assert.equal(exportedFiles.length, 1);
  assert.match(exportedFiles[0].filename, /\.kitecampaign\.json$/);
  const exportedSpec = JSON.parse(exportedFiles[0].content);
  assert.equal(exportedSpec.protein_groups.length, 1);
  assert.equal(exportedSpec.ligand_sets.length, 2);
  assert.equal(exportedSpec.output.enabled, true);
  assert.equal(exportedSpec.output.output_dir, 'D:/KITE_Results');
  assert.equal(exportedSpec.output.top1_complexes_pdb, true);
  assert.equal(exportedSpec.output.diagrams_2d_svg, true);
  assert.equal(exportedSpec.output.renders_3d_molstar_png, true);

  // Launch campaign -> closes wizard, restores #card-dock-engine home & inspector width (376px), fires onRunMultiProteinBatch!
  btnLaunch.click();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(ui.isBatchWizardOpen(), false);
  assert.equal(engineCard.classList.contains('in-wizard-step4'), false);
  assert.equal(engineCard.parentNode, mount.querySelector('#card-dock-engine-home').parentNode);
  assert.equal(ui.getInspectorWidth(), 376);
  assert.equal(launchedRuns.length, 1);
  assert.equal(launchedRuns[0].targets.length, 3);
  assert.ok(launchedRuns[0].extra?.campaign);
  assert.equal(launchedRuns[0].extra.campaign.protein_groups[0].name, 'Kinases');
  assert.equal(launchedRuns[0].extra.campaign.output.output_dir, 'D:/KITE_Results');

  // 3) Matrix results render honest N/A vs ERR and partial coverage % pill
  ui.setMultiProteinReport({
    matrix_id: 'matrix_cov_1',
    status: 'completed',
    engine_mode: 'vina',
    total_targets: 3,
    completed_targets: 3,
    total_ligands: 1,
    total_pairs: 2,
    completed_pairs: 1,
    failed_pairs: 1,
    elapsed_ms: 100,
    targets: [
      { complex_id: 'HOLO_A', status: 'completed', box_source: 'auto_ligand', results: [] },
      { complex_id: 'HOLO_B', status: 'completed', box_source: 'auto_ligand', results: [] },
      { complex_id: 'APO_C', status: 'completed', box_source: 'blind', results: [] },
    ],
    matrix_rows: [
      {
        ligand_id: 'L1',
        ligand_name: 'Comp_1',
        best_complex_id: 'HOLO_A',
        best_affinity_kcal: -9.5,
        selectivity_delta_kcal: null,
        scored_target_count: 1,
        total_target_count: 3,
        coverage_pct: 33.3,
        cells: [
          { complex_id: 'HOLO_A', ligand_id: 'L1', status: 'completed', best_affinity_kcal: -9.5 },
          { complex_id: 'HOLO_B', ligand_id: 'L1', status: 'failed', best_affinity_kcal: null, error: 'timeout' },
          { complex_id: 'APO_C', ligand_id: 'L1', status: 'skipped', best_affinity_kcal: null },
        ],
      },
    ],
  });
  const tbodyHtml = mount.querySelector('#multi-matrix-tbody').innerHTML;
  assert.match(tbodyHtml, />ERR</);
  assert.match(tbodyHtml, />N\/A</);
  assert.match(tbodyHtml, /33%/);

  // 4) Post-run Output Folder button, Open Folder banner, and offline HTML report builder
  const btnBundle = mount.querySelector('#btn-export-multi-bundle');
  assert.equal(btnBundle.disabled, false);
  const wizSssSel = mount.querySelector('#wiz-out-3d-sss-preset');
  assert.ok(wizSssSel, 'Step 4 should expose 3D SSS Surface Finish selector');
  assert.equal(wizSssSel.value, 'warm-beeswax');
  mount.querySelector('[data-comp-tune="surface"]').click();
  const tuneSssSel = mount.querySelector('#comp-tune-subpreset-select');
  assert.ok(tuneSssSel, 'Tab 3 Tune should expose 10-preset SSS selector when Organic Waxy SSS is active');
  assert.equal(tuneSssSel.value, 'warm-beeswax');
  const tuneSssChips = mount.querySelectorAll('#comp-tune-subpreset-chips [data-mat-subpreset]');
  assert.equal(tuneSssChips.length, 10, 'Tab 3 Tune should render all 10 SSS surface preset chips');
  btnBundle.click();
  assert.equal(bundleExports.length, 1);
  assert.equal(bundleExports[0].output.enabled, true);
  assert.equal(bundleExports[0].output.renders_3d_sss_preset, 'warm-beeswax');

  ui.setCampaignBundleStatus({
    text: '✓ Output folder saved (18 files)',
    bundleDir: 'D:/KITE_Results/run_1',
    busy: false,
    kind: 'ok',
  });
  assert.equal(mount.querySelector('#multi-bundle-status-bar').style.display, 'flex');
  mount.querySelector('#btn-multi-open-bundle-dir').click();
  assert.deepEqual(openedFolders, ['D:/KITE_Results/run_1']);

  const html = buildCampaignReportHtml({
    report: {
      matrix_id: 'matrix_cov_1',
      engine_mode: 'vina',
      total_targets: 1,
      total_ligands: 1,
      total_pairs: 1,
      completed_pairs: 1,
      targets: [{ complex_id: 'HOLO_A' }],
      matrix_rows: [
        {
          ligand_id: 'L1',
          ligand_name: 'Comp_<1>',
          best_complex_id: 'HOLO_A',
          scored_target_count: 1,
          total_target_count: 1,
          coverage_pct: 100,
          cells: [{ complex_id: 'HOLO_A', status: 'completed', best_affinity_kcal: -9.5 }],
        },
      ],
    },
    bundleReport: {
      written_files: [{ rel_path: '01_top1_complexes/HOLO_A__r01_Comp_1_top1.pdb' }],
      visual_targets: [
        {
          complex_id: 'HOLO_A',
          ligand_name: 'Comp_<1>',
          safe_stem: 'HOLO_A__r01_Comp_1',
          rank_in_target: 1,
          affinity_kcal: -9.5,
          hbond_count: 2,
        },
      ],
    },
    generatedMedia: new Map([
      ['HOLO_A__r01_Comp_1', { diagramSvg: '04_diagrams_2d/HOLO_A__r01_Comp_1_2d.svg', molstarPng: '05_renders_3d/HOLO_A__r01_Comp_1_molstar.png' }],
    ]),
  });
  assert.match(html, /Comp_&lt;1&gt;/);
  assert.match(html, /04_diagrams_2d\/HOLO_A__r01_Comp_1_2d\.svg/);
  assert.match(html, /05_renders_3d\/HOLO_A__r01_Comp_1_molstar\.png/);
  assert.match(html, /01_top1_complexes\/HOLO_A__r01_Comp_1_top1\.pdb/);
});

test('Tab 3 Manual Light Rig 2D Light Dome Pad, templates, per-light sliders & lighting reset', async () => {
  const { lightToDomeCoords, domeCoordsToLight } = await import('../src/panels/lightRigPanel.js');

  // Verify exact top-down Light Dome Pad coordinate projection & inverse
  const frontHoriz = lightToDomeCoords({ azimuthDeg: 0, elevationDeg: 0 });
  assert.equal(frontHoriz.x, 110);
  assert.ok(frontHoriz.y > 190, 'az=0° (Camera) should sit at bottom of dome');
  const backHoriz = lightToDomeCoords({ azimuthDeg: 180, elevationDeg: 0 });
  assert.equal(backHoriz.x, 110);
  assert.ok(backHoriz.y < 30, 'az=180° (Back) should sit at top of dome');
  const overhead = lightToDomeCoords({ azimuthDeg: 45, elevationDeg: 85 });
  assert.equal(overhead.x, 110);
  assert.equal(overhead.y, 110);
  const roundTrip = domeCoordsToLight(
    lightToDomeCoords({ azimuthDeg: -52, elevationDeg: 38 }).x,
    lightToDomeCoords({ azimuthDeg: -52, elevationDeg: 38 }).y
  );
  assert.ok(Math.abs(roundTrip.azimuthDeg - (-52)) < 0.5);
  assert.ok(Math.abs(roundTrip.elevationDeg - 38) < 0.5);

  const mount = new MockElement('div');
  const emitted = [];
  createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: 'Human ABL1 Kinase (2HYY)', ligand_atom_count: 37 }],
    presets: [{ id: 'active-scene', label: '0. Active Scene' }],
    initialComplex: '2HYY',
    initialPreset: 'active-scene',
    initialTab: 'studio',
    transportKind: 'tauri-ipc',
    onSceneAppearanceChange(app) {
      emitted.push(structuredClone(app));
    },
  });

  const rigRoot = mount.querySelector('#studio-manual-light-rig');
  const toggleBtn = mount.querySelector('#btn-toggle-light-rig');
  const modeBadge = mount.querySelector('#light-rig-mode-badge');
  const domeSvg = mount.querySelector('#light-rig-dome');
  assert.ok(rigRoot && toggleBtn && modeBadge && domeSvg, 'Tab 3 should render Manual Light Rig section, quick toggle button, and 2D Light Dome Pad');
  assert.equal(modeBadge.textContent, 'Auto');
  assert.equal(toggleBtn.getAttribute('aria-expanded'), 'false');
  toggleBtn.click();
  assert.equal(toggleBtn.getAttribute('aria-expanded'), 'true');
  assert.equal(Boolean(rigRoot.open), true);

  // 1) Quick template selection ("Backlit Glass")
  mount.querySelector('[data-light-rig-tpl="backlit-glass"]').click();
  assert.equal(modeBadge.textContent, 'Backlit Glass');
  assert.equal(emitted.at(-1).lightRig.enabled, true);
  assert.equal(emitted.at(-1).lightRig.template, 'backlit-glass');

  // 2) Switch to Rim slot (index 1) and disable it
  mount.querySelector('[data-light-slot="1"]').click();
  const slotEnabled = mount.querySelector('#light-rig-slot-enabled');
  slotEnabled.checked = false;
  slotEnabled.dispatchEvent('change');
  assert.equal(modeBadge.textContent, 'Custom');
  assert.equal(emitted.at(-1).lightRig.lights[1].enabled, false);

  // 3) Dragging in the 2D Light Dome Pad moves active light (Rim) and re-enables it
  domeSvg.dispatchEvent('pointerdown', { clientX: 165, clientY: 75, pointerId: 1 });
  domeSvg.dispatchEvent('pointermove', { clientX: 172, clientY: 68, pointerId: 1 });
  domeSvg.dispatchEvent('pointerup', { clientX: 172, clientY: 68, pointerId: 1 });
  const draggedRim = emitted.at(-1).lightRig.lights[1];
  assert.equal(draggedRim.enabled, true);
  assert.ok(draggedRim.azimuthDeg > 90 && draggedRim.azimuthDeg < 165, `Expected back-right azimuth, got ${draggedRim.azimuthDeg}`);

  // 4) Per-light physical sliders: Elevation, Intensity, Softness/Size, Distance, Color Temp & Color
  const elev = mount.querySelector('#light-rig-elevation');
  elev.value = '-20';
  elev.dispatchEvent('input');
  assert.equal(emitted.at(-1).lightRig.lights[1].elevationDeg, -20);

  const inten = mount.querySelector('#light-rig-intensity');
  inten.value = '2.25';
  inten.dispatchEvent('input');
  assert.equal(emitted.at(-1).lightRig.lights[1].intensity, 2.25);

  const size = mount.querySelector('#light-rig-size');
  size.value = '1.80';
  size.dispatchEvent('input');
  assert.equal(emitted.at(-1).lightRig.lights[1].size, 1.8);

  const dist = mount.querySelector('#light-rig-distance');
  dist.value = '1.50';
  dist.dispatchEvent('input');
  assert.equal(emitted.at(-1).lightRig.lights[1].distance, 1.5);

  const kelvin = mount.querySelector('#light-rig-kelvin');
  kelvin.value = '3200';
  kelvin.dispatchEvent('input');
  assert.equal(mount.querySelector('#light-rig-kelvin-val').textContent, '3200K');
  assert.match(emitted.at(-1).lightRig.lights[1].color, /^#[0-9a-f]{6}$/);

  const col = mount.querySelector('#light-rig-color');
  col.value = '#38bdf8';
  col.dispatchEvent('change');
  assert.equal(emitted.at(-1).lightRig.lights[1].color, '#38bdf8');

  // 5) Reset returns rig to Auto preset mode
  mount.querySelector('#btn-light-rig-reset').click();
  assert.equal(modeBadge.textContent, 'Auto');
  assert.equal(emitted.at(-1).lightRig.enabled, false);
  assert.equal(emitted.at(-1).lightRig.template, 'preset');

  // 6) Changing top Lighting preset resets manual lightRig cleanly to new preset dome defaults
  mount.querySelector('[data-light-rig-tpl="rembrandt"]').click();
  assert.equal(emitted.at(-1).lightRig.enabled, true);
  const lightingSel = mount.querySelector('#studio-lighting-select');
  lightingSel.value = 'dark-jewel';
  lightingSel.dispatchEvent('change');
  assert.equal(emitted.at(-1).lighting, 'dark-jewel');
  assert.equal(emitted.at(-1).lightRig.enabled, false);
  assert.equal(modeBadge.textContent, 'Auto');
});
