import test from 'node:test';
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';

import { createWorkbenchUI } from '../src/index.js';
import {
  FrameKind,
  encodeKiteFrame,
  encodeMeshChunkFrame,
} from '../../bridge/src/proto.js';

const BLENDER_CATALOG_URL = new URL('../../studio-pathtracer/src/blenderLookCatalog.js', import.meta.url).href;
const IMAGE_COMPOSITE_URL = new URL('../../studio-pathtracer/src/imageComposite.js', import.meta.url).href;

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
    this.focused = false;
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
    if (this.tagName === 'select') {
      const opts = this.querySelectorAll('option');
      const selected = opts.find((o) => o.hasAttribute('selected'));
      this._value = selected
        ? selected.getAttribute('value') ?? selected.textContent
        : opts[0]?.getAttribute('value') ?? '';
    }
  }

  appendChild(child) {
    this.children.push(child);
    return child;
  }

  replaceChildren(...nodes) {
    this.children = [...nodes];
  }

  toHtml() {
    const attrStr = Object.entries(this.attributes)
      .map(([k, v]) => (v === '' ? k : `${k}="${v}"`))
      .join(' ');
    const open = attrStr ? `<${this.tagName} ${attrStr}>` : `<${this.tagName}>`;
    if (VOID_TAGS.has(this.tagName)) return open;
    return `${open}${this.innerHTML}</${this.tagName}>`;
  }

  focus() {
    this.focused = true;
  }

  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }

  removeEventListener(type, fn) {
    const arr = this.listeners.get(type);
    if (!arr) return;
    this.listeners.set(
      type,
      arr.filter((item) => item !== fn)
    );
  }

  dispatchEvent(type, extra = {}) {
    const fns = this.listeners.get(type) || [];
    for (const fn of [...fns]) {
      fn({
        type,
        target: this,
        currentTarget: this,
        preventDefault() {
          this.defaultPrevented = true;
        },
        ...extra,
      });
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
  const tokenRe =
    /<!--[\s\S]*?-->|<\/([a-zA-Z][a-zA-Z0-9-]*)\s*>|<([a-zA-Z][a-zA-Z0-9-]*)([^>]*?)(\/?)>|([^<]+)/g;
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
      parent.children.push(el);
      const selfClosing = m[4] === '/' || VOID_TAGS.has(tag);
      if (!selfClosing) {
        stack.push(el);
      }
    } else if (m[5]) {
      parent.children.push(new MockTextNode(decodeEntities(m[5])));
    }
  }
  for (const sel of root.querySelectorAll('select')) {
    const opts = sel.querySelectorAll('option');
    const chosen = opts.find((o) => o.hasAttribute('selected'));
    sel._value = chosen
      ? chosen.getAttribute('value') ?? chosen.textContent
      : opts[0]?.getAttribute('value') ?? '';
  }
  return root.children;
}

function createKeyTarget() {
  const listeners = new Map();
  return {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      const arr = listeners.get(type) || [];
      listeners.set(
        type,
        arr.filter((item) => item !== fn)
      );
    },
    listenerCount(type) {
      return (listeners.get(type) || []).length;
    },
    dispatchKeyDown(ev) {
      for (const fn of [...(listeners.get('keydown') || [])]) {
        fn({
          type: 'keydown',
          preventDefault() {},
          ...ev,
        });
      }
    },
    dispatch(type, ev = {}) {
      for (const fn of [...(listeners.get(type) || [])]) {
        fn({
          type,
          preventDefault() {},
          ...ev,
        });
      }
    },
    dispatchEvent(ev) {
      const t = ev?.type || '';
      for (const fn of [...(listeners.get(t) || [])]) {
        fn(ev);
      }
    },
  };
}

function makeConfiguredView(enabled = true) {
  return {
    config: {
      enabled,
      active_provider: 'gemini',
      openai_compat: { base_url: 'https://api.openai.com/v1', model: 'gpt-4.1' },
      gemini: { model: 'gemini-2.5-flash' },
      anthropic: { model: 'claude-sonnet-4-5' },
      local_cli: { flavor: 'claude', model: null },
    },
    configured: true,
    openai_compat_auth: { has_api_key: false, key_hint: null, bound_origin: null },
    gemini_auth: { has_api_key: true, key_hint: '••••1234', bound_origin: 'https://generativelanguage.googleapis.com:443' },
    anthropic_auth: { has_api_key: false, key_hint: null, bound_origin: null },
    discovered_clis: [{ flavor: 'claude', available: true, resolved_path: 'claude', version_hint: 'ok' }],
  };
}

test('AI Chat has zero dock DOM footprint and zero global key listeners when disabled', async () => {
  const mount = new MockElement('div');
  const keyTarget = createKeyTarget();
  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: '2HYY' }],
    presets: [{ id: 'studio-clay', label: 'Clay' }],
    initialComplex: '2HYY',
    initialPreset: 'studio-clay',
    transportKind: 'tauri-ipc',
    copilotKeyTarget: keyTarget,
  });

  const dockHost = mount.querySelector('#copilot-dock-host');
  const viewportWrap = mount.querySelector('.kite-viewport-wrap');
  assert.ok(dockHost);
  assert.equal(dockHost.children.length, 0);
  assert.equal(viewportWrap.classList.contains('has-copilot-bar'), false);
  assert.equal(keyTarget.listenerCount('keydown'), 0);

  // External MCP pending approval renders in floating overlay even while AI Chat is disabled
  let resolvedArgs = null;
  const mountWithApprove = new MockElement('div');
  const uiWithApprove = createWorkbenchUI({
    mount: mountWithApprove,
    complexes: [{ id: '2HYY', title: '2HYY' }],
    presets: [{ id: 'studio-clay', label: 'Clay' }],
    initialComplex: '2HYY',
    initialPreset: 'studio-clay',
    transportKind: 'tauri-ipc',
    copilotKeyTarget: keyTarget,
    onResolveAgentApproval: async (id, ok) => {
      resolvedArgs = { id, ok };
      return { approval_id: id, status: ok ? 'approved' : 'denied' };
    },
  });
  uiWithApprove.onPendingAgentApproval({
    approval_id: 'appr_ext_1',
    tool: 'kite_dock',
    category: 'batch_docking',
    summary: 'Confirm external batch dock',
  });
  ui.setCopilotSupported(true);
  assert.equal(uiWithApprove.getCopilotState().pendingApprovals.length, 1);
  const floatDenyBtn = mountWithApprove.querySelector('[data-copilot-deny-idx="0"]');
  assert.ok(floatDenyBtn);
  floatDenyBtn.click();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(resolvedArgs, { id: 'appr_ext_1', ok: false });
  assert.equal(uiWithApprove.getCopilotState().pendingApprovals.length, 0);
});

test('AI Chat Ctrl+K focus, IME Enter guard, history, Send/Stop morph, Esc drawer & XSS safety', async () => {
  const mount = new MockElement('div');
  const keyTarget = createKeyTarget();
  const sentPrompts = [];
  let cancelCalls = 0;
  const approvalCalls = [];

  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: '2HYY' }],
    presets: [{ id: 'studio-clay', label: 'Clay' }],
    initialComplex: '2HYY',
    initialPreset: 'studio-clay',
    transportKind: 'tauri-ipc',
    copilotKeyTarget: keyTarget,
    onSendCopilotMessage: async (prompt) => {
      sentPrompts.push(prompt);
      // Keep Promise pending briefly until stream finishes explicitly in test
      return new Promise(() => {});
    },
    onCancelCopilotTurn: async () => {
      cancelCalls += 1;
      return true;
    },
    onResolveAgentApproval: async (id, approved) => {
      approvalCalls.push({ id, approved });
      return { approval_id: id, status: approved ? 'approved' : 'denied' };
    },
  });

  ui.setCopilotState({ configView: makeConfiguredView(true), messages: [] });
  assert.equal(mount.querySelector('.kite-viewport-wrap').classList.contains('has-copilot-bar'), true);
  assert.equal(keyTarget.listenerCount('keydown'), 1);

  // Ctrl+K focuses bottom input
  const input = mount.querySelector('#copilot-prompt-input');
  assert.ok(input);
  assert.equal(input.focused, false);
  keyTarget.dispatchKeyDown({ ctrlKey: true, key: 'k' });
  assert.equal(input.focused, true);

  // Enter during IME composition MUST NOT submit
  input.value = '2HYY yukle';
  input.dispatchEvent('keydown', { key: 'Enter', isComposing: true });
  assert.equal(sentPrompts.length, 0);

  // Normal Enter submits & opens drawer, morphs Send -> Stop
  input.dispatchEvent('keydown', { key: 'Enter', isComposing: false });
  assert.deepEqual(sentPrompts, ['2HYY yukle']);
  assert.equal(mount.querySelector('#btn-copilot-send').textContent, 'Stop');
  assert.ok(mount.querySelector('#btn-copilot-send').classList.contains('is-running'));

  // Clicking Stop calls cancel handler
  mount.querySelector('#btn-copilot-send').click();
  assert.equal(cancelCalls, 1);

  // Simulate turn events with ApprovalRequired + untrusted HTML in payloads (XSS check)
  ui.handleCopilotStreamEvent({
    type: 'turn_started',
    turn_id: 'turn_9',
    provider: 'gemini',
    model: 'gemini-2.5-flash',
  });
  ui.handleCopilotStreamEvent({
    type: 'tool_call_started',
    turn_id: 'turn_9',
    call_id: 'c1',
    tool: 'kite_dock',
    args_preview: '<img src=x onerror=alert(1)>',
  });
  ui.handleCopilotStreamEvent({
    type: 'approval_required',
    turn_id: 'turn_9',
    approval: {
      approval_id: 'appr_inline_1',
      tool: 'kite_dock',
      category: 'batch_docking',
      summary: '<script>evil()</script>Approve batch docking on 2HYY',
    },
  });

  // Escape collapses drawer WITHOUT approving pending confirmation
  input.dispatchEvent('keydown', { key: 'Escape' });
  assert.equal(ui.getCopilotState().drawerOpen, false);
  assert.equal(approvalCalls.length, 0);

  // Reopen drawer and verify Approve & Run button dispatches approval
  mount.querySelector('#btn-copilot-drawer-toggle').click();
  assert.equal(ui.getCopilotState().drawerOpen, true);
  const approveBtn = mount.querySelector('[data-copilot-approve-idx="0"]');
  assert.ok(approveBtn);
  approveBtn.click();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(approvalCalls, [{ id: 'appr_inline_1', approved: true }]);

  // Finish turn with malicious HTML string; confirm ZERO <img> or <script> tags exist in DOM
  ui.handleCopilotStreamEvent({
    type: 'turn_finished',
    turn_id: 'turn_9',
    message: {
      id: 'm_fin',
      role: 'assistant',
      content: '<img src=x onerror=alert(1)>Done<script>alert(2)</script>',
      tool_steps: [],
      created_at_ms: 1700000000000,
    },
  });

  const dockHost = mount.querySelector('#copilot-dock-host');
  assert.equal(dockHost.querySelectorAll('img').length, 0);
  assert.equal(dockHost.querySelectorAll('script').length, 0);
  assert.equal(mount.querySelector('#btn-copilot-send').textContent, 'Send');

  // ArrowUp recalls previous prompt from history
  input.value = '';
  input.dispatchEvent('keydown', { key: 'ArrowUp' });
  assert.equal(input.value, '2HYY yukle');

  // Turning disabled tears down DOM & Ctrl+K listener cleanly
  ui.setCopilotState({ configView: makeConfiguredView(false) });
  assert.equal(dockHost.children.length, 0);
  assert.equal(mount.querySelector('.kite-viewport-wrap').classList.contains('has-copilot-bar'), false);
  assert.equal(keyTarget.listenerCount('keydown'), 0);
});

test('AI Chat setup modal switches 4 providers, saves API key, tests connection, and saves config', async () => {
  const mount = new MockElement('div');
  const savedKeys = [];
  const savedConfigs = [];
  const listModelCalls = [];
  let testedDraft = null;
  let anthropicSaved = false;
  let geminiSaved = false;

  const currentViewSnapshot = (enabled = false, activeProvider = 'gemini') => ({
    config: {
      enabled,
      active_provider: activeProvider,
      openai_compat: { base_url: 'https://api.openai.com/v1', model: 'gpt-4.1' },
      gemini: { model: 'gemini-2.5-flash' },
      anthropic: { model: 'claude-sonnet-4-5' },
      local_cli: { flavor: 'claude', model: null },
    },
    configured: geminiSaved || anthropicSaved,
    openai_compat_auth: { has_api_key: false, key_hint: null, bound_origin: null },
    gemini_auth: {
      has_api_key: geminiSaved,
      key_hint: geminiSaved ? '••••9999' : null,
      bound_origin: geminiSaved ? 'https://generativelanguage.googleapis.com:443' : null,
    },
    anthropic_auth: {
      has_api_key: anthropicSaved,
      key_hint: anthropicSaved ? '••••2gAA' : null,
      bound_origin: anthropicSaved ? 'https://api.anthropic.com:443' : null,
    },
    discovered_clis: [{ flavor: 'claude', available: true, resolved_path: 'claude', version_hint: 'ok' }],
  });

  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: '2HYY' }],
    presets: [{ id: 'studio-clay', label: 'Clay' }],
    initialComplex: '2HYY',
    initialPreset: 'studio-clay',
    transportKind: 'tauri-ipc',
    copilotKeyTarget: createKeyTarget(),
    onSetCopilotApiKey: async (payload) => {
      savedKeys.push(payload);
      if (payload.provider === 'anthropic') anthropicSaved = true;
      if (payload.provider === 'gemini') geminiSaved = true;
      return currentViewSnapshot(false, payload.provider);
    },
    onListCopilotModels: async (opts) => {
      listModelCalls.push(opts);
      if (opts.provider === 'anthropic') {
        return {
          provider: 'anthropic',
          source: 'Anthropic /v1/models',
          recommended_model: 'claude-sonnet-4-6',
          models: [
            { id: 'claude-sonnet-4-6', label: 'Claude Sonnet 4.6 (claude-sonnet-4-6)' },
            { id: '<img src=x onerror=alert(1)>claude-opus-4-6', label: '<script>evil()</script>Opus 4.6' },
          ],
        };
      }
      if (opts.provider === 'openai_compat') {
        return {
          provider: 'openai_compat',
          source: 'Local Endpoint /models',
          recommended_model: 'llama3.3:70b',
          models: [{ id: 'llama3.3:70b', label: 'llama3.3:70b' }],
        };
      }
      return {
        provider: opts.provider,
        source: 'Google Gemini /v1beta/models',
        recommended_model: 'gemini-2.5-flash',
        models: [
          { id: 'gemini-2.5-flash', label: 'Gemini 2.5 Flash (gemini-2.5-flash)' },
          { id: 'gemini-2.5-pro', label: 'Gemini 2.5 Pro (gemini-2.5-pro)' },
        ],
      };
    },
    onTestCopilotProvider: async (draft) => {
      testedDraft = draft;
      return { ok: true, provider: draft.active_provider, model: 'test', latency_ms: 42, message: 'OK' };
    },
    onSaveCopilotConfig: async (cfg) => {
      savedConfigs.push(cfg);
      return currentViewSnapshot(cfg.enabled, cfg.active_provider);
    },
  });

  // Set existing retired claude-sonnet-4-5 view to verify auto-replacement after key save
  ui.setCopilotState({ configView: currentViewSnapshot(false, 'gemini') });

  // Clicking topbar button when unconfigured opens modal
  mount.querySelector('#btn-copilot-chat').click();
  assert.equal(ui.getCopilotState().modalOpen, true);

  // Switch to Anthropic Claude, enter & save API key -> automatically scans /v1/models & replaces retired default!
  mount.querySelector('[data-copilot-tab="anthropic"]').click();
  assert.equal(mount.querySelector('#copilot-modal-ready-badge').textContent, 'Setup Needed');
  mount.querySelector('#copilot-api-key-input').value = 'sk-ant-demo-2gAA';
  mount.querySelector('#btn-copilot-save-key').click();
  await new Promise((r) => setTimeout(r, 10));

  assert.equal(savedKeys[0].provider, 'anthropic');
  assert.ok(listModelCalls.some((c) => c.provider === 'anthropic'));
  assert.equal(mount.querySelector('#copilot-modal-ready-badge').textContent, 'Ready');
  assert.equal(mount.querySelector('#copilot-anthropic-model').value, 'claude-sonnet-4-6');
  const modalHost = mount.querySelector('#copilot-modal-host');
  assert.equal(modalHost.querySelectorAll('img').length, 0);
  assert.equal(modalHost.querySelectorAll('script').length, 0);
  assert.ok(mount.querySelector('#copilot-discovered-model-select'));

  // Switch to OpenAI / Local tab and click Ollama preset -> auto-scans local models
  mount.querySelector('[data-copilot-tab="openai_compat"]').click();
  mount.querySelector('[data-openai-preset="ollama"]').click();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(mount.querySelector('#copilot-openai-url').value, 'http://127.0.0.1:11434/v1');
  assert.ok(listModelCalls.some((c) => c.provider === 'openai_compat'));

  // Test Connection
  mount.querySelector('#btn-copilot-test').click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(testedDraft.active_provider, 'openai_compat');
  assert.match(mount.querySelector('#copilot-test-status').textContent, /42 ms/);

  // Switch to Gemini tab, enter & save API key, select a different discovered model, then Save & Apply
  mount.querySelector('[data-copilot-tab="gemini"]').click();
  mount.querySelector('#copilot-api-key-input').value = 'AIza-demo-9999';
  mount.querySelector('#btn-copilot-save-key').click();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(savedKeys[1].provider, 'gemini');
  assert.equal(savedKeys[1].apiKey, 'AIza-demo-9999');

  const gemSel = mount.querySelector('#copilot-discovered-model-select');
  assert.ok(gemSel);
  gemSel.value = 'gemini-2.5-pro';
  gemSel.dispatchEvent('change');
  assert.equal(mount.querySelector('#copilot-gemini-model').value, 'gemini-2.5-pro');

  mount.querySelector('#copilot-enable-check').checked = true;
  mount.querySelector('#btn-copilot-modal-save').click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(savedConfigs.length, 1);
  assert.equal(savedConfigs[0].enabled, true);
  assert.equal(savedConfigs[0].gemini.model, 'gemini-2.5-pro');
  assert.equal(ui.getCopilotState().modalOpen, false);
  assert.equal(ui.getCopilotState().enabled, true);
});

test('main.js Tauri bootstrap initializes Co-Pilot with configView without ReferenceError and mounts AI Chat bar', async (t) => {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevSetInterval = globalThis.setInterval;
  const activeIntervals = [];
  const invokedCommands = [];

  const appMount = new MockElement('div');
  appMount.id = 'app';

  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        specifier === '@kite-studio/ui/theme.css' ||
        specifier === '@kite-studio/viewer-molstar' ||
        specifier === '@kite-studio/studio-pathtracer' ||
        specifier === '@tauri-apps/api/core' ||
        specifier === '@tauri-apps/api/event'
      ) {
        return { shortCircuit: true, url: `kite-copilot-boot:///${specifier}` };
      }
      return nextResolve(specifier, context);
    },
    load(url, context, nextLoad) {
      if (url === 'kite-copilot-boot:///@kite-studio/ui/theme.css') {
        return { shortCircuit: true, format: 'module', source: 'export default "";' };
      }
      if (url === 'kite-copilot-boot:///@kite-studio/viewer-molstar') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export class MolstarViewer {
              constructor() {
                this.canvasEl = {
                  width: 640,
                  height: 480,
                  toDataURL: () => 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
                };
              }
              async init() {}
              async loadPdbText() { return { ligandCentroid: [1, 2, 3] }; }
              async setGridBox() {}
              async applyPoseCoords() { return true; }
              async setDockingPoses() {}
              async setShowCrystalReference() { return true; }
              async setRepresentations() {}
              async applySceneAppearance() {}
              setResidueLabels() { return 0; }
              setSelectedResidues() {}
              async setViewOptics() {}
              async clearLigandSurfaceMesh() {}
              async setLigandSurfaceMesh() { return true; }
              async setSurfaceMesh() {}
              computeAutoPocketSlab() { return { slabEnabled: true, slabNearOffset: -10, slabFarOffset: 10, focusOffset: 0, fogClearHalfWidth: 7 }; }
              focusLigand() { return true; }
              focusResidue() { return true; }
              getCameraSnapshot() { return { position: [0, 0, 40], target: [1, 2, 3], up: [0, 1, 0], fovDeg: 40 }; }
              setMeasurementMode() {}
              setCallbacks() {}
              setMeasurements() {}
              _flushCanvasSync() {}
              resize() {}
              getStats() { return { fps: 60 }; }
            }
          `,
        };
      }
      if (url === 'kite-copilot-boot:///@kite-studio/studio-pathtracer') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export * from ${JSON.stringify(BLENDER_CATALOG_URL)};
            export * from ${JSON.stringify(IMAGE_COMPOSITE_URL)};
            export function computeBasisFromSnapshot() {
              return { right: { x: 1, y: 0, z: 0 }, up: { x: 0, y: 1, z: 0 }, forward: { x: 0, y: 0, z: 1 } };
            }
            export function levelUpVector() {
              return [0, 1, 0];
            }
            export const COMPLEX_CONFIGS = {
              '2HYY': { title: 'Human ABL1 Kinase + Imatinib (2HYY)', ligandRes: 'STI' },
            };
            export const PRESET_DEFINITIONS = [
              { id: 'active-scene', label: '0. Active Scene' },
              { id: 'porcelain', label: 'Porcelain Studio' },
            ];
            export class StudioEngine {
              async init() {}
              async setComplexFromPdb() {}
              async setSceneAppearance() {}
              async setPreset() {}
              async setViewOptics() {}
              async setLigandPoseStatic() {}
              async setShowCrystalReference() {}
              getLigandCentroid() { return [1, 2, 3]; }
              setOverlayLabels() {}
              setLabelLayer() {}
              getCameraSnapshot() { return { position: [0, 0, 40], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 40 }; }
              async applyCameraSnapshot(s) { return s; }
              exportPngDataUrl() { return 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII='; }
              resize() {}
              getState() { return { stage: 'complete', complete: true, samples: { avg: 16 } }; }
              getDiagnostics() { return { gpu: null, oidn: null, deviceLostCount: 0 }; }
            }
          `,
        };
      }
      if (url === 'kite-copilot-boot:///@tauri-apps/api/core') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            const SAMPLE_PDB = 'ATOM      1  OD1 ASP A 381       1.000   2.000   3.000  1.00 20.00           O\\nHETATM    2  O29 STI A 600       3.500   2.000   3.000  1.00 20.00           O\\nEND\\n';
            export class Channel { constructor() { this.onmessage = null; } }
            export async function invoke(cmd, args) {
              globalThis.__KITE_COPILOT_BOOT__.invoked.push({ cmd, args });
              switch (cmd) {
                case 'get_runtime_manifest':
                  return { app: 'kite-studio', version: '0.1.0', transport: 'tauri-ipc', builtin_complexes: 1 };
                case 'get_docking_capabilities':
                  return { platforms: [] };
                case 'consume_startup_files':
                  return { opened: false };
                case 'list_complexes':
                  return [{ id: '2HYY', title: 'Human ABL1 Kinase + Imatinib (2HYY)' }];
                case 'list_ligands':
                  return [];
                case 'load_complex_frame':
                  return globalThis.__KITE_COPILOT_BOOT__.makeTopologyBuf(args?.requestId || 1, SAMPLE_PDB);
                case 'get_raw_pdb_text':
                  return SAMPLE_PDB;
                case 'inspect_receptor_prep':
                case 'inspect_receptor_prep_with_config':
                  return { complex_id: '2HYY', protein_atoms: 1, ligand_atoms: 1, water_count: 0, metal_cofactors: [], warnings: [], retained_waters: 0, retained_cofactors: [], flexible_residues: [], ligand_rotatable_bonds: 0 };
                case 'auto_grid_box':
                  return { center: [1, 2, 3], size: [20, 20, 20], padding_angstrom: 4.0 };
                case 'analyze_interactions':
                  return [];
                case 'get_complex_sequence':
                  return {
                    complex_id: '2HYY',
                    total_residues: 1,
                    pocket_residue_count: 1,
                    chains: [{ chain_id: 'A', residue_count: 1, residues: [{ chain: 'A', res_seq: 381, ins_code: '', res_name: 'ASP', code1: 'D', ss: 'coil', is_pocket: true, atom_count: 1 }] }],
                    selectable_atoms: [],
                  };
                case 'get_interaction_diagram_2d':
                  return null;
                case 'compute_molecular_surface':
                  return globalThis.__KITE_COPILOT_BOOT__.makeSurfaceBuf(args?.requestId || 1);
                case 'get_project_audit':
                  return { active_project: null, run_manifests: [], uploaded_receptors: 0, ligands: 0, batch_reports: 0, md_sessions: 0, provenance_entries: 0 };
                case 'get_blender_capabilities':
                  return { available: false };
                case 'get_ai_bridge_status':
                  return { enabled: false };
                case 'get_copilot_config':
                  return globalThis.__KITE_COPILOT_BOOT__.configView;
                case 'get_copilot_history':
                  return [];
                case 'enroll_in_app_ui_relay':
                  return 1;
                case 'send_in_app_ui_relay_msg':
                  globalThis.__KITE_COPILOT_BOOT__.relayMsgs.push(args?.msg);
                  return null;
                default:
                  return null;
              }
            }
          `,
        };
      }
      if (url === 'kite-copilot-boot:///@tauri-apps/api/event') {
        return {
          shortCircuit: true,
          format: 'module',
          source: `
            export async function listen(name, cb) {
              globalThis.__KITE_COPILOT_BOOT__.listeners.set(name, cb);
              return () => globalThis.__KITE_COPILOT_BOOT__.listeners.delete(name);
            }
          `,
        };
      }
      return nextLoad(url, context);
    },
  });

  globalThis.__KITE_COPILOT_BOOT__ = {
    invoked: invokedCommands,
    relayMsgs: [],
    listeners: new Map(),
    configView: makeConfiguredView(true),
    makeTopologyBuf(reqId, pdbText) {
      return encodeKiteFrame({
        kind: FrameKind.TopologyBytes,
        flags: 0,
        requestId: BigInt(reqId),
        elementCount: 1,
        payload: new TextEncoder().encode(pdbText),
      }).buffer;
    },
    makeSurfaceBuf(reqId) {
      return encodeMeshChunkFrame({
        requestId: BigInt(reqId),
        metrics: {
          mode: 'ses',
          probe_radius_angstrom: 1.4,
          total_sasa_angstrom2: 120.0,
          clashing_ligand_atoms: 0,
        },
        positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
        normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
        vertexSasa: new Float32Array([0.5, 0.5, 0.5]),
        indices: new Uint32Array([0, 1, 2]),
      }).buffer;
    },
  };
  globalThis.window = {
    __TAURI_INTERNALS__: {},
    location: { search: '', origin: 'tauri://localhost' },
    crossOriginIsolated: false,
    addEventListener() {},
    removeEventListener() {},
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
    delete globalThis.__KITE_COPILOT_BOOT__;
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
    if (prevRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = prevRaf;
  });

  const mainUrl = `${new URL('../../../apps/shell-tauri/src/main.js', import.meta.url).href}?copilotBootTest=1`;
  await import(mainUrl);

  const deadline = Date.now() + 5000;
  while (
    (!globalThis.window.__KITE_STUDIO__ ||
      !invokedCommands.some((c) => c.cmd === 'enroll_in_app_ui_relay')) &&
    Date.now() < deadline
  ) {
    await new Promise((r) => setTimeout(r, 15));
  }

  assert.equal(globalThis.window.__KITE_ERROR__ ?? null, null);
  assert.ok(globalThis.window.__KITE_STUDIO__);
  assert.ok(invokedCommands.some((c) => c.cmd === 'get_copilot_config'));
  assert.ok(invokedCommands.some((c) => c.cmd === 'enroll_in_app_ui_relay'));
  assert.ok(appMount.querySelector('#copilot-bottom-bar'));
  assert.match(appMount.querySelector('#copilot-provider-label').textContent, /Gemini/);

  // Exercise live direct UI relay command handler (`kite-in-app-ui-cmd`) end-to-end
  const cmdCb = globalThis.__KITE_COPILOT_BOOT__.listeners.get('kite-in-app-ui-cmd');
  assert.ok(cmdCb, 'kite-in-app-ui-cmd listener must be registered');

  const dispatchDirectCmd = async (reqId, action, payload) => {
    cmdCb({
      payload: {
        type: 'command',
        request_id: reqId,
        action,
        payload,
      },
    });
    const ackDeadline = Date.now() + 3000;
    while (Date.now() < ackDeadline) {
      const hit = globalThis.__KITE_COPILOT_BOOT__.relayMsgs.find(
        (m) => m?.type === 'ack' && m?.request_id === reqId
      );
      if (hit) return hit;
      await new Promise((r) => setTimeout(r, 15));
    }
    throw new Error(`Timed out waiting for direct relay ACK on ${reqId} (${action})`);
  };

  // 1. apply_view with run docking_result + view_shortcut + selected_residues + residue_overrides + crystal_overlay_visible
  const ackView = await dispatchDirectCmd('req_v1', 'apply_view', {
    complex_id: '2HYY',
    tab: 'analyze',
    view_shortcut: 'pocket-focus',
    selected_residues: ['A:ASP381'],
    residue_overrides: { sticks: ['A:ASP381'] },
    crystal_overlay_visible: false,
    docking_result: {
      run_id: 7,
      complex_id: '2HYY',
      is_redocking: true,
      poses: [{ pose_id: 1, affinity_kcal: -9.5, coords_centered: [0, 0, 0] }],
    },
    pose_id: 1,
  });
  assert.equal(ackView.ok, true);
  assert.equal(ackView.state.active_run_id, 7);
  assert.equal(ackView.state.crystal_overlay_visible, false);
  assert.deepEqual(ackView.state.selected_residues, ['A:381']);
  assert.deepEqual(ackView.state.residue_overrides.sticks, ['A:381']);

  // 2. sync_surface (ligand scope -> sets ligandStyle === 'surface')
  const ackSurf = await dispatchDirectCmd('req_s1', 'sync_surface', {
    request: { complex_id: '2HYY', scope: 'ligand', mode: 'ses' },
  });
  assert.equal(ackSurf.ok, true);
  assert.equal(ackSurf.state.scene_appearance.ligandStyle, 'surface');

  // 3. sync_measurement
  const ackMeas = await dispatchDirectCmd('req_m1', 'sync_measurement', {
    measurement: {
      measurement_id: 'dist_demo_1',
      kind: 'distance',
      value: 2.5,
      unit: 'Å',
      label: '2.50 Å',
      atoms: [],
    },
  });
  assert.equal(ackMeas.ok, true);
  assert.equal(ackMeas.state.measurements_count, 1);

  // 4. export_diagram_2d_svg with Rust-precomputed diagram_report
  const ackSvg = await dispatchDirectCmd('req_d1', 'export_diagram_2d_svg', {
    complex_id: '2HYY',
    theme: 'publication',
    diagram_report: {
      ligand_atoms: [{ atom_name: 'O29', elem: 'O', x: 0, y: 0 }],
      ligand_bonds: [],
      residues: [],
      contacts: [],
      residue_links: [],
      water_bridges: [],
      diagram_bounds: [-6, -5, 6, 5],
    },
  });
  assert.equal(ackSvg.ok, true);
  assert.match(ackSvg.data.svg, /^<svg\b/);

  // 5. render_figure
  const ackRender = await dispatchDirectCmd('req_r1', 'render_figure', {
    complex_id: '2HYY',
    backend: 'studio_webgpu',
    samples: 4,
  });
  assert.equal(ackRender.ok, true);
  assert.ok(ackRender.data.png_base64.length > 10);

  // 6. apply_view with sync_camera_from_molstar transitions to Studio and syncs exact Mol* camera
  const ackStudioSync = await dispatchDirectCmd('req_v_sync', 'apply_view', {
    tab: 'studio',
    side_view: false,
    sync_camera_from_molstar: true,
  });
  assert.equal(ackStudioSync.ok, true);
  assert.equal(ackStudioSync.state.active_tab, 'studio');

  // 7. clear_measurements and clear_superpose relay cleanup handlers acknowledge cleanly
  const ackClearMeas = await dispatchDirectCmd('req_clr_m', 'clear_measurements', {});
  assert.equal(ackClearMeas.ok, true);
  assert.equal(ackClearMeas.state.measurements_count, 0);
  const ackClearSup = await dispatchDirectCmd('req_clr_s', 'clear_superpose', {});
  assert.equal(ackClearSup.ok, true);

  // 8. sync_batch_progress and sync_batch_result update live batch UI without error
  cmdCb({
    payload: {
      request_id: 'notify_b_prog',
      action: 'sync_batch_progress',
      payload: {
        event: {
          batch_id: 'batch_live_1',
          status: 'running',
          total_ligands: 2,
          completed_ligands: 1,
          failed_ligands: 0,
        },
      },
    },
  });
  cmdCb({
    payload: {
      request_id: 'notify_b_res',
      action: 'sync_batch_result',
      payload: {
        report: {
          batch_id: 'batch_live_1',
          complex_id: '2HYY',
          status: 'completed',
          total_ligands: 2,
          completed_ligands: 2,
          failed_ligands: 0,
          results: [],
        },
      },
    },
  });
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(globalThis.window.__KITE_ERROR__ ?? null, null);
});

test('AI Chat removes all tour DOM, wires folder picker & starter prompts, and expands drawer', async () => {
  const mount = new MockElement('div');
  const sentPrompts = [];
  let pickerCalls = 0;

  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: '2HYY' }],
    presets: [{ id: 'studio-clay', label: 'Clay' }],
    initialComplex: '2HYY',
    initialPreset: 'studio-clay',
    transportKind: 'tauri-ipc',
    copilotKeyTarget: createKeyTarget(),
    onPickCopilotPath: async (mode) => {
      pickerCalls += 1;
      assert.equal(mode, 'folder');
      return 'D:\\Calismalar\\Ligand Seti';
    },
    onSendCopilotMessage: async (prompt) => {
      sentPrompts.push(prompt);
      return {
        id: 'm_ask_folder',
        role: 'assistant',
        content: 'Hangi klasördeki ligandları taramak istersiniz?',
        tool_steps: [],
        attachments: [],
        created_at_ms: 1700000000001,
      };
    },
  });

  ui.setCopilotState({ configView: makeConfiguredView(true), messages: [] });

  // Zero guided tour controls or overlays exist
  assert.equal(mount.querySelector('#btn-copilot-tour'), null);
  assert.equal(mount.querySelector('#copilot-tour-deck'), null);
  assert.equal(mount.querySelector('#copilot-tour-welcome'), null);
  assert.equal(mount.querySelector('#copilot-demo-ghost'), null);

  // Folder picker inserts path into input and opens spacious drawer with starter chips
  const pickBtn = mount.querySelector('#btn-copilot-pick-folder');
  const input = mount.querySelector('#copilot-prompt-input');
  const drawer = mount.querySelector('#copilot-drawer');
  assert.ok(pickBtn && input && drawer);

  pickBtn.click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(pickerCalls, 1);
  assert.equal(input.value, 'D:\\Calismalar\\Ligand Seti');
  assert.equal(drawer.style.display, 'flex');

  // Expand toggle widens drawer cleanly
  const expandBtn = mount.querySelector('#btn-copilot-expand');
  assert.ok(expandBtn);
  expandBtn.click();
  assert.equal(drawer.classList.contains('is-expanded'), true);
  expandBtn.click();
  assert.equal(drawer.classList.contains('is-expanded'), false);

  // Starter scenario chips render cleanly and send conversational starter prompt on click
  const starters = mount.querySelectorAll('.kite-copilot-starter-btn');
  assert.equal(starters.length, 4);
  starters[0].click();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(sentPrompts.length, 1);
  assert.match(sentPrompts[0], /klasördeki ligandlarla çoklu docking/i);
});

test('AI Chat renders zero-innerHTML Markdown tables, interactive RankingTable SVG/rows, and XSS-safe Figure attachments', async () => {
  const mount = new MockElement('div');
  const selectedResults = [];

  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: '2HYY' }],
    presets: [{ id: 'studio-clay', label: 'Clay' }],
    initialComplex: '2HYY',
    initialPreset: 'studio-clay',
    transportKind: 'tauri-ipc',
    copilotKeyTarget: createKeyTarget(),
    onSelectCopilotResult: async (sel) => {
      selectedResults.push(sel);
      return true;
    },
  });

  const validPng =
    'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';

  ui.setCopilotState({
    configView: makeConfiguredView(true),
    messages: [
      {
        id: 'm_rich_1',
        role: 'assistant',
        content: [
          '### Toplu Docking Sonucu',
          '',
          '**imatinib_analog** en iyi `kcal/mol` skoru aldı. <img src=x onerror=alert(1)>',
          '',
          '| Ligand | Skor |',
          '| --- | --- |',
          '| imatinib_analog | -10.8 kcal/mol |',
        ].join('\n'),
        tool_steps: [],
        attachments: [
          {
            kind: 'ranking_table',
            title: 'Çoklu Docking Sıralaması (2HYY)',
            subtitle: '2 / 2 ligand tamamlandı',
            metric_label: 'Bağlanma Enerjisi',
            unit: 'kcal/mol',
            complex_id: '2HYY',
            batch_id: 'batch_42',
            run_id: null,
            rows: [
              {
                rank: 1,
                label: 'imatinib_analog <img src=x onerror=alert(2)>',
                ligand_id: 'lig_1',
                pose_id: 1,
                score: -10.8,
                secondary: 'CNN 0.92',
                rmsd_a: 0.74,
                hbonds: 5,
              },
              {
                rank: 2,
                label: 'compound_b',
                ligand_id: 'lig_2',
                pose_id: 1,
                score: -8.9,
                secondary: 'CNN 0.78',
                rmsd_a: 1.4,
                hbonds: 3,
              },
            ],
          },
          {
            kind: 'figure',
            title: '3B Yapısal Görünüm Figürü',
            filename: 'docking_top1.png',
            path: 'C:\\temp\\docking_top1.png',
            mime_type: 'image/png',
            data_url: validPng,
            width: 1280,
            height: 720,
            sha256: 'abc123',
          },
          {
            kind: 'figure',
            title: 'Engellenmesi Gereken Zararlı Figür',
            filename: 'evil.png',
            path: 'C:\\temp\\evil.png',
            mime_type: 'image/png',
            data_url: 'javascript:alert(1)',
            sha256: 'bad999',
          },
          {
            kind: 'artifact_file',
            label: 'Toplu Tarama Sonuçları (CSV)',
            file_kind: 'batch_csv',
            filename: 'batch.csv',
            path: 'C:\\temp\\batch.csv',
            bytes: 2048,
            sha256: 'csv777',
          },
        ],
        created_at_ms: 1700000000500,
      },
    ],
  });

  // Open drawer cleanly via toggle button
  mount.querySelector('#btn-copilot-drawer-toggle').click();

  // Only the single valid Figure produces an <img> element; injected HTML & javascript: URI do NOT
  const allImgs = mount.querySelectorAll('img');
  assert.equal(allImgs.length, 1);
  assert.equal(allImgs[0].getAttribute('src'), validPng);

  // Markdown heading + table rendered purely in DOM
  assert.ok(mount.querySelector('.kite-copilot-md-heading'));
  assert.equal(mount.querySelectorAll('.kite-copilot-md-table').length, 2);

  // RankingTable SVG bar and "3B Göster" row button trigger onSelectCopilotResult
  const rankBar = mount.querySelector('[data-copilot-rank-bar="1"]');
  const showBtn = mount.querySelector('[data-testid="btn-copilot-show-3d"][data-rank="2"]');
  assert.ok(rankBar && showBtn);
  rankBar.click();
  showBtn.click();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(selectedResults, [
    { complexId: '2HYY', batchId: 'batch_42', runId: null, ligandId: 'lig_1', poseId: 1 },
    { complexId: '2HYY', batchId: 'batch_42', runId: null, ligandId: 'lig_2', poseId: 1 },
  ]);

  // Clicking Zoom opens lightbox overlay with valid figure and Close hides it
  const zoomBtn = mount.querySelector('[data-testid="btn-copilot-zoom-fig"]');
  assert.ok(zoomBtn);
  zoomBtn.click();
  const lb = mount.querySelector('#copilot-figure-lightbox');
  assert.equal(lb.style.display, 'flex');
  mount.querySelector('#btn-copilot-lightbox-close').click();
  assert.equal(lb.style.display, 'none');

  // Artifact file badge rendered cleanly
  assert.ok(mount.querySelector('[data-testid="copilot-att-file"]'));
});

test('AI Chat splits viewport without overlapping 3D canvas, supports mouse/keyboard resize, and switches bottom/right dock side', async () => {
  const mount = new MockElement('div');
  const keyTarget = createKeyTarget();
  let resizeDispatches = 0;
  keyTarget.addEventListener('resize', () => {
    resizeDispatches += 1;
  });

  const ui = createWorkbenchUI({
    mount,
    complexes: [{ id: '2HYY', title: '2HYY' }],
    presets: [{ id: 'studio-clay', label: 'Clay' }],
    initialComplex: '2HYY',
    initialPreset: 'studio-clay',
    transportKind: 'tauri-ipc',
    copilotKeyTarget: keyTarget,
  });

  const viewportWrap = mount.querySelector('.kite-viewport-wrap');
  assert.ok(viewportWrap);
  viewportWrap.getBoundingClientRect = () => ({ width: 1280, height: 760 });

  ui.setCopilotState({ configView: makeConfiguredView(true), messages: [] });
  assert.equal(viewportWrap.style['--kite-copilot-drawer-h'], '0px');
  assert.equal(viewportWrap.style['--kite-copilot-right-w'], '0px');

  // Opening drawer reserves bottom split space so 3D viewport scales cleanly above it
  mount.querySelector('#btn-copilot-drawer-toggle').click();
  assert.equal(viewportWrap.classList.contains('has-copilot-drawer'), true);
  assert.equal(viewportWrap.style['--kite-copilot-drawer-h'], '250px');
  assert.equal(viewportWrap.style['--kite-copilot-right-w'], '0px');
  assert.ok(resizeDispatches >= 1);

  const resizer = mount.querySelector('#copilot-drawer-resizer');
  const drawer = mount.querySelector('#copilot-drawer');
  assert.ok(resizer && drawer);

  // Dragging resizer upward increases bottom split height live and clamps to preserve 3D viewport (>= 180px)
  resizer.dispatchEvent('pointerdown', { button: 0, clientY: 500, clientX: 600 });
  assert.equal(drawer.classList.contains('is-resizing'), true);
  keyTarget.dispatch('pointermove', { clientY: 360, clientX: 600 });
  assert.equal(viewportWrap.style['--kite-copilot-drawer-h'], '390px');
  keyTarget.dispatch('pointermove', { clientY: 10, clientX: 600 });
  assert.equal(viewportWrap.style['--kite-copilot-drawer-h'], '538px'); // 760 - 42 - 180
  keyTarget.dispatch('pointerup', {});
  assert.equal(drawer.classList.contains('is-resizing'), false);

  // Keyboard ArrowDown shrinks height by 32px
  resizer.dispatchEvent('keydown', { key: 'ArrowDown' });
  assert.equal(viewportWrap.style['--kite-copilot-drawer-h'], '506px');

  // Switching to right-side dock moves reservation from bottom height to right width
  const sideBtn = mount.querySelector('#btn-copilot-dock-side');
  assert.ok(sideBtn);
  sideBtn.click();
  assert.equal(drawer.classList.contains('is-dock-right'), true);
  assert.equal(viewportWrap.classList.contains('has-copilot-dock-right'), true);
  assert.equal(viewportWrap.style['--kite-copilot-drawer-h'], '0px');
  assert.equal(viewportWrap.style['--kite-copilot-right-w'], '380px');

  // Dragging left edge resizer widens right panel and clamps to preserve 3D width (>= 320px)
  resizer.dispatchEvent('pointerdown', { button: 0, clientX: 900, clientY: 300 });
  keyTarget.dispatch('pointermove', { clientX: 760, clientY: 300 });
  assert.equal(viewportWrap.style['--kite-copilot-right-w'], '520px');
  keyTarget.dispatch('pointermove', { clientX: 100, clientY: 300 });
  assert.equal(viewportWrap.style['--kite-copilot-right-w'], '960px'); // 1280 - 320
  keyTarget.dispatch('pointerup', {});

  // Double-click resets expanded width back to default 380px
  resizer.dispatchEvent('dblclick', {});
  assert.equal(viewportWrap.style['--kite-copilot-right-w'], '380px');

  // Collapsing drawer returns 100% of viewport space back to the 3D canvas
  mount.querySelector('#btn-copilot-collapse').click();
  assert.equal(viewportWrap.classList.contains('has-copilot-drawer'), false);
  assert.equal(viewportWrap.style['--kite-copilot-drawer-h'], '0px');
  assert.equal(viewportWrap.style['--kite-copilot-right-w'], '0px');
});
