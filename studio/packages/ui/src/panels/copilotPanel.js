const DEFAULT_COPILOT_CONFIG = Object.freeze({
  enabled: false,
  active_provider: 'gemini',
  openai_compat: { base_url: 'https://api.openai.com/v1', model: 'gpt-4.1' },
  gemini: { model: 'gemini-2.5-flash' },
  anthropic: { model: 'claude-sonnet-4-6' },
  local_cli: { flavor: 'claude', model: null },
});

const COPILOT_BAR_HEIGHT_PX = 42;
const DEFAULT_COPILOT_DRAWER_HEIGHT = 250;
const MIN_COPILOT_DRAWER_HEIGHT = 130;
const MIN_VIEWPORT_3D_HEIGHT = 180;
const DEFAULT_COPILOT_RIGHT_WIDTH = 380;
const MIN_COPILOT_RIGHT_WIDTH = 260;
const MIN_VIEWPORT_3D_WIDTH = 320;
const STORAGE_KEY_DOCK_SIDE = 'kite.copilot.dockSide';
const STORAGE_KEY_DRAWER_H = 'kite.copilot.drawerHeight';
const STORAGE_KEY_RIGHT_W = 'kite.copilot.rightWidth';

function readStoredDockSide() {
  try {
    const raw = typeof localStorage !== 'undefined' ? localStorage.getItem(STORAGE_KEY_DOCK_SIDE) : null;
    return raw === 'right' ? 'right' : 'bottom';
  } catch {
    return 'bottom';
  }
}

function readStoredNumber(key, fallback) {
  try {
    const raw = typeof localStorage !== 'undefined' ? localStorage.getItem(key) : null;
    const n = Number(raw);
    return Number.isFinite(n) && n > 0 ? Math.round(n) : fallback;
  } catch {
    return fallback;
  }
}

function writeStoredLayout(side, heightPx, widthPx) {
  try {
    if (typeof localStorage === 'undefined') return;
    localStorage.setItem(STORAGE_KEY_DOCK_SIDE, side === 'right' ? 'right' : 'bottom');
    localStorage.setItem(STORAGE_KEY_DRAWER_H, String(Math.round(heightPx)));
    localStorage.setItem(STORAGE_KEY_RIGHT_W, String(Math.round(widthPx)));
  } catch {
    // Ignore storage unavailability in sandboxed/headless environments
  }
}

function setCssVar(el, prop, value) {
  if (!el?.style) return;
  if (typeof el.style.setProperty === 'function') {
    el.style.setProperty(prop, value);
  } else {
    el.style[prop] = value;
  }
}

const CONVERSATIONAL_STARTERS = Object.freeze([
  {
    id: 'batch_folder',
    label: '🧪 Klasörden Çoklu Docking',
    prompt: 'Aktif proteine bir klasördeki ligandlarla çoklu docking yapmak istiyorum.',
  },
  {
    id: 'pocket_figure',
    label: '🎯 Cep Etkileşimi & Figür',
    prompt: 'Aktif yapının bağlanma cebindeki kritik etkileşimleri analiz edip 2B diyagram ve 3B figür üret.',
  },
  {
    id: 'affinity_val',
    label: '📊 Afinite (Kd/Ki) Doğrulama',
    prompt: 'Elimdeki ligand klasörü ve deneysel aktivite tablosuyla Boltz-2 afinite doğrulaması yapalım.',
  },
  {
    id: 'md_traj',
    label: '🎬 MD Yörünge Analizi',
    prompt: 'Bir GROMACS (.gro + .xtc) simülasyon yörüngesini açıp RMSD ve RMSF analizini çıkaralım.',
  },
]);

const OPENAI_PRESETS = Object.freeze([
  { id: 'openai', label: 'OpenAI', baseUrl: 'https://api.openai.com/v1', model: 'gpt-4.1' },
  { id: 'openrouter', label: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', model: 'openai/gpt-4.1' },
  { id: 'ollama', label: 'Ollama (Local)', baseUrl: 'http://127.0.0.1:11434/v1', model: 'qwen2.5:14b' },
  { id: 'lmstudio', label: 'LM Studio (Local)', baseUrl: 'http://127.0.0.1:1234/v1', model: 'local-model' },
]);

function isLoopbackBaseUrl(rawUrl) {
  const s = String(rawUrl || '').toLowerCase();
  return s.includes('127.0.0.1') || s.includes('localhost') || s.includes('[::1]');
}

function cloneConfig(raw) {
  const src = raw && typeof raw === 'object' ? raw : {};
  return {
    enabled: Boolean(src.enabled),
    active_provider: String(src.active_provider || DEFAULT_COPILOT_CONFIG.active_provider),
    openai_compat: {
      base_url: String(src.openai_compat?.base_url ?? DEFAULT_COPILOT_CONFIG.openai_compat.base_url),
      model: String(src.openai_compat?.model ?? DEFAULT_COPILOT_CONFIG.openai_compat.model),
    },
    gemini: {
      model: String(src.gemini?.model ?? DEFAULT_COPILOT_CONFIG.gemini.model),
    },
    anthropic: {
      model: String(src.anthropic?.model ?? DEFAULT_COPILOT_CONFIG.anthropic.model),
    },
    local_cli: {
      flavor: String(src.local_cli?.flavor || DEFAULT_COPILOT_CONFIG.local_cli.flavor),
      model: src.local_cli?.model ? String(src.local_cli.model) : null,
    },
  };
}

function activeProviderLabel(cfg) {
  const kind = cfg?.active_provider || 'gemini';
  if (kind === 'openai_compat') {
    const base = String(cfg?.openai_compat?.base_url || '');
    const prefix = base.includes('127.0.0.1') || base.includes('localhost') ? 'Local' : 'OpenAI';
    return `${prefix} · ${cfg?.openai_compat?.model || 'model'}`;
  }
  if (kind === 'anthropic') {
    return `Claude · ${cfg?.anthropic?.model || 'claude-sonnet-4-6'}`;
  }
  if (kind === 'local_cli') {
    const fl = cfg?.local_cli?.flavor === 'codex' ? 'Codex CLI' : 'Claude CLI';
    return cfg?.local_cli?.model ? `${fl} · ${cfg.local_cli.model}` : fl;
  }
  return `Gemini · ${cfg?.gemini?.model || 'gemini-2.5-flash'}`;
}

export function bindCopilotPanel({
  mount,
  viewportWrap,
  topbarBtn,
  dockHost,
  modalHost,
  floatingApprovalHost,
  transportKind,
  keyTarget = null,
  callbacks = {},
}) {
  const win = keyTarget ?? (typeof window !== 'undefined' ? window : null);

  let supported = transportKind === 'tauri-ipc' || transportKind === 'tauri';
  let configView = {
    config: cloneConfig(DEFAULT_COPILOT_CONFIG),
    configured: false,
    openai_compat_auth: { has_api_key: false, key_hint: null, bound_origin: null },
    gemini_auth: { has_api_key: false, key_hint: null, bound_origin: null },
    anthropic_auth: { has_api_key: false, key_hint: null, bound_origin: null },
    discovered_clis: [],
  };
  let messages = [];
  let promptHistory = [];
  let historyCursor = -1;
  let draftBeforeHistory = '';
  let drawerOpen = false;
  let modalOpen = false;
  let modalDraft = cloneConfig(DEFAULT_COPILOT_CONFIG);
  let modalTab = modalDraft.active_provider;
  let modalStatus = null;
  let modalBusy = false;
  let pendingKeyDraft = '';
  let scanSeq = 0;
  const modelScanCache = new Map();

  let turnRunning = false;
  let activeTurnId = null;
  let livePromptText = '';
  let liveAssistantText = '';
  let liveToolSteps = [];
  let liveError = null;
  let globalKeyBound = false;
  let barRendered = false;
  let drawerExpanded = false;
  let dockSide = readStoredDockSide();
  let drawerHeight = readStoredNumber(STORAGE_KEY_DRAWER_H, DEFAULT_COPILOT_DRAWER_HEIGHT);
  let drawerWidth = readStoredNumber(STORAGE_KEY_RIGHT_W, DEFAULT_COPILOT_RIGHT_WIDTH);
  let activeDrawerDrag = false;
  let resizeListenerBound = false;
  let dispatchingSyntheticResize = false;
  let lightboxFigure = null;

  const pendingApprovals = new Map();

  function createDomChild(parentEl, tag, attrs = {}, text = null) {
    const doc = dockHost?.ownerDocument ?? (typeof document !== 'undefined' ? document : null);
    const useDom = doc && typeof doc.createElement === 'function' && parentEl?.constructor?.name !== 'MockElement';
    const Ctor = typeof parentEl?.constructor === 'function' ? parentEl.constructor : null;
    const el = useDom ? doc.createElement(tag) : Ctor ? new Ctor(tag) : null;
    if (!el) return null;
    if (attrs && typeof attrs === 'object') {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) {
          el.setAttribute(k, String(v));
        }
      }
    }
    if (text !== null && text !== undefined) {
      el.textContent = String(text);
    }
    return el;
  }

  function createSvgChild(parentEl, tag, attrs = {}, text = null) {
    const doc = dockHost?.ownerDocument ?? (typeof document !== 'undefined' ? document : null);
    const useDomNs = doc && typeof doc.createElementNS === 'function' && parentEl?.constructor?.name !== 'MockElement';
    const Ctor = typeof parentEl?.constructor === 'function' ? parentEl.constructor : null;
    const el = useDomNs ? doc.createElementNS('http://www.w3.org/2000/svg', tag) : Ctor ? new Ctor(tag) : null;
    if (!el) return null;
    if (attrs && typeof attrs === 'object') {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) {
          el.setAttribute(k, String(v));
        }
      }
    }
    if (text !== null && text !== undefined) {
      el.textContent = String(text);
    }
    return el;
  }

  function clearDomChildren(el) {
    if (!el) return;
    if (typeof el.replaceChildren === 'function') {
      el.replaceChildren();
    } else if (Array.isArray(el.children)) {
      el.children = [];
    }
  }

  function appendDomChild(parent, child) {
    if (!parent || !child) return child;
    if (typeof parent.appendChild === 'function') {
      parent.appendChild(child);
    } else if (Array.isArray(parent.children)) {
      parent.children.push(child);
    }
    return child;
  }

  function appendInlineFormatted(parentEl, rawStr) {
    const text = String(rawStr ?? '');
    const re = /`([^`]+)`|\*\*([^*]+)\*\*/g;
    let lastIdx = 0;
    let match;
    let sawFormatted = false;
    while ((match = re.exec(text)) !== null) {
      sawFormatted = true;
      if (match.index > lastIdx) {
        appendDomChild(parentEl, createDomChild(parentEl, 'span', {}, text.slice(lastIdx, match.index)));
      }
      if (match[1] !== undefined) {
        appendDomChild(
          parentEl,
          createDomChild(parentEl, 'code', { class: 'kite-copilot-inline-code' }, match[1])
        );
      } else if (match[2] !== undefined) {
        appendDomChild(parentEl, createDomChild(parentEl, 'strong', {}, match[2]));
      }
      lastIdx = re.lastIndex;
    }
    if (!sawFormatted) {
      parentEl.textContent = text;
    } else if (lastIdx < text.length) {
      appendDomChild(parentEl, createDomChild(parentEl, 'span', {}, text.slice(lastIdx)));
    }
  }

  function splitMdPipeRow(line) {
    const trimmed = line.trim();
    const inner = trimmed.replace(/^\|/, '').replace(/\|$/, '');
    return inner.split('|').map((c) => c.trim());
  }

  function isMdTableSeparator(line) {
    const t = line.trim();
    if (!t.includes('|')) return false;
    const cells = splitMdPipeRow(t);
    return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
  }

  function renderMarkdownBlocksInto(container, rawContent) {
    if (!container) return;
    clearDomChildren(container);
    const lines = String(rawContent ?? '').replace(/\r\n?/g, '\n').split('\n');
    let i = 0;

    while (i < lines.length) {
      const raw = lines[i];
      const trimmed = raw.trim();
      if (!trimmed) {
        i += 1;
        continue;
      }

      // Fenced code block
      if (trimmed.startsWith('```')) {
        const codeLines = [];
        i += 1;
        while (i < lines.length && !lines[i].trim().startsWith('```')) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length && lines[i].trim().startsWith('```')) i += 1;
        const pre = createDomChild(container, 'pre', { class: 'kite-copilot-code-block' });
        const codeEl = createDomChild(pre, 'code', {}, codeLines.join('\n'));
        appendDomChild(pre, codeEl);
        appendDomChild(container, pre);
        continue;
      }

      // Markdown table (`| a | b |` + `| --- | --- |`)
      if (trimmed.includes('|') && i + 1 < lines.length && isMdTableSeparator(lines[i + 1])) {
        const headers = splitMdPipeRow(lines[i]);
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].trim().includes('|') && !isMdTableSeparator(lines[i])) {
          bodyRows.push(splitMdPipeRow(lines[i]));
          i += 1;
        }
        const wrap = createDomChild(container, 'div', { class: 'kite-copilot-md-table-wrap' });
        const table = createDomChild(wrap, 'table', { class: 'kite-copilot-md-table' });
        const thead = createDomChild(table, 'thead', {});
        const htr = createDomChild(thead, 'tr', {});
        for (const hCell of headers) {
          const th = createDomChild(htr, 'th', {});
          appendInlineFormatted(th, hCell);
          appendDomChild(htr, th);
        }
        appendDomChild(thead, htr);
        appendDomChild(table, thead);
        const tbody = createDomChild(table, 'tbody', {});
        for (const rCells of bodyRows) {
          const tr = createDomChild(tbody, 'tr', {});
          headers.forEach((_, cIdx) => {
            const td = createDomChild(tr, 'td', {});
            appendInlineFormatted(td, rCells[cIdx] ?? '');
            appendDomChild(tr, td);
          });
          appendDomChild(tbody, tr);
        }
        appendDomChild(table, tbody);
        appendDomChild(wrap, table);
        appendDomChild(container, wrap);
        continue;
      }

      // Headings
      const hMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
      if (hMatch) {
        const hd = createDomChild(container, 'div', { class: 'kite-copilot-md-heading' });
        appendInlineFormatted(hd, hMatch[2]);
        appendDomChild(container, hd);
        i += 1;
        continue;
      }

      // Unordered list
      if (/^[-*]\s+/.test(trimmed)) {
        const ul = createDomChild(container, 'ul', { class: 'kite-copilot-md-list' });
        while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
          const li = createDomChild(ul, 'li', {});
          appendInlineFormatted(li, lines[i].trim().replace(/^[-*]\s+/, ''));
          appendDomChild(ul, li);
          i += 1;
        }
        appendDomChild(container, ul);
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(trimmed)) {
        const ol = createDomChild(container, 'ol', { class: 'kite-copilot-md-list' });
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          const li = createDomChild(ol, 'li', {});
          appendInlineFormatted(li, lines[i].trim().replace(/^\d+\.\s+/, ''));
          appendDomChild(ol, li);
          i += 1;
        }
        appendDomChild(container, ol);
        continue;
      }

      // Paragraph
      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() !== '' &&
        !lines[i].trim().startsWith('```') &&
        !/^#{1,3}\s+/.test(lines[i].trim()) &&
        !/^[-*]\s+/.test(lines[i].trim()) &&
        !/^\d+\.\s+/.test(lines[i].trim()) &&
        !(lines[i].trim().includes('|') && i + 1 < lines.length && isMdTableSeparator(lines[i + 1]))
      ) {
        pLines.push(lines[i]);
        i += 1;
      }
      const p = createDomChild(container, 'p', { class: 'kite-copilot-md-p' });
      appendInlineFormatted(p, pLines.join('\n'));
      appendDomChild(container, p);
    }
  }

  function isSafeFigureDataUrl(raw) {
    if (typeof raw !== 'string') return false;
    return raw.startsWith('data:image/png;base64,') || raw.startsWith('data:image/svg+xml;base64,');
  }

  function renderAttachmentsInto(container, attList) {
    if (!container) return;
    clearDomChildren(container);
    if (!Array.isArray(attList) || attList.length === 0) return;

    for (const att of attList) {
      if (!att || typeof att !== 'object') continue;

      if (att.kind === 'ranking_table') {
        const card = createDomChild(container, 'div', {
          class: 'kite-copilot-att-card kite-copilot-att-ranking',
          'data-testid': 'copilot-att-ranking',
        });
        const head = createDomChild(card, 'div', { class: 'kite-copilot-att-head' });
        appendDomChild(head, createDomChild(head, 'span', { class: 'kite-copilot-att-title' }, att.title || 'Sonuç Sıralaması'));
        appendDomChild(head, createDomChild(head, 'span', { class: 'kite-mono-meta' }, att.subtitle || ''));
        appendDomChild(card, head);

        const rows = Array.isArray(att.rows) ? att.rows : [];
        if (rows.length > 0) {
          // Horizontal interactive SVG bar plot for top 8 entries
          const chartRows = rows.slice(0, 8);
          const unitStr = String(att.unit || '');
          const isEnergy = unitStr.includes('kcal');
          const mags = chartRows.map((r) => {
            const sc = Number(r.score || 0);
            return isEnergy ? (sc < 0 ? -sc : Math.abs(sc)) : Math.max(0.05, sc);
          });
          const maxMag = Math.max(0.5, ...mags);
          const rowH = 20;
          const svgH = 12 + chartRows.length * rowH;
          const svg = createSvgChild(card, 'svg', {
            xmlns: 'http://www.w3.org/2000/svg',
            viewBox: `0 0 520 ${svgH}`,
            width: '100%',
            class: 'kite-copilot-att-svg',
          });
          appendDomChild(svg, createSvgChild(svg, 'rect', { x: 0, y: 0, width: 520, height: svgH, rx: 6, fill: '#f8fafc' }));

          chartRows.forEach((row, idx) => {
            const ry = 6 + idx * rowH;
            const frac = Math.max(0.06, Math.min(1, mags[idx] / maxMag));
            const barW = frac * 250;
            const g = createSvgChild(svg, 'g', {
              class: 'kite-copilot-rank-bar',
              'data-copilot-rank-bar': row.rank ?? idx + 1,
              role: 'button',
              tabindex: '0',
            });
            const labelTxt = `${row.rank ?? idx + 1}. ${String(row.label || '').slice(0, 18)}`;
            appendDomChild(
              g,
              createSvgChild(g, 'text', { x: 8, y: ry + 13, fill: '#16202e', 'font-size': 10, 'font-weight': 600 }, labelTxt)
            );
            appendDomChild(g, createSvgChild(g, 'rect', { x: 165, y: ry + 4, width: 250, height: 10, rx: 4, fill: '#e2e8f0' }));
            appendDomChild(
              g,
              createSvgChild(g, 'rect', {
                x: 165,
                y: ry + 4,
                width: barW.toFixed(1),
                height: 10,
                rx: 4,
                fill: idx === 0 ? '#0d9488' : '#0b63ce',
              })
            );
            appendDomChild(
              g,
              createSvgChild(
                g,
                'text',
                { x: 512, y: ry + 13, fill: '#334155', 'font-size': 9.5, 'text-anchor': 'end', 'font-weight': 600 },
                `${Number(row.score).toFixed(2)} ${unitStr}`
              )
            );
            g.addEventListener('click', () => {
              void callbacks.onSelectCopilotResult?.({
                complexId: att.complex_id,
                batchId: att.batch_id,
                runId: att.run_id,
                ligandId: row.ligand_id,
                poseId: row.pose_id,
              });
            });
            appendDomChild(svg, g);
          });
          appendDomChild(card, svg);

          // Ranked interactive table
          const tableWrap = createDomChild(card, 'div', { class: 'kite-copilot-md-table-wrap' });
          const table = createDomChild(tableWrap, 'table', { class: 'kite-copilot-md-table' });
          const thead = createDomChild(table, 'thead', {});
          const htr = createDomChild(thead, 'tr', {});
          for (const colLbl of ['#', 'Bileşik / Poz', att.metric_label || 'Skor', 'Detay', '3B']) {
            appendDomChild(htr, createDomChild(htr, 'th', {}, colLbl));
          }
          appendDomChild(thead, htr);
          appendDomChild(table, thead);
          const tbody = createDomChild(table, 'tbody', {});
          rows.forEach((row) => {
            const tr = createDomChild(tbody, 'tr', {});
            appendDomChild(tr, createDomChild(tr, 'td', {}, String(row.rank ?? '')));
            appendDomChild(tr, createDomChild(tr, 'td', { class: 'kite-copilot-td-strong' }, String(row.label || '')));
            appendDomChild(tr, createDomChild(tr, 'td', {}, `${Number(row.score).toFixed(2)} ${unitStr}`));
            const detParts = [];
            if (row.secondary) detParts.push(row.secondary);
            if (row.rmsd_a != null) detParts.push(`RMSD ${Number(row.rmsd_a).toFixed(2)} Å`);
            if (row.hbonds != null) detParts.push(`${row.hbonds} HB`);
            appendDomChild(tr, createDomChild(tr, 'td', {}, detParts.join(' · ') || '—'));
            const actTd = createDomChild(tr, 'td', {});
            const showBtn = createDomChild(
              actTd,
              'button',
              { type: 'button', class: 'kite-btn sm', 'data-testid': 'btn-copilot-show-3d', 'data-rank': row.rank ?? '' },
              '3B Göster'
            );
            showBtn.addEventListener('click', () => {
              void callbacks.onSelectCopilotResult?.({
                complexId: att.complex_id,
                batchId: att.batch_id,
                runId: att.run_id,
                ligandId: row.ligand_id,
                poseId: row.pose_id,
              });
            });
            appendDomChild(actTd, showBtn);
            appendDomChild(tr, actTd);
            appendDomChild(tbody, tr);
          });
          appendDomChild(table, tbody);
          appendDomChild(tableWrap, table);
          appendDomChild(card, tableWrap);
        }
        appendDomChild(container, card);
      } else if (att.kind === 'figure') {
        const card = createDomChild(container, 'div', {
          class: 'kite-copilot-att-card kite-copilot-att-figure',
          'data-testid': 'copilot-att-figure',
        });
        const head = createDomChild(card, 'div', { class: 'kite-copilot-att-head' });
        appendDomChild(head, createDomChild(head, 'span', { class: 'kite-copilot-att-title' }, att.title || 'Figür'));
        const dims = att.width && att.height ? `${att.width}×${att.height}` : att.filename || '';
        appendDomChild(head, createDomChild(head, 'span', { class: 'kite-mono-meta' }, dims));
        appendDomChild(card, head);

        if (isSafeFigureDataUrl(att.data_url)) {
          const img = createDomChild(card, 'img', {
            class: 'kite-copilot-figure-img',
            src: att.data_url,
            alt: att.filename || att.title || 'KITE Figure',
          });
          appendDomChild(card, img);

          const foot = createDomChild(card, 'div', { class: 'kite-copilot-att-actions' });
          const zoomBtn = createDomChild(
            foot,
            'button',
            { type: 'button', class: 'kite-btn sm', 'data-testid': 'btn-copilot-zoom-fig' },
            '🔍 Büyüt'
          );
          zoomBtn.addEventListener('click', () => {
            lightboxFigure = { title: att.title || att.filename || 'Figür', data_url: att.data_url, filename: att.filename || 'figure.png' };
            renderLightbox();
          });
          const dlLink = createDomChild(
            foot,
            'a',
            {
              class: 'kite-btn sm',
              href: att.data_url,
              download: String(att.filename || 'figure').replace(/[^a-zA-Z0-9._-]/g, '_'),
            },
            '⬇ İndir'
          );
          appendDomChild(foot, zoomBtn);
          appendDomChild(foot, dlLink);
          appendDomChild(card, foot);
        } else {
          appendDomChild(card, createDomChild(card, 'div', { class: 'kite-copilot-error' }, 'Geçersiz görsel URL formatı engellendi.'));
        }
        appendDomChild(container, card);
      } else if (att.kind === 'artifact_file') {
        const card = createDomChild(container, 'div', {
          class: 'kite-copilot-att-card kite-copilot-att-file',
          'data-testid': 'copilot-att-file',
        });
        const kb = att.bytes ? `${(Number(att.bytes) / 1024).toFixed(1)} KB` : '';
        appendDomChild(card, createDomChild(card, 'span', { class: 'kite-copilot-att-title' }, `📄 ${att.label || att.filename || 'Çıktı'}`));
        appendDomChild(card, createDomChild(card, 'span', { class: 'kite-mono-meta' }, `${att.filename || ''} ${kb ? `· ${kb}` : ''}`.trim()));
        if (att.path) {
          appendDomChild(card, createDomChild(card, 'div', { class: 'kite-copilot-att-path' }, att.path));
        }
        appendDomChild(container, card);
      }
    }
  }

  function renderLightbox() {
    const lbEl = dockHost?.querySelector('#copilot-figure-lightbox');
    if (!lbEl) return;
    if (!lightboxFigure || !isSafeFigureDataUrl(lightboxFigure.data_url)) {
      lbEl.style.display = 'none';
      clearDomChildren(lbEl);
      return;
    }
    lbEl.style.display = 'flex';
    clearDomChildren(lbEl);
    const panel = createDomChild(lbEl, 'div', { class: 'kite-copilot-lightbox-panel' });
    const head = createDomChild(panel, 'div', { class: 'kite-copilot-att-head' });
    appendDomChild(head, createDomChild(head, 'span', { class: 'kite-copilot-att-title' }, lightboxFigure.title));
    const closeBtn = createDomChild(head, 'button', { type: 'button', class: 'kite-btn sm', id: 'btn-copilot-lightbox-close' }, '✕ Kapat');
    closeBtn.addEventListener('click', () => {
      lightboxFigure = null;
      renderLightbox();
    });
    appendDomChild(head, closeBtn);
    appendDomChild(panel, head);
    appendDomChild(
      panel,
      createDomChild(panel, 'img', {
        class: 'kite-copilot-lightbox-img',
        src: lightboxFigure.data_url,
        alt: lightboxFigure.filename,
      })
    );
    appendDomChild(lbEl, panel);
  }

  function isEnabled() {
    return Boolean(supported && configView?.config?.enabled);
  }

  function formatErrText(err) {
    if (!err) return 'Unknown error';
    if (typeof err === 'string') return err;
    if (err.code) return `[${err.code}] ${err.message || 'Co-Pilot failed'}`;
    return err.message || String(err);
  }

  function handleGlobalKeyDown(ev) {
    if (!isEnabled() || modalOpen) return;
    const k = String(ev?.key || '').toLowerCase();
    if ((ev?.ctrlKey || ev?.metaKey) && k === 'k') {
      ev.preventDefault?.();
      const inputEl = dockHost?.querySelector('#copilot-prompt-input');
      inputEl?.focus?.();
    }
  }

  function getViewportBounds() {
    const rect = viewportWrap?.getBoundingClientRect?.();
    const w = Number(rect?.width);
    const h = Number(rect?.height);
    return {
      width: Number.isFinite(w) && w > 0 ? w : 1280,
      height: Number.isFinite(h) && h > 0 ? h : 760,
    };
  }

  function clampDrawerHeight(rawH) {
    const { height } = getViewportBounds();
    const maxH = Math.max(
      MIN_COPILOT_DRAWER_HEIGHT,
      Math.round(height - COPILOT_BAR_HEIGHT_PX - MIN_VIEWPORT_3D_HEIGHT)
    );
    const n = Number(rawH);
    const base = Number.isFinite(n) && n > 0 ? Math.round(n) : DEFAULT_COPILOT_DRAWER_HEIGHT;
    return Math.max(MIN_COPILOT_DRAWER_HEIGHT, Math.min(maxH, base));
  }

  function clampDrawerWidth(rawW) {
    const { width } = getViewportBounds();
    const maxW = Math.max(MIN_COPILOT_RIGHT_WIDTH, Math.round(width - MIN_VIEWPORT_3D_WIDTH));
    const n = Number(rawW);
    const base = Number.isFinite(n) && n > 0 ? Math.round(n) : DEFAULT_COPILOT_RIGHT_WIDTH;
    return Math.max(MIN_COPILOT_RIGHT_WIDTH, Math.min(maxW, base));
  }

  function getExpandedTargetHeight() {
    const { height } = getViewportBounds();
    return clampDrawerHeight(Math.max(420, Math.round(height * 0.56)));
  }

  function getExpandedTargetWidth() {
    const { width } = getViewportBounds();
    return clampDrawerWidth(Math.max(520, Math.round(width * 0.48)));
  }

  function notifyViewportResize() {
    if (dispatchingSyntheticResize) return;
    if (typeof win?.dispatchEvent === 'function' && typeof Event === 'function') {
      dispatchingSyntheticResize = true;
      try {
        win.dispatchEvent(new Event('resize'));
      } catch {
        // Ignore mock event targets
      } finally {
        dispatchingSyntheticResize = false;
      }
    }
  }

  function syncViewportSplitLayout({ notifyResize = false } = {}) {
    const enabled = isEnabled();
    const openNow = enabled && drawerOpen;
    const drawerEl = dockHost?.querySelector('#copilot-drawer');
    const resizerEl = dockHost?.querySelector('#copilot-drawer-resizer');
    const dockSideBtn = dockHost?.querySelector('#btn-copilot-dock-side');
    const expandBtn = dockHost?.querySelector('#btn-copilot-expand');

    if (!openNow) {
      setCssVar(viewportWrap, '--kite-copilot-drawer-h', '0px');
      setCssVar(viewportWrap, '--kite-copilot-right-w', '0px');
      viewportWrap?.classList?.remove('has-copilot-drawer');
      viewportWrap?.classList?.remove('has-copilot-dock-right');
      if (drawerEl) {
        drawerEl.classList.toggle('is-dock-right', dockSide === 'right');
      }
      if (notifyResize) notifyViewportResize();
      return;
    }

    if (dockSide === 'right') {
      drawerWidth = clampDrawerWidth(drawerWidth);
      drawerExpanded = drawerWidth >= getExpandedTargetWidth() - 32;
      setCssVar(viewportWrap, '--kite-copilot-drawer-h', '0px');
      setCssVar(viewportWrap, '--kite-copilot-right-w', `${drawerWidth}px`);
      viewportWrap?.classList?.add('has-copilot-drawer');
      viewportWrap?.classList?.add('has-copilot-dock-right');
      if (drawerEl) {
        drawerEl.classList.add('is-dock-right');
        drawerEl.classList.toggle('is-expanded', drawerExpanded);
        drawerEl.style.width = `${drawerWidth}px`;
        drawerEl.style.height = '';
      }
      if (resizerEl) {
        resizerEl.setAttribute('aria-orientation', 'vertical');
        resizerEl.setAttribute('aria-valuenow', String(drawerWidth));
        resizerEl.setAttribute(
          'title',
          'Genişliği ayarlamak için sola/sağa sürükleyin (çift tık: büyüt/sıfırla)'
        );
      }
    } else {
      drawerHeight = clampDrawerHeight(drawerHeight);
      drawerExpanded = drawerHeight >= getExpandedTargetHeight() - 32;
      setCssVar(viewportWrap, '--kite-copilot-drawer-h', `${drawerHeight}px`);
      setCssVar(viewportWrap, '--kite-copilot-right-w', '0px');
      viewportWrap?.classList?.add('has-copilot-drawer');
      viewportWrap?.classList?.remove('has-copilot-dock-right');
      if (drawerEl) {
        drawerEl.classList.remove('is-dock-right');
        drawerEl.classList.toggle('is-expanded', drawerExpanded);
        drawerEl.style.height = `${drawerHeight}px`;
        drawerEl.style.width = '';
      }
      if (resizerEl) {
        resizerEl.setAttribute('aria-orientation', 'horizontal');
        resizerEl.setAttribute('aria-valuenow', String(drawerHeight));
        resizerEl.setAttribute(
          'title',
          'Yüksekliği ayarlamak için yukarı/aşağı sürükleyin (çift tık: büyüt/sıfırla)'
        );
      }
    }

    if (dockSideBtn) {
      dockSideBtn.textContent = dockSide === 'right' ? '⬓ Alt' : '◨ Sağ';
      dockSideBtn.title =
        dockSide === 'right'
          ? 'Co-Pilot panelini alt bölmeye al'
          : 'Co-Pilot panelini sağ bölmeye al (3B pencere sola ölçeklenir)';
    }
    if (expandBtn) {
      expandBtn.textContent = drawerExpanded ? '⤡ Normal' : '⤢ Büyüt';
    }
    if (notifyResize) notifyViewportResize();
  }

  function handleWindowResize() {
    if (dispatchingSyntheticResize || !isEnabled() || !drawerOpen) return;
    syncViewportSplitLayout();
  }

  function syncGlobalKeyListener() {
    const shouldBind = isEnabled();
    if (shouldBind && !globalKeyBound) {
      win?.addEventListener?.('keydown', handleGlobalKeyDown);
      globalKeyBound = true;
    } else if (!shouldBind && globalKeyBound) {
      win?.removeEventListener?.('keydown', handleGlobalKeyDown);
      globalKeyBound = false;
    }
    if (shouldBind && !resizeListenerBound) {
      win?.addEventListener?.('resize', handleWindowResize);
      resizeListenerBound = true;
    } else if (!shouldBind && resizeListenerBound) {
      win?.removeEventListener?.('resize', handleWindowResize);
      resizeListenerBound = false;
    }
  }

  function syncTopbarButton() {
    if (!topbarBtn) return;
    topbarBtn.style.display = supported ? '' : 'none';
    const enabled = isEnabled();
    topbarBtn.classList.toggle('active', enabled);
    topbarBtn.setAttribute('aria-pressed', String(enabled));
    topbarBtn.textContent = enabled ? '✦ AI Chat: ON' : '✦ AI Chat';
  }

  function renderApprovalCardListInto(container, list, prefixId) {
    if (!container) return;
    if (!list.length) {
      container.innerHTML = '';
      return;
    }
    container.innerHTML = list
      .map(
        (_, i) => `
          <div class="kite-copilot-approval-card" data-approval-card-idx="${i}">
            <div class="kite-copilot-approval-head">
              <span class="kite-badge warn" id="${prefixId}-cat-${i}"></span>
              <code class="kite-copilot-approval-tool" id="${prefixId}-tool-${i}"></code>
            </div>
            <div class="kite-copilot-approval-summary" id="${prefixId}-sum-${i}"></div>
            <div class="kite-copilot-approval-actions">
              <button type="button" class="kite-btn primary sm" data-copilot-approve-idx="${i}">Approve &amp; Run</button>
              <button type="button" class="kite-btn sm" data-copilot-deny-idx="${i}">Deny</button>
            </div>
          </div>`
      )
      .join('');

    list.forEach((appr, i) => {
      const catEl = container.querySelector(`#${prefixId}-cat-${i}`);
      const toolEl = container.querySelector(`#${prefixId}-tool-${i}`);
      const sumEl = container.querySelector(`#${prefixId}-sum-${i}`);
      if (catEl) catEl.textContent = String(appr.category || 'approval');
      if (toolEl) toolEl.textContent = String(appr.tool || '');
      if (sumEl) sumEl.textContent = String(appr.summary || 'Action requires confirmation.');

      const approveBtn = container.querySelector(`[data-copilot-approve-idx="${i}"]`);
      const denyBtn = container.querySelector(`[data-copilot-deny-idx="${i}"]`);
      approveBtn?.addEventListener('click', () => void resolveApproval(appr.approval_id, true));
      denyBtn?.addEventListener('click', () => void resolveApproval(appr.approval_id, false));
    });
  }

  function renderFloatingApprovals() {
    if (!floatingApprovalHost) return;
    const list = Array.from(pendingApprovals.values());
    const showFloating = list.length > 0 && (!isEnabled() || !drawerOpen);
    if (!showFloating) {
      floatingApprovalHost.innerHTML = '';
      floatingApprovalHost.style.display = 'none';
      return;
    }
    floatingApprovalHost.style.display = 'flex';
    renderApprovalCardListInto(floatingApprovalHost, list, 'copilot-float-appr');
  }

  async function resolveApproval(approvalId, approved) {
    if (!approvalId) return;
    try {
      const res = await callbacks.onResolveAgentApproval?.(approvalId, Boolean(approved));
      pendingApprovals.delete(approvalId);
      if (res && turnRunning) {
        liveToolSteps = liveToolSteps.map((s) =>
          s.status === 'approval_required' ? { ...s, status: approved ? 'running' : 'error' } : s
        );
      }
      renderBarContents();
      renderFloatingApprovals();
    } catch (err) {
      liveError = formatErrText(err);
      renderBarContents();
    }
  }

  function renderTranscriptAndDrawer() {
    const drawerEl = dockHost?.querySelector('#copilot-drawer');
    const toggleBtn = dockHost?.querySelector('#btn-copilot-drawer-toggle');
    const apprList = Array.from(pendingApprovals.values());
    if (toggleBtn) {
      const count = messages.length + (turnRunning ? 1 : 0);
      toggleBtn.textContent = drawerOpen ? `▾ Hide (${count})` : `▴ Chat (${count})`;
      toggleBtn.setAttribute('aria-expanded', String(drawerOpen));
    }
    if (!drawerEl) {
      syncViewportSplitLayout({ notifyResize: true });
      return;
    }
    drawerEl.style.display = drawerOpen ? 'flex' : 'none';
    syncViewportSplitLayout({ notifyResize: true });
    if (!drawerOpen) {
      renderFloatingApprovals();
      return;
    }

    const listEl = dockHost?.querySelector('#copilot-transcript-list');
    const drawerModelEl = dockHost?.querySelector('#copilot-drawer-model');
    if (drawerModelEl) {
      drawerModelEl.textContent = activeProviderLabel(configView.config);
    }
    if (!listEl) return;

    const allItems = [...messages];
    if (turnRunning && livePromptText) {
      const alreadyHasPrompt =
        allItems.length > 0 &&
        allItems[allItems.length - 1].role === 'user' &&
        allItems[allItems.length - 1].content === livePromptText;
      if (!alreadyHasPrompt) {
        allItems.push({
          id: 'live_user',
          role: 'user',
          content: livePromptText,
          tool_steps: [],
          attachments: [],
        });
      }
    }
    if (turnRunning || liveAssistantText || liveToolSteps.length > 0) {
      allItems.push({
        id: 'live_assistant',
        role: 'assistant',
        content: liveAssistantText || (turnRunning ? 'Düşünüyor ve araçları çalıştırıyor...' : ''),
        tool_steps: liveToolSteps,
        attachments: [],
        live: turnRunning,
      });
    }

    clearDomChildren(listEl);
    if (allItems.length === 0 && !liveError) {
      const emptyWrap = createDomChild(listEl, 'div', { class: 'kite-copilot-empty' });
      appendDomChild(
        emptyWrap,
        createDomChild(
          emptyWrap,
          'div',
          { class: 'kite-copilot-empty-lead' },
          'KITE Studio ile sohbet edin: protein yükleyin, klasör yolu yapıştırıp veya 📁 ile seçip çoklu docking başlatın, 2B/3B yayın figürleri üretin.'
        )
      );
      const startersRow = createDomChild(emptyWrap, 'div', {
        class: 'kite-copilot-starters',
        'data-testid': 'copilot-starters',
      });
      for (const st of CONVERSATIONAL_STARTERS) {
        const sBtn = createDomChild(
          startersRow,
          'button',
          { type: 'button', class: 'kite-copilot-starter-btn', 'data-starter-id': st.id },
          st.label
        );
        sBtn.addEventListener('click', () => {
          const inp = dockHost?.querySelector('#copilot-prompt-input');
          if (inp) inp.value = st.prompt;
          if (configView.configured) {
            void submitPrompt();
          } else {
            openSettingsModal();
          }
        });
        appendDomChild(startersRow, sBtn);
      }
      appendDomChild(emptyWrap, startersRow);
      appendDomChild(listEl, emptyWrap);
    } else {
      allItems.forEach((m, idx) => {
        const card = createDomChild(listEl, 'div', {
          class: `kite-copilot-msg ${m.role === 'user' ? 'user' : 'assistant'}`,
          'data-msg-idx': idx,
        });
        const roleEl = createDomChild(
          card,
          'div',
          { class: 'kite-copilot-msg-role', id: `copilot-msg-role-${idx}` },
          m.role === 'user' ? 'Siz' : m.live ? 'Co-Pilot (çalışıyor)' : 'KITE Co-Pilot'
        );
        const bodyEl = createDomChild(card, 'div', {
          class: 'kite-copilot-msg-body',
          id: `copilot-msg-body-${idx}`,
        });
        if (m.role === 'user') {
          bodyEl.textContent = String(m.content || '');
        } else {
          renderMarkdownBlocksInto(bodyEl, String(m.content || ''));
        }
        appendDomChild(card, roleEl);
        appendDomChild(card, bodyEl);

        if (Array.isArray(m.tool_steps) && m.tool_steps.length > 0) {
          const toolsEl = createDomChild(card, 'div', {
            class: 'kite-copilot-tools-row',
            id: `copilot-msg-tools-${idx}`,
          });
          m.tool_steps.forEach((step, sIdx) => {
            const stCls = [
              'kite-copilot-tool-pill',
              step.status === 'ok' ? 'ok' : '',
              step.is_error || step.status === 'error' ? 'err' : '',
              step.status === 'running' || step.status === 'approval_required' ? 'running' : '',
            ]
              .filter(Boolean)
              .join(' ');
            const pill = createDomChild(toolsEl, 'span', {
              class: stCls,
              id: `copilot-tool-${idx}-${sIdx}`,
            });
            appendDomChild(
              pill,
              createDomChild(
                pill,
                'span',
                { class: 'kite-copilot-tool-name', id: `copilot-tool-name-${idx}-${sIdx}` },
                String(step.tool || '')
              )
            );
            const dur = step.duration_ms != null ? ` ${step.duration_ms}ms` : '';
            const metaText = step.summary ? `${step.status}${dur}: ${step.summary}` : `${step.status}${dur}`;
            appendDomChild(
              pill,
              createDomChild(
                pill,
                'span',
                { class: 'kite-copilot-tool-meta', id: `copilot-tool-meta-${idx}-${sIdx}`, title: metaText },
                metaText
              )
            );
            appendDomChild(toolsEl, pill);
          });
          appendDomChild(card, toolsEl);
        }

        if (Array.isArray(m.attachments) && m.attachments.length > 0) {
          const attHost = createDomChild(card, 'div', {
            class: 'kite-copilot-attachments',
            id: `copilot-msg-attachments-${idx}`,
          });
          renderAttachmentsInto(attHost, m.attachments);
          appendDomChild(card, attHost);
        }

        appendDomChild(listEl, card);
      });

      if (liveError) {
        appendDomChild(
          listEl,
          createDomChild(listEl, 'div', { class: 'kite-copilot-error', id: 'copilot-live-error' }, String(liveError))
        );
      }
    }

    renderLightbox();
    const drawerApprHost = dockHost?.querySelector('#copilot-drawer-approvals');
    renderApprovalCardListInto(drawerApprHost, apprList, 'copilot-drawer-appr');
    renderFloatingApprovals();
    listEl.scrollTop = listEl.scrollHeight;
  }

  function syncSendButtonState() {
    const sendBtn = dockHost?.querySelector('#btn-copilot-send');
    const inputEl = dockHost?.querySelector('#copilot-prompt-input');
    const pickBtn = dockHost?.querySelector('#btn-copilot-pick-folder');
    if (sendBtn) {
      sendBtn.textContent = turnRunning ? 'Stop' : 'Send';
      sendBtn.classList.toggle('is-running', turnRunning);
      sendBtn.classList.toggle('primary', !turnRunning);
      sendBtn.title = turnRunning ? 'Cancel active Co-Pilot turn' : 'Send message (Enter)';
    }
    if (inputEl) {
      inputEl.disabled = turnRunning;
    }
    if (pickBtn) {
      pickBtn.disabled = turnRunning;
    }
  }

  function syncBarHeaderLabels() {
    const lblEl = dockHost?.querySelector('#copilot-provider-label');
    if (lblEl) {
      lblEl.textContent = activeProviderLabel(configView.config);
    }
    const statusDot = dockHost?.querySelector('#copilot-config-dot');
    if (statusDot) {
      statusDot.classList.toggle('ready', Boolean(configView.configured));
    }
  }

  async function submitPrompt() {
    if (turnRunning) {
      await callbacks.onCancelCopilotTurn?.();
      return;
    }
    const inputEl = dockHost?.querySelector('#copilot-prompt-input');
    const text = String(inputEl?.value || '').trim();
    if (!text) return;

    if (!configView.configured) {
      openSettingsModal();
      return;
    }

    if (inputEl) inputEl.value = '';
    if (promptHistory[0] !== text) {
      promptHistory = [text, ...promptHistory].slice(0, 30);
    }
    historyCursor = -1;
    draftBeforeHistory = '';
    drawerOpen = true;
    liveError = null;
    turnRunning = true;
    livePromptText = text;
    liveAssistantText = '';
    liveToolSteps = [];

    renderBarContents();
    try {
      const assistantMsg = await callbacks.onSendCopilotMessage?.(text);
      if (assistantMsg && turnRunning) {
        messages = [
          ...messages,
          { id: `u_${Date.now()}`, role: 'user', content: text, tool_steps: [], attachments: [] },
          assistantMsg,
        ].slice(-24);
        turnRunning = false;
        livePromptText = '';
        liveAssistantText = '';
        liveToolSteps = [];
        renderBarContents();
      }
    } catch (err) {
      const msgText = formatErrText(err);
      if (!msgText.includes('BATCH_CANCELLED')) {
        liveError = msgText;
      }
      turnRunning = false;
      renderBarContents();
    }
  }

  function mountBarSkeleton() {
    if (!dockHost) return;
    dockHost.innerHTML = `
      <div class="kite-copilot-lightbox" id="copilot-figure-lightbox" style="display:none"></div>
      <div class="kite-copilot-drawer" id="copilot-drawer" style="display:none">
        <div
          class="kite-copilot-resizer"
          id="copilot-drawer-resizer"
          data-testid="copilot-drawer-resizer"
          role="separator"
          aria-orientation="horizontal"
          aria-label="Resize AI Co-Pilot panel"
          tabindex="0"
          title="Yüksekliği ayarlamak için yukarı/aşağı sürükleyin (çift tık: büyüt/sıfırla)"
        >
          <span class="kite-copilot-resizer-grip" aria-hidden="true"></span>
        </div>
        <div class="kite-copilot-drawer-head" id="copilot-drawer-head">
          <div class="kite-copilot-drawer-title-wrap">
            <span class="kite-card-title">KITE AI Co-Pilot</span>
            <span class="kite-mono-meta" id="copilot-drawer-model"></span>
          </div>
          <div class="kite-copilot-drawer-actions">
            <button type="button" class="kite-btn sm" id="btn-copilot-dock-side" data-testid="btn-copilot-dock-side" title="Co-Pilot panelini sağ bölmeye al">◨ Sağ</button>
            <button type="button" class="kite-btn sm" id="btn-copilot-expand" data-testid="btn-copilot-expand">⤢ Büyüt</button>
            <button type="button" class="kite-btn sm" id="btn-copilot-clear">Clear</button>
            <button type="button" class="kite-btn sm" id="btn-copilot-collapse">Hide (Esc)</button>
          </div>
        </div>
        <div class="kite-copilot-transcript" id="copilot-transcript-list"></div>
        <div class="kite-copilot-drawer-approvals" id="copilot-drawer-approvals"></div>
      </div>
      <div class="kite-copilot-bar" id="copilot-bottom-bar" data-testid="copilot-bottom-bar">
        <button type="button" class="kite-copilot-provider-pill" id="btn-copilot-provider-pill" title="Configure AI provider &amp; API key">
          <span class="kite-copilot-dot" id="copilot-config-dot"></span>
          <span id="copilot-provider-label">Gemini · gemini-2.5-flash</span>
        </button>
        <button type="button" class="kite-btn sm" id="btn-copilot-settings" title="AI Co-Pilot Settings">&#9881;</button>
        <div class="kite-copilot-input-wrap" id="copilot-input-wrap">
          <input type="text" class="kite-copilot-input" id="copilot-prompt-input" data-testid="copilot-prompt-input" placeholder="Komut yazın veya klasör yolu yapıştırın... (Ctrl+K)" aria-label="AI Co-Pilot Prompt" />
        </div>
        <button type="button" class="kite-btn sm kite-copilot-folder-btn" id="btn-copilot-pick-folder" data-testid="btn-copilot-pick-folder" title="Klasör seç ve sohbete ekle">📁</button>
        <button type="button" class="kite-btn sm" id="btn-copilot-drawer-toggle" aria-expanded="false">▴ Chat (0)</button>
        <button type="button" class="kite-btn primary sm" id="btn-copilot-send" data-testid="copilot-send-btn">Send</button>
      </div>
    `;
    const pillBtn = dockHost.querySelector('#btn-copilot-provider-pill');
    const lblSpan = dockHost.querySelector('#copilot-provider-label');
    if (pillBtn && lblSpan) {
      lblSpan.textContent = activeProviderLabel(configView.config);
    }

    dockHost.querySelector('#btn-copilot-provider-pill')?.addEventListener('click', () => openSettingsModal());
    dockHost.querySelector('#btn-copilot-settings')?.addEventListener('click', () => openSettingsModal());
    dockHost.querySelector('#btn-copilot-pick-folder')?.addEventListener('click', () => {
      void (async () => {
        const picked = await callbacks.onPickCopilotPath?.('folder');
        if (!picked) return;
        const inputEl = dockHost?.querySelector('#copilot-prompt-input');
        if (inputEl) {
          const cur = String(inputEl.value || '').trim();
          inputEl.value = cur ? `${cur} ${picked}` : picked;
          inputEl.focus?.();
        }
        drawerOpen = true;
        renderTranscriptAndDrawer();
      })();
    });
    const toggleExpandSize = () => {
      if (dockSide === 'right') {
        const targetW = getExpandedTargetWidth();
        drawerWidth = drawerExpanded ? DEFAULT_COPILOT_RIGHT_WIDTH : targetW;
      } else {
        const targetH = getExpandedTargetHeight();
        drawerHeight = drawerExpanded ? DEFAULT_COPILOT_DRAWER_HEIGHT : targetH;
      }
      writeStoredLayout(dockSide, drawerHeight, drawerWidth);
      syncViewportSplitLayout({ notifyResize: true });
    };

    dockHost.querySelector('#btn-copilot-dock-side')?.addEventListener('click', () => {
      dockSide = dockSide === 'right' ? 'bottom' : 'right';
      writeStoredLayout(dockSide, drawerHeight, drawerWidth);
      syncViewportSplitLayout({ notifyResize: true });
    });
    dockHost.querySelector('#btn-copilot-expand')?.addEventListener('click', toggleExpandSize);

    const resizerEl = dockHost.querySelector('#copilot-drawer-resizer');
    const drawerHeadEl = dockHost.querySelector('#copilot-drawer-head');
    const beginDrawerResize = (e) => {
      if (activeDrawerDrag) return;
      if (e?.button !== undefined && e.button !== 0) return;
      const fromHeader = e?.currentTarget === drawerHeadEl;
      if (fromHeader && dockSide === 'right') return;
      if (e?.target && typeof e.target.closest === 'function') {
        if (
          e.target !== resizerEl &&
          e.target.closest('.kite-copilot-drawer-actions, button, input, label, select, a')
        ) {
          return;
        }
      }
      activeDrawerDrag = true;
      e?.preventDefault?.();
      const drawerEl = dockHost?.querySelector('#copilot-drawer');
      drawerEl?.classList?.add('is-resizing');

      const startX = Number(e?.clientX) || 0;
      const startY = Number(e?.clientY) || 0;
      const rect = drawerEl?.getBoundingClientRect?.();
      const startH = Number(rect?.height) > 0 ? Math.round(rect.height) : drawerHeight;
      const startW = Number(rect?.width) > 0 ? Math.round(rect.width) : drawerWidth;

      const moveEvtName = e?.type === 'mousedown' ? 'mousemove' : 'pointermove';
      const upEvtName = e?.type === 'mousedown' ? 'mouseup' : 'pointerup';
      const targetWin =
        win && typeof win.addEventListener === 'function' ? win : dockHost;

      const onMove = (moveEvt) => {
        if (dockSide === 'right') {
          const cx = Number(moveEvt?.clientX);
          if (!Number.isFinite(cx)) return;
          drawerWidth = clampDrawerWidth(startW + (startX - cx));
        } else {
          const cy = Number(moveEvt?.clientY);
          if (!Number.isFinite(cy)) return;
          drawerHeight = clampDrawerHeight(startH + (startY - cy));
        }
        syncViewportSplitLayout();
      };

      const finish = () => {
        if (!activeDrawerDrag) return;
        activeDrawerDrag = false;
        drawerEl?.classList?.remove('is-resizing');
        targetWin?.removeEventListener?.(moveEvtName, onMove);
        targetWin?.removeEventListener?.(upEvtName, finish);
        targetWin?.removeEventListener?.('pointercancel', finish);
        targetWin?.removeEventListener?.('blur', finish);
        writeStoredLayout(dockSide, drawerHeight, drawerWidth);
        notifyViewportResize();
      };

      targetWin?.addEventListener?.(moveEvtName, onMove);
      targetWin?.addEventListener?.(upEvtName, finish);
      targetWin?.addEventListener?.('pointercancel', finish);
      targetWin?.addEventListener?.('blur', finish);
    };

    resizerEl?.addEventListener('pointerdown', beginDrawerResize);
    resizerEl?.addEventListener('mousedown', beginDrawerResize);
    drawerHeadEl?.addEventListener('pointerdown', beginDrawerResize);
    drawerHeadEl?.addEventListener('mousedown', beginDrawerResize);
    resizerEl?.addEventListener('dblclick', toggleExpandSize);
    resizerEl?.addEventListener('keydown', (ev) => {
      if (dockSide === 'right') {
        if (ev?.key === 'ArrowLeft') {
          ev.preventDefault?.();
          drawerWidth = clampDrawerWidth(drawerWidth + 32);
          writeStoredLayout(dockSide, drawerHeight, drawerWidth);
          syncViewportSplitLayout({ notifyResize: true });
        } else if (ev?.key === 'ArrowRight') {
          ev.preventDefault?.();
          drawerWidth = clampDrawerWidth(drawerWidth - 32);
          writeStoredLayout(dockSide, drawerHeight, drawerWidth);
          syncViewportSplitLayout({ notifyResize: true });
        }
      } else if (ev?.key === 'ArrowUp') {
        ev.preventDefault?.();
        drawerHeight = clampDrawerHeight(drawerHeight + 32);
        writeStoredLayout(dockSide, drawerHeight, drawerWidth);
        syncViewportSplitLayout({ notifyResize: true });
      } else if (ev?.key === 'ArrowDown') {
        ev.preventDefault?.();
        drawerHeight = clampDrawerHeight(drawerHeight - 32);
        writeStoredLayout(dockSide, drawerHeight, drawerWidth);
        syncViewportSplitLayout({ notifyResize: true });
      }
    });
    dockHost.querySelector('#btn-copilot-drawer-toggle')?.addEventListener('click', () => {
      drawerOpen = !drawerOpen;
      renderTranscriptAndDrawer();
    });
    dockHost.querySelector('#btn-copilot-collapse')?.addEventListener('click', () => {
      drawerOpen = false;
      renderTranscriptAndDrawer();
    });
    dockHost.querySelector('#btn-copilot-clear')?.addEventListener('click', () => {
      void (async () => {
        await callbacks.onClearCopilotHistory?.();
        messages = [];
        liveError = null;
        liveAssistantText = '';
        liveToolSteps = [];
        renderTranscriptAndDrawer();
      })();
    });
    dockHost.querySelector('#btn-copilot-send')?.addEventListener('click', () => {
      void submitPrompt();
    });

    const inputEl = dockHost.querySelector('#copilot-prompt-input');
    inputEl?.addEventListener('keydown', (ev) => {
      if (ev?.isComposing || ev?.keyCode === 229) return;
      if (ev?.key === 'Enter' && !ev?.shiftKey) {
        ev.preventDefault?.();
        void submitPrompt();
        return;
      }
      if (ev?.key === 'Escape') {
        if (lightboxFigure) {
          lightboxFigure = null;
          renderLightbox();
        } else if (drawerOpen) {
          drawerOpen = false;
          renderTranscriptAndDrawer();
        }
        return;
      }
      if (ev?.key === 'ArrowUp' && promptHistory.length > 0) {
        ev.preventDefault?.();
        if (historyCursor === -1) {
          draftBeforeHistory = String(inputEl.value || '');
        }
        historyCursor = Math.min(promptHistory.length - 1, historyCursor + 1);
        inputEl.value = promptHistory[historyCursor];
        return;
      }
      if (ev?.key === 'ArrowDown' && historyCursor !== -1) {
        ev.preventDefault?.();
        historyCursor -= 1;
        inputEl.value = historyCursor >= 0 ? promptHistory[historyCursor] : draftBeforeHistory;
      }
    });
    barRendered = true;
  }

  function renderBarContents() {
    syncTopbarButton();
    syncGlobalKeyListener();
    const enabled = isEnabled();
    viewportWrap?.classList.toggle('has-copilot-bar', enabled);

    if (!enabled) {
      if (dockHost) dockHost.innerHTML = '';
      barRendered = false;
      syncViewportSplitLayout({ notifyResize: true });
      renderFloatingApprovals();
      return;
    }

    if (!barRendered || !dockHost?.querySelector('#copilot-bottom-bar')) {
      mountBarSkeleton();
    }
    const dot = dockHost?.querySelector('#copilot-config-dot');
    if (dot) dot.classList.toggle('ready', Boolean(configView.configured));
    const lbl = dockHost?.querySelector('#copilot-provider-label');
    if (lbl) lbl.textContent = activeProviderLabel(configView.config);
    syncBarHeaderLabels();
    syncSendButtonState();
    renderTranscriptAndDrawer();
  }

  function authSummaryForTab(tab) {
    if (tab === 'openai_compat') {
      const a = configView.openai_compat_auth;
      const origin = String(modalDraft.openai_compat.base_url || '');
      if (a?.has_api_key) {
        return `Saved key: ${a.key_hint || '••••'} (bound to ${a.bound_origin || 'origin'})`;
      }
      if (origin.includes('127.0.0.1') || origin.includes('localhost') || origin.includes('[::1]')) {
        return 'No API key saved (keyless mode active for localhost Ollama / LM Studio).';
      }
      return 'No API key saved yet.';
    }
    if (tab === 'gemini') {
      const a = configView.gemini_auth;
      return a?.has_api_key
        ? `Saved Gemini key: ${a.key_hint || '••••'} (sent via x-goog-api-key header)`
        : 'No Gemini API key saved yet.';
    }
    if (tab === 'anthropic') {
      const a = configView.anthropic_auth;
      return a?.has_api_key
        ? `Saved Anthropic key: ${a.key_hint || '••••'} (sent via x-api-key header)`
        : 'No Anthropic API key saved yet.';
    }
    return 'Uses your installed claude or codex CLI session (read-only sandbox, isolated env).';
  }

  function isTabConfigured(tab) {
    if (tab === 'openai_compat') {
      return (
        Boolean(configView.openai_compat_auth?.has_api_key) ||
        isLoopbackBaseUrl(modalDraft.openai_compat.base_url)
      );
    }
    if (tab === 'gemini') {
      return Boolean(configView.gemini_auth?.has_api_key);
    }
    if (tab === 'anthropic') {
      return Boolean(configView.anthropic_auth?.has_api_key);
    }
    const flavor = modalDraft.local_cli.flavor || 'claude';
    return (
      Array.isArray(configView.discovered_clis) &&
      configView.discovered_clis.some((c) => c.flavor === flavor && c.available)
    );
  }

  function modelCacheKey(tab) {
    if (tab === 'openai_compat') {
      return `openai_compat:${String(modalDraft.openai_compat.base_url || '').trim()}`;
    }
    if (tab === 'local_cli') {
      return `local_cli:${String(modalDraft.local_cli.flavor || 'claude')}`;
    }
    return String(tab || 'gemini');
  }

  function canAutoScanTab(tab) {
    if (typeof callbacks.onListCopilotModels !== 'function') return false;
    if (tab === 'gemini') return Boolean(configView.gemini_auth?.has_api_key);
    if (tab === 'anthropic') return Boolean(configView.anthropic_auth?.has_api_key);
    if (tab === 'openai_compat') {
      return (
        Boolean(configView.openai_compat_auth?.has_api_key) ||
        isLoopbackBaseUrl(modalDraft.openai_compat.base_url)
      );
    }
    if (tab === 'local_cli') return true;
    return false;
  }

  async function scanModelsForTab(tab, { autoSelect = true, force = false } = {}) {
    if (typeof callbacks.onListCopilotModels !== 'function') return null;
    const key = modelCacheKey(tab);
    const prev = modelScanCache.get(key);
    if (
      !force &&
      prev &&
      (prev.loading || (Array.isArray(prev.models) && prev.models.length > 0 && !prev.error))
    ) {
      return prev;
    }

    const token = ++scanSeq;
    modelScanCache.set(key, {
      loading: true,
      models: Array.isArray(prev?.models) ? prev.models : [],
      recommended_model: prev?.recommended_model || null,
      source: prev?.source || '',
      error: null,
      token,
    });
    if (modalOpen && modalTab === tab) {
      renderModal();
    }

    try {
      const report = await callbacks.onListCopilotModels({
        provider: tab,
        baseUrl: tab === 'openai_compat' ? modalDraft.openai_compat.base_url : null,
        cliFlavor: tab === 'local_cli' ? modalDraft.local_cli.flavor : null,
      });
      if (modelScanCache.get(key)?.token !== token) return null;
      const models = Array.isArray(report?.models) ? report.models : [];
      const recommended = report?.recommended_model ?? null;
      const source = String(report?.source || '');
      modelScanCache.set(key, {
        loading: false,
        models,
        recommended_model: recommended,
        source,
        error: null,
        token,
      });
      if (autoSelect && models.length > 0 && tab !== 'local_cli') {
        const fallback = String(recommended || models[0].id || '').trim();
        const current = String(modalDraft[tab]?.model || '').trim();
        const exists = models.some((m) => String(m?.id || '') === current);
        if (fallback && (!current || !exists)) {
          modalDraft[tab].model = fallback;
        }
      }
      if (modalOpen && modalTab === tab) {
        renderModal();
      }
      return report;
    } catch (err) {
      if (modelScanCache.get(key)?.token !== token) return null;
      modelScanCache.set(key, {
        loading: false,
        models: Array.isArray(prev?.models) ? prev.models : [],
        recommended_model: prev?.recommended_model || null,
        source: prev?.source || '',
        error: formatErrText(err),
        token,
      });
      if (modalOpen && modalTab === tab) {
        renderModal();
      }
      return null;
    }
  }

  function renderModelFieldSkeleton(inputId, labelText, placeholder, models) {
    const hasModels = Array.isArray(models) && models.length > 0;
    const currentModel =
      modalTab === 'local_cli'
        ? String(modalDraft.local_cli.model || '')
        : String(modalDraft[modalTab]?.model || '');
    const needsPromptOpt =
      hasModels &&
      modalTab !== 'local_cli' &&
      !models.some((m) => String(m?.id || '') === currentModel);

    return `
      <div class="kite-field">
        <div class="kite-copilot-field-head">
          <label for="${inputId}">${labelText}</label>
          <button type="button" class="kite-btn sm" id="btn-copilot-scan-models">&#8635; Scan Models</button>
        </div>
        ${
          hasModels
            ? `<div class="kite-copilot-model-picker" id="copilot-model-picker-wrap">
                 <select id="copilot-discovered-model-select" class="kite-select-sm mono" aria-label="Discovered Models">
                   ${needsPromptOpt ? `<option id="copilot-mopt-prompt" value=""></option>` : ''}
                   ${models.map((_, idx) => `<option id="copilot-mopt-${idx}"></option>`).join('')}
                 </select>
               </div>`
            : ''
        }
        <input id="${inputId}" class="kite-text-input mono" type="text" placeholder="${placeholder}" />
        <div class="kite-copilot-scan-hint" id="copilot-model-scan-hint"></div>
      </div>`;
  }

  function hydrateModelPickerDom(inputId, tab, scanEntry) {
    const modelIn = modalHost.querySelector(`#${inputId}`);
    const currentVal =
      tab === 'local_cli'
        ? String(modalDraft.local_cli.model || '')
        : String(modalDraft[tab]?.model || '');
    if (modelIn) modelIn.value = currentVal;

    const selEl = modalHost.querySelector('#copilot-discovered-model-select');
    const models = Array.isArray(scanEntry?.models) ? scanEntry.models : [];
    if (selEl && models.length > 0) {
      const promptOpt = modalHost.querySelector('#copilot-mopt-prompt');
      if (promptOpt) {
        promptOpt.textContent = `-- Choose discovered model (${models.length}) --`;
      }
      models.forEach((m, idx) => {
        const optEl = modalHost.querySelector(`#copilot-mopt-${idx}`);
        if (!optEl) return;
        const optId = String(m?.id ?? '');
        optEl.setAttribute('value', optId);
        optEl.textContent = String(m?.label || optId || 'Default');
        if (optId === currentVal) {
          optEl.setAttribute('selected', '');
        }
      });
      if (models.some((m) => String(m?.id ?? '') === currentVal)) {
        selEl.value = currentVal;
      } else if (promptOpt) {
        selEl.value = '';
      }
      selEl.addEventListener('change', () => {
        const picked = String(selEl.value ?? '').trim();
        if (tab === 'local_cli') {
          modalDraft.local_cli.model = picked || null;
        } else {
          modalDraft[tab].model = picked;
        }
        if (modelIn) modelIn.value = picked;
      });
    }

    const hintEl = modalHost.querySelector('#copilot-model-scan-hint');
    if (hintEl) {
      hintEl.className = 'kite-copilot-scan-hint';
      if (scanEntry?.loading) {
        hintEl.textContent = 'Scanning live models from provider...';
      } else if (scanEntry?.error) {
        hintEl.className = 'kite-copilot-scan-hint err';
        hintEl.textContent = `Model scan failed: ${scanEntry.error}`;
      } else if (models.length > 0) {
        hintEl.className = 'kite-copilot-scan-hint ok';
        hintEl.textContent = `Found ${models.length} live models (${scanEntry.source || 'provider API'}).`;
      } else if (tab === 'local_cli') {
        hintEl.textContent = 'Click ↻ Scan Models to load CLI aliases or local model cache.';
      } else if (tab === 'openai_compat' && !canAutoScanTab('openai_compat')) {
        hintEl.textContent = 'Save an API key (or pick localhost Ollama / LM Studio) to auto-scan models.';
      } else if (!canAutoScanTab(tab)) {
        hintEl.textContent = 'Save your API key below to automatically scan available models.';
      } else {
        hintEl.textContent = 'Click ↻ Scan Models to fetch live models.';
      }
    }

    const scanBtn = modalHost.querySelector('#btn-copilot-scan-models');
    if (scanBtn) {
      scanBtn.disabled = Boolean(scanEntry?.loading || modalBusy);
      scanBtn.textContent = scanEntry?.loading ? 'Scanning...' : '↻ Scan Models';
    }
  }

  function readDraftFieldsFromModal() {
    if (!modalHost || !modalOpen) return;
    if (modalTab === 'openai_compat') {
      const urlIn = modalHost.querySelector('#copilot-openai-url');
      const modelIn = modalHost.querySelector('#copilot-openai-model');
      if (urlIn) modalDraft.openai_compat.base_url = String(urlIn.value || '').trim();
      if (modelIn) modalDraft.openai_compat.model = String(modelIn.value || '').trim();
    } else if (modalTab === 'gemini') {
      const modelIn = modalHost.querySelector('#copilot-gemini-model');
      if (modelIn) modalDraft.gemini.model = String(modelIn.value || '').trim();
    } else if (modalTab === 'anthropic') {
      const modelIn = modalHost.querySelector('#copilot-anthropic-model');
      if (modelIn) modalDraft.anthropic.model = String(modelIn.value || '').trim();
    } else if (modalTab === 'local_cli') {
      const flavorSel = modalHost.querySelector('#copilot-cli-flavor');
      const modelIn = modalHost.querySelector('#copilot-cli-model');
      if (flavorSel) modalDraft.local_cli.flavor = String(flavorSel.value || 'claude');
      if (modelIn) {
        const trimmed = String(modelIn.value || '').trim();
        modalDraft.local_cli.model = trimmed || null;
      }
    }
    const keyIn = modalHost.querySelector('#copilot-api-key-input');
    if (keyIn) pendingKeyDraft = String(keyIn.value || '');
    modalDraft.active_provider = modalTab;
    const enableCheck = modalHost.querySelector('#copilot-enable-check');
    if (enableCheck) modalDraft.enabled = Boolean(enableCheck.checked);
  }

  function renderModal() {
    if (!modalHost) return;
    if (!modalOpen) {
      modalHost.innerHTML = '';
      return;
    }

    const scanEntry = modelScanCache.get(modelCacheKey(modalTab)) || null;
    const discoveredModels = Array.isArray(scanEntry?.models) ? scanEntry.models : [];

    let bodyHtml = '';
    if (modalTab === 'openai_compat') {
      bodyHtml = `
        <div class="kite-copilot-presets" id="copilot-openai-presets">
          ${OPENAI_PRESETS.map(
            (p) =>
              `<button type="button" class="kite-chip sm" data-openai-preset="${p.id}">${p.label}</button>`
          ).join('')}
        </div>
        <div class="kite-field">
          <label for="copilot-openai-url">Base URL (https:// or loopback http://)</label>
          <input id="copilot-openai-url" class="kite-text-input mono" type="text" placeholder="https://api.openai.com/v1" />
        </div>
        ${renderModelFieldSkeleton('copilot-openai-model', 'Model Name', 'gpt-4.1', discoveredModels)}
        <div class="kite-field">
          <label for="copilot-api-key-input">API Key (optional for localhost Ollama/LM Studio)</label>
          <div class="kite-copilot-key-row">
            <input id="copilot-api-key-input" class="kite-text-input mono" type="password" placeholder="sk-..." autocomplete="off" />
            <button type="button" class="kite-btn sm" id="btn-copilot-save-key">Save Key</button>
            <button type="button" class="kite-btn sm" id="btn-copilot-clear-key">Clear Key</button>
          </div>
          <div class="kite-copilot-key-status" id="copilot-key-status"></div>
        </div>`;
    } else if (modalTab === 'gemini') {
      bodyHtml = `
        ${renderModelFieldSkeleton('copilot-gemini-model', 'Gemini Model', 'gemini-2.5-flash', discoveredModels)}
        <div class="kite-field">
          <label for="copilot-api-key-input">Google AI Studio API Key (OS-encrypted)</label>
          <div class="kite-copilot-key-row">
            <input id="copilot-api-key-input" class="kite-text-input mono" type="password" placeholder="AIza..." autocomplete="off" />
            <button type="button" class="kite-btn sm" id="btn-copilot-save-key">Save Key</button>
            <button type="button" class="kite-btn sm" id="btn-copilot-clear-key">Clear Key</button>
          </div>
          <div class="kite-copilot-key-status" id="copilot-key-status"></div>
        </div>`;
    } else if (modalTab === 'anthropic') {
      bodyHtml = `
        ${renderModelFieldSkeleton('copilot-anthropic-model', 'Claude Model', 'claude-sonnet-4-6', discoveredModels)}
        <div class="kite-field">
          <label for="copilot-api-key-input">Anthropic API Key (OS-encrypted)</label>
          <div class="kite-copilot-key-row">
            <input id="copilot-api-key-input" class="kite-text-input mono" type="password" placeholder="sk-ant-..." autocomplete="off" />
            <button type="button" class="kite-btn sm" id="btn-copilot-save-key">Save Key</button>
            <button type="button" class="kite-btn sm" id="btn-copilot-clear-key">Clear Key</button>
          </div>
          <div class="kite-copilot-key-status" id="copilot-key-status"></div>
        </div>`;
    } else {
      const clis = Array.isArray(configView.discovered_clis) ? configView.discovered_clis : [];
      bodyHtml = `
        <div class="kite-copilot-cli-discovery" id="copilot-cli-discovery">
          ${clis
            .map(
              (c, idx) => `
                <div class="kite-copilot-cli-item">
                  <span class="kite-badge ${c.available ? 'ok' : ''}" id="copilot-cli-badge-${idx}"></span>
                  <span class="kite-mono-meta" id="copilot-cli-path-${idx}"></span>
                </div>`
            )
            .join('')}
        </div>
        <div class="kite-field">
          <label for="copilot-cli-flavor">Local CLI Binary</label>
          <select id="copilot-cli-flavor" class="kite-select-sm">
            <option value="claude">Claude Code CLI (claude -p)</option>
            <option value="codex">OpenAI Codex CLI (codex exec)</option>
          </select>
        </div>
        ${renderModelFieldSkeleton('copilot-cli-model', 'Optional Model Override', 'Leave blank for CLI default', discoveredModels)}
        <div class="kite-copilot-key-status" id="copilot-key-status"></div>`;
    }

    modalHost.innerHTML = `
      <div class="kite-modal-backdrop kite-copilot-modal-backdrop" id="copilot-settings-modal" role="dialog" aria-modal="true" aria-labelledby="copilot-modal-title">
        <div class="kite-modal-dialog kite-copilot-modal">
          <div class="kite-modal-header">
            <div class="kite-modal-title-wrap">
              <h2 id="copilot-modal-title" class="kite-modal-title">AI Co-Pilot Provider &amp; Security Settings</h2>
              <span class="kite-badge" id="copilot-modal-ready-badge"></span>
            </div>
            <button type="button" class="kite-btn sm" id="btn-copilot-modal-close">Close</button>
          </div>
          <div class="kite-modal-body">
            <div class="kite-copilot-provider-tabs" role="tablist">
              <button type="button" class="kite-chip" data-copilot-tab="openai_compat">OpenAI / Local</button>
              <button type="button" class="kite-chip" data-copilot-tab="gemini">Google Gemini</button>
              <button type="button" class="kite-chip" data-copilot-tab="anthropic">Anthropic Claude</button>
              <button type="button" class="kite-chip" data-copilot-tab="local_cli">Local CLI</button>
            </div>
            <section class="kite-card kite-copilot-modal-section">
              ${bodyHtml}
            </section>
            <div class="kite-copilot-modal-footer-bar">
              <label class="kite-check">
                <input type="checkbox" id="copilot-enable-check" />
                <span>Enable bottom AI Chat bar (Ctrl+K)</span>
              </label>
              <div class="kite-copilot-modal-actions">
                <button type="button" class="kite-btn sm" id="btn-copilot-test">Test Connection</button>
                <button type="button" class="kite-btn primary sm" id="btn-copilot-modal-save">Save &amp; Apply</button>
              </div>
            </div>
            <div class="kite-callout" id="copilot-test-status" style="display:none"></div>
          </div>
        </div>
      </div>
    `;

    // Assign every dynamic value safely via DOM properties / textContent
    const tabReady = isTabConfigured(modalTab);
    const readyBadge = modalHost.querySelector('#copilot-modal-ready-badge');
    if (readyBadge) {
      readyBadge.textContent = tabReady ? 'Ready' : 'Setup Needed';
      readyBadge.className = `kite-badge ${tabReady ? 'ok' : 'warn'}`;
    }

    modalHost.querySelectorAll('[data-copilot-tab]').forEach((btn) => {
      const tabId = btn.dataset.copilotTab;
      btn.classList.toggle('active', tabId === modalTab);
      btn.addEventListener('click', () => {
        readDraftFieldsFromModal();
        pendingKeyDraft = '';
        modalTab = tabId;
        modalDraft.active_provider = tabId;
        modalStatus = null;
        renderModal();
        if (canAutoScanTab(tabId)) {
          void scanModelsForTab(tabId, { autoSelect: true });
        }
      });
    });

    if (modalTab === 'openai_compat') {
      const urlIn = modalHost.querySelector('#copilot-openai-url');
      if (urlIn) urlIn.value = modalDraft.openai_compat.base_url;
      hydrateModelPickerDom('copilot-openai-model', 'openai_compat', scanEntry);
      modalHost.querySelectorAll('[data-openai-preset]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const preset = OPENAI_PRESETS.find((p) => p.id === btn.dataset.openaiPreset);
          if (!preset) return;
          modalDraft.openai_compat.base_url = preset.baseUrl;
          modalDraft.openai_compat.model = preset.model;
          modalStatus = null;
          renderModal();
          if (canAutoScanTab('openai_compat')) {
            void scanModelsForTab('openai_compat', { autoSelect: true, force: true });
          }
        });
      });
    } else if (modalTab === 'gemini') {
      hydrateModelPickerDom('copilot-gemini-model', 'gemini', scanEntry);
    } else if (modalTab === 'anthropic') {
      hydrateModelPickerDom('copilot-anthropic-model', 'anthropic', scanEntry);
    } else {
      const flavorSel = modalHost.querySelector('#copilot-cli-flavor');
      if (flavorSel) {
        flavorSel.value = modalDraft.local_cli.flavor || 'claude';
        flavorSel.addEventListener('change', () => {
          modalDraft.local_cli.flavor = String(flavorSel.value || 'claude');
          modalDraft.local_cli.model = null;
          renderModal();
          if (canAutoScanTab('local_cli')) {
            void scanModelsForTab('local_cli', { autoSelect: false });
          }
        });
      }
      hydrateModelPickerDom('copilot-cli-model', 'local_cli', scanEntry);
      const clis = Array.isArray(configView.discovered_clis) ? configView.discovered_clis : [];
      clis.forEach((c, idx) => {
        const b = modalHost.querySelector(`#copilot-cli-badge-${idx}`);
        const p = modalHost.querySelector(`#copilot-cli-path-${idx}`);
        if (b) b.textContent = `${c.flavor}: ${c.available ? 'Found' : 'Not Found'}`;
        if (p) p.textContent = String(c.resolved_path || 'Not installed on PATH');
      });
    }

    const keyInputRestore = modalHost.querySelector('#copilot-api-key-input');
    if (keyInputRestore && pendingKeyDraft) {
      keyInputRestore.value = pendingKeyDraft;
    }

    const keyStatusEl = modalHost.querySelector('#copilot-key-status');
    if (keyStatusEl) keyStatusEl.textContent = authSummaryForTab(modalTab);

    const enableCheck = modalHost.querySelector('#copilot-enable-check');
    if (enableCheck) enableCheck.checked = Boolean(modalDraft.enabled);

    const statusEl = modalHost.querySelector('#copilot-test-status');
    if (statusEl && modalStatus) {
      statusEl.style.display = 'block';
      statusEl.className = `kite-callout ${modalStatus.ok ? 'ok' : 'err'}`;
      statusEl.textContent = String(modalStatus.text || '');
    }

    modalHost.querySelector('#btn-copilot-modal-close')?.addEventListener('click', () => closeSettingsModal());

    modalHost.querySelector('#btn-copilot-scan-models')?.addEventListener('click', () => {
      void (async () => {
        if (modalBusy) return;
        readDraftFieldsFromModal();
        const keyInput = modalHost.querySelector('#copilot-api-key-input');
        const unsavedKey = String(keyInput?.value || '').trim();
        if (unsavedKey && modalTab !== 'local_cli') {
          modalBusy = true;
          try {
            const nextView = await callbacks.onSetCopilotApiKey?.({
              provider: modalTab,
              apiKey: unsavedKey,
              baseUrl: modalTab === 'openai_compat' ? modalDraft.openai_compat.base_url : null,
            });
            if (nextView) configView = nextView;
            pendingKeyDraft = '';
            if (keyInput) keyInput.value = '';
            renderBarContents();
          } catch (err) {
            modalStatus = { ok: false, text: formatErrText(err) };
            modalBusy = false;
            renderModal();
            return;
          }
          modalBusy = false;
        }
        const report = await scanModelsForTab(modalTab, { autoSelect: true, force: true });
        if (report && Array.isArray(report.models) && report.models.length > 0) {
          modalStatus = {
            ok: true,
            text: `Scanned ${report.models.length} live models from ${report.source || modalTab}.`,
          };
          renderModal();
        }
      })();
    });

    modalHost.querySelector('#btn-copilot-save-key')?.addEventListener('click', () => {
      void (async () => {
        if (modalBusy) return;
        readDraftFieldsFromModal();
        const keyInput = modalHost.querySelector('#copilot-api-key-input');
        const rawKey = String(keyInput?.value || '').trim();
        if (!rawKey) {
          modalStatus = { ok: false, text: 'Enter an API key first.' };
          renderModal();
          return;
        }
        modalBusy = true;
        try {
          const nextView = await callbacks.onSetCopilotApiKey?.({
            provider: modalTab,
            apiKey: rawKey,
            baseUrl: modalTab === 'openai_compat' ? modalDraft.openai_compat.base_url : null,
          });
          if (nextView) {
            configView = nextView;
          }
          pendingKeyDraft = '';
          if (keyInput) keyInput.value = '';
          modalStatus = { ok: true, text: 'API key saved. Scanning available models...' };
          renderBarContents();
          renderModal();
          const report = await scanModelsForTab(modalTab, { autoSelect: true, force: true });
          const scanEntryAfter = modelScanCache.get(modelCacheKey(modalTab));
          if (report && Array.isArray(report.models) && report.models.length > 0) {
            const chosen =
              modalDraft[modalTab]?.model || report.recommended_model || report.models[0].id;
            modalStatus = {
              ok: true,
              text: `API key encrypted & saved. Found ${report.models.length} models — selected "${chosen}".`,
            };
          } else if (scanEntryAfter?.error) {
            modalStatus = {
              ok: false,
              text: `API key saved, but model scan failed: ${scanEntryAfter.error}`,
            };
          } else {
            modalStatus = { ok: true, text: 'API key encrypted & saved in local OS credential store.' };
          }
        } catch (err) {
          modalStatus = { ok: false, text: formatErrText(err) };
        } finally {
          modalBusy = false;
          renderModal();
        }
      })();
    });

    modalHost.querySelector('#btn-copilot-clear-key')?.addEventListener('click', () => {
      void (async () => {
        if (modalBusy) return;
        readDraftFieldsFromModal();
        modalBusy = true;
        try {
          const nextView = await callbacks.onClearCopilotApiKey?.(modalTab);
          if (nextView) configView = nextView;
          pendingKeyDraft = '';
          modelScanCache.delete(modelCacheKey(modalTab));
          modalStatus = { ok: true, text: 'Saved API key cleared.' };
          renderBarContents();
        } catch (err) {
          modalStatus = { ok: false, text: formatErrText(err) };
        } finally {
          modalBusy = false;
          renderModal();
        }
      })();
    });

    modalHost.querySelector('#btn-copilot-test')?.addEventListener('click', () => {
      void (async () => {
        if (modalBusy) return;
        readDraftFieldsFromModal();
        modalBusy = true;
        modalStatus = { ok: true, text: 'Testing connection...' };
        renderModal();
        try {
          const report = await callbacks.onTestCopilotProvider?.(cloneConfig(modalDraft));
          modalStatus = {
            ok: Boolean(report?.ok),
            text: `${report?.message || 'Connected'} (${report?.latency_ms ?? 0} ms)`,
          };
        } catch (err) {
          modalStatus = { ok: false, text: formatErrText(err) };
        } finally {
          modalBusy = false;
          renderModal();
        }
      })();
    });

    modalHost.querySelector('#btn-copilot-modal-save')?.addEventListener('click', () => {
      void (async () => {
        if (modalBusy) return;
        readDraftFieldsFromModal();
        modalBusy = true;
        try {
          // If the user typed a key directly without clicking "Save Key", persist it too!
          const keyInput = modalHost.querySelector('#copilot-api-key-input');
          const pendingKey = String(keyInput?.value || '').trim();
          const savedView = await callbacks.onSaveCopilotConfig?.(cloneConfig(modalDraft));
          if (savedView) configView = savedView;
          if (pendingKey && modalTab !== 'local_cli') {
            const afterKeyView = await callbacks.onSetCopilotApiKey?.({
              provider: modalTab,
              apiKey: pendingKey,
              baseUrl: modalTab === 'openai_compat' ? modalDraft.openai_compat.base_url : null,
            });
            if (afterKeyView) configView = afterKeyView;
          }
          pendingKeyDraft = '';
          modalOpen = false;
          modalStatus = null;
          renderModal();
          renderBarContents();
          if (isEnabled()) {
            dockHost?.querySelector('#copilot-prompt-input')?.focus?.();
          }
        } catch (err) {
          modalStatus = { ok: false, text: formatErrText(err) };
          renderModal();
        } finally {
          modalBusy = false;
        }
      })();
    });
  }

  function openSettingsModal() {
    modalDraft = cloneConfig(configView.config);
    // When opening setup because Co-Pilot isn't enabled/configured yet, default enable checkbox ON for convenience
    if (!configView.configured) {
      modalDraft.enabled = true;
    }
    modalTab = modalDraft.active_provider || 'gemini';
    modalStatus = null;
    pendingKeyDraft = '';
    modalOpen = true;
    renderModal();
    if (canAutoScanTab(modalTab)) {
      void scanModelsForTab(modalTab, { autoSelect: true });
    }
  }

  function closeSettingsModal() {
    pendingKeyDraft = '';
    modalOpen = false;
    modalStatus = null;
    renderModal();
  }

  function handleStreamEvent(evt) {
    if (!evt || typeof evt !== 'object') return;
    switch (evt.type) {
      case 'turn_started':
        turnRunning = true;
        activeTurnId = evt.turn_id || null;
        liveError = null;
        drawerOpen = true;
        break;
      case 'assistant_message':
        liveAssistantText = String(evt.text || '');
        break;
      case 'tool_call_started':
        liveToolSteps = [
          ...liveToolSteps,
          {
            call_id: evt.call_id,
            tool: evt.tool,
            status: 'running',
            duration_ms: null,
            summary: evt.args_preview || '',
            is_error: false,
          },
        ];
        drawerOpen = true;
        break;
      case 'tool_call_finished':
        liveToolSteps = liveToolSteps.map((s) =>
          s.call_id === evt.call_id
            ? {
                ...s,
                status: evt.ok ? 'ok' : 'error',
                duration_ms: evt.duration_ms ?? null,
                summary: evt.summary || s.summary,
                is_error: !evt.ok,
              }
            : s
        );
        break;
      case 'approval_required':
        if (evt.approval?.approval_id) {
          pendingApprovals.set(evt.approval.approval_id, evt.approval);
          liveToolSteps = liveToolSteps.map((s) =>
            s.status === 'running' ? { ...s, status: 'approval_required' } : s
          );
          drawerOpen = true;
        }
        break;
      case 'approval_resolved':
        if (evt.approval_id) {
          pendingApprovals.delete(evt.approval_id);
        }
        break;
      case 'turn_finished':
        turnRunning = false;
        activeTurnId = null;
        if (evt.message) {
          const already = messages.some((m) => m.id && m.id === evt.message.id);
          if (!already) {
            const existsUser =
              livePromptText &&
              messages[messages.length - 1]?.content === livePromptText &&
              messages[messages.length - 1]?.role === 'user';
            if (livePromptText && !existsUser) {
              messages.push({
                id: `u_${Date.now()}`,
                role: 'user',
                content: livePromptText,
                tool_steps: [],
              });
            }
            messages = [...messages, evt.message].slice(-24);
          }
        }
        livePromptText = '';
        liveAssistantText = '';
        liveToolSteps = [];
        break;
      case 'turn_cancelled':
        turnRunning = false;
        activeTurnId = null;
        if (livePromptText) {
          messages = [
            ...messages,
            { id: `u_${Date.now()}`, role: 'user', content: livePromptText, tool_steps: [] },
            {
              id: `c_${Date.now()}`,
              role: 'assistant',
              content: '(Turn cancelled.)',
              tool_steps: liveToolSteps,
            },
          ].slice(-24);
        }
        livePromptText = '';
        liveAssistantText = '';
        liveToolSteps = [];
        break;
      case 'turn_error':
        turnRunning = false;
        activeTurnId = null;
        liveError = formatErrText(evt.error);
        livePromptText = '';
        break;
      default:
        break;
    }
    renderBarContents();
  }

  topbarBtn?.addEventListener('click', () => {
    void (async () => {
      const nextEnabled = !isEnabled();
      if (nextEnabled && !configView.configured) {
        openSettingsModal();
        return;
      }
      const nextCfg = { ...cloneConfig(configView.config), enabled: nextEnabled };
      const resView = await callbacks.onToggleCopilot?.(nextEnabled, nextCfg);
      if (resView) {
        configView = resView;
      } else {
        configView = { ...configView, config: nextCfg };
      }
      renderBarContents();
      if (isEnabled()) {
        dockHost?.querySelector('#copilot-prompt-input')?.focus?.();
      }
    })();
  });

  // Ensure zero DOM nodes / listeners on initial disabled mount
  renderBarContents();

  return {
    setCopilotSupported(nextSupported) {
      supported = Boolean(nextSupported);
      renderBarContents();
    },
    setCopilotState({ configView: nextView, messages: nextMessages } = {}) {
      if (nextView && typeof nextView === 'object') {
        configView = {
          ...configView,
          ...nextView,
          config: cloneConfig(nextView.config ?? configView.config),
        };
      }
      if (Array.isArray(nextMessages)) {
        messages = [...nextMessages];
      }
      renderBarContents();
      if (modalOpen) renderModal();
    },
    getCopilotState() {
      return {
        supported,
        enabled: isEnabled(),
        drawerOpen,
        drawerExpanded,
        dockSide,
        drawerHeight,
        drawerWidth,
        modalOpen,
        turnRunning,
        activeTurnId,
        configView,
        messages: [...messages],
        pendingApprovals: Array.from(pendingApprovals.values()),
      };
    },
    handleCopilotStreamEvent: handleStreamEvent,
    openCopilotSettings: openSettingsModal,
    closeCopilotSettings: closeSettingsModal,
    onPendingAgentApproval(appr) {
      if (!appr?.approval_id) return;
      pendingApprovals.set(appr.approval_id, appr);
      if (isEnabled()) {
        drawerOpen = true;
      }
      renderBarContents();
    },
    onAgentApprovalResolved(resolved) {
      if (!resolved?.approval_id) return;
      pendingApprovals.delete(resolved.approval_id);
      renderBarContents();
    },
  };
}
