import {
  STUDIO_LIGHT_RIG_TEMPLATES,
  STUDIO_LIGHT_SLOT_META,
  applyLightRigTemplate,
  createDefaultLightRig,
  kelvinToHex,
  normalizeLightRig,
} from '@kite-studio/scene';

export const LIGHT_DOME_CX = 110;
export const LIGHT_DOME_CY = 110;
export const LIGHT_DOME_R = 84;

function parseHexRgb(hex) {
  const m = String(hex || '#ffffff')
    .trim()
    .match(/^#([0-9a-f]{6})$/i);
  if (!m) return [255, 255, 255];
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function approxKelvinFromHex(hex) {
  const [r, g, b] = parseHexRgb(hex);
  let bestK = 6500;
  let bestDist = Infinity;
  for (let k = 2700; k <= 10000; k += 100) {
    const [kr, kg, kb] = parseHexRgb(kelvinToHex(k));
    const d = (r - kr) ** 2 + (g - kg) ** 2 + (b - kb) ** 2;
    if (d < bestDist) {
      bestDist = d;
      bestK = k;
    }
  }
  return bestK;
}

function getContrastTextColor(hex) {
  const [r, g, b] = parseHexRgb(hex);
  const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  return lum > 0.62 ? '#16202e' : '#ffffff';
}

function formatSignedDeg(v) {
  const n = Math.round(Number(v) || 0);
  return n > 0 ? `+${n}°` : `${n}°`;
}

/**
 * Projects `{ azimuthDeg, elevationDeg }` onto the top-down 2D Light Dome Pad (`220x220`).
 * Bottom = Camera (`az = 0°`), Top = Back (`az = ±180°`), Center = Overhead (`el = +85°`).
 */
export function lightToDomeCoords({ azimuthDeg = 40, elevationDeg = 42 } = {}) {
  const rawEl = Number(elevationDeg);
  const el = Number.isFinite(rawEl) ? rawEl : 42;
  const visEl = Math.max(0, Math.min(85, el));
  const rad = ((85 - visEl) / 85) * LIGHT_DOME_R;
  const azRad = ((Number(azimuthDeg) || 0) * Math.PI) / 180;
  const x = Math.round((LIGHT_DOME_CX + Math.sin(azRad) * rad) * 10) / 10;
  const y = Math.round((LIGHT_DOME_CY + Math.cos(azRad) * rad) * 10) / 10;
  return {
    x,
    y,
    rad,
    isBelowHorizon: el < 0,
  };
}

/**
 * Converts a 2D SVG point `(x, y)` inside the Light Dome Pad (`220x220`) into `{ azimuthDeg, elevationDeg }`.
 */
export function domeCoordsToLight(x, y, fallbackAzimuthDeg = 0) {
  const dx = Number(x) - LIGHT_DOME_CX;
  const dy = Number(y) - LIGHT_DOME_CY;
  const dist = Math.min(LIGHT_DOME_R, Math.hypot(dx, dy));
  const azimuthDeg =
    dist < 1.5
      ? Number(fallbackAzimuthDeg) || 0
      : Math.round(((Math.atan2(dx, dy) * 180) / Math.PI) * 10) / 10;
  const elevationDeg = Math.round(Math.max(0, Math.min(85, 85 * (1 - dist / LIGHT_DOME_R))) * 10) / 10;
  return { azimuthDeg, elevationDeg };
}

function getModeBadgeText(rig) {
  if (!rig?.enabled) return 'Auto';
  const tpl = STUDIO_LIGHT_RIG_TEMPLATES.find((t) => t.id === rig.template);
  if (tpl && tpl.id !== 'preset') return tpl.label;
  return 'Custom';
}

function buildDomeSvgInner(rig, activeSlot) {
  const lights = rig?.lights || [];
  const r60 = Math.round((((85 - 60) / 85) * LIGHT_DOME_R) * 10) / 10;
  const r30 = Math.round((((85 - 30) / 85) * LIGHT_DOME_R) * 10) / 10;

  // Shift specular highlight on center protein sphere toward the dominant active light
  const primaryLight = lights[activeSlot]?.enabled
    ? lights[activeSlot]
    : lights.find((l) => l.enabled) || lights[0];
  const pCoords = lightToDomeCoords(primaryLight || { azimuthDeg: 40, elevationDeg: 42 });
  const fxPct = Math.round(50 + ((pCoords.x - LIGHT_DOME_CX) / LIGHT_DOME_R) * 26);
  const fyPct = Math.round(50 + ((pCoords.y - LIGHT_DOME_CY) / LIGHT_DOME_R) * 26);

  const rays = lights
    .map((l, idx) => {
      const { x, y } = lightToDomeCoords(l);
      const isSel = idx === activeSlot;
      const stroke = !l.enabled ? '#cbd5e1' : isSel ? '#0b63ce' : '#94a3b8';
      const opacity = !l.enabled ? '0.35' : isSel ? '0.88' : '0.45';
      const width = isSel ? '1.8' : '1.1';
      const dash = !l.enabled ? '3 3' : l.elevationDeg < 0 ? '4 2' : '';
      return `<line x1="${LIGHT_DOME_CX}" y1="${LIGHT_DOME_CY}" x2="${x}" y2="${y}" stroke="${stroke}" stroke-opacity="${opacity}" stroke-width="${width}"${dash ? ` stroke-dasharray="${dash}"` : ''} />`;
    })
    .join('');

  // Render unselected handles first, selected handle on top
  const order = [0, 1, 2].sort((a, b) => (a === activeSlot ? 1 : b === activeSlot ? -1 : a - b));
  const handles = order
    .map((idx) => {
      const l = lights[idx];
      if (!l) return '';
      const meta = STUDIO_LIGHT_SLOT_META[idx] || { badge: String(idx + 1), label: `Light ${idx + 1}` };
      const { x, y, isBelowHorizon } = lightToDomeCoords(l);
      const isSel = idx === activeSlot;
      const haloR = Math.round((10 + Math.min(2.5, Math.max(0.35, Number(l.size) || 1.0)) * 4.5) * 10) / 10;
      const fill = l.enabled ? l.color || '#ffffff' : '#e2e8f0';
      const txtCol = l.enabled ? getContrastTextColor(fill) : '#64748b';
      const ringStroke = isSel ? '#0b63ce' : l.enabled ? '#475569' : '#94a3b8';
      const ringW = isSel ? '2.2' : '1.2';
      const op = l.enabled ? '1' : '0.55';
      return `
        <g data-dome-light="${idx}" class="kite-dome-handle${isSel ? ' active' : ''}" opacity="${op}" style="cursor:grab;">
          <circle cx="${x}" cy="${y}" r="${haloR}" fill="${fill}" fill-opacity="${isSel ? '0.28' : '0.16'}" stroke="${ringStroke}" stroke-opacity="${isSel ? '0.45' : '0.25'}" stroke-width="1"${isBelowHorizon ? ' stroke-dasharray="3 2"' : ''} />
          <circle cx="${x}" cy="${y}" r="${isSel ? 11.5 : 9.8}" fill="${fill}" stroke="${ringStroke}" stroke-width="${ringW}" />
          <text x="${x}" y="${y + 3.6}" text-anchor="middle" font-size="${isSel ? 10.5 : 9.5}" font-weight="700" font-family="system-ui, -apple-system, sans-serif" fill="${txtCol}" pointer-events="none">${meta.badge}</text>
        </g>
      `;
    })
    .join('');

  return `
    <defs>
      <radialGradient id="light-rig-dome-bg" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="#ffffff" />
        <stop offset="100%" stop-color="#f1f5f9" />
      </radialGradient>
      <radialGradient id="light-rig-protein-grad" cx="${fxPct}%" cy="${fyPct}%" r="65%">
        <stop offset="0%" stop-color="#ffffff" />
        <stop offset="45%" stop-color="#e5d8c5" />
        <stop offset="100%" stop-color="#9b8a76" />
      </radialGradient>
    </defs>
    <circle cx="${LIGHT_DOME_CX}" cy="${LIGHT_DOME_CY}" r="${LIGHT_DOME_R}" fill="url(#light-rig-dome-bg)" stroke="#cbd5e1" stroke-width="1.25" />
    <circle cx="${LIGHT_DOME_CX}" cy="${LIGHT_DOME_CY}" r="${r30}" fill="none" stroke="#dde4ee" stroke-width="1" stroke-dasharray="3 3" />
    <circle cx="${LIGHT_DOME_CX}" cy="${LIGHT_DOME_CY}" r="${r60}" fill="none" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="2 3" />
    <line x1="${LIGHT_DOME_CX - LIGHT_DOME_R}" y1="${LIGHT_DOME_CY}" x2="${LIGHT_DOME_CX + LIGHT_DOME_R}" y2="${LIGHT_DOME_CY}" stroke="#e2e8f0" stroke-width="1" />
    <line x1="${LIGHT_DOME_CX}" y1="${LIGHT_DOME_CY - LIGHT_DOME_R}" x2="${LIGHT_DOME_CX}" y2="${LIGHT_DOME_CY + LIGHT_DOME_R}" stroke="#e2e8f0" stroke-width="1" />
    <text x="${LIGHT_DOME_CX}" y="16" text-anchor="middle" font-size="9.5" font-weight="600" fill="#64748b">Back</text>
    <text x="${LIGHT_DOME_CX}" y="213" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0b63ce">Camera</text>
    <text x="12" y="${LIGHT_DOME_CY + 3}" text-anchor="middle" font-size="9" font-weight="600" fill="#94a3b8">L</text>
    <text x="208" y="${LIGHT_DOME_CY + 3}" text-anchor="middle" font-size="9" font-weight="600" fill="#94a3b8">R</text>
    ${rays}
    <circle cx="${LIGHT_DOME_CX}" cy="${LIGHT_DOME_CY}" r="17" fill="url(#light-rig-protein-grad)" stroke="#b5a48e" stroke-width="1.2" />
    <text x="${LIGHT_DOME_CX}" y="${LIGHT_DOME_CY + 3}" text-anchor="middle" font-size="7.5" font-weight="700" fill="#475569" pointer-events="none">Protein</text>
    ${handles}
  `;
}

/**
 * Renders the collapsible Manual Light Rig inspector HTML for Tab 3 (`Studio Render`).
 */
export function renderManualLightRigHtml({ escapeHtml, initialAppearance = null }) {
  const lightingId = initialAppearance?.lighting || 'sculpted-studio';
  const rig = normalizeLightRig(initialAppearance?.lightRig, lightingId);
  const slot = rig.lights[0];
  const initKelvin = approxKelvinFromHex(slot.color);
  const badgeText = getModeBadgeText(rig);

  return `
    <details id="studio-manual-light-rig" class="kite-light-rig-details">
      <summary class="kite-light-rig-summary">
        <span class="kite-light-rig-summary-title">☀ Manual Light Rig · 3-Point Dome</span>
        <span class="kite-badge" id="light-rig-mode-badge">${escapeHtml(badgeText)}</span>
      </summary>
      <div class="kite-light-rig-body">
        <div class="kite-chip-row compact" id="light-rig-templates" role="group" aria-label="Studio Light Rig Templates">
          ${STUDIO_LIGHT_RIG_TEMPLATES.map(
            (t) =>
              `<button type="button" class="kite-chip xs${rig.template === t.id ? ' active' : ''}" data-light-rig-tpl="${escapeHtml(t.id)}">${escapeHtml(t.label)}</button>`
          ).join('')}
        </div>

        <div class="kite-light-rig-slotbar">
          <div class="kite-chip-row compact" id="light-rig-slots" role="tablist" aria-label="Studio Lights">
            ${STUDIO_LIGHT_SLOT_META.map((m, idx) => {
              const l = rig.lights[idx];
              return `<button type="button" class="kite-chip xs${idx === 0 ? ' active' : ''}" data-light-slot="${idx}" aria-pressed="${idx === 0 ? 'true' : 'false'}"><span class="kite-light-dot" data-light-dot="${idx}" style="background:${escapeHtml(l.color)};opacity:${l.enabled ? '1' : '0.35'};"></span>${escapeHtml(m.label)}</button>`;
            }).join('')}
          </div>
          <div class="kite-light-rig-slot-actions">
            <label class="kite-check-label" style="font-size:11px;">
              <input id="light-rig-slot-enabled" type="checkbox" ${slot.enabled ? 'checked' : ''} />
              <span>On</span>
            </label>
            <button type="button" class="kite-btn xs" id="btn-light-rig-reset" title="Reset lights to active Lighting preset">Reset</button>
          </div>
        </div>

        <div class="kite-light-dome-wrap">
          <svg id="light-rig-dome" class="kite-light-dome-svg" viewBox="0 0 220 220" role="application" aria-label="Top-down Studio Light Dome Pad">
            ${buildDomeSvgInner(rig, 0)}
          </svg>
          <div class="kite-light-dome-caption">
            <span class="mono" id="light-rig-angle-readout">Az ${formatSignedDeg(slot.azimuthDeg)} · El ${formatSignedDeg(slot.elevationDeg)}</span>
            <span class="kite-light-dome-hint">Drag K / R / F around protein</span>
          </div>
        </div>

        <div class="kite-tune-grid" style="margin-top:6px;">
          <div class="kite-field">
            <label for="light-rig-elevation">Elevation (<span id="light-rig-elevation-val">${formatSignedDeg(slot.elevationDeg)}</span>)</label>
            <input id="light-rig-elevation" class="kite-range" type="range" min="-75" max="85" step="1" value="${Math.round(slot.elevationDeg)}" />
          </div>
          <div class="kite-field">
            <label for="light-rig-intensity">Intensity (<span id="light-rig-intensity-val">${Math.round(slot.intensity * 100)}%</span>)</label>
            <input id="light-rig-intensity" class="kite-range" type="range" min="0" max="3" step="0.05" value="${slot.intensity.toFixed(2)}" />
          </div>
          <div class="kite-field">
            <label for="light-rig-size">Softness / Size (<span id="light-rig-size-val">${Math.round(slot.size * 100)}%</span>)</label>
            <input id="light-rig-size" class="kite-range" type="range" min="0.35" max="2.5" step="0.05" value="${slot.size.toFixed(2)}" />
          </div>
          <div class="kite-field">
            <label for="light-rig-distance">Distance (<span id="light-rig-distance-val">${Math.round(slot.distance * 100)}%</span>)</label>
            <input id="light-rig-distance" class="kite-range" type="range" min="0.55" max="2.0" step="0.05" value="${slot.distance.toFixed(2)}" />
          </div>
          <div class="kite-field span-2">
            <div class="kite-light-color-head">
              <label for="light-rig-kelvin">Color Temp (<span id="light-rig-kelvin-val">${initKelvin}K</span>)</label>
              <input id="light-rig-color" class="kite-color-swatch" type="color" value="${escapeHtml(slot.color)}" aria-label="Light Tint Color" />
            </div>
            <input id="light-rig-kelvin" class="kite-range" type="range" min="2700" max="10000" step="100" value="${initKelvin}" />
          </div>
        </div>
      </div>
    </details>
  `;
}

/**
 * Binds interactive events for the 2D Light Dome Pad, templates, slot tabs, and physical sliders.
 */
export function createManualLightRigController({
  mount,
  getAppearance,
  onUpdateLightRig,
}) {
  const root = mount.querySelector('#studio-manual-light-rig');
  const toggleBtn = mount.querySelector('#btn-toggle-light-rig');
  if (!root) {
    return {
      sync() {},
      getActiveSlot: () => 0,
      setActiveSlot() {},
    };
  }

  const syncToggleBtnState = () => {
    const isOpen = Boolean(root.open || root.hasAttribute?.('open'));
    if (toggleBtn) {
      toggleBtn.classList.toggle('active', isOpen);
      toggleBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
    }
  };

  toggleBtn?.addEventListener('click', () => {
    const nextOpen = !(root.open || root.hasAttribute?.('open'));
    root.open = nextOpen;
    if (nextOpen) root.setAttribute?.('open', '');
    else root.removeAttribute?.('open');
    syncToggleBtnState();
  });
  root.addEventListener?.('toggle', syncToggleBtnState);

  const modeBadge = root.querySelector('#light-rig-mode-badge');
  const domeSvg = root.querySelector('#light-rig-dome');
  const angleReadout = root.querySelector('#light-rig-angle-readout');
  const slotEnabledCb = root.querySelector('#light-rig-slot-enabled');
  const resetBtn = root.querySelector('#btn-light-rig-reset');
  const elevSlider = root.querySelector('#light-rig-elevation');
  const elevVal = root.querySelector('#light-rig-elevation-val');
  const intSlider = root.querySelector('#light-rig-intensity');
  const intVal = root.querySelector('#light-rig-intensity-val');
  const sizeSlider = root.querySelector('#light-rig-size');
  const sizeVal = root.querySelector('#light-rig-size-val');
  const distSlider = root.querySelector('#light-rig-distance');
  const distVal = root.querySelector('#light-rig-distance-val');
  const kelvinSlider = root.querySelector('#light-rig-kelvin');
  const kelvinVal = root.querySelector('#light-rig-kelvin-val');
  const colorInput = root.querySelector('#light-rig-color');

  let activeSlot = 0;
  let dragging = false;

  function getCurrentRig() {
    const app = getAppearance?.() || {};
    return normalizeLightRig(app.lightRig, app.lighting || 'sculpted-studio');
  }

  function commitRig(nextRig) {
    const app = getAppearance?.() || {};
    const normalized = normalizeLightRig(nextRig, app.lighting || 'sculpted-studio');
    onUpdateLightRig?.(normalized);
  }

  function updateActiveSlotLight(patch, { forceEnable = true } = {}) {
    const rig = getCurrentRig();
    const nextLights = rig.lights.map((l, idx) =>
      idx === activeSlot ? { ...l, ...patch } : { ...l }
    );
    commitRig({
      ...rig,
      enabled: forceEnable ? true : rig.enabled,
      template: 'custom',
      lights: nextLights,
    });
  }

  function sync() {
    const rig = getCurrentRig();
    const slot = rig.lights[activeSlot] || rig.lights[0];

    if (modeBadge) {
      modeBadge.textContent = getModeBadgeText(rig);
      modeBadge.classList.toggle('accent', Boolean(rig.enabled));
    }

    root.querySelectorAll('[data-light-rig-tpl]').forEach((btn) => {
      const isAct = (!rig.enabled && btn.dataset.lightRigTpl === 'preset') ||
        (rig.enabled && rig.template === btn.dataset.lightRigTpl);
      btn.classList.toggle('active', isAct);
    });

    root.querySelectorAll('[data-light-slot]').forEach((btn) => {
      const idx = Number(btn.dataset.lightSlot);
      const isAct = idx === activeSlot;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-pressed', isAct ? 'true' : 'false');
      const dot = btn.querySelector('[data-light-dot]');
      const l = rig.lights[idx];
      if (dot && l) {
        dot.style.background = l.color;
        dot.style.opacity = l.enabled ? '1' : '0.35';
      }
    });

    if (slotEnabledCb) slotEnabledCb.checked = Boolean(slot.enabled);
    if (elevSlider) elevSlider.value = String(Math.round(slot.elevationDeg));
    if (elevVal) elevVal.textContent = formatSignedDeg(slot.elevationDeg);
    if (intSlider) intSlider.value = Number(slot.intensity).toFixed(2);
    if (intVal) intVal.textContent = `${Math.round(Number(slot.intensity) * 100)}%`;
    if (sizeSlider) sizeSlider.value = Number(slot.size).toFixed(2);
    if (sizeVal) sizeVal.textContent = `${Math.round(Number(slot.size) * 100)}%`;
    if (distSlider) distSlider.value = Number(slot.distance).toFixed(2);
    if (distVal) distVal.textContent = `${Math.round(Number(slot.distance) * 100)}%`;
    if (colorInput) colorInput.value = slot.color;
    const approxK = approxKelvinFromHex(slot.color);
    if (kelvinSlider) kelvinSlider.value = String(approxK);
    if (kelvinVal) kelvinVal.textContent = `${approxK}K`;
    if (angleReadout) {
      angleReadout.textContent = `Az ${formatSignedDeg(slot.azimuthDeg)} · El ${formatSignedDeg(slot.elevationDeg)}`;
    }
    if (domeSvg) {
      domeSvg.innerHTML = buildDomeSvgInner(rig, activeSlot);
    }
    syncToggleBtnState();
  }

  function pointerEventToSvgCoords(ev) {
    const rect =
      typeof domeSvg?.getBoundingClientRect === 'function'
        ? domeSvg.getBoundingClientRect()
        : { left: 0, top: 0, width: 220, height: 220 };
    const w = rect.width > 0 ? rect.width : 220;
    const h = rect.height > 0 ? rect.height : 220;
    const cx = Number(ev?.clientX ?? LIGHT_DOME_CX);
    const cy = Number(ev?.clientY ?? LIGHT_DOME_CY);
    return {
      x: ((cx - rect.left) / w) * 220,
      y: ((cy - rect.top) / h) * 220,
    };
  }

  function findClosestHandle(x, y, rig) {
    let bestIdx = -1;
    let bestDist = 17;
    for (let i = 0; i < rig.lights.length; i += 1) {
      const c = lightToDomeCoords(rig.lights[i]);
      const d = Math.hypot(x - c.x, y - c.y);
      if (d <= bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  function applyDomePoint(x, y) {
    const rig = getCurrentRig();
    const cur = rig.lights[activeSlot] || rig.lights[0];
    const { azimuthDeg, elevationDeg } = domeCoordsToLight(x, y, cur.azimuthDeg);
    updateActiveSlotLight({
      azimuthDeg,
      elevationDeg,
      enabled: true,
    });
  }

  root.querySelectorAll('[data-light-rig-tpl]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const app = getAppearance?.() || {};
      const tplId = btn.dataset.lightRigTpl || 'preset';
      commitRig(applyLightRigTemplate(tplId, app.lighting || 'sculpted-studio'));
    });
  });

  root.querySelectorAll('[data-light-slot]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.dataset.lightSlot);
      if (idx >= 0 && idx < 3) {
        activeSlot = idx;
        sync();
      }
    });
  });

  slotEnabledCb?.addEventListener('change', () => {
    updateActiveSlotLight({ enabled: Boolean(slotEnabledCb.checked) });
  });

  resetBtn?.addEventListener('click', () => {
    const app = getAppearance?.() || {};
    commitRig(createDefaultLightRig(app.lighting || 'sculpted-studio'));
  });

  const handleElevation = () => {
    const v = Math.max(-75, Math.min(85, Math.round(Number(elevSlider.value) || 0)));
    if (elevVal) elevVal.textContent = formatSignedDeg(v);
    updateActiveSlotLight({ elevationDeg: v });
  };
  elevSlider?.addEventListener('input', handleElevation);
  elevSlider?.addEventListener('change', handleElevation);

  const handleIntensity = () => {
    const v = Math.max(0, Math.min(3, Math.round((Number(intSlider.value) || 0) * 100) / 100));
    if (intVal) intVal.textContent = `${Math.round(v * 100)}%`;
    updateActiveSlotLight({ intensity: v });
  };
  intSlider?.addEventListener('input', handleIntensity);
  intSlider?.addEventListener('change', handleIntensity);

  const handleSize = () => {
    const v = Math.max(0.35, Math.min(2.5, Math.round((Number(sizeSlider.value) || 1) * 100) / 100));
    if (sizeVal) sizeVal.textContent = `${Math.round(v * 100)}%`;
    updateActiveSlotLight({ size: v });
  };
  sizeSlider?.addEventListener('input', handleSize);
  sizeSlider?.addEventListener('change', handleSize);

  const handleDistance = () => {
    const v = Math.max(0.55, Math.min(2.0, Math.round((Number(distSlider.value) || 1) * 100) / 100));
    if (distVal) distVal.textContent = `${Math.round(v * 100)}%`;
    updateActiveSlotLight({ distance: v });
  };
  distSlider?.addEventListener('input', handleDistance);
  distSlider?.addEventListener('change', handleDistance);

  const handleKelvin = () => {
    const k = Math.max(2700, Math.min(10000, Math.round((Number(kelvinSlider.value) || 6500) / 100) * 100));
    const hex = kelvinToHex(k);
    if (kelvinVal) kelvinVal.textContent = `${k}K`;
    if (colorInput) colorInput.value = hex;
    updateActiveSlotLight({ color: hex });
  };
  kelvinSlider?.addEventListener('input', handleKelvin);
  kelvinSlider?.addEventListener('change', handleKelvin);

  const handleColor = () => {
    const hex = String(colorInput.value || '#ffffff').trim();
    updateActiveSlotLight({ color: hex });
  };
  colorInput?.addEventListener('input', handleColor);
  colorInput?.addEventListener('change', handleColor);

  domeSvg?.addEventListener('pointerdown', (ev) => {
    ev?.preventDefault?.();
    const { x, y } = pointerEventToSvgCoords(ev);
    const rig = getCurrentRig();
    const hitIdx = findClosestHandle(x, y, rig);
    if (hitIdx >= 0) {
      activeSlot = hitIdx;
    }
    dragging = true;
    domeSvg.classList?.add('dragging');
    if (ev?.pointerId !== undefined) {
      domeSvg.setPointerCapture?.(ev.pointerId);
    }
    applyDomePoint(x, y);
  });

  domeSvg?.addEventListener('pointermove', (ev) => {
    if (!dragging) return;
    const { x, y } = pointerEventToSvgCoords(ev);
    applyDomePoint(x, y);
  });

  const endDrag = (ev) => {
    if (!dragging) return;
    dragging = false;
    domeSvg?.classList?.remove('dragging');
    if (ev?.pointerId !== undefined) {
      domeSvg?.releasePointerCapture?.(ev.pointerId);
    }
  };
  domeSvg?.addEventListener('pointerup', endDrag);
  domeSvg?.addEventListener('pointercancel', endDrag);

  sync();

  return {
    sync,
    getActiveSlot: () => activeSlot,
    setActiveSlot(idx) {
      if (idx >= 0 && idx < 3) {
        activeSlot = idx;
        sync();
      }
    },
  };
}
