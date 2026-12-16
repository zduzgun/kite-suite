import {
  CAMERA_PROJECTION_OPTIONS,
  SLICE_MODE_OPTIONS,
  createDefaultViewOptics,
  normalizeViewOptics,
} from '@kite-studio/scene';

export const VIEW_OPTICS_PRESETS = Object.freeze([
  {
    id: 'full-view',
    label: 'Full View',
    patch: {
      slabEnabled: false,
      fogEnabled: false,
      sliceMode: 'none',
      dofEnabled: false,
    },
  },
  {
    id: 'pocket-slab',
    label: 'Pocket Slab',
    patch: {
      slabEnabled: true,
      slabNearOffset: -10.0,
      slabFarOffset: 10.0,
      slabLockThickness: true,
      fogEnabled: false,
    },
  },
  {
    id: 'tomography-ct',
    label: 'CT 8 Å',
    patch: {
      slabEnabled: true,
      slabNearOffset: -4.0,
      slabFarOffset: 4.0,
      slabLockThickness: true,
      fogEnabled: true,
      fogFrontIntensity: 0.25,
      fogBackIntensity: 0.45,
      fogClearHalfWidth: 4.0,
    },
  },
  {
    id: 'pocket-fog',
    label: 'Pocket Fog',
    patch: {
      slabEnabled: false,
      fogEnabled: true,
      fogFrontIntensity: 0.35,
      fogBackIntensity: 0.72,
      fogClearHalfWidth: 7.0,
      focusOffset: 0.0,
    },
  },
  {
    id: 'surface-cutaway',
    label: 'Cutaway',
    patch: {
      sliceMode: 'view-plane',
      sliceOffset: 0.0,
      sliceInvert: false,
      sliceAffectAtoms: false,
    },
  },
]);

/**
 * Renders the canonical Chimera-style View, Slice & Depth Fog inspector card HTML.
 * Reused symmetrically in Tab 2 (`prefix: 'analyze'`) and Tab 3 (`prefix: 'studio'`).
 */
export function renderViewOpticsCardHtml({ prefix, escapeHtml, initialOptics = null }) {
  const vo = normalizeViewOptics(initialOptics);
  const p = escapeHtml(prefix);
  return `
    <section class="kite-card" id="${p}-view-optics-card">
      <div class="kite-card-header">
        <span class="kite-card-title">View, Slice &amp; Depth Fog</span>
        <div class="kite-header-actions">
          <span class="kite-badge" id="${p}-vopt-badge">${vo.slabEnabled || vo.fogEnabled || vo.sliceMode !== 'none' ? 'Active' : 'Full'}</span>
          <button type="button" class="kite-chip sm" id="${p}-vopt-sideview-btn" aria-pressed="false">Side View</button>
        </div>
      </div>

      <div class="kite-chip-row compact" id="${p}-vopt-presets">
        ${VIEW_OPTICS_PRESETS.map(
          (pr) =>
            `<button type="button" class="kite-chip sm" data-vopt-preset="${escapeHtml(pr.id)}">${escapeHtml(pr.label)}</button>`
        ).join('')}
        <button type="button" class="kite-btn soft sm" id="${p}-vopt-autopocket" title="Fit clipping slab tightly around binding pocket">Auto Pocket</button>
        <button type="button" class="kite-btn sm" id="${p}-vopt-reset">Reset</button>
      </div>

      <div class="kite-vopt-section">
        <div class="kite-vopt-row-head">
          <span class="kite-mini-label" style="margin:0;">Projection</span>
          <div class="kite-chip-row compact" role="group" aria-label="Camera Projection">
            ${CAMERA_PROJECTION_OPTIONS.map(
              (o) =>
                `<button type="button" class="kite-chip sm${o.id === vo.projection ? ' active' : ''}" data-vopt-proj="${escapeHtml(o.id)}">${escapeHtml(o.id === 'perspective' ? 'Perspective' : 'Ortho')}</button>`
            ).join('')}
          </div>
        </div>
        <div class="kite-field" id="${p}-vopt-fov-row" style="margin-top:6px;display:${vo.projection === 'orthographic' ? 'none' : 'grid'};">
          <label for="${p}-vopt-fov">Field of View (<span id="${p}-vopt-fov-val">${Math.round(vo.fovDeg)}°</span>)</label>
          <input id="${p}-vopt-fov" class="kite-range" type="range" min="10" max="120" step="1" value="${Math.round(vo.fovDeg)}" />
        </div>
        <div class="kite-field" id="${p}-vopt-ortho-row" style="margin-top:6px;display:${vo.projection === 'orthographic' ? 'grid' : 'none'};">
          <label for="${p}-vopt-ortho">Ortho Height (<span id="${p}-vopt-ortho-val">${vo.orthoScale.toFixed(1)} Å</span>)</label>
          <input id="${p}-vopt-ortho" class="kite-range" type="range" min="6" max="240" step="1" value="${vo.orthoScale.toFixed(1)}" />
        </div>
      </div>

      <div class="kite-vopt-section">
        <div class="kite-vopt-row-head">
          <label class="kite-check-label">
            <input id="${p}-vopt-slab-enabled" type="checkbox" ${vo.slabEnabled ? 'checked' : ''} />
            <span>Near / Far Clipping Slab</span>
          </label>
          <label class="kite-check-label">
            <input id="${p}-vopt-slab-lock" type="checkbox" ${vo.slabLockThickness ? 'checked' : ''} />
            <span>Lock CT</span>
          </label>
        </div>
        <div class="kite-tune-grid" style="margin-top:6px;">
          <div class="kite-field">
            <label for="${p}-vopt-slab-near">Near (<span id="${p}-vopt-slab-near-val">${vo.slabNearOffset.toFixed(1)} Å</span>)</label>
            <input id="${p}-vopt-slab-near" class="kite-range" type="range" min="-120" max="120" step="0.5" value="${vo.slabNearOffset}" />
          </div>
          <div class="kite-field">
            <label for="${p}-vopt-slab-far">Far (<span id="${p}-vopt-slab-far-val">${vo.slabFarOffset.toFixed(1)} Å</span>)</label>
            <input id="${p}-vopt-slab-far" class="kite-range" type="range" min="-120" max="120" step="0.5" value="${vo.slabFarOffset}" />
          </div>
          <div class="kite-field span-2">
            <label for="${p}-vopt-slab-center">Tomography Slide Center (<span id="${p}-vopt-slab-center-val">${((vo.slabNearOffset + vo.slabFarOffset) * 0.5).toFixed(1)} Å</span>)</label>
            <input id="${p}-vopt-slab-center" class="kite-range" type="range" min="-120" max="120" step="0.5" value="${((vo.slabNearOffset + vo.slabFarOffset) * 0.5).toFixed(1)}" />
          </div>
        </div>
      </div>

      <div class="kite-vopt-section">
        <div class="kite-vopt-row-head">
          <label class="kite-check-label">
            <input id="${p}-vopt-fog-enabled" type="checkbox" ${vo.fogEnabled ? 'checked' : ''} />
            <span>Front + Back Depth Fog</span>
          </label>
          <label class="kite-check-label">
            <input id="${p}-vopt-dof-enabled" type="checkbox" ${vo.dofEnabled ? 'checked' : ''} />
            <span>Optical DoF</span>
          </label>
        </div>
        <div class="kite-tune-grid" style="margin-top:6px;">
          <div class="kite-field">
            <label for="${p}-vopt-fog-front">Front Fog (<span id="${p}-vopt-fog-front-val">${Math.round(vo.fogFrontIntensity * 100)}%</span>)</label>
            <input id="${p}-vopt-fog-front" class="kite-range" type="range" min="0" max="100" step="5" value="${Math.round(vo.fogFrontIntensity * 100)}" />
          </div>
          <div class="kite-field">
            <label for="${p}-vopt-fog-back">Back Fog (<span id="${p}-vopt-fog-back-val">${Math.round(vo.fogBackIntensity * 100)}%</span>)</label>
            <input id="${p}-vopt-fog-back" class="kite-range" type="range" min="0" max="100" step="5" value="${Math.round(vo.fogBackIntensity * 100)}" />
          </div>
          <div class="kite-field">
            <label for="${p}-vopt-fog-clear">Clear Band (<span id="${p}-vopt-fog-clear-val">±${vo.fogClearHalfWidth.toFixed(1)} Å</span>)</label>
            <input id="${p}-vopt-fog-clear" class="kite-range" type="range" min="1" max="40" step="0.5" value="${vo.fogClearHalfWidth}" />
          </div>
          <div class="kite-field">
            <label for="${p}-vopt-focus-offset">Focus Offset (<span id="${p}-vopt-focus-offset-val">${vo.focusOffset >= 0 ? '+' : ''}${vo.focusOffset.toFixed(1)} Å</span>)</label>
            <input id="${p}-vopt-focus-offset" class="kite-range" type="range" min="-60" max="60" step="0.5" value="${vo.focusOffset}" />
          </div>
          <div class="kite-field span-2">
            <label for="${p}-vopt-dof-fstop">Aperture f-Stop (<span id="${p}-vopt-dof-fstop-val">f/${vo.dofFStop.toFixed(1)}</span>)</label>
            <input id="${p}-vopt-dof-fstop" class="kite-range" type="range" min="0.7" max="16" step="0.1" value="${vo.dofFStop}" />
          </div>
        </div>
      </div>

      <div class="kite-vopt-section">
        <div class="kite-prep-grid">
          <div class="kite-field span-2">
            <label for="${p}-vopt-slice-mode">Capped Cross-Section Slice</label>
            <select id="${p}-vopt-slice-mode" class="kite-select-sm">
              ${SLICE_MODE_OPTIONS.map(
                (m) =>
                  `<option value="${escapeHtml(m.id)}" ${m.id === vo.sliceMode ? 'selected' : ''}>${escapeHtml(m.label)}</option>`
              ).join('')}
            </select>
          </div>
          <div class="kite-field">
            <label for="${p}-vopt-slice-offset">Slice Offset (<span id="${p}-vopt-slice-offset-val">${vo.sliceOffset.toFixed(1)} Å</span>)</label>
            <input id="${p}-vopt-slice-offset" class="kite-range" type="range" min="-50" max="50" step="0.5" value="${vo.sliceOffset}" />
          </div>
          <div class="kite-field">
            <label for="${p}-vopt-slice-thick">Slab / Radius (<span id="${p}-vopt-slice-thick-val">${vo.sliceThickness.toFixed(1)} Å</span>)</label>
            <input id="${p}-vopt-slice-thick" class="kite-range" type="range" min="2" max="60" step="0.5" value="${vo.sliceThickness}" />
          </div>
        </div>
        <div class="kite-check-row" style="margin-top:6px;justify-content:space-between;">
          <label class="kite-check-label">
            <input id="${p}-vopt-slice-invert" type="checkbox" ${vo.sliceInvert ? 'checked' : ''} />
            <span>Invert Cut</span>
          </label>
          <label class="kite-check-label">
            <input id="${p}-vopt-slice-atoms" type="checkbox" ${vo.sliceAffectAtoms ? 'checked' : ''} />
            <span>Slice Atoms &amp; Ribbon</span>
          </label>
        </div>
      </div>
    </section>
  `;
}

/**
 * Binds all View, Slice & Depth Fog controls for a given panel prefix (`analyze` or `studio`).
 */
export function createViewOpticsPanelController({
  mount,
  prefix,
  getOptics,
  onPatchOptics,
  onAutoPocketSlab,
  onToggleSideView,
}) {
  const q = (id) => mount.querySelector(`#${prefix}-${id}`);
  const card = q('view-optics-card');
  if (!card) {
    return { sync() {}, setSideViewActive() {}, bind() {} };
  }

  const els = {
    badge: q('vopt-badge'),
    sideViewBtn: q('vopt-sideview-btn'),
    autoPocket: q('vopt-autopocket'),
    reset: q('vopt-reset'),
    fovRow: q('vopt-fov-row'),
    orthoRow: q('vopt-ortho-row'),
    fov: q('vopt-fov'),
    fovVal: q('vopt-fov-val'),
    ortho: q('vopt-ortho'),
    orthoVal: q('vopt-ortho-val'),
    slabEnabled: q('vopt-slab-enabled'),
    slabLock: q('vopt-slab-lock'),
    slabNear: q('vopt-slab-near'),
    slabNearVal: q('vopt-slab-near-val'),
    slabFar: q('vopt-slab-far'),
    slabFarVal: q('vopt-slab-far-val'),
    slabCenter: q('vopt-slab-center'),
    slabCenterVal: q('vopt-slab-center-val'),
    fogEnabled: q('vopt-fog-enabled'),
    dofEnabled: q('vopt-dof-enabled'),
    fogFront: q('vopt-fog-front'),
    fogFrontVal: q('vopt-fog-front-val'),
    fogBack: q('vopt-fog-back'),
    fogBackVal: q('vopt-fog-back-val'),
    fogClear: q('vopt-fog-clear'),
    fogClearVal: q('vopt-fog-clear-val'),
    focusOffset: q('vopt-focus-offset'),
    focusOffsetVal: q('vopt-focus-offset-val'),
    dofFstop: q('vopt-dof-fstop'),
    dofFstopVal: q('vopt-dof-fstop-val'),
    sliceMode: q('vopt-slice-mode'),
    sliceOffset: q('vopt-slice-offset'),
    sliceOffsetVal: q('vopt-slice-offset-val'),
    sliceThick: q('vopt-slice-thick'),
    sliceThickVal: q('vopt-slice-thick-val'),
    sliceInvert: q('vopt-slice-invert'),
    sliceAtoms: q('vopt-slice-atoms'),
  };

  function sync(rawVo) {
    const vo = normalizeViewOptics(rawVo);
    const activeCount =
      (vo.slabEnabled ? 1 : 0) +
      (vo.fogEnabled ? 1 : 0) +
      (vo.sliceMode !== 'none' ? 1 : 0) +
      (vo.dofEnabled ? 1 : 0) +
      (vo.projection === 'orthographic' ? 1 : 0);
    if (els.badge) {
      els.badge.textContent = activeCount > 0 ? `${activeCount} active` : 'Full';
      els.badge.className = activeCount > 0 ? 'kite-badge accent' : 'kite-badge';
    }

    card.querySelectorAll('[data-vopt-proj]').forEach((btn) => {
      const act = btn.dataset.voptProj === vo.projection;
      btn.classList.toggle('active', act);
      btn.setAttribute('aria-pressed', act ? 'true' : 'false');
    });

    const isOrtho = vo.projection === 'orthographic';
    if (els.fovRow) els.fovRow.style.display = isOrtho ? 'none' : 'grid';
    if (els.orthoRow) els.orthoRow.style.display = isOrtho ? 'grid' : 'none';
    if (els.fov) els.fov.value = String(Math.round(vo.fovDeg));
    if (els.fovVal) els.fovVal.textContent = `${Math.round(vo.fovDeg)}°`;
    if (els.ortho) els.ortho.value = vo.orthoScale.toFixed(1);
    if (els.orthoVal) els.orthoVal.textContent = `${vo.orthoScale.toFixed(1)} Å`;

    if (els.slabEnabled) els.slabEnabled.checked = Boolean(vo.slabEnabled);
    if (els.slabLock) els.slabLock.checked = Boolean(vo.slabLockThickness);
    if (els.slabNear) els.slabNear.value = String(vo.slabNearOffset);
    if (els.slabNearVal) els.slabNearVal.textContent = `${vo.slabNearOffset >= 0 ? '+' : ''}${vo.slabNearOffset.toFixed(1)} Å`;
    if (els.slabFar) els.slabFar.value = String(vo.slabFarOffset);
    if (els.slabFarVal) els.slabFarVal.textContent = `${vo.slabFarOffset >= 0 ? '+' : ''}${vo.slabFarOffset.toFixed(1)} Å`;
    const center = (vo.slabNearOffset + vo.slabFarOffset) * 0.5;
    if (els.slabCenter) els.slabCenter.value = String(center);
    if (els.slabCenterVal) els.slabCenterVal.textContent = `${center >= 0 ? '+' : ''}${center.toFixed(1)} Å`;

    if (els.fogEnabled) els.fogEnabled.checked = Boolean(vo.fogEnabled);
    if (els.dofEnabled) {
      els.dofEnabled.checked = Boolean(vo.dofEnabled && !isOrtho);
      els.dofEnabled.disabled = isOrtho;
    }
    if (els.fogFront) els.fogFront.value = String(Math.round(vo.fogFrontIntensity * 100));
    if (els.fogFrontVal) els.fogFrontVal.textContent = `${Math.round(vo.fogFrontIntensity * 100)}%`;
    if (els.fogBack) els.fogBack.value = String(Math.round(vo.fogBackIntensity * 100));
    if (els.fogBackVal) els.fogBackVal.textContent = `${Math.round(vo.fogBackIntensity * 100)}%`;
    if (els.fogClear) els.fogClear.value = String(vo.fogClearHalfWidth);
    if (els.fogClearVal) els.fogClearVal.textContent = `±${vo.fogClearHalfWidth.toFixed(1)} Å`;
    if (els.focusOffset) els.focusOffset.value = String(vo.focusOffset);
    if (els.focusOffsetVal) els.focusOffsetVal.textContent = `${vo.focusOffset >= 0 ? '+' : ''}${vo.focusOffset.toFixed(1)} Å`;
    if (els.dofFstop) {
      els.dofFstop.value = vo.dofFStop.toFixed(1);
      els.dofFstop.disabled = !vo.dofEnabled || isOrtho;
    }
    if (els.dofFstopVal) els.dofFstopVal.textContent = `f/${vo.dofFStop.toFixed(1)}`;

    if (els.sliceMode) els.sliceMode.value = vo.sliceMode;
    if (els.sliceOffset) els.sliceOffset.value = String(vo.sliceOffset);
    if (els.sliceOffsetVal) els.sliceOffsetVal.textContent = `${vo.sliceOffset >= 0 ? '+' : ''}${vo.sliceOffset.toFixed(1)} Å`;
    if (els.sliceThick) {
      els.sliceThick.value = String(vo.sliceThickness);
      els.sliceThick.disabled = vo.sliceMode !== 'view-slab' && vo.sliceMode !== 'pocket-sphere';
    }
    if (els.sliceThickVal) els.sliceThickVal.textContent = `${vo.sliceThickness.toFixed(1)} Å`;
    if (els.sliceInvert) els.sliceInvert.checked = Boolean(vo.sliceInvert);
    if (els.sliceAtoms) els.sliceAtoms.checked = Boolean(vo.sliceAffectAtoms);
  }

  function setSideViewActive(active) {
    if (els.sideViewBtn) {
      els.sideViewBtn.classList.toggle('active', Boolean(active));
      els.sideViewBtn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
  }

  function bind() {
    els.sideViewBtn?.addEventListener('click', () => {
      onToggleSideView?.();
    });
    els.autoPocket?.addEventListener('click', () => {
      onAutoPocketSlab?.();
    });
    els.reset?.addEventListener('click', () => {
      onPatchOptics(createDefaultViewOptics(), { replace: true });
    });

    card.querySelectorAll('[data-vopt-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const preset = VIEW_OPTICS_PRESETS.find((x) => x.id === btn.dataset.voptPreset);
        if (preset) onPatchOptics(preset.patch);
      });
    });

    card.querySelectorAll('[data-vopt-proj]').forEach((btn) => {
      btn.addEventListener('click', () => {
        onPatchOptics({ projection: btn.dataset.voptProj });
      });
    });

    els.fov?.addEventListener('input', () => {
      onPatchOptics({ fovDeg: Number(els.fov.value) });
    });
    els.ortho?.addEventListener('input', () => {
      onPatchOptics({ orthoScale: Number(els.ortho.value) });
    });

    els.slabEnabled?.addEventListener('change', () => {
      onPatchOptics({ slabEnabled: Boolean(els.slabEnabled.checked) });
    });
    els.slabLock?.addEventListener('change', () => {
      onPatchOptics({ slabLockThickness: Boolean(els.slabLock.checked) });
    });

    els.slabNear?.addEventListener('input', () => {
      const vo = normalizeViewOptics(getOptics());
      const nextNear = Number(els.slabNear.value);
      if (vo.slabLockThickness) {
        const thick = Math.max(1.5, vo.slabFarOffset - vo.slabNearOffset);
        onPatchOptics({
          slabEnabled: true,
          slabNearOffset: nextNear,
          slabFarOffset: Math.min(180, nextNear + thick),
        });
      } else {
        onPatchOptics({
          slabEnabled: true,
          slabNearOffset: nextNear,
          slabFarOffset: Math.max(vo.slabFarOffset, nextNear + 1.5),
        });
      }
    });

    els.slabFar?.addEventListener('input', () => {
      const vo = normalizeViewOptics(getOptics());
      const nextFar = Number(els.slabFar.value);
      if (vo.slabLockThickness) {
        const thick = Math.max(1.5, vo.slabFarOffset - vo.slabNearOffset);
        onPatchOptics({
          slabEnabled: true,
          slabNearOffset: Math.max(-180, nextFar - thick),
          slabFarOffset: nextFar,
        });
      } else {
        onPatchOptics({
          slabEnabled: true,
          slabNearOffset: Math.min(vo.slabNearOffset, nextFar - 1.5),
          slabFarOffset: nextFar,
        });
      }
    });

    els.slabCenter?.addEventListener('input', () => {
      const vo = normalizeViewOptics(getOptics());
      const half = Math.max(0.75, (vo.slabFarOffset - vo.slabNearOffset) * 0.5);
      const center = Number(els.slabCenter.value);
      onPatchOptics({
        slabEnabled: true,
        slabNearOffset: Math.max(-180, center - half),
        slabFarOffset: Math.min(180, center + half),
      });
    });

    els.fogEnabled?.addEventListener('change', () => {
      onPatchOptics({ fogEnabled: Boolean(els.fogEnabled.checked) });
    });
    els.dofEnabled?.addEventListener('change', () => {
      onPatchOptics({ dofEnabled: Boolean(els.dofEnabled.checked) });
    });
    els.fogFront?.addEventListener('input', () => {
      onPatchOptics({ fogEnabled: true, fogFrontIntensity: Number(els.fogFront.value) / 100 });
    });
    els.fogBack?.addEventListener('input', () => {
      onPatchOptics({ fogEnabled: true, fogBackIntensity: Number(els.fogBack.value) / 100 });
    });
    els.fogClear?.addEventListener('input', () => {
      onPatchOptics({ fogClearHalfWidth: Number(els.fogClear.value) });
    });
    els.focusOffset?.addEventListener('input', () => {
      onPatchOptics({ focusOffset: Number(els.focusOffset.value) });
    });
    els.dofFstop?.addEventListener('input', () => {
      onPatchOptics({ dofEnabled: true, dofFStop: Number(els.dofFstop.value) });
    });

    els.sliceMode?.addEventListener('change', () => {
      onPatchOptics({ sliceMode: els.sliceMode.value });
    });
    els.sliceOffset?.addEventListener('input', () => {
      onPatchOptics({ sliceOffset: Number(els.sliceOffset.value) });
    });
    els.sliceThick?.addEventListener('input', () => {
      onPatchOptics({ sliceThickness: Number(els.sliceThick.value) });
    });
    els.sliceInvert?.addEventListener('change', () => {
      onPatchOptics({ sliceInvert: Boolean(els.sliceInvert.checked) });
    });
    els.sliceAtoms?.addEventListener('change', () => {
      onPatchOptics({ sliceAffectAtoms: Boolean(els.sliceAtoms.checked) });
    });
  }

  return { sync, setSideViewActive, bind };
}
