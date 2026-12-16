import {
  RESIDUE_HIGHLIGHT_PALETTE,
  normalizeResidueKey,
  normalizeResidueOverrides,
} from '@kite-studio/scene';

export function renderResidueSelectionCardHtml({ escapeHtml } = {}) {
  const esc = typeof escapeHtml === 'function' ? escapeHtml : (v) => String(v ?? '');
  return `
    <section class="kite-card" id="residue-selection-card">
      <div class="kite-card-header">
        <span class="kite-card-title">Residue Selection &amp; Actions</span>
        <div class="kite-header-actions">
          <span class="kite-badge" id="res-sel-count-badge">0 selected</span>
          <button
            type="button"
            class="kite-chip sm active"
            id="btn-res-multi-toggle"
            aria-pressed="true"
            title="Keep clicked residues selected so you can build multi-residue selections across clicks (Shift+Click for range)"
          >Multi-Select</button>
        </div>
      </div>

      <div class="kite-chip-row compact" id="res-quick-select-row">
        <button type="button" class="kite-chip sm" id="btn-res-quick-pocket" title="Select all residues within 5 Å binding pocket">Pocket 5Å</button>
        <button type="button" class="kite-chip sm" id="btn-res-quick-contacts" title="Select all residues currently forming receptor–ligand interactions">Contacts</button>
        <button type="button" class="kite-chip sm" id="btn-res-quick-chain" title="Select active chain residues">Chain</button>
        <button type="button" class="kite-chip sm" id="btn-res-quick-invert" title="Invert current selection across polymer residues">Invert</button>
        <button type="button" class="kite-chip sm" id="btn-res-quick-clear" title="Clear persistent selection">Clear</button>
      </div>

      <div class="kite-res-chips-tray" id="res-sel-chips-tray" aria-label="Selected residues">
        <span class="kite-hint" style="margin:0;">Click residues in 3D or the Sequence Strip to keep them selected.</span>
      </div>

      <div class="kite-res-actions-grid">
        <button type="button" class="kite-btn sm soft" id="btn-res-hide" disabled title="Hide selected residues from Cartoon, Surface, and Pocket Sticks">Hide Selected</button>
        <button type="button" class="kite-btn sm soft" id="btn-res-show" disabled title="Restore selected residues if hidden">Show Selected</button>
        <button type="button" class="kite-btn sm soft" id="btn-res-isolate" disabled title="Hide all other polymer residues (keep selected residues + ligand)">Isolate (+Ligand)</button>
        <button type="button" class="kite-btn sm" id="btn-res-show-all" disabled title="Unhide all currently hidden residues">Show All (0)</button>

        <button type="button" class="kite-btn sm" id="btn-res-sticks-on" disabled title="Display atomistic sticks for selected residues (works outside 5 Å)">Show Sticks</button>
        <button type="button" class="kite-btn sm" id="btn-res-sticks-off" disabled title="Hide sticks for selected pocket residues">Hide Sticks</button>
        <button type="button" class="kite-btn sm" id="btn-res-pin-label" disabled title="Pin 3D residue labels onto selected residues">Pin Label</button>
        <button type="button" class="kite-btn sm" id="btn-res-focus" disabled title="Focus Mol* camera onto selected residues">Focus</button>
      </div>

      <div class="kite-res-color-row">
        <span class="kite-mini-label" style="margin:0;">Color</span>
        <div class="kite-res-swatches" role="group" aria-label="Residue Highlight Swatches">
          ${RESIDUE_HIGHLIGHT_PALETTE.map(
            (sw) =>
              `<button type="button" class="kite-res-swatch-btn" data-res-color-swatch="${esc(sw.hex)}" style="background:${esc(sw.hex)}" title="${esc(sw.label)} (${esc(sw.hex)})" aria-label="Color selected residues ${esc(sw.label)}"></button>`
          ).join('')}
        </div>
        <input type="color" id="input-res-custom-color" class="kite-color-swatch" value="#0ea5e9" title="Custom highlight color for selected residues" aria-label="Custom residue color" />
        <button type="button" class="kite-btn sm" id="btn-res-color-reset" disabled title="Clear custom color on selected residues">Reset Color</button>
        <button type="button" class="kite-btn sm" id="btn-res-reset-all" disabled title="Clear all hidden, stick, and color residue overrides">Reset All</button>
      </div>
    </section>
  `;
}

export function createResidueSelectionController({
  mount,
  escapeHtml,
  getResidueMeta,
  getSelectedKeys,
  getOverrides,
  getMultiSelect,
  onSetMultiSelect,
  onQuickSelect,
  onDeselectKey,
  onOverrideAction,
  onPinLabels,
  onFocusSelected,
} = {}) {
  const esc = typeof escapeHtml === 'function' ? escapeHtml : (v) => String(v ?? '');
  const countBadge = mount.querySelector('#res-sel-count-badge');
  const btnMulti = mount.querySelector('#btn-res-multi-toggle');
  const chipsTray = mount.querySelector('#res-sel-chips-tray');

  const btnQuickPocket = mount.querySelector('#btn-res-quick-pocket');
  const btnQuickContacts = mount.querySelector('#btn-res-quick-contacts');
  const btnQuickChain = mount.querySelector('#btn-res-quick-chain');
  const btnQuickInvert = mount.querySelector('#btn-res-quick-invert');
  const btnQuickClear = mount.querySelector('#btn-res-quick-clear');

  const btnHide = mount.querySelector('#btn-res-hide');
  const btnShow = mount.querySelector('#btn-res-show');
  const btnIsolate = mount.querySelector('#btn-res-isolate');
  const btnShowAll = mount.querySelector('#btn-res-show-all');
  const btnSticksOn = mount.querySelector('#btn-res-sticks-on');
  const btnSticksOff = mount.querySelector('#btn-res-sticks-off');
  const btnPinLabel = mount.querySelector('#btn-res-pin-label');
  const btnFocus = mount.querySelector('#btn-res-focus');
  const inputColor = mount.querySelector('#input-res-custom-color');
  const btnColorReset = mount.querySelector('#btn-res-color-reset');
  const btnResetAll = mount.querySelector('#btn-res-reset-all');
  const swatchBtns = [...mount.querySelectorAll('[data-res-color-swatch]')];

  function sync() {
    const selected = Array.isArray(getSelectedKeys?.()) ? getSelectedKeys() : [];
    const ro = normalizeResidueOverrides(getOverrides?.());
    const isMulti = getMultiSelect ? Boolean(getMultiSelect()) : true;

    const hiddenSet = new Set(ro.hidden);
    const sticksSet = new Set(ro.sticks);
    const colorMap = ro.colors || {};
    const hasSel = selected.length > 0;
    const totalOverrides =
      ro.hidden.length + ro.sticks.length + ro.hiddenSticks.length + Object.keys(colorMap).length;

    if (countBadge) {
      countBadge.textContent = `${selected.length} selected`;
      countBadge.className = `kite-badge ${hasSel ? 'ok' : ''}`;
    }
    if (btnMulti) {
      btnMulti.classList.toggle('active', isMulti);
      btnMulti.setAttribute('aria-pressed', String(isMulti));
    }

    for (const btn of [btnHide, btnShow, btnIsolate, btnSticksOn, btnSticksOff, btnPinLabel, btnFocus, btnColorReset]) {
      if (btn) btn.disabled = !hasSel;
    }
    if (inputColor) inputColor.disabled = !hasSel;
    for (const sw of swatchBtns) {
      sw.disabled = !hasSel;
    }
    if (btnQuickClear) btnQuickClear.disabled = !hasSel;
    if (btnShowAll) {
      btnShowAll.textContent = `Show All (${ro.hidden.length})`;
      btnShowAll.disabled = ro.hidden.length === 0;
    }
    if (btnResetAll) {
      btnResetAll.disabled = totalOverrides === 0;
    }

    if (!chipsTray) return;
    if (!hasSel) {
      chipsTray.innerHTML =
        '<span class="kite-hint" style="margin:0;">Click residues in 3D or the Sequence Strip to keep them selected.</span>';
      return;
    }

    const MAX_VISIBLE = 24;
    const visibleKeys = selected.slice(0, MAX_VISIBLE);
    const extraCount = selected.length - visibleKeys.length;
    const parts = visibleKeys.map((rawKey) => {
      const k = normalizeResidueKey(rawKey) || String(rawKey);
      const meta = getResidueMeta?.(k);
      const shortLabel = meta
        ? `${meta.chain}:${meta.res_name}${meta.res_seq}`
        : k;
      const isHidden = hiddenSet.has(k);
      const isSticks = sticksSet.has(k);
      const colHex = colorMap[k] || '';
      const dotStyle = colHex
        ? `background:${esc(colHex)};`
        : isHidden
          ? 'background:#94a3b8;'
          : isSticks
            ? 'background:#0284c7;'
            : '';
      const dotHtml = dotStyle ? `<i class="kite-res-chip-dot" style="${dotStyle}"></i>` : '';
      return `<span class="kite-res-chip${isHidden ? ' is-hidden' : ''}" data-sel-chip="${esc(k)}">${dotHtml}<span>${esc(shortLabel)}</span><button type="button" class="kite-res-chip-x" data-deselect-key="${esc(k)}" aria-label="Remove ${esc(shortLabel)}" title="Deselect ${esc(shortLabel)}">&times;</button></span>`;
    });
    if (extraCount > 0) {
      parts.push(`<span class="kite-mono-meta">+${extraCount} more</span>`);
    }
    chipsTray.innerHTML = parts.join('');
    chipsTray.querySelectorAll('[data-deselect-key]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        ev.stopPropagation?.();
        const k = btn.dataset.deselectKey;
        if (k) onDeselectKey?.(k);
      });
    });
  }

  function bind() {
    btnMulti?.addEventListener('click', () => {
      const cur = getMultiSelect ? Boolean(getMultiSelect()) : true;
      onSetMultiSelect?.(!cur);
      sync();
    });
    btnQuickPocket?.addEventListener('click', () => onQuickSelect?.('pocket'));
    btnQuickContacts?.addEventListener('click', () => onQuickSelect?.('contacts'));
    btnQuickChain?.addEventListener('click', () => onQuickSelect?.('chain'));
    btnQuickInvert?.addEventListener('click', () => onQuickSelect?.('invert'));
    btnQuickClear?.addEventListener('click', () => onQuickSelect?.('clear'));

    btnHide?.addEventListener('click', () => onOverrideAction?.({ type: 'hide', keys: getSelectedKeys?.() || [] }));
    btnShow?.addEventListener('click', () => onOverrideAction?.({ type: 'show', keys: getSelectedKeys?.() || [] }));
    btnIsolate?.addEventListener('click', () => onOverrideAction?.({ type: 'isolate', keys: getSelectedKeys?.() || [] }));
    btnShowAll?.addEventListener('click', () => onOverrideAction?.({ type: 'show-all' }));
    btnSticksOn?.addEventListener('click', () => onOverrideAction?.({ type: 'sticks-on', keys: getSelectedKeys?.() || [] }));
    btnSticksOff?.addEventListener('click', () => onOverrideAction?.({ type: 'sticks-off', keys: getSelectedKeys?.() || [] }));
    btnPinLabel?.addEventListener('click', () => onPinLabels?.(getSelectedKeys?.() || []));
    btnFocus?.addEventListener('click', () => onFocusSelected?.(getSelectedKeys?.() || []));

    for (const sw of swatchBtns) {
      sw.addEventListener('click', () => {
        const hex = sw.dataset.resColorSwatch;
        if (hex) {
          if (inputColor) inputColor.value = hex;
          onOverrideAction?.({ type: 'color', keys: getSelectedKeys?.() || [], color: hex });
        }
      });
    }
    inputColor?.addEventListener('change', () => {
      onOverrideAction?.({ type: 'color', keys: getSelectedKeys?.() || [], color: inputColor.value });
    });
    btnColorReset?.addEventListener('click', () => {
      onOverrideAction?.({ type: 'color-reset', keys: getSelectedKeys?.() || [] });
    });
    btnResetAll?.addEventListener('click', () => {
      onOverrideAction?.({ type: 'reset-all' });
    });
    sync();
  }

  return { bind, sync };
}
