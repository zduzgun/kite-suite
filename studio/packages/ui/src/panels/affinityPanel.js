export function renderTierCapabilitiesHtml() {
  return `<div class="kite-tier-row" id="dock-tier-badges" style="display:none;margin-bottom:6px;"></div>`;
}

export function renderAffinityConfigHtml() {
  return `
    <details id="dock-affinity-details" class="kite-details">
      <summary>
        <span>Boltz-2 GPU Affinity</span>
        <span class="kite-badge" id="dock-affinity-badge">Off</span>
      </summary>
      <div class="kite-affinity-panel">
        <label class="kite-check-label" style="margin-bottom:6px;">
          <input id="dock-affinity-enabled" type="checkbox" />
          <span>Enable Boltz-2 GPU Affinity scoring (<code>--affinity</code>)</span>
        </label>
        <div class="kite-prep-grid" style="margin-bottom:6px;">
          <div class="kite-field">
            <label for="dock-affinity-mode">Affinity Mode</label>
            <select id="dock-affinity-mode" class="kite-select-sm">
              <option value="hybrid" selected>Hybrid (2.0 Å Basin)</option>
              <option value="standard">Standard Fixed-Pose</option>
            </select>
          </div>
          <div class="kite-field">
            <label for="dock-affinity-top-k">Affinity Top-K</label>
            <input id="dock-affinity-top-k" class="kite-text-input mono" type="text" value="3" title="Integer 1..500 or 'all'" />
          </div>
          <div class="kite-field" style="grid-column:1 / -1;">
            <label for="dock-affinity-msa-mode">MSA Policy</label>
            <select id="dock-affinity-msa-mode" class="kite-select-sm">
              <option value="query_only" selected>Single-Seq (Offline)</option>
              <option value="local_a3m">Local .a3m / .a3m.gz</option>
              <option value="auto_mmseqs2">Auto MMseqs2 (ColabFold API)</option>
            </select>
          </div>
        </div>
        <div class="kite-net-warn-badge" id="dock-affinity-msa-network-warn" style="display:none;margin-bottom:6px;">
          Requires external ColabFold MMseqs2 network lookup during GPU scoring.
        </div>
        <div id="dock-affinity-a3m-row" style="display:none;margin-bottom:6px;">
          <div class="kite-field">
            <label for="dock-affinity-msa-path">Local .a3m Path (optional CHAIN:path, comma-separated)</label>
            <div style="display:flex;gap:4px;align-items:center;">
              <input id="dock-affinity-msa-path" class="kite-text-input mono" style="flex:1;min-width:0;" type="text" placeholder="e.g. A:C:\\msa\\chain_a.a3m" />
              <button id="btn-browse-msa-a3m" class="kite-btn sm" type="button">Browse</button>
              <button id="btn-upload-msa-a3m" class="kite-btn sm" type="button">Upload</button>
              <input id="input-msa-a3m-file" type="file" accept=".a3m,.a3m.gz,.gz" multiple style="display:none" />
            </div>
          </div>
          <div class="kite-mono-meta" id="dock-affinity-msa-files-badge">0 inline .a3m file(s) staged</div>
        </div>
        <div class="kite-check-row" style="justify-content:space-between;flex-wrap:wrap;gap:6px;">
          <label class="kite-check-label">
            <input id="dock-affinity-ignore-hetatm" type="checkbox" />
            <span>Ignore HETATM</span>
          </label>
          <label class="kite-check-label">
            <input id="dock-affinity-no-augment" type="checkbox" />
            <span>No Augment</span>
          </label>
        </div>
      </div>
    </details>
  `;
}

export function renderDockingAffinityResultsHtml() {
  return `
    <div class="kite-boltz2-bar" id="dock-boltz2-bar" style="display:none;">
      <div class="kite-boltz2-summary" id="dock-boltz2-summary" style="display:none;"></div>
      <div class="kite-action-row" style="margin-top:6px;">
        <button id="btn-dock-boltz2-rescore" class="kite-btn soft sm" type="button" disabled>
          Rescore with Boltz-2 Affinity
        </button>
        <button id="btn-open-pose-compare" class="kite-btn sm" type="button" disabled>
          Compare Poses &amp; IFP
        </button>
      </div>
    </div>
  `;
}

export function bindAffinityPanel({
  mount,
  escapeHtml,
  onPickBinaryFile,
  onRunApexRescore,
  onOpenPoseComparison,
  onAffinityChange,
}) {
  const tierBadgesEl = mount.querySelector('#dock-tier-badges');
  const detailsEl = mount.querySelector('#dock-affinity-details');
  const badgeEl = mount.querySelector('#dock-affinity-badge');
  const enabledChk = mount.querySelector('#dock-affinity-enabled');
  const modeSelect = mount.querySelector('#dock-affinity-mode');
  const topKInput = mount.querySelector('#dock-affinity-top-k');
  const msaModeSelect = mount.querySelector('#dock-affinity-msa-mode');
  const netWarnEl = mount.querySelector('#dock-affinity-msa-network-warn');
  const a3mRowEl = mount.querySelector('#dock-affinity-a3m-row');
  const msaPathInput = mount.querySelector('#dock-affinity-msa-path');
  const btnBrowseMsa = mount.querySelector('#btn-browse-msa-a3m');
  const btnUploadMsa = mount.querySelector('#btn-upload-msa-a3m');
  const inputMsaFile = mount.querySelector('#input-msa-a3m-file');
  const msaFilesBadge = mount.querySelector('#dock-affinity-msa-files-badge');
  const ignoreHetatmChk = mount.querySelector('#dock-affinity-ignore-hetatm');
  const noAugmentChk = mount.querySelector('#dock-affinity-no-augment');

  const boltz2BarEl = mount.querySelector('#dock-boltz2-bar');
  const boltz2SummaryEl = mount.querySelector('#dock-boltz2-summary');
  const btnBoltz2Rescore = mount.querySelector('#btn-dock-boltz2-rescore');
  const btnOpenPoseCompare = mount.querySelector('#btn-open-pose-compare');

  let stagedMsaFiles = [];
  let userTouchedAffinity = false;
  let lastCaps = null;

  function parseTopK(raw) {
    const s = String(raw ?? '').trim().toLowerCase();
    if (!s || s === 'all') return null;
    const n = Number(s);
    return Number.isFinite(n) ? Math.trunc(n) : 3;
  }

  function parseMsaPaths(raw) {
    return String(raw ?? '')
      .split(/[,\n]+/)
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function syncAffinityControls() {
    const enabled = Boolean(enabledChk?.checked);
    const mode = modeSelect?.value === 'standard' ? 'standard' : 'hybrid';
    const msaMode = msaModeSelect?.value || 'query_only';

    if (badgeEl) {
      if (enabled) {
        badgeEl.textContent = mode === 'standard' ? 'Standard' : 'Hybrid · Ready';
        badgeEl.className = 'kite-badge ok';
      } else {
        badgeEl.textContent = 'Off';
        badgeEl.className = 'kite-badge';
      }
    }
    if (netWarnEl) {
      netWarnEl.style.display = msaMode === 'auto_mmseqs2' ? 'block' : 'none';
    }
    if (a3mRowEl) {
      a3mRowEl.style.display = msaMode === 'local_a3m' ? 'block' : 'none';
    }
    if (msaFilesBadge) {
      msaFilesBadge.textContent =
        stagedMsaFiles.length > 0
          ? `${stagedMsaFiles.length} inline .a3m staged (${stagedMsaFiles.map((f) => f.filename).join(', ')})`
          : '0 inline .a3m file(s) staged';
    }
  }

  function getAffinityConfig(forceEnabled = null) {
    const enabled = forceEnabled !== null ? Boolean(forceEnabled) : Boolean(enabledChk?.checked);
    return {
      enabled,
      mode: modeSelect?.value === 'standard' ? 'standard' : 'hybrid',
      top_k: parseTopK(topKInput?.value ?? '3'),
      msa_mode: msaModeSelect?.value || 'query_only',
      msa_files: stagedMsaFiles.map((f) => ({ ...f })),
      msa_paths: parseMsaPaths(msaPathInput?.value ?? ''),
      ignore_hetatm: Boolean(ignoreHetatmChk?.checked),
      no_augment: Boolean(noAugmentChk?.checked),
    };
  }

  function setAffinityConfig(cfg) {
    if (!cfg || typeof cfg !== 'object') {
      if (enabledChk) enabledChk.checked = false;
      syncAffinityControls();
      return;
    }
    if (cfg.enabled !== undefined && enabledChk) {
      enabledChk.checked = Boolean(cfg.enabled);
      if (cfg.enabled && detailsEl) detailsEl.open = true;
    }
    if (cfg.mode !== undefined && modeSelect) {
      modeSelect.value = cfg.mode === 'standard' ? 'standard' : 'hybrid';
    }
    if (cfg.top_k !== undefined && topKInput) {
      topKInput.value = cfg.top_k === null ? 'all' : String(cfg.top_k);
    } else if (cfg.topK !== undefined && topKInput) {
      topKInput.value = cfg.topK === null ? 'all' : String(cfg.topK);
    }
    const rawMsa = cfg.msa_mode ?? cfg.msaMode;
    if (rawMsa !== undefined && msaModeSelect) {
      msaModeSelect.value = String(rawMsa);
    }
    if (Array.isArray(cfg.msa_files ?? cfg.msaFiles)) {
      stagedMsaFiles = (cfg.msa_files ?? cfg.msaFiles).map((f) => ({
        filename: String(f?.filename || 'alignment.a3m'),
        content: String(f?.content || ''),
      }));
    }
    if (Array.isArray(cfg.msa_paths ?? cfg.msaPaths) && msaPathInput) {
      msaPathInput.value = (cfg.msa_paths ?? cfg.msaPaths).join(', ');
    }
    if (cfg.ignore_hetatm !== undefined && ignoreHetatmChk) {
      ignoreHetatmChk.checked = Boolean(cfg.ignore_hetatm);
    }
    if (cfg.no_augment !== undefined && noAugmentChk) {
      noAugmentChk.checked = Boolean(cfg.no_augment);
    }
    syncAffinityControls();
  }

  function renderCapabilitiesTiers(caps, doctorReport = null) {
    lastCaps = caps || null;
    if (!tierBadgesEl) return;
    if (!caps && !doctorReport) {
      tierBadgesEl.style.display = 'none';
      tierBadgesEl.innerHTML = '';
      return;
    }
    const pills = [];
    const hasCore = Boolean(caps?.resolved_kite_bin_path);
    const hasAff = Boolean(caps?.resolved_affinity_bin_path || caps?.supports_boltz2_affinity);
    const hasApexPlus = Boolean(caps?.supports_apex_plus);
    pills.push(
      `<span class="kite-badge ${hasCore ? 'ok' : ''}" title="${escapeHtml(caps?.resolved_kite_bin_path || 'No Core binary')}">Core: ${hasCore ? escapeHtml(caps?.binary_version || 'Ready') : 'None'}</span>`
    );
    pills.push(
      `<span class="kite-badge ${hasAff ? 'ok' : ''}" title="${escapeHtml(caps?.resolved_affinity_bin_path || 'No GPU Affinity binary')}">Affinity GPU: ${hasAff ? escapeHtml(caps?.affinity_binary_version || 'Ready') : 'Unavailable'}</span>`
    );
    if (hasApexPlus) {
      pills.push('<span class="kite-badge accent">Apex+ + Boltz-2</span>');
    }
    if (doctorReport?.gpu_name || doctorReport?.cuda_available !== undefined) {
      const gpuOk = Boolean(doctorReport.cuda_available);
      const gpuLabel = doctorReport.gpu_name
        ? `${doctorReport.gpu_name}${doctorReport.vram_gb ? ` (${Number(doctorReport.vram_gb).toFixed(0)} GB)` : ''}`
        : gpuOk
          ? 'CUDA Ready'
          : 'CPU Only';
      pills.push(`<span class="kite-badge ${gpuOk ? 'ok' : 'warn'}">${escapeHtml(gpuLabel)}</span>`);
    }
    tierBadgesEl.innerHTML = pills.join('');
    tierBadgesEl.style.display = pills.length > 0 ? 'flex' : 'none';
  }

  function renderAffinityRunSummary(result, hasPoses = false) {
    if (!boltz2BarEl) return;
    const aff = result?.boltz2_affinity || null;
    const showBar = Boolean(hasPoses || aff);
    boltz2BarEl.style.display = showBar ? 'block' : 'none';
    if (btnBoltz2Rescore) {
      btnBoltz2Rescore.disabled = !hasPoses;
    }
    if (btnOpenPoseCompare) {
      btnOpenPoseCompare.disabled = !hasPoses;
    }
    if (!boltz2SummaryEl) return;
    if (!aff) {
      boltz2SummaryEl.style.display = 'none';
      boltz2SummaryEl.innerHTML = '';
      return;
    }
    const items = [];
    if (aff.hybrid_pk != null && Number.isFinite(Number(aff.hybrid_pk))) {
      items.push(`<span class="kite-breakdown-pill"><span>Hybrid pK</span>${Number(aff.hybrid_pk).toFixed(3)}</span>`);
    }
    if (aff.hybrid_s_rank != null && Number.isFinite(Number(aff.hybrid_s_rank))) {
      items.push(`<span class="kite-breakdown-pill"><span>S_rank</span>${Number(aff.hybrid_s_rank).toFixed(3)}</span>`);
    }
    if (aff.best_p_bind != null && Number.isFinite(Number(aff.best_p_bind))) {
      items.push(`<span class="kite-breakdown-pill"><span>P(bind)</span>${(Number(aff.best_p_bind) * 100).toFixed(1)}%</span>`);
    }
    items.push(
      `<span class="kite-breakdown-pill"><span>Boltz-2</span>${Number(aff.n_poses_scored || 0)} poses · ${escapeHtml(aff.affinity_mode || 'hybrid')} · ${escapeHtml(aff.gpu_device || 'cuda')}</span>`
    );
    if (aff.msa_source) {
      items.push(`<span class="kite-breakdown-pill"><span>MSA</span>${escapeHtml(aff.msa_source)}</span>`);
    }
    const warnHtml =
      Array.isArray(aff.warnings) && aff.warnings.length > 0
        ? `<div class="kite-mono-meta" style="margin-top:4px;color:var(--kite-warn);">${escapeHtml(aff.warnings.join(' · '))}</div>`
        : '';
    boltz2SummaryEl.innerHTML = `<div class="kite-boltz2-banner"><div class="kite-breakdown-row">${items.join('')}</div>${warnHtml}</div>`;
    boltz2SummaryEl.style.display = 'block';
  }

  let initialized = false;
  function notifyAffinityChanged() {
    if (initialized) onAffinityChange?.(getAffinityConfig());
  }

  function setAffinityEnabledAndMode({ enabled, mode, openDetails = false, userAction = true } = {}) {
    if (userAction) userTouchedAffinity = true;
    if (enabled !== undefined && enabledChk) {
      enabledChk.checked = Boolean(enabled);
    }
    if (mode !== undefined && modeSelect) {
      modeSelect.value = mode === 'standard' ? 'standard' : 'hybrid';
    }
    if (openDetails && detailsEl) {
      detailsEl.open = true;
    }
    syncAffinityControls();
    notifyAffinityChanged();
  }

  enabledChk?.addEventListener('change', () => {
    userTouchedAffinity = true;
    syncAffinityControls();
    notifyAffinityChanged();
  });
  modeSelect?.addEventListener('change', () => {
    syncAffinityControls();
    notifyAffinityChanged();
  });
  msaModeSelect?.addEventListener('change', () => {
    syncAffinityControls();
    notifyAffinityChanged();
  });

  btnBrowseMsa?.addEventListener('click', async () => {
    const picked = await onPickBinaryFile?.('msa_a3m');
    if (typeof picked === 'string' && picked.trim() && msaPathInput) {
      const existing = parseMsaPaths(msaPathInput.value);
      existing.push(picked.trim());
      msaPathInput.value = existing.join(', ');
      syncAffinityControls();
    }
  });

  btnUploadMsa?.addEventListener('click', () => {
    inputMsaFile?.click();
  });

  inputMsaFile?.addEventListener('change', async () => {
    const files = Array.from(inputMsaFile.files || []);
    if (!files.length) return;
    const loaded = [];
    for (const f of files) {
      const name = String(f.name || 'alignment.a3m');
      let content = '';
      if (name.toLowerCase().endsWith('.gz') && typeof f.arrayBuffer === 'function') {
        const bytes = new Uint8Array(await f.arrayBuffer());
        if (bytes.length > 0) {
          let bin = '';
          for (let idx = 0; idx < bytes.length; idx += 0x8000) {
            bin += String.fromCharCode(...bytes.subarray(idx, idx + 0x8000));
          }
          content = `base64:${btoa(bin)}`;
        }
      } else {
        content = typeof f.text === 'function' ? await f.text() : String(f.content || '');
      }
      if (content.trim()) {
        loaded.push({ filename: name, content });
      }
    }
    stagedMsaFiles = loaded;
    inputMsaFile.value = '';
    syncAffinityControls();
  });

  btnBoltz2Rescore?.addEventListener('click', () => {
    onRunApexRescore?.({
      affinity: getAffinityConfig(true),
    });
  });

  btnOpenPoseCompare?.addEventListener('click', () => {
    onOpenPoseComparison?.();
  });

  syncAffinityControls();
  initialized = true;

  return {
    getAffinityConfig,
    setAffinityConfig,
    setAffinityEnabledAndMode,
    syncAffinityControls,
    renderCapabilitiesTiers,
    renderAffinityRunSummary,
    setRescoreBusy(busy) {
      if (btnBoltz2Rescore) {
        btnBoltz2Rescore.disabled = Boolean(busy);
        btnBoltz2Rescore.textContent = busy
          ? 'Rescoring GPU...'
          : 'Rescore with Boltz-2 Affinity';
      }
    },
    onProfileSelected(profile) {
      if (profile === 'apex_plus' && enabledChk && !userTouchedAffinity) {
        enabledChk.checked = lastCaps
          ? Boolean(lastCaps.supports_apex_plus || lastCaps.supports_boltz2_affinity)
          : true;
        if (detailsEl) detailsEl.open = true;
      }
      syncAffinityControls();
      notifyAffinityChanged();
    },
  };
}
