function shortSha(sha, len = 12) {
  const s = String(sha || '').trim();
  if (!s) return '—';
  return s.length > len ? `${s.slice(0, len)}...` : s;
}

function formatGradeMeta(grade) {
  const g = String(grade || '').trim().toLowerCase();
  if (g === 'exact_deterministic') {
    return { label: 'Exact Deterministic', cls: 'ok' };
  }
  if (g === 'external_unpinned') {
    return { label: 'External Unpinned', cls: 'warn' };
  }
  return { label: 'GPU Stochastic Seeded', cls: 'accent' };
}

function formatBytesSummary(bytes) {
  const n = Number(bytes || 0);
  if (!Number.isFinite(n) || n <= 0) return '0 B';
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}

export function renderProjectTopbarControlsHtml({ desktopOnly = '' } = {}) {
  return `
          <div class="kite-project-toolbar"${desktopOnly}>
            <button id="btn-open-project" class="kite-btn sm" type="button" title="Open signed .kiteproj reproducibility bundle">Open .kiteproj</button>
            <input id="input-project-file" type="file" accept=".kiteproj" style="display:none" />
            <button id="btn-save-project" class="kite-btn sm" type="button" title="Save signed .kiteproj reproducibility bundle">Save .kiteproj</button>
            <button id="btn-project-audit" class="kite-btn sm soft" type="button" title="Inspect SHA-256 RunManifests &amp; bundle integrity">RunManifest</button>
          </div>`;
}

export function renderProjectModalHtml({ desktopOnly = '' } = {}) {
  return `
      <div id="project-audit-modal" class="kite-modal-backdrop"${desktopOnly} style="display:none" role="dialog" aria-modal="true" aria-labelledby="project-modal-title">
        <div class="kite-modal-dialog">
          <div class="kite-modal-header">
            <div class="kite-modal-title-wrap">
              <h2 id="project-modal-title" class="kite-modal-title">Signed Project (.kiteproj) &amp; RunManifest Audit</h2>
              <span class="kite-badge" id="project-integrity-badge">Session Unsaved</span>
            </div>
            <button id="btn-close-project-modal" class="kite-btn sm" type="button" aria-label="Close RunManifest Audit">Close</button>
          </div>

          <div class="kite-modal-body">
            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Bundle Capture &amp; Storage Policy</span>
                <span class="kite-mono-meta" id="project-counts-meta">0 runs · 0 ligands · 0 MD · 0 provenance</span>
              </div>
              <div class="kite-prep-grid" style="margin-bottom:6px;">
                <div class="kite-field">
                  <label for="project-title-input">Project Title</label>
                  <input id="project-title-input" class="kite-text-input" type="text" value="KITE Studio Session" placeholder="Project bundle title" />
                </div>
                <div class="kite-field">
                  <label for="project-md-policy">MD Trajectory Policy</label>
                  <select id="project-md-policy" class="kite-select-sm">
                    <option value="auto_threshold" selected>Auto (embed &le; 64 MiB, external &gt; 64 MiB)</option>
                    <option value="always_embed">Always Embed Trajectory</option>
                    <option value="external_ref_only">External File Ref + Cached Report</option>
                  </select>
                </div>
              </div>
              <div class="kite-field" style="margin-bottom:8px;">
                <label for="project-notes-input">Notes / Reproducibility Log (optional)</label>
                <input id="project-notes-input" class="kite-text-input" type="text" placeholder="e.g. Apex+ + Boltz-2 redock benchmark (seed 42)" />
              </div>
              <div class="kite-action-row">
                <button id="btn-modal-save-project" class="kite-btn primary sm" type="button">Save .kiteproj</button>
                <button id="btn-modal-open-project" class="kite-btn sm" type="button">Open .kiteproj</button>
              </div>
            </section>

            <section class="kite-card" id="project-integrity-section">
              <div class="kite-card-header">
                <span class="kite-card-title">SHA-256 Archive Integrity &amp; Host Environment</span>
                <span class="kite-mono-meta" id="project-manifest-sha">manifest: unsaved</span>
              </div>
              <div id="project-integrity-body" class="kite-callout">
                Save or open a signed <code>.kiteproj</code> bundle to verify manifest SHA-256, content-addressed blobs, and host binary/fixture parity.
              </div>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Cryptographic RunManifests</span>
                <span class="kite-badge" id="project-runs-badge">0 runs</span>
              </div>
              <div id="project-run-manifests-list" class="kite-run-manifest-list">
                <div class="kite-empty-row">Run docking or open a signed <code>.kiteproj</code> bundle to inspect per-run SHA-256 provenance digests.</div>
              </div>
            </section>
          </div>
        </div>
      </div>`;
}

export function bindProjectPanel({
  mount,
  transportKind,
  escapeHtml,
  onSaveProject,
  onOpenProject,
  onRequestProjectAudit,
}) {
  const btnOpen = mount.querySelector('#btn-open-project');
  const inputFile = mount.querySelector('#input-project-file');
  const btnSave = mount.querySelector('#btn-save-project');
  const btnAudit = mount.querySelector('#btn-project-audit');

  const modal = mount.querySelector('#project-audit-modal');
  const btnClose = mount.querySelector('#btn-close-project-modal');
  const integrityBadge = mount.querySelector('#project-integrity-badge');
  const countsMeta = mount.querySelector('#project-counts-meta');
  const titleInput = mount.querySelector('#project-title-input');
  const mdPolicySelect = mount.querySelector('#project-md-policy');
  const notesInput = mount.querySelector('#project-notes-input');
  const btnModalSave = mount.querySelector('#btn-modal-save-project');
  const btnModalOpen = mount.querySelector('#btn-modal-open-project');
  const manifestShaEl = mount.querySelector('#project-manifest-sha');
  const integrityBody = mount.querySelector('#project-integrity-body');
  const runsBadge = mount.querySelector('#project-runs-badge');
  const runsList = mount.querySelector('#project-run-manifests-list');

  let busy = false;
  let lastSnapshot = null;

  function getProjectSaveOptions() {
    const title = String(titleInput?.value || '').trim() || 'KITE Studio Session';
    const notesRaw = String(notesInput?.value || '').trim();
    const policy = String(mdPolicySelect?.value || 'auto_threshold');
    return {
      title,
      notes: notesRaw || null,
      md_trajectory_policy: ['auto_threshold', 'always_embed', 'external_ref_only'].includes(policy)
        ? policy
        : 'auto_threshold',
    };
  }

  function setProjectBusy(nextBusy) {
    busy = Boolean(nextBusy);
    for (const el of [btnOpen, btnSave, btnModalSave, btnModalOpen]) {
      if (el) el.disabled = busy;
    }
  }

  function openModal() {
    if (modal) modal.style.display = 'flex';
  }

  function closeModal() {
    if (modal) modal.style.display = 'none';
  }

  function isModalOpen() {
    return Boolean(modal && modal.style.display && modal.style.display !== 'none');
  }

  function triggerOpenFlow() {
    if (busy) return;
    if (transportKind === 'tauri-ipc') {
      onOpenProject?.(null);
      return;
    }
    if (inputFile) {
      inputFile.click();
    } else {
      onOpenProject?.(null);
    }
  }

  function triggerSaveFlow() {
    if (busy) return;
    onSaveProject?.(getProjectSaveOptions());
  }

  function renderWarningsBlock(label, items, cls = 'warn') {
    if (!Array.isArray(items) || items.length === 0) return '';
    return `
      <div class="kite-callout ${cls}" style="margin-top:6px;">
        <strong>${escapeHtml(label)} (${items.length})</strong>
        <ul style="margin:4px 0 0 16px;">
          ${items.map((w) => `<li>${escapeHtml(w)}</li>`).join('')}
        </ul>
      </div>`;
  }

  function renderRunManifestCard(rm) {
    const grade = formatGradeMeta(rm?.reproducibility_grade);
    const binaries = Array.isArray(rm?.binaries) ? rm.binaries : [];
    return `
      <article class="kite-run-manifest-card">
        <div class="kite-run-manifest-head">
          <div>
            <strong>Run #${escapeHtml(rm?.run_id ?? 0)}</strong>
            <span class="kite-mono-meta" style="margin-left:6px;">${escapeHtml(rm?.complex_id || '—')}${rm?.ligand_id ? ` · ${escapeHtml(rm.ligand_id)}` : ''}</span>
          </div>
          <div class="kite-header-actions">
            <span class="kite-badge">${escapeHtml(rm?.pipeline || 'vina')} · ${escapeHtml(rm?.profile || 'apex')}</span>
            <span class="kite-badge ${grade.cls}">${escapeHtml(grade.label)}</span>
          </div>
        </div>
        <div class="kite-digest-grid">
          <span class="kite-kv-k">effective seed</span>
          <span class="kite-digest-hash">${escapeHtml(rm?.effective_seed ?? 0)}</span>
          <span class="kite-kv-k">receptor SHA-256</span>
          <span class="kite-digest-hash" title="${escapeHtml(rm?.receptor_sha256 || '')}">${escapeHtml(shortSha(rm?.receptor_sha256, 20))}</span>
          <span class="kite-kv-k">ligand SHA-256</span>
          <span class="kite-digest-hash" title="${escapeHtml(rm?.ligand_sha256 || '')}">${escapeHtml(rm?.ligand_sha256 ? shortSha(rm.ligand_sha256, 20) : 'crystal / inline')}</span>
          <span class="kite-kv-k">prep SHA-256</span>
          <span class="kite-digest-hash" title="${escapeHtml(rm?.prep_sha256 || '')}">${escapeHtml(shortSha(rm?.prep_sha256, 20))}</span>
          <span class="kite-kv-k">grid_box SHA-256</span>
          <span class="kite-digest-hash" title="${escapeHtml(rm?.grid_box_sha256 || '')}">${escapeHtml(shortSha(rm?.grid_box_sha256, 20))}</span>
          <span class="kite-kv-k">output poses SHA-256</span>
          <span class="kite-digest-hash" title="${escapeHtml(rm?.output_poses_sha256 || '')}">${escapeHtml(shortSha(rm?.output_poses_sha256, 20))}</span>
        </div>
        ${
          binaries.length > 0
            ? `<div class="kite-bin-fp-list">
                ${binaries
                  .map(
                    (b) => `
                  <div class="kite-bin-fp-row">
                    <span class="kite-badge">${escapeHtml(b.role || 'binary')}</span>
                    <span class="kite-mono-meta">${escapeHtml(b.binary_version || 'unknown')} · ${escapeHtml(b.host_os || '?')}/${escapeHtml(b.host_arch || '?')}${b.gpu_device ? ` · ${escapeHtml(b.gpu_device)}` : ''}</span>
                    <span class="kite-digest-hash" title="${escapeHtml(b.sha256 || '')}">${escapeHtml(shortSha(b.sha256, 16))}</span>
                  </div>`
                  )
                  .join('')}
              </div>`
            : ''
        }
      </article>`;
  }

  function setProjectAuditSnapshot(snapshot) {
    lastSnapshot = snapshot || null;
    const proj = snapshot?.active_project || null;
    const integrity = snapshot?.integrity || null;
    const runs = Array.isArray(snapshot?.run_manifests) ? snapshot.run_manifests : [];

    if (titleInput && proj?.title && !titleInput.value.trim()) {
      titleInput.value = proj.title;
    }
    if (notesInput && proj?.notes && !notesInput.value.trim()) {
      notesInput.value = proj.notes;
    }

    if (countsMeta) {
      const receptors = snapshot?.uploaded_receptors ?? 0;
      const ligands = snapshot?.ligands ?? 0;
      const batches = snapshot?.batch_reports ?? 0;
      const mds = snapshot?.md_sessions ?? 0;
      const prov = snapshot?.provenance_entries ?? 0;
      countsMeta.textContent = `${runs.length} runs · ${receptors} uploaded rec · ${ligands} ligands · ${batches} batch · ${mds} MD · ${prov} prov`;
    }

    if (runsBadge) {
      runsBadge.textContent = `${runs.length} run${runs.length === 1 ? '' : 's'}`;
      runsBadge.className = runs.length > 0 ? 'kite-badge ok' : 'kite-badge';
    }

    const driftCount =
      (integrity?.binary_drift_warnings?.length || 0) +
      (integrity?.fixture_drift_warnings?.length || 0) +
      (integrity?.missing_external_trajectories?.length || 0);

    if (integrityBadge) {
      if (integrity?.verified) {
        integrityBadge.textContent = driftCount > 0 ? 'Verified (Drift Warnings)' : 'Verified SHA-256';
        integrityBadge.className = `kite-badge ${driftCount > 0 ? 'warn' : 'ok'}`;
      } else if (proj) {
        integrityBadge.textContent = 'Integrity Failed';
        integrityBadge.className = 'kite-badge err';
      } else {
        integrityBadge.textContent = runs.length > 0 ? `${runs.length} Live RunManifests` : 'Session Unsaved';
        integrityBadge.className = 'kite-badge';
      }
    }

    if (btnAudit) {
      if (integrity?.verified) {
        btnAudit.textContent = driftCount > 0 ? 'RunManifest (!)' : 'RunManifest Verified';
      } else if (runs.length > 0) {
        btnAudit.textContent = `RunManifest (${runs.length})`;
      } else {
        btnAudit.textContent = 'RunManifest';
      }
    }

    if (manifestShaEl) {
      manifestShaEl.textContent = proj?.manifest_sha256
        ? `manifest ${shortSha(proj.manifest_sha256, 16)}`
        : 'manifest: unsaved';
      manifestShaEl.title = proj?.manifest_sha256 || '';
    }

    if (integrityBody) {
      if (!proj && !integrity) {
        integrityBody.className = 'kite-callout';
        integrityBody.innerHTML =
          'Save or open a signed <code>.kiteproj</code> bundle to verify manifest SHA-256, content-addressed blobs, and host binary/fixture parity.';
      } else {
        const blobs = Array.isArray(proj?.blobs) ? proj.blobs : [];
        const totalBlobBytes = blobs.reduce((acc, b) => acc + Number(b?.bytes || 0), 0);
        const cls = !integrity?.verified ? 'err' : driftCount > 0 ? 'warn' : 'ok';
        integrityBody.className = `kite-callout ${cls}`;
        integrityBody.innerHTML = `
          <div class="kite-digest-grid">
            <span class="kite-kv-k">Bundle</span>
            <span class="kite-digest-hash">${escapeHtml(proj?.title || 'Project')} (${escapeHtml(proj?.schema_version || 'kiteproj-v1')})</span>
            <span class="kite-kv-k">Manifest SHA-256</span>
            <span class="kite-digest-hash" title="${escapeHtml(proj?.manifest_sha256 || '')}">${escapeHtml(proj?.manifest_sha256 || '—')}</span>
            <span class="kite-kv-k">Verified Blobs</span>
            <span class="kite-digest-hash">${escapeHtml(integrity?.verified_blob_count ?? 0)} blobs · ${escapeHtml(formatBytesSummary(totalBlobBytes))}</span>
          </div>
          ${renderWarningsBlock('Tampered Blobs', integrity?.tampered_blobs, 'err')}
          ${renderWarningsBlock('Host Binary Drift', integrity?.binary_drift_warnings, 'warn')}
          ${renderWarningsBlock('Host Fixture Drift', integrity?.fixture_drift_warnings, 'warn')}
          ${renderWarningsBlock('Detached External MD Trajectories', integrity?.missing_external_trajectories, 'warn')}
        `;
      }
    }

    if (runsList) {
      if (runs.length === 0) {
        runsList.innerHTML =
          '<div class="kite-empty-row">Run docking or open a signed <code>.kiteproj</code> bundle to inspect per-run SHA-256 provenance digests.</div>';
      } else {
        runsList.innerHTML = runs.map((rm) => renderRunManifestCard(rm)).join('');
      }
    }
  }

  btnOpen?.addEventListener('click', triggerOpenFlow);
  btnModalOpen?.addEventListener('click', triggerOpenFlow);
  btnSave?.addEventListener('click', triggerSaveFlow);
  btnModalSave?.addEventListener('click', triggerSaveFlow);

  inputFile?.addEventListener('change', async () => {
    const file = inputFile.files?.[0];
    inputFile.value = '';
    if (file) {
      await onOpenProject?.(file);
    }
  });

  btnAudit?.addEventListener('click', () => {
    openModal();
    onRequestProjectAudit?.();
  });

  btnClose?.addEventListener('click', closeModal);
  modal?.addEventListener('click', (ev) => {
    if (ev?.target === modal) {
      closeModal();
    }
  });
  closeModal();

  return {
    setProjectAuditSnapshot,
    getProjectSaveOptions,
    setProjectBusy,
    openModal,
    closeModal,
    isModalOpen,
    getLastSnapshot: () => lastSnapshot,
  };
}
