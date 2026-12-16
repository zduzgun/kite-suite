/**
 * @file Tab 5 (Affinity) inspector cards, resizable benchmark dock, and telemetry controller.
 */

import {
  buildCombinedAffinitySvgSheet,
  renderAffinityMethodComparisonSvg,
  renderAffinityScatterSvg,
  renderDualHeadBasinSvg,
} from '../affinityCharts.js';

export function renderTab5InspectorHtml({ isWebEdition = false, desktopOnly = '' } = {}) {
  return `
    ${
      isWebEdition
        ? `<section class="kite-card highlight" id="web-affinity-note">
             <h2 class="kite-web-guide-title">Tab 5: Affinity Workbench</h2>
             <p class="kite-hint">Connected via HTTP/WS daemon when running locally; GPU execution &amp; file browsing require a local KITE daemon host.</p>
           </section>`
        : ''
    }

    <section class="kite-card" id="aff5-gpu-card">
      <div class="kite-card-header">
        <span class="kite-card-title">Boltz-2 GPU &amp; Weights Engine</span>
        <span class="kite-badge" id="aff5-tier-badge">Probing...</span>
      </div>
      <div class="kite-tier-row" id="aff5-head-pills" style="margin-bottom:6px;">
        <span class="kite-badge" id="aff5-heads-pill">Affinity Heads: —</span>
        <span class="kite-badge" id="aff5-diff-pill">kite2 Diffusion: —</span>
      </div>
      <div class="kite-kv-grid" style="margin-bottom:6px;">
        <span class="kite-kv-k">GPU Device</span>
        <span class="kite-kv-v mono" id="aff5-gpu-name">—</span>
        <span class="kite-kv-k">VRAM / Payload</span>
        <span class="kite-kv-v mono" id="aff5-vram-text">—</span>
        <span class="kite-kv-k">Cold Ready</span>
        <span class="kite-kv-v mono" id="aff5-cold-text">—</span>
      </div>
      <div class="kite-vram-bar" title="CUDA VRAM utilization reported by doctor">
        <div class="kite-vram-fill" id="aff5-vram-fill" style="width:0%"></div>
      </div>
      <div class="kite-form-stack" style="margin-top:8px;">
        <label class="kite-field">
          <span>Weight Bundle (<code>--weights</code>)</span>
          <select id="aff5-weights-preset" class="kite-select-sm">
            <option value="embedded" selected>Embedded Default (Q8_G32 Self-Contained)</option>
            <option value="custom">External Weight Bundle (.kaff / .kaff2 — BF16-Plane / BF16-Fast)</option>
          </select>
        </label>
        <div id="aff5-weights-path-row" style="display:none;">
          <div style="display:flex;gap:4px;align-items:center;">
            <input id="aff5-weights-path" class="kite-text-input mono" style="flex:1;min-width:0;" type="text" placeholder="Path to .kaff / .kaff2 bundle" />
            <button id="btn-aff5-browse-weights" class="kite-btn sm"${desktopOnly} type="button">Browse</button>
          </div>
        </div>
      </div>
      <div class="kite-action-row" style="margin-top:8px;">
        <button id="btn-aff5-doctor" class="kite-btn soft sm" type="button">Verify GPU &amp; Weights (Doctor)</button>
      </div>
    </section>

    <section class="kite-card" id="aff5-mode-card">
      <div class="kite-card-header">
        <span class="kite-card-title">Affinity Workflow Engine</span>
        <span class="kite-badge accent" id="aff5-run-status-badge">Ready</span>
      </div>

      <div class="kite-aff-mode-pills" role="group" aria-label="Affinity workflow mode">
        <button type="button" class="kite-pill active" data-aff5-mode="apex_plus" id="btn-aff5-mode-apex">Apex+ + Aff</button>
        <button type="button" class="kite-pill" data-aff5-mode="universal_rescore" id="btn-aff5-mode-rescore">Universal Rescore</button>
        <button type="button" class="kite-pill" data-aff5-mode="kite2_diffusion" id="btn-aff5-mode-kite2">kite2 Diffusion</button>
        <button type="button" class="kite-pill" data-aff5-mode="external_docker" id="btn-aff5-mode-docker">External Docker</button>
      </div>

      <!-- Mode 1: Apex+ + Affinity -->
      <div id="aff5-pane-apex_plus" class="kite-aff-subpane" style="margin-top:8px;">
        <div class="kite-prep-grid">
          <div class="kite-field">
            <label for="aff5-apex-scope">Scope</label>
            <select id="aff5-apex-scope" class="kite-select-sm">
              <option value="single" selected>Single Ligand / Crystal</option>
              <option value="batch">Batch Ligand Library (2-Stage)</option>
            </select>
          </div>
          <div class="kite-field">
            <label for="aff5-apex-profile">Docking Profile</label>
            <select id="aff5-apex-profile" class="kite-select-sm">
              <option value="apex_plus" selected>Apex+ (4 Phys + kite2)</option>
              <option value="apex">Apex (4 Physical)</option>
              <option value="soar">Soar (3 Physical)</option>
              <option value="cruise">Cruise (2 Physical)</option>
              <option value="hop">Hop (Fast · Single kite_ga)</option>
              <option value="dock_native">KITE3 Native (Single kite3)</option>
            </select>
          </div>
          <div class="kite-field" style="grid-column:1 / -1;">
            <label for="aff5-top-n-ligands">Stage-B Batch Cap (<code>top_n_ligands</code>, <code>all</code> or integer)</label>
            <input id="aff5-top-n-ligands" class="kite-text-input mono" type="text" value="all" placeholder="all or 10" />
          </div>
        </div>
        <div class="kite-gen-row" style="margin-top:6px;">
          <span>Active Generators</span>
          <span class="kite-badge accent mono" id="aff5-active-generators">kite3 + qvina2 + gnina + kite_ga + kite2</span>
        </div>
        <button id="btn-aff5-run-apex" class="kite-btn primary" type="button" style="width:100%;margin-top:8px;">
          Run Apex+ + Boltz-2 Affinity
        </button>
      </div>

      <!-- Mode 2: Universal Multi-Format Rescore -->
      <div id="aff5-pane-universal_rescore" class="kite-aff-subpane" style="display:none;margin-top:8px;">
        <div class="kite-aff-dropzone" id="aff5-dropzone" tabindex="0">
          <div>Drop <code>.sdf</code>, <code>.pdbqt</code>, <code>.mol2</code>, or <code>.pdb</code> pose files here</div>
          <div style="display:flex;gap:6px;margin-top:6px;justify-content:center;flex-wrap:wrap;">
            <button id="btn-aff5-add-pose-files" class="kite-btn soft sm" type="button">Add Pose Files</button>
            <button id="btn-aff5-clear-pose-files" class="kite-btn sm" type="button">Clear</button>
            <input id="input-aff5-pose-files" type="file" accept=".sdf,.pdbqt,.mol2,.pdb" multiple style="display:none" />
          </div>
          <div class="kite-mono-meta" id="aff5-staged-files-label" style="margin-top:6px;">0 pose file(s) staged</div>
        </div>
        <div class="kite-field" style="margin-top:6px;">
          <label for="aff5-ligand-resname">PDB Ligand Resname (<code>--ligand-resname</code>, optional)</label>
          <input id="aff5-ligand-resname" class="kite-text-input mono" type="text" maxlength="4" placeholder="Auto / e.g. LIG" />
        </div>
        <div class="kite-action-row" style="margin-top:8px;">
          <button id="btn-aff5-run-universal" class="kite-btn primary sm" type="button" style="flex:1;">Run Score Batch</button>
          <button id="btn-aff5-rescore-active-run" class="kite-btn soft sm" type="button" title="Rescore the currently loaded docking run">Rescore Active Run</button>
        </div>
      </div>

      <!-- Mode 3: Standalone kite2 Diffusion (apex-support) -->
      <div id="aff5-pane-kite2_diffusion" class="kite-aff-subpane" style="display:none;margin-top:8px;">
        <p class="kite-hint" style="margin:0 0 6px;">Pure-Rust/PTX Boltz-2 RePaint AtomDiffusion pose generator inside active pocket box (10 samples, 30 steps, RDKit-free chirality/stereo check).</p>
        <div class="kite-form-grid-2">
          <label class="kite-field">
            <span>Diffusion Seed</span>
            <input id="aff5-kite2-seed" class="kite-text-input mono" type="number" min="0" value="20261201" />
          </label>
          <label class="kite-check-label" style="align-self:end;padding-bottom:6px;">
            <input id="aff5-kite2-rescore" type="checkbox" checked />
            <span>Score w/ Affinity</span>
          </label>
        </div>
        <button id="btn-aff5-run-kite2" class="kite-btn primary" type="button" style="width:100%;margin-top:8px;">
          Generate kite2 Diffusion Poses
        </button>
        <div class="kite-mono-meta" id="aff5-kite2-diag" style="margin-top:6px;">No standalone kite2 run yet.</div>
      </div>

      <!-- Mode 4: External Docker Bridge (run-docker) -->
      <div id="aff5-pane-external_docker" class="kite-aff-subpane" style="display:none;margin-top:8px;">
        <div class="kite-form-stack">
          <label class="kite-field">
            <span>External Docking Driver (<code>--docker</code>)</span>
            <select id="aff5-docker-driver" class="kite-select-sm">
              <option value="vina" selected>AutoDock Vina (--docker vina)</option>
              <option value="qvina2">QuickVina 2 (--docker qvina2)</option>
              <option value="smina">Smina (--docker smina)</option>
              <option value="gnina">GNINA (--docker gnina)</option>
              <option value="kite">KITE Apex (--docker kite)</option>
              <option value="custom_template">Custom Command Template ({out})</option>
            </select>
          </label>
          <div id="aff5-docker-template-row" style="display:none;">
            <label class="kite-field">
              <span>Template (<code>{receptor} {ligand} {box} {out}</code>)</span>
              <input id="aff5-docker-template" class="kite-text-input mono" type="text" placeholder="smina -r {receptor} -l {ligand} --config {box} -o {out}" />
            </label>
          </div>
          <label class="kite-field">
            <span>Docker Binary Override (optional)</span>
            <input id="aff5-docker-bin" class="kite-text-input mono" type="text" placeholder="Auto-discover bundled/PATH binary" />
          </label>
          <label class="kite-field">
            <span>Extra Flags (<code>--docker-arg</code>, space-separated)</span>
            <input id="aff5-docker-extra-args" class="kite-text-input mono" type="text" placeholder="e.g. --exhaustiveness 16" />
          </label>
        </div>
        <button id="btn-aff5-run-docker" class="kite-btn primary" type="button" style="width:100%;margin-top:8px;">
          Run External Docker + Boltz-2 GPU
        </button>
      </div>

      <div class="kite-dock-progress" id="aff5-progress-panel" style="display:none;margin-top:10px;">
        <div class="kite-dock-progress-head">
          <span class="kite-dock-progress-stage" id="aff5-progress-stage">Starting...</span>
          <span class="kite-dock-progress-meta">
            <strong id="aff5-progress-pct">0%</strong>
            <span id="aff5-progress-elapsed">0.0s</span>
          </span>
        </div>
        <div class="kite-dock-progress-track">
          <div class="kite-dock-progress-fill" id="aff5-progress-fill" style="width:0%"></div>
        </div>
        <div class="kite-dock-progress-note" id="aff5-progress-note" style="display:none"></div>
        <div class="kite-dock-progress-steps" id="aff5-progress-steps"></div>
      </div>
    </section>

    <section class="kite-card" id="aff5-featurizer-card">
      <div class="kite-card-header">
        <span class="kite-card-title">Featurizer, MSA &amp; 2.0 Å Basin</span>
        <span class="kite-badge" id="aff5-basin-badge">Hybrid</span>
      </div>
      <div class="kite-prep-grid">
        <div class="kite-field">
          <label for="aff5-mode-select">Consensus Mode</label>
          <select id="aff5-mode-select" class="kite-select-sm">
            <option value="hybrid" selected>Hybrid (2.0 Å Basin)</option>
            <option value="standard">Standard Fixed-Pose</option>
          </select>
        </div>
        <div class="kite-field">
          <label for="aff5-top-k-select">Top-K Poses</label>
          <select id="aff5-top-k-select" class="kite-select-sm">
            <option value="1">1</option>
            <option value="3" selected>3</option>
            <option value="5">5</option>
            <option value="10">10</option>
            <option value="all">all</option>
          </select>
        </div>
        <div class="kite-field">
          <label for="aff5-msa-mode-select">MSA Policy</label>
          <select id="aff5-msa-mode-select" class="kite-select-sm">
            <option value="query_only" selected>Query-Only (Offline)</option>
            <option value="local_a3m">Local .a3m / .a3m.gz</option>
            <option value="auto_mmseqs2">Auto MMseqs2</option>
          </select>
        </div>
        <div class="kite-field">
          <label for="aff5-seed-input">Affinity Seed</label>
          <input id="aff5-seed-input" class="kite-text-input mono" type="number" min="0" value="20261201" />
        </div>
      </div>

      <div id="aff5-msa-a3m-row" style="display:none;margin-top:6px;">
        <label class="kite-field">
          <span>Local <code>[CHAIN:]path.a3m</code> (comma-separated)</span>
          <div style="display:flex;gap:4px;">
            <input id="aff5-msa-path" class="kite-text-input mono" style="flex:1;min-width:0;" type="text" placeholder="A:C:\\msa\\target.a3m" />
            <button id="btn-aff5-browse-msa" class="kite-btn sm"${desktopOnly} type="button">Browse</button>
          </div>
        </label>
      </div>

      <details class="kite-details" style="margin-top:8px;">
        <summary><span>Advanced Featurizer &amp; MSA Cache Options</span></summary>
        <div class="kite-form-stack" style="padding-top:6px;">
          <label class="kite-field">
            <span>MSA Cache Dir (<code>--msa-cache</code>)</span>
            <div style="display:flex;gap:4px;">
              <input id="aff5-msa-cache" class="kite-text-input mono" style="flex:1;min-width:0;" type="text" placeholder="Optional cache folder" />
              <button id="btn-aff5-browse-cache" class="kite-btn sm"${desktopOnly} type="button">Dir</button>
            </div>
          </label>
          <label class="kite-field">
            <span>Max MSA Seqs (<code>--max-msa-seqs</code>, kite-affinity)</span>
            <input id="aff5-max-msa-seqs" class="kite-text-input mono" type="number" min="1" max="16384" placeholder="Default (e.g. 2048)" />
          </label>
          <div class="kite-check-row" style="justify-content:space-between;flex-wrap:wrap;">
            <label class="kite-check-label">
              <input id="aff5-ignore-hetatm" type="checkbox" />
              <span>Ignore HETATM</span>
            </label>
            <label class="kite-check-label">
              <input id="aff5-no-augment" type="checkbox" />
              <span>No Augment</span>
            </label>
          </div>
        </div>
      </details>
    </section>

    <section class="kite-card" id="aff5-validation-card">
      <div class="kite-card-header">
        <span class="kite-card-title">Experimental Validation &amp; Export</span>
        <span class="kite-badge" id="aff5-val-badge">No Data</span>
      </div>
      <div class="kite-prep-grid" style="margin-bottom:6px;">
        <div class="kite-field">
          <label for="aff5-exp-unit">Activity Unit</label>
          <select id="aff5-exp-unit" class="kite-select-sm">
            <option value="pk" selected>pK / pKi / pKd / pIC50</option>
            <option value="ki_nm">Ki (nM)</option>
            <option value="kd_nm">Kd (nM)</option>
            <option value="ic50_nm">IC50 (nM)</option>
            <option value="ki_um">Ki (µM)</option>
            <option value="ic50_um">IC50 (µM)</option>
            <option value="delta_g_kcal_mol">ΔG (kcal/mol)</option>
          </select>
        </div>
        <div class="kite-field">
          <label for="aff5-cutoff-pk">Active Cutoff (pK ≥)</label>
          <input id="aff5-cutoff-pk" class="kite-text-input mono" type="number" step="0.1" value="7.0" />
        </div>
      </div>
      <div class="kite-action-row" style="margin-bottom:6px;">
        <button id="btn-aff5-load-exp" class="kite-btn soft sm" type="button">Load CSV / SDF Tags</button>
        <input id="input-aff5-exp-file" type="file" accept=".csv,.tsv,.txt,.sdf" style="display:none" />
        <button id="btn-aff5-validate" class="kite-btn primary sm" type="button" style="flex:1;">Evaluate Benchmark</button>
      </div>
      <textarea id="aff5-exp-textarea" class="kite-textarea mono" rows="4" placeholder="Paste CSV/TSV or SDF experimental affinities, e.g.&#10;compound_id,pKi&#10;CHEMBL1,9.52&#10;CHEMBL2,8.15"></textarea>
      <div class="kite-aff-export-grid" style="margin-top:8px;">
        <button id="btn-aff5-export-csv" class="kite-btn sm" type="button" disabled>33-Col Affinity CSV</button>
        <button id="btn-aff5-export-xlsx" class="kite-btn sm" type="button" disabled>Excel .xlsx</button>
        <button id="btn-aff5-export-svg" class="kite-btn sm" type="button">Charts .svg</button>
        <button id="btn-aff5-save-project" class="kite-btn sm" type="button">Save .kiteproj</button>
      </div>
    </section>
  `;
}

export function renderTab5WorkbenchDockHtml() {
  return `
    <div class="kite-affinity-dock" id="affinity-workbench-dock" style="display:none">
      <div
        class="kite-md-dock-resizer"
        id="affinity-dock-resizer"
        role="separator"
        aria-orientation="horizontal"
        aria-label="Resize Tab 5 Affinity analytics dock"
        tabindex="0"
        title="Drag up/down to resize Affinity charts and telemetry table"
      >
        <span class="kite-d2-dock-grip" aria-hidden="true"></span>
      </div>
      <div class="kite-aff-dock-header">
        <div class="kite-aff-dock-title-row">
          <span class="kite-card-title">Tab 5 · Boltz-2 Affinity Benchmark &amp; Dual-Head Telemetry</span>
          <span class="kite-badge" id="aff5-dock-source-badge">Standby</span>
        </div>
        <div class="kite-aff-dock-actions">
          <label class="kite-aff-method-pick">
            <span>Scatter Method</span>
            <select id="aff5-primary-method" class="kite-select-sm">
              <option value="hybrid_pk" selected>Boltz-2 Hybrid pK</option>
              <option value="hybrid_s_rank">Boltz-2 Hybrid S_rank</option>
              <option value="boltz2_top1_pk">Boltz-2 Top-1 pK</option>
              <option value="binder_probability">Binder Prob P_bind</option>
              <option value="cnn_affinity_pk">GNINA 3-CNN pK</option>
              <option value="native_score_kcal">Physical Native</option>
            </select>
          </label>
          <button id="btn-aff5-dock-toggle" class="kite-btn sm" type="button">Collapse</button>
        </div>
      </div>

      <div class="kite-aff-kpi-strip" id="aff5-kpi-strip">
        <div class="kite-kpi"><span class="k">Matched</span><span class="v" id="aff5-kpi-n">—</span></div>
        <div class="kite-kpi"><span class="k">Spearman ρ</span><span class="v" id="aff5-kpi-rho">—</span></div>
        <div class="kite-kpi"><span class="k">Pearson r</span><span class="v" id="aff5-kpi-r">—</span></div>
        <div class="kite-kpi"><span class="k">Kendall τ_b</span><span class="v" id="aff5-kpi-tau">—</span></div>
        <div class="kite-kpi"><span class="k">RMSE (pK)</span><span class="v" id="aff5-kpi-rmse">—</span></div>
        <div class="kite-kpi"><span class="k">MAE (pK)</span><span class="v" id="aff5-kpi-mae">—</span></div>
        <div class="kite-kpi"><span class="k">ROC-AUC</span><span class="v" id="aff5-kpi-auc">—</span></div>
        <div class="kite-kpi"><span class="k">EF5% / EF10%</span><span class="v" id="aff5-kpi-ef">—</span></div>
      </div>

      <div class="kite-aff-dock-scroll" id="aff5-dock-body">
        <div class="kite-aff-charts-grid" id="aff5-charts-grid">
          <div class="kite-aff-chart-host" id="aff5-chart-scatter"></div>
          <div class="kite-aff-chart-host" id="aff5-chart-comparison"></div>
          <div class="kite-aff-chart-host" id="aff5-chart-dualhead"></div>
        </div>

        <div class="kite-aff-table-wrap">
          <table class="kite-table kite-aff-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Compound</th>
                <th>Exp pK</th>
                <th>ΔErr</th>
                <th>Hybrid pK</th>
                <th>S_rank</th>
                <th>P_bind</th>
                <th>head1 / head2</th>
                <th>prob1 / prob2</th>
                <th>Anchor ΔRMSD</th>
                <th>Format</th>
                <th>MSA</th>
                <th>3D</th>
              </tr>
            </thead>
            <tbody id="aff5-telemetry-tbody">
              <tr><td colspan="13" class="kite-muted" style="text-align:center;padding:10px;">Run Apex+ + Affinity, Universal Rescore, kite2 Diffusion, or External Docker to populate telemetry.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;
}

export function bindTab5AffinityPanel({
  mount,
  escapeHtml,
  onRunDoctor,
  onPickAffinityPath,
  onPickBinaryFile,
  onRunApexPlusAffinity,
  onRunUniversalScoreBatch,
  onRescoreActiveRun,
  onRunKite2Diffusion,
  onRunExternalDocker,
  onEvaluateBenchmark,
  onExportAffinityCsv,
  onExportXlsx,
  onSaveProject,
  onDownloadArtifact,
  onSelectTelemetryTarget,
}) {
  const tierBadge = mount.querySelector('#aff5-tier-badge');
  const headsPill = mount.querySelector('#aff5-heads-pill');
  const diffPill = mount.querySelector('#aff5-diff-pill');
  const gpuNameEl = mount.querySelector('#aff5-gpu-name');
  const vramTextEl = mount.querySelector('#aff5-vram-text');
  const coldTextEl = mount.querySelector('#aff5-cold-text');
  const vramFillEl = mount.querySelector('#aff5-vram-fill');
  const weightsPresetEl = mount.querySelector('#aff5-weights-preset');
  const weightsRowEl = mount.querySelector('#aff5-weights-path-row');
  const weightsPathEl = mount.querySelector('#aff5-weights-path');
  const btnBrowseWeights = mount.querySelector('#btn-aff5-browse-weights');
  const btnDoctor = mount.querySelector('#btn-aff5-doctor');

  const runBadge = mount.querySelector('#aff5-run-status-badge');
  const modeButtons = Array.from(mount.querySelectorAll('[data-aff5-mode]'));
  const subpanes = {
    apex_plus: mount.querySelector('#aff5-pane-apex_plus'),
    universal_rescore: mount.querySelector('#aff5-pane-universal_rescore'),
    kite2_diffusion: mount.querySelector('#aff5-pane-kite2_diffusion'),
    external_docker: mount.querySelector('#aff5-pane-external_docker'),
  };

  const apexScopeEl = mount.querySelector('#aff5-apex-scope');
  const apexProfileEl = mount.querySelector('#aff5-apex-profile');
  const topNLigandsEl = mount.querySelector('#aff5-top-n-ligands');
  const activeGenEl = mount.querySelector('#aff5-active-generators');
  const btnRunApex = mount.querySelector('#btn-aff5-run-apex');
  const progressPanelEl = mount.querySelector('#aff5-progress-panel');
  const progressStageEl = mount.querySelector('#aff5-progress-stage');
  const progressPctEl = mount.querySelector('#aff5-progress-pct');
  const progressElapsedEl = mount.querySelector('#aff5-progress-elapsed');
  const progressFillEl = mount.querySelector('#aff5-progress-fill');
  const progressNoteEl = mount.querySelector('#aff5-progress-note');
  const progressStepsEl = mount.querySelector('#aff5-progress-steps');

  const dropzoneEl = mount.querySelector('#aff5-dropzone');
  const btnAddPoseFiles = mount.querySelector('#btn-aff5-add-pose-files');
  const btnClearPoseFiles = mount.querySelector('#btn-aff5-clear-pose-files');
  const inputPoseFiles = mount.querySelector('#input-aff5-pose-files');
  const stagedFilesLabel = mount.querySelector('#aff5-staged-files-label');
  const ligResnameEl = mount.querySelector('#aff5-ligand-resname');
  const btnRunUniversal = mount.querySelector('#btn-aff5-run-universal');
  const btnRescoreActive = mount.querySelector('#btn-aff5-rescore-active-run');

  const kite2SeedEl = mount.querySelector('#aff5-kite2-seed');
  const kite2RescoreChk = mount.querySelector('#aff5-kite2-rescore');
  const btnRunKite2 = mount.querySelector('#btn-aff5-run-kite2');
  const kite2DiagEl = mount.querySelector('#aff5-kite2-diag');

  const dockerDriverEl = mount.querySelector('#aff5-docker-driver');
  const dockerTemplateRowEl = mount.querySelector('#aff5-docker-template-row');
  const dockerTemplateEl = mount.querySelector('#aff5-docker-template');
  const dockerBinEl = mount.querySelector('#aff5-docker-bin');
  const dockerExtraArgsEl = mount.querySelector('#aff5-docker-extra-args');
  const btnRunDocker = mount.querySelector('#btn-aff5-run-docker');

  const basinBadge = mount.querySelector('#aff5-basin-badge');
  const modeSelect = mount.querySelector('#aff5-mode-select');
  const topKSelect = mount.querySelector('#aff5-top-k-select');
  const msaModeSelect = mount.querySelector('#aff5-msa-mode-select');
  const seedInput = mount.querySelector('#aff5-seed-input');
  const msaRowEl = mount.querySelector('#aff5-msa-a3m-row');
  const msaPathEl = mount.querySelector('#aff5-msa-path');
  const btnBrowseMsa = mount.querySelector('#btn-aff5-browse-msa');
  const msaCacheEl = mount.querySelector('#aff5-msa-cache');
  const btnBrowseCache = mount.querySelector('#btn-aff5-browse-cache');
  const maxMsaSeqsEl = mount.querySelector('#aff5-max-msa-seqs');
  const ignoreHetatmChk = mount.querySelector('#aff5-ignore-hetatm');
  const noAugmentChk = mount.querySelector('#aff5-no-augment');

  const valBadge = mount.querySelector('#aff5-val-badge');
  const expUnitEl = mount.querySelector('#aff5-exp-unit');
  const cutoffPkEl = mount.querySelector('#aff5-cutoff-pk');
  const btnLoadExp = mount.querySelector('#btn-aff5-load-exp');
  const inputExpFile = mount.querySelector('#input-aff5-exp-file');
  const btnValidate = mount.querySelector('#btn-aff5-validate');
  const expTextarea = mount.querySelector('#aff5-exp-textarea');

  const btnExportCsv = mount.querySelector('#btn-aff5-export-csv');
  const btnExportXlsx = mount.querySelector('#btn-aff5-export-xlsx');
  const btnExportSvg = mount.querySelector('#btn-aff5-export-svg');
  const btnSaveProj = mount.querySelector('#btn-aff5-save-project');

  const dockEl = mount.querySelector('#affinity-workbench-dock');
  const dockResizer = mount.querySelector('#affinity-dock-resizer');
  const dockSourceBadge = mount.querySelector('#aff5-dock-source-badge');
  const dockBodyEl = mount.querySelector('#aff5-dock-body');
  const btnDockToggle = mount.querySelector('#btn-aff5-dock-toggle');
  const primaryMethodEl = mount.querySelector('#aff5-primary-method');

  const kpiN = mount.querySelector('#aff5-kpi-n');
  const kpiRho = mount.querySelector('#aff5-kpi-rho');
  const kpiR = mount.querySelector('#aff5-kpi-r');
  const kpiTau = mount.querySelector('#aff5-kpi-tau');
  const kpiRmse = mount.querySelector('#aff5-kpi-rmse');
  const kpiMae = mount.querySelector('#aff5-kpi-mae');
  const kpiAuc = mount.querySelector('#aff5-kpi-auc');
  const kpiEf = mount.querySelector('#aff5-kpi-ef');

  const chartScatterEl = mount.querySelector('#aff5-chart-scatter');
  const chartCompEl = mount.querySelector('#aff5-chart-comparison');
  const chartDualEl = mount.querySelector('#aff5-chart-dualhead');
  const telemetryTbody = mount.querySelector('#aff5-telemetry-tbody');

  let activeWorkflowMode = 'apex_plus';
  let stagedPoseFiles = [];
  let loadedSdfExpText = null;
  let lastBatchReport = null;
  let lastDockingResult = null;
  let lastUniversalReport = null;
  let lastValidationReport = null;
  let lastCapabilities = null;
  let selectedCompoundId = null;

  const TAB5_PROFILE_GENERATORS = {
    apex_plus: ['kite3', 'qvina2', 'gnina', 'kite_ga', 'kite2'],
    apex: ['kite3', 'qvina2', 'gnina', 'kite_ga'],
    soar: ['qvina2', 'gnina', 'kite_ga'],
    cruise: ['qvina2', 'kite_ga'],
    hop: ['kite_ga'],
  };
  const TAB5_PROFILE_LABELS = {
    apex_plus: 'Apex+',
    apex: 'Apex',
    soar: 'Soar',
    cruise: 'Cruise',
    hop: 'Hop',
  };
  let dockCollapsed = false;
  let dockHeightPx = 330;
  let busy = false;
  let activeBusyAction = null;
  let progressStartWallMs = 0;
  let progressCurrentPct = 0;
  let progressStageText = 'Starting...';
  let progressStepsList = [];
  let progressTimer = null;

  const fmtOpt = (v, digits = 3) =>
    v !== null && v !== undefined && Number.isFinite(Number(v)) ? Number(v).toFixed(digits) : '—';

  function parsePositiveIntOrNull(raw) {
    const s = String(raw ?? '').trim().toLowerCase();
    if (!s || s === 'all') return null;
    const n = Number(s);
    return Number.isFinite(n) && n >= 1 ? Math.trunc(n) : null;
  }

  function getAffinityConfig() {
    const useCustomWeights = weightsPresetEl?.value === 'custom';
    const weightsPath =
      useCustomWeights && weightsPathEl?.value.trim() ? weightsPathEl.value.trim() : null;
    const msaPaths = String(msaPathEl?.value || '')
      .split(/[,\n]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    return {
      enabled: true,
      mode: modeSelect?.value === 'standard' ? 'standard' : 'hybrid',
      top_k: parsePositiveIntOrNull(topKSelect?.value ?? '3'),
      top_n_ligands: parsePositiveIntOrNull(topNLigandsEl?.value ?? 'all'),
      msa_mode: msaModeSelect?.value || 'query_only',
      msa_files: [],
      msa_paths: msaPaths,
      weights_path: weightsPath,
      affinity_seed: parsePositiveIntOrNull(seedInput?.value ?? '20261201') ?? 20261201,
      msa_cache_dir: msaCacheEl?.value.trim() || null,
      max_msa_seqs: parsePositiveIntOrNull(maxMsaSeqsEl?.value),
      ligand_resname: ligResnameEl?.value.trim().toUpperCase() || null,
      ignore_hetatm: Boolean(ignoreHetatmChk?.checked),
      no_augment: Boolean(noAugmentChk?.checked),
    };
  }

  function setWorkflowMode(mode) {
    activeWorkflowMode = subpanes[mode] ? mode : 'apex_plus';
    for (const btn of modeButtons) {
      btn.classList.toggle('active', btn.dataset.aff5Mode === activeWorkflowMode);
    }
    for (const [k, pane] of Object.entries(subpanes)) {
      if (pane) pane.style.display = k === activeWorkflowMode ? 'block' : 'none';
    }
  }

  function syncUiVis() {
    if (weightsRowEl) {
      weightsRowEl.style.display = weightsPresetEl?.value === 'custom' ? 'block' : 'none';
    }
    if (msaRowEl) {
      msaRowEl.style.display = msaModeSelect?.value === 'local_a3m' ? 'block' : 'none';
    }
    if (dockerTemplateRowEl) {
      dockerTemplateRowEl.style.display =
        dockerDriverEl?.value === 'custom_template' ? 'block' : 'none';
    }
    if (basinBadge) {
      basinBadge.textContent = modeSelect?.value === 'standard' ? 'Standard' : 'Hybrid · 2.0 Å';
    }
    const selProf = apexProfileEl?.value || 'apex_plus';
    if (selProf === 'dock_native') {
      if (activeGenEl) activeGenEl.textContent = 'kite3 (physical)';
      if (btnRunApex && !busy) btnRunApex.textContent = 'Run KITE3 Native + Boltz-2 Affinity';
    } else {
      const capId = selProf === 'apex_plus' ? 'apex+' : selProf;
      const capMatch = Array.isArray(lastCapabilities?.profiles_detail)
        ? lastCapabilities.profiles_detail.find((p) => p.id === selProf || p.id === capId)
        : null;
      const gens =
        capMatch?.engines?.length > 0
          ? capMatch.engines
          : TAB5_PROFILE_GENERATORS[selProf] || TAB5_PROFILE_GENERATORS.apex_plus;
      if (activeGenEl) activeGenEl.textContent = gens.join(' + ');
      if (btnRunApex && !busy) {
        const lbl = TAB5_PROFILE_LABELS[selProf] || 'Apex+';
        btnRunApex.textContent = `Run ${lbl} + Boltz-2 Affinity`;
      }
    }
    if (stagedFilesLabel) {
      stagedFilesLabel.textContent =
        stagedPoseFiles.length > 0
          ? `${stagedPoseFiles.length} pose file(s): ${stagedPoseFiles.map((f) => f.filename).join(', ')}`
          : '0 pose file(s) staged';
    }
    if (btnExportCsv) btnExportCsv.disabled = !lastBatchReport;
    if (btnExportXlsx) btnExportXlsx.disabled = !lastBatchReport;
  }

  function currentTelemetryRows() {
    if (lastValidationReport?.points?.length) {
      return lastValidationReport.points;
    }
    if (lastUniversalReport?.items?.length) {
      return lastUniversalReport.items.map((it) => ({
        compound_id: it.case_id,
        ligand_id: it.case_id,
        run_id: it.run_id ?? null,
        pose_id: it.best_pose_input_rank ?? 1,
        experimental_pk: null,
        hybrid_pk: it.hybrid_pk ?? it.predicted_pk ?? null,
        hybrid_s_rank: it.hybrid_s_rank ?? it.ranking_score ?? null,
        binder_probability: it.binder_probability ?? null,
        head1: it.head1 ?? null,
        head2: it.head2 ?? null,
        prob1: it.prob1 ?? null,
        prob2: it.prob2 ?? null,
        rmsd_to_anchor_a: it.rmsd_to_anchor_a ?? null,
        pose_format: it.pose_format || 'sdf',
        msa_source: it.msa_source || null,
        n_msa: it.n_msa ?? null,
      }));
    }
    if (lastBatchReport?.results?.length) {
      return lastBatchReport.results.map((r) => {
        const bestAff =
          (r.poses || [])
            .map((p) => p.boltz2_affinity)
            .filter(Boolean)
            .sort((a, b) => (a.affinity_rank ?? 999) - (b.affinity_rank ?? 999))[0] || null;
        const bestPose = (r.poses || [])[0] || null;
        return {
          compound_id: r.ligand_name || r.ligand_id,
          ligand_id: r.ligand_id,
          run_id: null,
          pose_id: bestPose?.pose_id ?? 1,
          experimental_pk: null,
          hybrid_pk: r.boltz2_hybrid_pk ?? bestAff?.est_pk ?? null,
          hybrid_s_rank: r.boltz2_hybrid_s_rank ?? r.boltz2_best_s_rank ?? bestAff?.s_rank ?? null,
          binder_probability: r.boltz2_best_p_bind ?? bestAff?.p_bind ?? null,
          head1: bestAff?.head1 ?? null,
          head2: bestAff?.head2 ?? null,
          prob1: bestAff?.prob1 ?? null,
          prob2: bestAff?.prob2 ?? null,
          rmsd_to_anchor_a: bestAff?.rmsd_to_anchor_a ?? null,
          pose_format: bestAff?.pose_format || 'sdf',
          msa_source: r.boltz2_msa_source || bestAff?.msa_source || null,
          n_msa: bestAff?.n_msa ?? null,
        };
      });
    }
    if (lastDockingResult?.poses?.length) {
      return lastDockingResult.poses
        .filter((p) => p.boltz2_affinity)
        .map((p) => ({
          compound_id: p.source_pose_tag || `Pose #${p.pose_id}`,
          ligand_id: lastDockingResult.ligand_id ?? null,
          run_id: lastDockingResult.run_id ?? null,
          pose_id: p.pose_id,
          experimental_pk: null,
          hybrid_pk: p.boltz2_affinity.est_pk,
          hybrid_s_rank: p.boltz2_affinity.s_rank,
          binder_probability: p.boltz2_affinity.p_bind,
          head1: p.boltz2_affinity.head1,
          head2: p.boltz2_affinity.head2,
          prob1: p.boltz2_affinity.prob1,
          prob2: p.boltz2_affinity.prob2,
          rmsd_to_anchor_a: p.boltz2_affinity.rmsd_to_anchor_a,
          pose_format: p.boltz2_affinity.pose_format || p.source_engine || 'sdf',
          msa_source: p.boltz2_affinity.msa_source || lastDockingResult.boltz2_affinity?.msa_source || null,
          n_msa: p.boltz2_affinity.n_msa ?? lastDockingResult.boltz2_affinity?.n_msa ?? null,
        }));
    }
    return [];
  }

  function renderDockTelemetry() {
    const rows = currentTelemetryRows();
    const chosenMethodId = primaryMethodEl?.value || lastValidationReport?.primary_method_id || 'hybrid_pk';
    const methodStats =
      lastValidationReport?.methods?.find((m) => m.method_id === chosenMethodId) ||
      lastValidationReport?.methods?.[0] ||
      null;

    if (kpiN) kpiN.textContent = lastValidationReport ? `${lastValidationReport.matched_count}` : `${rows.length}`;
    if (kpiRho) kpiRho.textContent = fmtOpt(methodStats?.spearman_rho, 3);
    if (kpiR) kpiR.textContent = fmtOpt(methodStats?.pearson_r, 3);
    if (kpiTau) kpiTau.textContent = fmtOpt(methodStats?.kendall_tau_b, 3);
    if (kpiRmse) kpiRmse.textContent = fmtOpt(methodStats?.rmse_pk, 3);
    if (kpiMae) kpiMae.textContent = fmtOpt(methodStats?.mae_pk, 3);
    if (kpiAuc) kpiAuc.textContent = fmtOpt(methodStats?.roc_auc, 3);
    if (kpiEf) {
      kpiEf.textContent = methodStats
        ? `${fmtOpt(methodStats.ef_5pct, 2)} / ${fmtOpt(methodStats.ef_10pct, 2)}`
        : '—';
    }

    if (chartScatterEl) {
      chartScatterEl.innerHTML = renderAffinityScatterSvg(lastValidationReport, {
        methodId: chosenMethodId,
        selectedCompoundId,
      });
    }
    if (chartCompEl) {
      chartCompEl.innerHTML = renderAffinityMethodComparisonSvg(lastValidationReport, {
        activeMethodId: chosenMethodId,
      });
    }
    if (chartDualEl) {
      chartDualEl.innerHTML = renderDualHeadBasinSvg(rows, { selectedCompoundId });
    }

    if (!telemetryTbody) return;
    if (rows.length === 0) {
      telemetryTbody.innerHTML =
        '<tr><td colspan="13" class="kite-muted" style="text-align:center;padding:10px;">Run Apex+ + Affinity, Universal Rescore, kite2 Diffusion, or External Docker to populate telemetry.</td></tr>';
      return;
    }

    const sorted = [...rows].sort((a, b) => {
      const sa = Number(a.hybrid_s_rank ?? -999);
      const sb = Number(b.hybrid_s_rank ?? -999);
      return sb - sa;
    });

    telemetryTbody.innerHTML = sorted
      .map((r, idx) => {
        const expPk = r.experimental_pk != null ? Number(r.experimental_pk) : null;
        const hybPk = r.hybrid_pk != null ? Number(r.hybrid_pk) : null;
        const err = expPk != null && hybPk != null ? hybPk - expPk : null;
        const isSel =
          selectedCompoundId &&
          String(r.compound_id || '').toLowerCase() === String(selectedCompoundId).toLowerCase();
        return `
          <tr class="kite-aff-row ${isSel ? 'selected' : ''}"
              data-compound-id="${escapeHtml(r.compound_id || '')}"
              data-ligand-id="${escapeHtml(r.ligand_id || '')}"
              data-run-id="${escapeHtml(r.run_id ?? '')}"
              data-pose-id="${escapeHtml(r.pose_id ?? '')}">
            <td class="mono">${idx + 1}</td>
            <td class="mono" title="${escapeHtml(r.compound_id || '')}">${escapeHtml(r.compound_id || '—')}</td>
            <td class="mono">${expPk != null ? expPk.toFixed(2) : '—'}</td>
            <td class="mono">${err != null ? (err >= 0 ? `+${err.toFixed(2)}` : err.toFixed(2)) : '—'}</td>
            <td class="mono"><strong>${hybPk != null ? hybPk.toFixed(3) : '—'}</strong></td>
            <td class="mono">${fmtOpt(r.hybrid_s_rank, 3)}</td>
            <td class="mono">${fmtOpt(r.binder_probability, 3)}</td>
            <td class="mono">${fmtOpt(r.head1, 2)} / ${fmtOpt(r.head2, 2)}</td>
            <td class="mono">${fmtOpt(r.prob1, 2)} / ${fmtOpt(r.prob2, 2)}</td>
            <td class="mono">${r.rmsd_to_anchor_a != null ? `${Number(r.rmsd_to_anchor_a).toFixed(2)} Å` : '—'}</td>
            <td class="mono">${escapeHtml(r.pose_format || '—')}</td>
            <td class="mono">${escapeHtml(r.msa_source || '—')}${r.n_msa != null ? ` (${r.n_msa})` : ''}</td>
            <td><button type="button" class="kite-btn sm kite-aff-focus-btn">View</button></td>
          </tr>
        `;
      })
      .join('');
  }

  function handleTargetClick(el) {
    const cid = el?.dataset?.compoundId || '';
    const lid = el?.dataset?.ligandId || '';
    const runIdRaw = el?.dataset?.runId;
    const poseIdRaw = el?.dataset?.poseId;
    selectedCompoundId = cid || lid || null;
    renderDockTelemetry();
    onSelectTelemetryTarget?.({
      compound_id: cid || null,
      ligand_id: lid || null,
      run_id: runIdRaw ? Number(runIdRaw) : null,
      pose_id: poseIdRaw ? Number(poseIdRaw) : null,
    });
  }

  async function ingestPoseFiles(fileList) {
    const added = [];
    for (const file of Array.from(fileList || [])) {
      if (!file) continue;
      const content = await file.text();
      if (!content.trim()) continue;
      added.push({
        case_id: file.name.replace(/\.[^.]+$/, ''),
        filename: file.name,
        content,
      });
    }
    if (added.length > 0) {
      stagedPoseFiles = stagedPoseFiles.concat(added);
      syncUiVis();
    }
  }

  // Event bindings
  for (const btn of modeButtons) {
    btn.addEventListener('click', () => setWorkflowMode(btn.dataset.aff5Mode));
  }
  weightsPresetEl?.addEventListener('change', syncUiVis);
  apexProfileEl?.addEventListener('change', syncUiVis);
  msaModeSelect?.addEventListener('change', syncUiVis);
  dockerDriverEl?.addEventListener('change', syncUiVis);
  modeSelect?.addEventListener('change', syncUiVis);
  primaryMethodEl?.addEventListener('change', renderDockTelemetry);

  btnBrowseWeights?.addEventListener('click', async () => {
    const p = await onPickAffinityPath?.('kaff_weights');
    if (p && weightsPathEl) {
      weightsPresetEl.value = 'custom';
      weightsPathEl.value = p;
      syncUiVis();
    }
  });
  btnBrowseMsa?.addEventListener('click', async () => {
    const p = await (onPickAffinityPath?.('msa_a3m') ?? onPickBinaryFile?.('msa_a3m'));
    if (p && msaPathEl) {
      const prev = msaPathEl.value.trim();
      msaPathEl.value = prev ? `${prev}, ${p}` : p;
    }
  });
  btnBrowseCache?.addEventListener('click', async () => {
    const d = await onPickAffinityPath?.('msa_cache_dir');
    if (d && msaCacheEl) msaCacheEl.value = d;
  });

  btnDoctor?.addEventListener('click', () => {
    const cfg = getAffinityConfig();
    onRunDoctor?.({ weights_path: cfg.weights_path });
  });
  btnRunApex?.addEventListener('click', () => {
    const cfg = getAffinityConfig();
    const sel = apexProfileEl?.value || 'apex_plus';
    const isNative = sel === 'dock_native';
    onRunApexPlusAffinity?.({
      scope: apexScopeEl?.value === 'batch' ? 'batch' : 'single',
      pipeline: isNative ? 'dock_native' : 'dock',
      profile: isNative ? 'apex' : sel,
      affinity: cfg,
    });
  });

  btnAddPoseFiles?.addEventListener('click', () => inputPoseFiles?.click());
  inputPoseFiles?.addEventListener('change', async () => {
    await ingestPoseFiles(inputPoseFiles.files);
    inputPoseFiles.value = '';
  });
  btnClearPoseFiles?.addEventListener('click', () => {
    stagedPoseFiles = [];
    syncUiVis();
  });
  dropzoneEl?.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzoneEl.classList.add('dragover');
  });
  dropzoneEl?.addEventListener('dragleave', () => dropzoneEl.classList.remove('dragover'));
  dropzoneEl?.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropzoneEl.classList.remove('dragover');
    if (e.dataTransfer?.files?.length) {
      await ingestPoseFiles(e.dataTransfer.files);
    }
  });
  btnRunUniversal?.addEventListener('click', () => {
    const cfg = getAffinityConfig();
    onRunUniversalScoreBatch?.({
      items: stagedPoseFiles.map((f) => ({ ...f })),
      affinity: cfg,
    });
  });
  btnRescoreActive?.addEventListener('click', () => {
    onRescoreActiveRun?.({ affinity: getAffinityConfig() });
  });

  btnRunKite2?.addEventListener('click', () => {
    const cfg = getAffinityConfig();
    onRunKite2Diffusion?.({
      seed: parsePositiveIntOrNull(kite2SeedEl?.value) ?? cfg.affinity_seed ?? 20261201,
      weights_path: cfg.weights_path,
      rescore_with_affinity: Boolean(kite2RescoreChk?.checked),
      affinity: cfg,
    });
  });

  btnRunDocker?.addEventListener('click', () => {
    const cfg = getAffinityConfig();
    const extraRaw = String(dockerExtraArgsEl?.value || '').trim();
    const extraArgs = extraRaw ? extraRaw.split(/\s+/).filter(Boolean) : [];
    onRunExternalDocker?.({
      driver: dockerDriverEl?.value || 'vina',
      custom_template: dockerTemplateEl?.value.trim() || null,
      docker_bin_path: dockerBinEl?.value.trim() || null,
      extra_docker_args: extraArgs,
      affinity: cfg,
    });
  });

  btnLoadExp?.addEventListener('click', () => inputExpFile?.click());
  inputExpFile?.addEventListener('change', async () => {
    const file = inputExpFile.files?.[0];
    if (!file) return;
    const text = await file.text();
    if (/\.sdf$/i.test(file.name)) {
      loadedSdfExpText = text;
      if (expTextarea) expTextarea.value = `# Loaded SDF tags from ${file.name} (${text.length} bytes)`;
    } else {
      loadedSdfExpText = null;
      if (expTextarea) expTextarea.value = text;
    }
    inputExpFile.value = '';
  });

  btnValidate?.addEventListener('click', () => {
    const txt = expTextarea?.value || '';
    const isSdfMarker = Boolean(loadedSdfExpText && txt.startsWith('# Loaded SDF'));
    const cutoff = Number(cutoffPkEl?.value ?? 7.0);
    onEvaluateBenchmark?.({
      batch_id: lastBatchReport?.batch_id || null,
      run_ids: lastUniversalReport?.items?.map((i) => i.run_id).filter((r) => r != null) || [],
      experimental_csv: isSdfMarker ? null : txt,
      experimental_sdf: isSdfMarker ? loadedSdfExpText : null,
      default_unit: expUnitEl?.value || 'pk',
      active_cutoff_pk: Number.isFinite(cutoff) ? cutoff : 7.0,
    });
  });

  btnExportCsv?.addEventListener('click', () => onExportAffinityCsv?.());
  btnExportXlsx?.addEventListener('click', () => onExportXlsx?.());
  btnSaveProj?.addEventListener('click', () => onSaveProject?.());
  btnExportSvg?.addEventListener('click', () => {
    const svg = buildCombinedAffinitySvgSheet(lastValidationReport, currentTelemetryRows(), {
      methodId: primaryMethodEl?.value || null,
    });
    onDownloadArtifact?.({
      filename: 'kite_affinity_charts.svg',
      mimeType: 'image/svg+xml;charset=utf-8',
      content: svg,
      filterName: 'SVG Vector Graphic',
      extensions: ['svg'],
    });
  });

  btnDockToggle?.addEventListener('click', () => {
    dockCollapsed = !dockCollapsed;
    if (dockBodyEl) dockBodyEl.style.display = dockCollapsed ? 'none' : 'flex';
    if (dockEl) dockEl.style.height = dockCollapsed ? '106px' : `${dockHeightPx}px`;
    btnDockToggle.textContent = dockCollapsed ? 'Expand' : 'Collapse';
  });

  if (dockResizer && dockEl) {
    let dragStartY = 0;
    let dragStartH = dockHeightPx;
    const onMove = (ev) => {
      const dy = dragStartY - ev.clientY;
      dockHeightPx = Math.max(190, Math.min(540, dragStartH + dy));
      dockEl.style.height = `${dockHeightPx}px`;
    };
    const onUp = () => {
      dockEl.classList.remove('is-resizing');
      globalThis.window?.removeEventListener('pointermove', onMove);
      globalThis.window?.removeEventListener('pointerup', onUp);
    };
    dockResizer.addEventListener('pointerdown', (ev) => {
      dragStartY = ev.clientY;
      dragStartH = dockEl.getBoundingClientRect().height || dockHeightPx;
      dockEl.classList.add('is-resizing');
      globalThis.window?.addEventListener('pointermove', onMove);
      globalThis.window?.addEventListener('pointerup', onUp);
    });
  }

  dockEl?.addEventListener('click', (ev) => {
    const methodBar = ev.target?.closest?.('.kite-aff-method-bar');
    if (methodBar?.dataset?.methodId && primaryMethodEl) {
      primaryMethodEl.value = methodBar.dataset.methodId;
      renderDockTelemetry();
      return;
    }
    const pt = ev.target?.closest?.('.kite-aff-pt');
    if (pt) {
      handleTargetClick(pt);
      return;
    }
    const row = ev.target?.closest?.('.kite-aff-row');
    if (row) {
      handleTargetClick(row);
    }
  });

  syncUiVis();
  renderDockTelemetry();

  const fmtElapsedSec = (ms) => `${(Math.max(0, Number(ms) || 0) / 1000).toFixed(1)}s`;

  function resolveBusyButton(action) {
    const resolvedAction =
      action ||
      (activeWorkflowMode === 'universal_rescore'
        ? 'universal'
        : activeWorkflowMode === 'kite2_diffusion'
          ? 'kite2'
          : activeWorkflowMode === 'external_docker'
            ? 'docker'
            : 'apex');
    switch (resolvedAction) {
      case 'universal':
        return btnRunUniversal;
      case 'rescore_active':
        return btnRescoreActive;
      case 'kite2':
        return btnRunKite2;
      case 'docker':
        return btnRunDocker;
      case 'validate':
        return btnValidate;
      case 'doctor':
        return btnDoctor;
      case 'apex':
      default:
        return btnRunApex;
    }
  }

  function restoreIdleButtonLabels() {
    if (btnRunUniversal) btnRunUniversal.textContent = 'Run Score Batch';
    if (btnRescoreActive) btnRescoreActive.textContent = 'Rescore Active Run';
    if (btnRunKite2) btnRunKite2.textContent = 'Generate kite2 Diffusion Poses';
    if (btnRunDocker) btnRunDocker.textContent = 'Run External Docker + Boltz-2 GPU';
    if (btnValidate) btnValidate.textContent = 'Evaluate Benchmark';
    if (btnDoctor) btnDoctor.textContent = 'Verify GPU & Weights (Doctor)';
    syncUiVis();
  }

  function updateActiveButtonProgressLabel(elapsedMsOverride = null) {
    if (!busy) return;
    const btn = resolveBusyButton(activeBusyAction);
    if (!btn) return;
    const ms =
      elapsedMsOverride !== null && elapsedMsOverride !== undefined
        ? Number(elapsedMsOverride)
        : Math.max(0, Date.now() - (progressStartWallMs || Date.now()));
    const secStr = fmtElapsedSec(ms);
    const stageClean = String(progressStageText || 'Running...').trim();
    const shortStage = stageClean.length > 26 ? `${stageClean.slice(0, 25)}…` : stageClean;
    btn.textContent = `${progressCurrentPct}% · ${shortStage} (${secStr})`;
  }

  function renderProgressSteps() {
    if (!progressStepsEl) return;
    progressStepsEl.innerHTML = progressStepsList
      .map(
        (step) => `
          <div class="kite-dock-progress-step ${step.done ? 'is-done' : 'is-active'}">
            <span>${step.done ? '&#10003;' : '&#9679;'} ${escapeHtml(step.stage)}</span>
            <span class="kite-mono-meta">${escapeHtml(step.elapsedSec)}</span>
          </div>`
      )
      .join('');
  }

  function setProgress(evt) {
    if (!evt) {
      if (progressTimer) {
        clearInterval(progressTimer);
        progressTimer = null;
      }
      progressStartWallMs = 0;
      progressCurrentPct = 0;
      progressStageText = 'Starting...';
      progressStepsList = [];
      if (progressPanelEl) progressPanelEl.style.display = 'none';
      if (progressNoteEl) {
        progressNoteEl.style.display = 'none';
        progressNoteEl.textContent = '';
      }
      if (progressStepsEl) progressStepsEl.innerHTML = '';
      return;
    }

    if (!progressStartWallMs) {
      progressStartWallMs = Date.now();
    }
    if (progressPanelEl) progressPanelEl.style.display = 'block';
    const rawPct = Math.round(Number(evt.percent ?? 0));
    const pct = Number.isFinite(rawPct)
      ? Math.max(progressCurrentPct, Math.min(100, rawPct))
      : progressCurrentPct;
    progressCurrentPct = pct;

    const elapsedMs = Number.isFinite(Number(evt.elapsed_ms))
      ? Math.max(0, Number(evt.elapsed_ms))
      : Math.max(0, Date.now() - progressStartWallMs);
    const elapsedText = fmtElapsedSec(elapsedMs);
    if (progressPctEl) progressPctEl.textContent = `${pct}%`;
    if (progressElapsedEl) progressElapsedEl.textContent = elapsedText;
    if (progressFillEl) progressFillEl.style.width = `${pct}%`;

    const stage = String(evt.stage || '').trim();
    if (stage) {
      progressStageText = stage;
      if (progressStageEl) progressStageEl.textContent = stage;
      if (runBadge && busy) {
        const shortBadgeStage = stage.length > 22 ? `${stage.slice(0, 21)}…` : stage;
        runBadge.textContent = `${pct}% · ${shortBadgeStage}`;
        runBadge.className = 'kite-badge warn';
      }
      if (
        progressStepsList.length === 1 &&
        progressStepsList[0].stage.startsWith('Starting')
      ) {
        progressStepsList = [];
      }
      const prev = progressStepsList[progressStepsList.length - 1];
      if (!prev || prev.stage !== stage) {
        for (const item of progressStepsList) item.done = true;
        progressStepsList.push({
          stage,
          elapsedSec: elapsedText,
          done: pct >= 100,
        });
      } else {
        prev.elapsedSec = elapsedText;
        if (pct >= 100) prev.done = true;
      }
      renderProgressSteps();
    }

    if (evt.detail && progressNoteEl) {
      progressNoteEl.style.display = 'block';
      progressNoteEl.textContent = String(evt.detail);
    }
    updateActiveButtonProgressLabel(elapsedMs);
  }

  return {
    getAffinityConfig,
    setWorkflowMode,
    isBusy() {
      return busy;
    },
    setProgress,
    setBusy(nextBusy, label = '', opts = {}) {
      busy = Boolean(nextBusy);
      for (const btn of [btnDoctor, btnRunApex, btnRunUniversal, btnRescoreActive, btnRunKite2, btnRunDocker, btnValidate]) {
        if (btn) btn.disabled = busy;
      }
      if (progressTimer) {
        clearInterval(progressTimer);
        progressTimer = null;
      }
      if (busy) {
        activeBusyAction = opts?.action || null;
        progressStartWallMs = Date.now();
        progressCurrentPct = 0;
        progressStageText = String(label || '').trim() || 'Starting...';
        progressStepsList = [
          { stage: progressStageText, elapsedSec: '0.0s', done: false },
        ];
        if (progressPanelEl) progressPanelEl.style.display = 'block';
        if (progressStageEl) progressStageEl.textContent = progressStageText;
        if (progressPctEl) progressPctEl.textContent = '0%';
        if (progressElapsedEl) progressElapsedEl.textContent = '0.0s';
        if (progressFillEl) progressFillEl.style.width = '0%';
        if (progressNoteEl) {
          progressNoteEl.style.display = 'none';
          progressNoteEl.textContent = '';
        }
        renderProgressSteps();
        if (runBadge) {
          runBadge.textContent = '0% · Running';
          runBadge.className = 'kite-badge warn';
        }
        updateActiveButtonProgressLabel(0);
        if (typeof setInterval === 'function') {
          progressTimer = setInterval(() => {
            const elapsedMs = Math.max(0, Date.now() - (progressStartWallMs || Date.now()));
            if (progressElapsedEl) {
              progressElapsedEl.textContent = fmtElapsedSec(elapsedMs);
            }
            updateActiveButtonProgressLabel(elapsedMs);
          }, 100);
          progressTimer?.unref?.();
        }
      } else {
        activeBusyAction = null;
        restoreIdleButtonLabels();
        const elapsedText =
          progressStartWallMs > 0
            ? fmtElapsedSec(Date.now() - progressStartWallMs)
            : '0.0s';
        if (opts?.failed) {
          if (progressElapsedEl && progressStartWallMs > 0) {
            progressElapsedEl.textContent = elapsedText;
          }
          if (runBadge) {
            runBadge.textContent = 'Failed';
            runBadge.className = 'kite-badge err';
          }
          if (opts.errorMessage && progressNoteEl) {
            progressNoteEl.style.display = 'block';
            progressNoteEl.textContent = String(opts.errorMessage);
          }
        } else if (progressStartWallMs > 0) {
          progressCurrentPct = 100;
          if (progressPctEl) progressPctEl.textContent = '100%';
          if (progressFillEl) progressFillEl.style.width = '100%';
          if (progressElapsedEl) progressElapsedEl.textContent = elapsedText;
          if (progressStageEl) progressStageEl.textContent = 'Complete';
          for (const item of progressStepsList) item.done = true;
          renderProgressSteps();
          if (runBadge) {
            runBadge.textContent = `Complete · ${elapsedText}`;
            runBadge.className = 'kite-badge ok';
          }
        } else if (runBadge) {
          runBadge.textContent = 'Ready';
          runBadge.className = 'kite-badge accent';
        }
      }
    },
    setCapabilities(caps, doctorReport = null) {
      lastCapabilities = caps || null;
      if (tierBadge) {
        const tierLabel = caps?.supports_apex_plus
          ? 'Apex+ + Affinity'
          : caps?.supports_boltz2_affinity
            ? 'Apex + Affinity'
            : caps?.resolved_affinity_bin_path
              ? 'kite-affinity'
              : 'Unavailable';
        tierBadge.textContent = tierLabel;
        tierBadge.className = `kite-badge ${caps?.resolved_affinity_bin_path || caps?.supports_boltz2_affinity ? 'ok' : 'warn'}`;
      }
      const gpu = doctorReport?.boltz2_gpu || null;
      if (headsPill) {
        const ok = Boolean(gpu?.has_affinity_heads ?? caps?.supports_universal_rescore);
        headsPill.textContent = ok ? 'Affinity Heads: Ready' : 'Affinity Heads: —';
        headsPill.className = `kite-badge ${ok ? 'ok' : ''}`;
      }
      if (diffPill) {
        const ok = Boolean(gpu?.has_structure_diffusion ?? caps?.supports_apex_plus);
        diffPill.textContent = ok ? 'kite2 Diffusion: Ready' : 'kite2 Diffusion: —';
        diffPill.className = `kite-badge ${ok ? 'ok' : ''}`;
      }
      if (gpuNameEl) {
        gpuNameEl.textContent = gpu?.device || doctorReport?.cnn_device || 'CPU / Auto';
      }
      if (vramTextEl) {
        const used = gpu?.vram_used_mib != null ? `${Number(gpu.vram_used_mib).toFixed(0)}` : '—';
        const tot = gpu?.vram_total_mib != null ? `${Number(gpu.vram_total_mib).toFixed(0)} MiB` : '—';
        const pay = gpu?.payload_mb != null ? ` · ${Number(gpu.payload_mb).toFixed(1)} MB` : '';
        vramTextEl.textContent = `${used} / ${tot}${pay}`;
      }
      if (vramFillEl) {
        const pct =
          gpu?.vram_used_mib != null && gpu?.vram_total_mib > 0
            ? Math.max(2, Math.min(100, (gpu.vram_used_mib / gpu.vram_total_mib) * 100))
            : 0;
        vramFillEl.style.width = `${pct.toFixed(1)}%`;
      }
      if (coldTextEl) {
        coldTextEl.textContent = gpu?.cold_ready_s != null ? `${Number(gpu.cold_ready_s).toFixed(2)} s` : '—';
      }
      syncUiVis();
    },
    setDockingResult(result) {
      lastDockingResult = result || null;
      if (dockSourceBadge && result) {
        dockSourceBadge.textContent = `Run #${result.run_id ?? '—'} · ${result.complex_id || ''}`;
        dockSourceBadge.className = 'kite-badge ok';
      }
      syncUiVis();
      renderDockTelemetry();
    },
    setBatchReport(report) {
      lastBatchReport = report || null;
      if (dockSourceBadge && report) {
        dockSourceBadge.textContent = `Batch ${report.batch_id} (${report.boltz2_rescored_count || report.completed_ligands}/${report.total_ligands})`;
        dockSourceBadge.className = `kite-badge ${report.boltz2_affinity_enabled ? 'ok' : 'accent'}`;
      }
      syncUiVis();
      renderDockTelemetry();
    },
    setUniversalBatchReport(report) {
      lastUniversalReport = report || null;
      if (dockSourceBadge && report) {
        dockSourceBadge.textContent = `Score-Batch (${report.completed_items}/${report.total_items})`;
        dockSourceBadge.className = 'kite-badge ok';
      }
      syncUiVis();
      renderDockTelemetry();
    },
    setApexSupportReport(report) {
      if (report?.updated_run) {
        lastDockingResult = report.updated_run;
      }
      if (kite2DiagEl && report) {
        const nValid = report.exported_pose_count ?? 0;
        const meanRmsd =
          Array.isArray(report.samples) && report.samples.length > 0
            ? (
                report.samples.reduce((s, x) => s + Number(x.fixed_x0_rmsd || 0), 0) /
                report.samples.length
              ).toFixed(3)
            : '—';
        kite2DiagEl.textContent = `kite2 ${report.status}: ${nValid} valid poses in ${Number(report.wall_s_in_process || 0).toFixed(2)}s (mean fixed_x0_rmsd=${meanRmsd} Å)`;
      }
      syncUiVis();
      renderDockTelemetry();
    },
    setValidationReport(report) {
      lastValidationReport = report || null;
      if (valBadge) {
        if (report) {
          valBadge.textContent = `${report.matched_count} matched`;
          valBadge.className = `kite-badge ${report.matched_count > 0 ? 'ok' : 'warn'}`;
        } else {
          valBadge.textContent = 'No Data';
          valBadge.className = 'kite-badge';
        }
      }
      if (dockSourceBadge && report) {
        dockSourceBadge.textContent = `${report.source_label || 'Benchmark'} (${report.matched_count} matched)`;
        dockSourceBadge.className = 'kite-badge ok';
      }
      renderDockTelemetry();
    },
  };
}
