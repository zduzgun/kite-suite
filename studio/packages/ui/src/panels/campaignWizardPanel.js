// SPDX-License-Identifier: Apache-2.0
/**
 * KITE Studio Multi-Protein Campaign Wizard, Protein Groups, Ligand Sets,
 * and Non-Blocking Inline Ligand Import Assignment Controller.
 *
 * Single source of truth: operates directly on the workbench's multi-target state
 * and delegates all scientific resolution / preflight checks to Rust `resolve_campaign`.
 */

import { SSS_SURFACE_PRESETS } from '@kite-studio/scene';

const FOLDER_MEMORY_STORAGE_KEY = 'kite-studio.campaignFolderMemory.v1';

const GROUP_PALETTE = ['#0b63ce', '#0f766e', '#7c3aed', '#b45309', '#be123c', '#0369a1'];

function escHtml(v) {
  return String(v ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function slugify(text, fallback = 'set') {
  const cleaned = String(text || '')
    .toLowerCase()
    .replace(/\.[^.]+$/, '')
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 36);
  return cleaned || fallback;
}

function readFolderMemory() {
  try {
    if (typeof localStorage === 'undefined') return {};
    const raw = localStorage.getItem(FOLDER_MEMORY_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : {};
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function writeFolderMemory(map) {
  try {
    if (typeof localStorage === 'undefined') return;
    localStorage.setItem(FOLDER_MEMORY_STORAGE_KEY, JSON.stringify(map || {}));
  } catch {
    // Ignore storage quota or headless mock errors
  }
}

export function renderImportAssignBarHtml() {
  return `
    <div id="ligand-import-assign-bar" class="kite-import-assign-bar" style="display:none;" role="region" aria-label="Assign imported ligands to proteins">
      <div class="kite-import-assign-head">
        <span class="kite-import-assign-title" id="import-assign-title">Ligands imported</span>
        <button id="btn-import-assign-close" class="kite-icon-btn" type="button" title="Assign later (Esc)">&times;</button>
      </div>
      <div class="kite-import-assign-set-row">
        <label class="kite-field-inline">
          <span>Set</span>
          <input id="import-assign-set-name" class="kite-text-input mono" type="text" placeholder="Ligand set name..." />
        </label>
      </div>
      <div class="kite-import-assign-quick" id="import-assign-quick-btns"></div>
      <div class="kite-import-assign-targets" id="import-assign-target-chips"></div>
      <div class="kite-import-assign-footer">
        <label class="kite-check-inline">
          <input id="import-assign-remember-chk" type="checkbox" />
          <span>Remember for this source</span>
        </label>
        <div class="kite-import-assign-actions">
          <button id="btn-import-assign-later" class="kite-btn sm" type="button">Assign Later</button>
          <button id="btn-import-assign-apply" class="kite-btn primary sm" type="button" disabled>Apply</button>
        </div>
      </div>
    </div>
    <div id="ligand-import-toast" class="kite-import-toast" style="display:none;" role="status"></div>
  `;
}

export function renderBatchWizardOverlayHtml() {
  return `
    <section id="batch-wizard-overlay" class="kite-wizard-overlay" style="display:none;" aria-label="Multi-Protein Batch Setup Wizard">
      <div class="kite-wizard-topbar">
        <button id="btn-wizard-exit" class="kite-btn sm" type="button" title="Return to normal Batch panel (changes are kept)">&larr; Exit Wizard</button>
        <span class="kite-wizard-title">Batch Setup Wizard</span>
        <div class="kite-wizard-top-tools">
          <button id="btn-wizard-import-json" class="kite-btn sm" type="button" title="Load .kitecampaign.json template">Load</button>
          <button id="btn-wizard-export-json" class="kite-btn sm" type="button" title="Save .kitecampaign.json template">Save</button>
          <input id="input-wizard-campaign-json" type="file" accept=".json,.kitecampaign.json" style="display:none" />
        </div>
      </div>

      <div class="kite-wizard-stepper" role="tablist" aria-label="Wizard Steps">
        <button type="button" class="kite-wiz-step active" data-wiz-step="1" role="tab" aria-selected="true">
          <span class="kite-wiz-step-num">1</span>
          <span class="kite-wiz-step-lbl">Proteins</span>
        </button>
        <button type="button" class="kite-wiz-step" data-wiz-step="2" role="tab" aria-selected="false">
          <span class="kite-wiz-step-num">2</span>
          <span class="kite-wiz-step-lbl">Pockets</span>
        </button>
        <button type="button" class="kite-wiz-step" data-wiz-step="3" role="tab" aria-selected="false">
          <span class="kite-wiz-step-num">3</span>
          <span class="kite-wiz-step-lbl">Ligands</span>
        </button>
        <button type="button" class="kite-wiz-step" data-wiz-step="4" role="tab" aria-selected="false">
          <span class="kite-wiz-step-num">4</span>
          <span class="kite-wiz-step-lbl">Engine &amp; Run</span>
        </button>
      </div>

      <div class="kite-wizard-body">
        <!-- STEP 1: PROTEINS & GROUPS -->
        <div class="kite-wiz-pane" data-wiz-pane="1">
          <div class="kite-wiz-section-head">
            <span class="kite-card-title">1. Target Proteins &amp; Groups</span>
            <button id="btn-wiz-add-proteins" class="kite-btn soft sm" type="button">+ Add Proteins</button>
          </div>
          <div class="kite-wiz-campaign-name-row">
            <input id="wiz-campaign-name" class="kite-text-input" type="text" placeholder="Campaign name (e.g. Kinase Selectivity Panel)..." aria-label="Campaign Name" />
          </div>
          <div id="wiz-step1-targets" class="kite-wiz-list"></div>

          <div class="kite-wiz-subcard">
            <div class="kite-wiz-section-head" style="margin-bottom:6px;">
              <span class="kite-card-title">Protein Groups (Optional)</span>
              <span class="kite-badge" id="wiz-groups-count">0 groups</span>
            </div>
            <div class="kite-wiz-group-create">
              <input id="wiz-new-group-name" class="kite-text-input" type="text" placeholder="New group name (e.g. Kinases, Off-Targets)..." />
              <button id="btn-wiz-create-group" class="kite-btn soft sm" type="button">+ Group</button>
            </div>
            <div id="wiz-groups-list" class="kite-wiz-groups-list"></div>
          </div>
        </div>

        <!-- STEP 2: POCKETS / CAVITIES & PREP -->
        <div class="kite-wiz-pane" data-wiz-pane="2" style="display:none;">
          <div class="kite-wiz-section-head">
            <span class="kite-card-title">2. Binding Pockets &amp; Prep</span>
            <div class="kite-wiz-filter-pills">
              <button id="btn-wiz-pockets-review" class="kite-chip sm" type="button">Needs Review (0)</button>
              <button id="btn-wiz-pockets-all" class="kite-chip sm active" type="button">All Targets</button>
            </div>
          </div>
          <div class="kite-wiz-hint">Click any protein to inspect and adjust its 3D Grid Box live in Mol* on the right. Apo proteins require either a Custom Box or explicit Blind confirmation.</div>
          <div id="wiz-step2-pockets" class="kite-wiz-list"></div>
          <div id="wiz-step2-box-editor" class="kite-wiz-subcard" style="display:none;">
            <div class="kite-wiz-section-head" style="margin-bottom:6px;">
              <span class="kite-card-title" id="wiz-box-editor-title">3D Grid Box Editor</span>
              <span class="kite-badge accent" id="wiz-box-editor-badge">Custom</span>
            </div>
            <div class="kite-action-row" style="margin-bottom:6px;">
              <button id="btn-wiz-box-auto" class="kite-btn sm" type="button">Auto-Box Ligand</button>
              <button id="btn-wiz-box-blind" class="kite-btn sm" type="button">Whole-Receptor (Blind)</button>
            </div>
            <div class="kite-wiz-box-grid">
              <label>Cx <input id="wiz-box-cx" class="kite-num-input mono" type="number" step="0.5" /></label>
              <label>Cy <input id="wiz-box-cy" class="kite-num-input mono" type="number" step="0.5" /></label>
              <label>Cz <input id="wiz-box-cz" class="kite-num-input mono" type="number" step="0.5" /></label>
              <label>Sx <input id="wiz-box-sx" class="kite-num-input mono" type="number" step="0.5" min="6" max="200" /></label>
              <label>Sy <input id="wiz-box-sy" class="kite-num-input mono" type="number" step="0.5" min="6" max="200" /></label>
              <label>Sz <input id="wiz-box-sz" class="kite-num-input mono" type="number" step="0.5" min="6" max="200" /></label>
            </div>
          </div>
        </div>

        <!-- STEP 3: LIGAND SETS & MAPPING MATRIX -->
        <div class="kite-wiz-pane" data-wiz-pane="3" style="display:none;">
          <div class="kite-wiz-section-head">
            <span class="kite-card-title">3. Ligand Sets &amp; Target Mapping</span>
            <button id="btn-wiz-add-ligands" class="kite-btn soft sm" type="button">+ Add Ligands</button>
          </div>
          <div class="kite-wiz-quick-presets">
            <button id="btn-wiz-map-all" class="kite-btn sm" type="button" title="Assign every ligand set to every selected protein">All &times; All</button>
            <button id="btn-wiz-map-clear" class="kite-btn sm" type="button" title="Clear all set-to-protein assignments">Clear Matrix</button>
            <span class="kite-badge" id="wiz-sets-count">0 sets</span>
          </div>
          <div id="wiz-step3-matrix-host" class="kite-wiz-matrix-host"></div>
        </div>

        <!-- STEP 4: ENGINE, PREFLIGHT DRY-RUN & LAUNCH -->
        <div class="kite-wiz-pane" data-wiz-pane="4" style="display:none;">
          <div class="kite-wiz-section-head">
            <span class="kite-card-title">4. Docking Engine &amp; Preflight Plan</span>
            <span class="kite-badge" id="wiz-preflight-badge">Checking...</span>
          </div>
          <div id="wiz-step4-engine-slot" class="kite-wiz-engine-slot"></div>

          <div class="kite-wiz-subcard kite-wiz-output-card" id="wiz-output-card">
            <div class="kite-wiz-section-head" style="margin-bottom:4px;">
              <span class="kite-card-title">Output Folder &amp; Deliverables</span>
              <span class="kite-badge accent" id="wiz-output-badge">Publication Kit</span>
            </div>
            <label class="kite-check-label" style="margin-bottom:6px;font-weight:600;">
              <input id="wiz-out-enabled" type="checkbox" checked />
              <span>Create structured output folder automatically after campaign</span>
            </label>
            <div id="wiz-out-controls">
              <div class="kite-wiz-row" style="margin-bottom:5px;">
                <input id="wiz-out-dir" class="kite-text-input mono" type="text" placeholder="Default: Documents/KITE-Campaigns" aria-label="Campaign output directory" />
                <button id="btn-wiz-out-browse" class="kite-btn soft sm" type="button">Browse&hellip;</button>
              </div>
              <div class="kite-prep-grid" style="margin-bottom:6px;">
                <div class="kite-field">
                  <label for="wiz-out-folder">Subfolder Name</label>
                  <input id="wiz-out-folder" class="kite-text-input mono" type="text" placeholder="Auto: campaign_timestamp" />
                </div>
                <div class="kite-field">
                  <label for="wiz-out-top-k">2D / 3D Visual Scope</label>
                  <select id="wiz-out-top-k" class="kite-select-sm">
                    <option value="1">Top 1 / protein</option>
                    <option value="3" selected>Top 3 / protein</option>
                    <option value="5">Top 5 / protein</option>
                    <option value="10">Top 10 / protein</option>
                    <option value="0">All completed pairs</option>
                  </select>
                </div>
              </div>

              <div class="kite-chip-row compact" id="wiz-out-presets" style="margin-bottom:7px;">
                <button type="button" class="kite-chip sm" data-wiz-out-preset="data_struct">Data + Structures</button>
                <button type="button" class="kite-chip sm active" data-wiz-out-preset="publication">Publication Kit</button>
                <button type="button" class="kite-chip sm" data-wiz-out-preset="full_archive">Full Archive</button>
              </div>

              <div class="kite-wiz-out-group">
                <div class="kite-wiz-out-group-title">3D Structures</div>
                <div class="kite-wiz-out-grid">
                  <label class="kite-check-label"><input id="wiz-out-pdb" type="checkbox" checked /><span>Top-1 Complexes (.pdb)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-sdf" type="checkbox" checked /><span>Top-1 Single Ligands (.sdf)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-all-sdf" type="checkbox" /><span>All Docked Poses (.sdf)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-pockets" type="checkbox" checked /><span>Pocket Boxes (box.json/txt)</span></label>
                </div>
              </div>

              <div class="kite-wiz-out-group">
                <div class="kite-wiz-out-group-title">Data Tables &amp; Reports</div>
                <div class="kite-wiz-out-grid">
                  <label class="kite-check-label"><input id="wiz-out-matrix" type="checkbox" checked /><span>Matrix CSV + Excel (.xlsx)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-per-protein" type="checkbox" checked /><span>Per-Protein CSV (+Boltz-2)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-interactions" type="checkbox" checked /><span>Interactions Summary (.csv)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-html" type="checkbox" checked /><span>HTML Report (REPORT.html)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-manifest" type="checkbox" checked /><span>Manifest + Spec (.json)</span></label>
                </div>
              </div>

              <div class="kite-wiz-out-group">
                <div class="kite-wiz-out-group-title">2D Pocket Interaction Diagrams</div>
                <div class="kite-wiz-out-grid">
                  <label class="kite-check-label"><input id="wiz-out-2d-svg" type="checkbox" checked /><span>2D Diagrams (.svg)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-2d-png" type="checkbox" /><span>2D Diagrams (.png)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-2d-json" type="checkbox" /><span>2D Layout Data (.json)</span></label>
                  <div class="kite-field" style="margin:0;">
                    <select id="wiz-out-2d-theme" class="kite-select-xs" aria-label="2D Diagram Theme" title="2D Diagram Color Theme">
                      <option value="nature-mineral" selected>Theme: Nature Mineral</option>
                      <option value="cell-botanical">Theme: Cell Botanical</option>
                      <option value="science-powder">Theme: Science Powder</option>
                      <option value="goodsell-ink">Theme: Goodsell Ink</option>
                      <option value="okabe-ito">Theme: Okabe-Ito CVD</option>
                    </select>
                  </div>
                </div>
              </div>

              <div class="kite-wiz-out-group">
                <div class="kite-wiz-out-group-title">3D Figures, Viewer Scripts &amp; Archive</div>
                <div class="kite-wiz-out-grid">
                  <label class="kite-check-label"><input id="wiz-out-3d-molstar" type="checkbox" checked /><span>Mol* 3D Snapshots (.png)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-3d-studio" type="checkbox" /><span>Studio Path-Traced (.png)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-3d-glb" type="checkbox" /><span>3D Scene Models (.glb)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-3d-clay" type="checkbox" checked /><span>SSS 3D Surface</span></label>
                  <div class="kite-field" style="margin:0;">
                    <select id="wiz-out-3d-sss-preset" class="kite-select-xs" aria-label="3D SSS Surface Finish" title="3D Subsurface Scattering Surface Finish Preset">
                      ${SSS_SURFACE_PRESETS.map(
                        (p) =>
                          `<option value="${escHtml(p.id)}" ${p.id === 'warm-beeswax' ? 'selected' : ''}>SSS: ${escHtml(p.shortLabel)}${p.id === 'warm-beeswax' ? ' (#5)' : ''}</option>`
                      ).join('')}
                    </select>
                  </div>
                  <label class="kite-check-label"><input id="wiz-out-3d-labels" type="checkbox" checked /><span>Contact Residues &amp; Labels</span></label>
                  <label class="kite-check-label"><input id="wiz-out-scripts" type="checkbox" checked /><span>PyMOL (.pml) &amp; ChimeraX (.cxc)</span></label>
                  <label class="kite-check-label"><input id="wiz-out-kiteproj" type="checkbox" /><span>Full Project (.kiteproj)</span></label>
                </div>
              </div>
            </div>
          </div>

          <div class="kite-wiz-subcard" id="wiz-preflight-card">
            <div class="kite-wiz-preflight-stats" id="wiz-preflight-stats"></div>
            <div id="wiz-preflight-diagnostics" class="kite-wiz-diagnostics"></div>
          </div>
        </div>
      </div>

      <div class="kite-wizard-footer">
        <div class="kite-wizard-summary-bar" id="wiz-footer-summary">0 targets · 0 sets · 0 pairs</div>
        <div class="kite-wizard-nav">
          <button id="btn-wiz-prev" class="kite-btn sm" type="button" disabled>&lsaquo; Back</button>
          <button id="btn-wiz-next" class="kite-btn primary sm" type="button">Next &rsaquo;</button>
          <button id="btn-wiz-launch" class="kite-btn primary sm" type="button" style="display:none;" disabled>&#9654; Launch Campaign</button>
        </div>
      </div>
    </section>
  `;
}

export function createCampaignWizardController({
  mount,
  escapeHtml,
  getComplexInventory,
  getVisibleMultiTargets,
  getSelectedTargetIds,
  setTargetChecked,
  getTargetBoxMode,
  setTargetBoxMode,
  getTargetBoxSummary,
  getActiveComplexId,
  getLigandLibrary,
  getInspectorWidth,
  setInspectorWidth,
  getDockPipeline,
  setDockPipeline,
  onMountEngineCardInStep4,
  getBatchEngineSummaryText,
  onAddProteinsClick,
  onAddLigandsClick,
  onFocusProteinIn3D,
  onAutoBoxForProtein,
  onBlindBoxForProtein,
  onCustomBoxEdit,
  onResolveCampaign,
  onSyncOverridesToWorkbench,
  onLaunchCampaign,
  onExportCampaignFile,
  onPickOutputDir,
  onWizardToggle,
}) {
  const overlay = mount.querySelector('#batch-wizard-overlay');
  const importBar = mount.querySelector('#ligand-import-assign-bar');
  const importToast = mount.querySelector('#ligand-import-toast');
  const importTitle = mount.querySelector('#import-assign-title');
  const importSetNameInput = mount.querySelector('#import-assign-set-name');
  const importQuickBtns = mount.querySelector('#import-assign-quick-btns');
  const importTargetChips = mount.querySelector('#import-assign-target-chips');
  const importRememberChk = mount.querySelector('#import-assign-remember-chk');
  const btnImportClose = mount.querySelector('#btn-import-assign-close');
  const btnImportLater = mount.querySelector('#btn-import-assign-later');
  const btnImportApply = mount.querySelector('#btn-import-assign-apply');

  const btnWizardExit = mount.querySelector('#btn-wizard-exit');
  const btnWizardExportJson = mount.querySelector('#btn-wizard-export-json');
  const btnWizardImportJson = mount.querySelector('#btn-wizard-import-json');
  const inputWizardCampaignJson = mount.querySelector('#input-wizard-campaign-json');
  const wizCampaignNameInput = mount.querySelector('#wiz-campaign-name');
  const btnWizAddProteins = mount.querySelector('#btn-wiz-add-proteins');
  const wizStep1Targets = mount.querySelector('#wiz-step1-targets');
  const wizGroupsCount = mount.querySelector('#wiz-groups-count');
  const wizNewGroupName = mount.querySelector('#wiz-new-group-name');
  const btnWizCreateGroup = mount.querySelector('#btn-wiz-create-group');
  const wizGroupsList = mount.querySelector('#wiz-groups-list');

  const btnWizPocketsReview = mount.querySelector('#btn-wiz-pockets-review');
  const btnWizPocketsAll = mount.querySelector('#btn-wiz-pockets-all');
  const wizStep2Pockets = mount.querySelector('#wiz-step2-pockets');
  const wizStep2BoxEditor = mount.querySelector('#wiz-step2-box-editor');
  const wizBoxEditorTitle = mount.querySelector('#wiz-box-editor-title');
  const wizBoxEditorBadge = mount.querySelector('#wiz-box-editor-badge');
  const btnWizBoxAuto = mount.querySelector('#btn-wiz-box-auto');
  const btnWizBoxBlind = mount.querySelector('#btn-wiz-box-blind');
  const wizBoxCx = mount.querySelector('#wiz-box-cx');
  const wizBoxCy = mount.querySelector('#wiz-box-cy');
  const wizBoxCz = mount.querySelector('#wiz-box-cz');
  const wizBoxSx = mount.querySelector('#wiz-box-sx');
  const wizBoxSy = mount.querySelector('#wiz-box-sy');
  const wizBoxSz = mount.querySelector('#wiz-box-sz');

  const btnWizAddLigands = mount.querySelector('#btn-wiz-add-ligands');
  const btnWizMapAll = mount.querySelector('#btn-wiz-map-all');
  const btnWizMapClear = mount.querySelector('#btn-wiz-map-clear');
  const wizSetsCount = mount.querySelector('#wiz-sets-count');
  const wizStep3MatrixHost = mount.querySelector('#wiz-step3-matrix-host');

  const wizPreflightBadge = mount.querySelector('#wiz-preflight-badge');
  const wizStep4EngineSlot = mount.querySelector('#wiz-step4-engine-slot');
  const wizOutputBadge = mount.querySelector('#wiz-output-badge');
  const wizOutEnabled = mount.querySelector('#wiz-out-enabled');
  const wizOutControls = mount.querySelector('#wiz-out-controls');
  const wizOutDir = mount.querySelector('#wiz-out-dir');
  const btnWizOutBrowse = mount.querySelector('#btn-wiz-out-browse');
  const wizOutFolder = mount.querySelector('#wiz-out-folder');
  const wizOutTopK = mount.querySelector('#wiz-out-top-k');
  const wizOutPresets = mount.querySelector('#wiz-out-presets');
  const wizOutPdb = mount.querySelector('#wiz-out-pdb');
  const wizOutSdf = mount.querySelector('#wiz-out-sdf');
  const wizOutAllSdf = mount.querySelector('#wiz-out-all-sdf');
  const wizOutPockets = mount.querySelector('#wiz-out-pockets');
  const wizOutMatrix = mount.querySelector('#wiz-out-matrix');
  const wizOutPerProtein = mount.querySelector('#wiz-out-per-protein');
  const wizOutInteractions = mount.querySelector('#wiz-out-interactions');
  const wizOutHtml = mount.querySelector('#wiz-out-html');
  const wizOutManifest = mount.querySelector('#wiz-out-manifest');
  const wizOut2dSvg = mount.querySelector('#wiz-out-2d-svg');
  const wizOut2dPng = mount.querySelector('#wiz-out-2d-png');
  const wizOut2dJson = mount.querySelector('#wiz-out-2d-json');
  const wizOut2dTheme = mount.querySelector('#wiz-out-2d-theme');
  const wizOut3dMolstar = mount.querySelector('#wiz-out-3d-molstar');
  const wizOut3dStudio = mount.querySelector('#wiz-out-3d-studio');
  const wizOut3dGlb = mount.querySelector('#wiz-out-3d-glb');
  const wizOut3dClay = mount.querySelector('#wiz-out-3d-clay');
  const wizOut3dSssPreset = mount.querySelector('#wiz-out-3d-sss-preset');
  const wizOut3dLabels = mount.querySelector('#wiz-out-3d-labels');
  const wizOutScripts = mount.querySelector('#wiz-out-scripts');
  const wizOutKiteproj = mount.querySelector('#wiz-out-kiteproj');
  const wizPreflightStats = mount.querySelector('#wiz-preflight-stats');
  const wizPreflightDiagnostics = mount.querySelector('#wiz-preflight-diagnostics');

  const OUTPUT_DIR_STORAGE_KEY = 'kite_campaign_output_dir_v1';
  try {
    const savedDir = globalThis.localStorage?.getItem(OUTPUT_DIR_STORAGE_KEY);
    if (savedDir && wizOutDir) wizOutDir.value = savedDir;
  } catch {
    // ignore storage errors
  }

  function getOutputConfig() {
    return {
      enabled: Boolean(wizOutEnabled?.checked),
      output_dir: String(wizOutDir?.value || '').trim(),
      folder_name: String(wizOutFolder?.value || '').trim(),
      visual_top_k: Math.max(0, Math.trunc(Number(wizOutTopK?.value ?? 3) || 0)),
      diagram_2d_theme: String(wizOut2dTheme?.value || 'nature-mineral'),
      top1_complexes_pdb: Boolean(wizOutPdb?.checked),
      top1_ligands_sdf: Boolean(wizOutSdf?.checked),
      all_poses_sdf: Boolean(wizOutAllSdf?.checked),
      pocket_configs: Boolean(wizOutPockets?.checked),
      matrix_tables: Boolean(wizOutMatrix?.checked),
      per_protein_tables: Boolean(wizOutPerProtein?.checked),
      interactions_csv: Boolean(wizOutInteractions?.checked),
      html_report: Boolean(wizOutHtml?.checked),
      campaign_manifest: Boolean(wizOutManifest?.checked),
      diagrams_2d_svg: Boolean(wizOut2dSvg?.checked),
      diagrams_2d_png: Boolean(wizOut2dPng?.checked),
      diagrams_2d_json: Boolean(wizOut2dJson?.checked),
      renders_3d_molstar_png: Boolean(wizOut3dMolstar?.checked),
      renders_3d_studio_png: Boolean(wizOut3dStudio?.checked),
      export_glb: Boolean(wizOut3dGlb?.checked),
      renders_3d_clay_surface: Boolean(wizOut3dClay?.checked),
      renders_3d_sss_preset: String(wizOut3dSssPreset?.value || 'warm-beeswax'),
      renders_3d_contact_labels: Boolean(wizOut3dLabels?.checked),
      viewer_scripts: Boolean(wizOutScripts?.checked),
      project_archive_kiteproj: Boolean(wizOutKiteproj?.checked),
    };
  }

  function syncOutputSummaryUi() {
    const cfg = getOutputConfig();
    if (wizOutControls) wizOutControls.style.display = cfg.enabled ? '' : 'none';
    if (wizOut3dSssPreset) wizOut3dSssPreset.disabled = !cfg.renders_3d_clay_surface;
    const checkedCount = [
      cfg.top1_complexes_pdb,
      cfg.top1_ligands_sdf,
      cfg.all_poses_sdf,
      cfg.pocket_configs,
      cfg.matrix_tables,
      cfg.per_protein_tables,
      cfg.interactions_csv,
      cfg.html_report,
      cfg.campaign_manifest,
      cfg.diagrams_2d_svg,
      cfg.diagrams_2d_png,
      cfg.diagrams_2d_json,
      cfg.renders_3d_molstar_png,
      cfg.renders_3d_studio_png,
      cfg.export_glb,
      cfg.viewer_scripts,
      cfg.project_archive_kiteproj,
    ].filter(Boolean).length;
    if (wizOutputBadge) {
      if (!cfg.enabled) {
        wizOutputBadge.textContent = 'Off';
        wizOutputBadge.className = 'kite-badge';
      } else {
        const scopeStr = cfg.visual_top_k === 0 ? 'All' : `Top ${cfg.visual_top_k}`;
        wizOutputBadge.textContent = `${checkedCount} items · ${scopeStr}`;
        wizOutputBadge.className = 'kite-badge accent';
      }
    }
  }

  function applyOutputPreset(presetKey) {
    const setChk = (el, val) => {
      if (el) el.checked = Boolean(val);
    };
    if (presetKey === 'data_struct') {
      setChk(wizOutPdb, true);
      setChk(wizOutSdf, true);
      setChk(wizOutAllSdf, false);
      setChk(wizOutPockets, true);
      setChk(wizOutMatrix, true);
      setChk(wizOutPerProtein, true);
      setChk(wizOutInteractions, true);
      setChk(wizOutHtml, false);
      setChk(wizOutManifest, true);
      setChk(wizOut2dSvg, false);
      setChk(wizOut2dPng, false);
      setChk(wizOut2dJson, false);
      setChk(wizOut3dMolstar, false);
      setChk(wizOut3dStudio, false);
      setChk(wizOut3dGlb, false);
      setChk(wizOutScripts, true);
      setChk(wizOutKiteproj, false);
    } else if (presetKey === 'full_archive') {
      setChk(wizOutPdb, true);
      setChk(wizOutSdf, true);
      setChk(wizOutAllSdf, true);
      setChk(wizOutPockets, true);
      setChk(wizOutMatrix, true);
      setChk(wizOutPerProtein, true);
      setChk(wizOutInteractions, true);
      setChk(wizOutHtml, true);
      setChk(wizOutManifest, true);
      setChk(wizOut2dSvg, true);
      setChk(wizOut2dPng, true);
      setChk(wizOut2dJson, true);
      setChk(wizOut3dMolstar, true);
      setChk(wizOut3dStudio, true);
      setChk(wizOut3dGlb, true);
      setChk(wizOutScripts, true);
      setChk(wizOutKiteproj, true);
    } else {
      // publication (default)
      setChk(wizOutPdb, true);
      setChk(wizOutSdf, true);
      setChk(wizOutAllSdf, false);
      setChk(wizOutPockets, true);
      setChk(wizOutMatrix, true);
      setChk(wizOutPerProtein, true);
      setChk(wizOutInteractions, true);
      setChk(wizOutHtml, true);
      setChk(wizOutManifest, true);
      setChk(wizOut2dSvg, true);
      setChk(wizOut2dPng, false);
      setChk(wizOut2dJson, false);
      setChk(wizOut3dMolstar, true);
      setChk(wizOut3dStudio, false);
      setChk(wizOut3dGlb, false);
      setChk(wizOutScripts, true);
      setChk(wizOutKiteproj, false);
    }
    wizOutPresets?.querySelectorAll('[data-wiz-out-preset]').forEach((b) => {
      b.classList.toggle('active', b.dataset.wizOutPreset === presetKey);
    });
    syncOutputSummaryUi();
  }

  function applyOutputConfig(cfg) {
    if (!cfg || typeof cfg !== 'object') return;
    if (cfg.enabled !== undefined && wizOutEnabled) wizOutEnabled.checked = Boolean(cfg.enabled);
    if (cfg.output_dir !== undefined && wizOutDir) wizOutDir.value = String(cfg.output_dir || '');
    if (cfg.folder_name !== undefined && wizOutFolder) wizOutFolder.value = String(cfg.folder_name || '');
    if (cfg.visual_top_k !== undefined && wizOutTopK) wizOutTopK.value = String(cfg.visual_top_k);
    if (cfg.diagram_2d_theme && wizOut2dTheme) wizOut2dTheme.value = String(cfg.diagram_2d_theme);
    if (cfg.renders_3d_sss_preset && wizOut3dSssPreset) wizOut3dSssPreset.value = String(cfg.renders_3d_sss_preset);
    const map = [
      ['top1_complexes_pdb', wizOutPdb],
      ['top1_ligands_sdf', wizOutSdf],
      ['all_poses_sdf', wizOutAllSdf],
      ['pocket_configs', wizOutPockets],
      ['matrix_tables', wizOutMatrix],
      ['per_protein_tables', wizOutPerProtein],
      ['interactions_csv', wizOutInteractions],
      ['html_report', wizOutHtml],
      ['campaign_manifest', wizOutManifest],
      ['diagrams_2d_svg', wizOut2dSvg],
      ['diagrams_2d_png', wizOut2dPng],
      ['diagrams_2d_json', wizOut2dJson],
      ['renders_3d_molstar_png', wizOut3dMolstar],
      ['renders_3d_studio_png', wizOut3dStudio],
      ['export_glb', wizOut3dGlb],
      ['renders_3d_clay_surface', wizOut3dClay],
      ['renders_3d_contact_labels', wizOut3dLabels],
      ['viewer_scripts', wizOutScripts],
      ['project_archive_kiteproj', wizOutKiteproj],
    ];
    for (const [k, el] of map) {
      if (cfg[k] !== undefined && el) el.checked = Boolean(cfg[k]);
    }
    syncOutputSummaryUi();
  }

  const wizFooterSummary = mount.querySelector('#wiz-footer-summary');
  const btnWizPrev = mount.querySelector('#btn-wiz-prev');
  const btnWizNext = mount.querySelector('#btn-wiz-next');
  const btnWizLaunch = mount.querySelector('#btn-wiz-launch');

  let wizardOpen = false;
  let currentStep = 1;
  let preWizardInspectorWidth = null;
  let campaignId = `camp_${Date.now().toString(36)}`;
  let campaignName = '';
  let pocketsFilterMode = 'all'; // 'review' | 'all'
  let activeEditingComplexId = null;
  let seqCounter = 1;

  /** @type {Array<{ group_id: string, name: string, complex_ids: string[], color_hex: string }>} */
  let proteinGroups = [];
  /** @type {Array<{ set_id: string, name: string, origin: any, ligand_ids: string[], sourceKey?: string }>} */
  let ligandSets = [];
  /** @type {Map<string, Set<string>>} set_id -> Set<complex_id> */
  const setAssignments = new Map();

  // Pending inline import prompt state
  let pendingImport = null; // { setId, sourceKey, selectedComplexIds: Set<string>, ligandCount: number }
  let lastAutoAssignUndo = null; // { setId, complexId }

  // Live Rust preflight dry-run state
  let resolveRevision = 0;
  let lastResolvedPlan = null;
  let busyLaunching = false;

  function pruneStaleMembers() {
    const validTargets = new Set((getVisibleMultiTargets?.() || []).map((c) => c.id));
    const validLigands = new Set((getLigandLibrary?.() || []).map((l) => l.ligand_id));

    for (const grp of proteinGroups) {
      grp.complex_ids = grp.complex_ids.filter((cid) => validTargets.has(cid));
    }

    const nextSets = [];
    for (const ls of ligandSets) {
      ls.ligand_ids = ls.ligand_ids.filter((lid) => validLigands.has(lid));
      if (ls.ligand_ids.length > 0) {
        nextSets.push(ls);
      } else {
        setAssignments.delete(ls.set_id);
      }
    }
    ligandSets = nextSets;

    // Ensure every loaded library ligand belongs to at least one set (grouped by source_file)
    const coveredLigs = new Set();
    for (const ls of ligandSets) {
      for (const lid of ls.ligand_ids) coveredLigs.add(lid);
    }
    const uncoveredByFile = new Map();
    for (const item of getLigandLibrary?.() || []) {
      if (coveredLigs.has(item.ligand_id)) continue;
      const src = String(item.source_file || 'Library').trim() || 'Library';
      if (!uncoveredByFile.has(src)) uncoveredByFile.set(src, []);
      uncoveredByFile.get(src).push(item.ligand_id);
    }
    for (const [src, lids] of uncoveredByFile.entries()) {
      const existing = ligandSets.find(
        (s) => s.origin?.kind === 'file' && s.origin.source_file === src
      );
      if (existing) {
        for (const lid of lids) {
          if (!existing.ligand_ids.includes(lid)) existing.ligand_ids.push(lid);
        }
      } else {
        const sid = `set_${slugify(src, 'ligs')}_${seqCounter++}`;
        const label = src.replace(/\.(sdf|mol2)$/i, '') || src;
        ligandSets.push({
          set_id: sid,
          name: label,
          origin: { kind: 'file', source_file: src },
          ligand_ids: lids,
          sourceKey: src,
        });
      }
    }

    for (const [sid, tset] of Array.from(setAssignments.entries())) {
      for (const cid of Array.from(tset)) {
        if (!validTargets.has(cid)) tset.delete(cid);
      }
      if (tset.size === 0) setAssignments.delete(sid);
    }
  }

  function hasAnyExplicitAssignment() {
    for (const tset of setAssignments.values()) {
      if (tset.size > 0) return true;
    }
    return false;
  }

  function pushAssignmentsToWorkbench() {
    pruneStaleMembers();
    const visibleTargets = getVisibleMultiTargets?.() || [];
    const overrideMap = new Map();
    if (hasAnyExplicitAssignment() || ligandSets.length > 0) {
      // Build exact per-target ligand sets from setAssignments ONLY when user has explicit assignments.
      // When no set has been assigned anywhere yet and wizard is closed, keep classic shared behavior.
      if (hasAnyExplicitAssignment()) {
        for (const t of visibleTargets) {
          const assigned = new Set();
          for (const ls of ligandSets) {
            const targetsForSet = setAssignments.get(ls.set_id);
            if (targetsForSet && targetsForSet.has(t.id)) {
              for (const lid of ls.ligand_ids) assigned.add(lid);
            }
          }
          overrideMap.set(t.id, assigned);
        }
      }
    }
    onSyncOverridesToWorkbench?.(overrideMap, hasAnyExplicitAssignment());
  }

  function buildCampaignSpec({ enforceExplicitApoBox = wizardOpen } = {}) {
    pruneStaleMembers();
    const visibleTargets = getVisibleMultiTargets?.() || [];
    const selectedIds = getSelectedTargetIds?.() || new Set();
    const activeTargetIds = visibleTargets.filter((c) => selectedIds.has(c.id)).map((c) => c.id);

    const assignments = [];
    for (const ls of ligandSets) {
      const assignedTargets = setAssignments.get(ls.set_id);
      if (!assignedTargets || assignedTargets.size === 0) continue;
      const inActive = activeTargetIds.filter((cid) => assignedTargets.has(cid));
      if (inActive.length === 0) continue;
      if (activeTargetIds.length > 0 && inActive.length === activeTargetIds.length) {
        assignments.push({ set_id: ls.set_id, targets: { kind: 'all_targets' } });
      } else {
        assignments.push({
          set_id: ls.set_id,
          targets: { kind: 'complex_ids', complex_ids: inActive },
        });
      }
    }

    return {
      schema_version: 1,
      campaign_id: campaignId,
      name: campaignName.trim() || 'Multi-Protein Campaign',
      protein_groups: proteinGroups.map((g) => ({
        group_id: g.group_id,
        name: g.name,
        complex_ids: [...g.complex_ids],
        color_hex: g.color_hex,
      })),
      ligand_sets: ligandSets.map((s) => ({
        set_id: s.set_id,
        name: s.name,
        origin: s.origin || { kind: 'manual' },
        ligand_ids: [...s.ligand_ids],
      })),
      assignments,
      enforce_explicit_apo_box: Boolean(enforceExplicitApoBox),
      output: getOutputConfig(),
    };
  }

  function computeLocalFallbackPlan() {
    pruneStaleMembers();
    const visible = getVisibleMultiTargets?.() || [];
    const selected = getSelectedTargetIds?.() || new Set();
    const chosen = visible.filter((c) => selected.has(c.id));
    const errors = [];
    const warnings = [];
    const targets = [];
    const uniqueLigs = new Set();
    const useAssignments = hasAnyExplicitAssignment();
    const allLibIds = (getLigandLibrary?.() || []).map((l) => l.ligand_id);

    for (const c of chosen) {
      const mode = getTargetBoxMode?.(c.id) || 'auto';
      const box = getTargetBoxSummary?.(c.id) || null;
      const hasCrystal = c.ligand_atom_count !== undefined ? Number(c.ligand_atom_count) > 0 : true;
      const reviewReasons = [];
      let boxSource = mode === 'blind' ? 'blind' : mode === 'custom' && box ? 'custom' : 'auto_ligand';
      if (mode === 'auto' && !box && !hasCrystal) {
        boxSource = 'apo_unconfirmed';
        reviewReasons.push('Apo protein: confirm Custom 3D Box or Blind mode');
        errors.push({
          code: 'CAMPAIGN_APO_BLIND_UNCONFIRMED',
          severity: 'error',
          complex_id: c.id,
          set_id: null,
          message: `Apo protein '${c.id}' has no crystal ligand; choose Custom Box or Blind.`,
        });
      }
      const assigned = [];
      if (useAssignments) {
        const seen = new Set();
        for (const ls of ligandSets) {
          if (setAssignments.get(ls.set_id)?.has(c.id)) {
            for (const lid of ls.ligand_ids) {
              if (!seen.has(lid)) {
                seen.add(lid);
                assigned.push(lid);
              }
            }
          }
        }
      } else {
        assigned.push(...allLibIds);
      }
      if (assigned.length === 0) {
        reviewReasons.push('0 assigned ligands');
        errors.push({
          code: 'CAMPAIGN_EMPTY_TARGET',
          severity: 'error',
          complex_id: c.id,
          set_id: null,
          message: `Target '${c.id}' has 0 assigned ligands.`,
        });
      }
      for (const lid of assigned) uniqueLigs.add(lid);
      targets.push({
        complex_id: c.id,
        title: c.title || c.id,
        has_crystal_ligand: hasCrystal,
        box_mode: mode,
        box_source: boxSource,
        grid_box: box || { center: [0, 0, 0], size: [20, 20, 20], padding_angstrom: 4.0 },
        box_volume_a3: box?.size ? box.size[0] * box.size[1] * box.size[2] : 8000,
        ligand_ids: assigned,
        prep_differs_from_global: false,
        needs_review: reviewReasons.length > 0,
        review_reasons: reviewReasons,
      });
    }
    const unusedSetIds = [];
    if (useAssignments) {
      for (const ls of ligandSets) {
        const tset = setAssignments.get(ls.set_id);
        const anyActive = chosen.some((c) => tset?.has(c.id));
        if (!anyActive) {
          unusedSetIds.push(ls.set_id);
          warnings.push({
            code: 'CAMPAIGN_UNUSED_SET',
            severity: 'warning',
            complex_id: null,
            set_id: ls.set_id,
            message: `Ligand set '${ls.name}' (${ls.ligand_ids.length} ligands) is not assigned to any target.`,
          });
        }
      }
    }
    const totalPairs = targets.reduce((acc, t) => acc + t.ligand_ids.length, 0);
    return {
      campaign_id: campaignId,
      campaign_sha256: '',
      targets,
      unique_ligand_ids: Array.from(uniqueLigs),
      total_targets: targets.length,
      total_unique_ligands: uniqueLigs.size,
      total_pairs: totalPairs,
      duplicate_assignments_removed: 0,
      unused_set_ids: unusedSetIds,
      review_target_count: targets.filter((t) => t.needs_review).length,
      errors,
      warnings,
      ready: errors.length === 0 && targets.length > 0 && totalPairs > 0,
    };
  }

  async function refreshResolvedPlan() {
    const rev = ++resolveRevision;
    const localPlan = computeLocalFallbackPlan();
    lastResolvedPlan = localPlan;
    renderWizardFooterAndPreflight();

    if (typeof onResolveCampaign !== 'function') return localPlan;
    const visible = getVisibleMultiTargets?.() || [];
    const selected = getSelectedTargetIds?.() || new Set();
    const chosen = visible.filter((c) => selected.has(c.id));
    if (chosen.length === 0) return localPlan;

    try {
      const camp = buildCampaignSpec({ enforceExplicitApoBox: wizardOpen });
      const resolved = await onResolveCampaign(camp);
      if (rev === resolveRevision && resolved) {
        lastResolvedPlan = resolved;
        renderWizardFooterAndPreflight();
        if (wizardOpen && currentStep === 2) renderStep2Pockets();
      }
      return resolved || localPlan;
    } catch {
      return localPlan;
    }
  }

  // ---- INLINE LIGAND IMPORT ASSIGNMENT BAR ----

  function hideImportBar() {
    pendingImport = null;
    if (importBar) importBar.style.display = 'none';
  }

  function showImportToast(message, { undoFn = null } = {}) {
    if (!importToast) return;
    importToast.style.display = '';
    importToast.innerHTML = `<span>${escapeHtml(message)}</span>${
      undoFn ? '<button id="btn-import-toast-undo" class="kite-btn sm" type="button">Undo</button>' : ''
    }`;
    const btnUndo = importToast.querySelector('#btn-import-toast-undo');
    if (btnUndo && undoFn) {
      btnUndo.addEventListener('click', () => {
        undoFn();
        importToast.style.display = 'none';
      });
    }
  }

  function renderImportAssignBar() {
    if (!importBar) return;
    if (!pendingImport) {
      importBar.style.display = 'none';
      return;
    }
    const visibleTargets = getVisibleMultiTargets?.() || [];
    if (visibleTargets.length < 2) {
      hideImportBar();
      return;
    }
    const lset = ligandSets.find((s) => s.set_id === pendingImport.setId);
    if (!lset) {
      hideImportBar();
      return;
    }

    importBar.style.display = '';
    if (importTitle) {
      importTitle.textContent = `✓ ${pendingImport.ligandCount} ${
        pendingImport.ligandCount === 1 ? 'ligand' : 'ligands'
      } imported — assign to proteins?`;
    }
    if (importSetNameInput && importSetNameInput.value !== lset.name) {
      importSetNameInput.value = lset.name;
    }

    const activeCid = getActiveComplexId?.();
    const activeInPool = visibleTargets.some((t) => t.id === activeCid);
    const allCount = visibleTargets.length;
    const allPairs = allCount * lset.ligand_ids.length;
    const allSelected = visibleTargets.every((t) => pendingImport.selectedComplexIds.has(t.id));

    if (importQuickBtns) {
      const quickHtml = [];
      if (activeInPool) {
        const isOnlyActive =
          pendingImport.selectedComplexIds.size === 1 &&
          pendingImport.selectedComplexIds.has(activeCid);
        quickHtml.push(
          `<button type="button" class="kite-chip sm${isOnlyActive ? ' active' : ''}" data-imp-quick="active">Active: ${escapeHtml(activeCid)}</button>`
        );
      }
      quickHtml.push(
        `<button type="button" class="kite-chip sm${allSelected ? ' active' : ''}" data-imp-quick="all">All ${allCount} (+${allPairs} pairs)</button>`
      );
      for (const grp of proteinGroups) {
        const members = grp.complex_ids.filter((id) => visibleTargets.some((t) => t.id === id));
        if (!members.length) continue;
        const allInGrp = members.every((id) => pendingImport.selectedComplexIds.has(id));
        quickHtml.push(
          `<button type="button" class="kite-chip sm${allInGrp ? ' active' : ''}" data-imp-group="${escapeHtml(grp.group_id)}">Group: ${escapeHtml(grp.name)} (${members.length})</button>`
        );
      }
      importQuickBtns.innerHTML = quickHtml.join('');

      importQuickBtns.querySelectorAll('[data-imp-quick="active"]').forEach((btn) => {
        btn.addEventListener('click', () => {
          pendingImport.selectedComplexIds = new Set([activeCid]);
          renderImportAssignBar();
        });
      });
      importQuickBtns.querySelectorAll('[data-imp-quick="all"]').forEach((btn) => {
        btn.addEventListener('click', () => {
          if (allSelected) pendingImport.selectedComplexIds.clear();
          else pendingImport.selectedComplexIds = new Set(visibleTargets.map((t) => t.id));
          renderImportAssignBar();
        });
      });
      importQuickBtns.querySelectorAll('[data-imp-group]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const gid = btn.dataset.impGroup;
          const grp = proteinGroups.find((g) => g.group_id === gid);
          if (!grp) return;
          const members = grp.complex_ids.filter((id) => visibleTargets.some((t) => t.id === id));
          const allIn = members.every((id) => pendingImport.selectedComplexIds.has(id));
          for (const id of members) {
            if (allIn) pendingImport.selectedComplexIds.delete(id);
            else pendingImport.selectedComplexIds.add(id);
          }
          renderImportAssignBar();
        });
      });
    }

    if (importTargetChips) {
      importTargetChips.innerHTML = visibleTargets
        .map((t) => {
          const sel = pendingImport.selectedComplexIds.has(t.id);
          return `<label class="kite-imp-target-chk${sel ? ' selected' : ''}"><input type="checkbox" data-imp-target="${escapeHtml(t.id)}" ${sel ? 'checked' : ''} /><span>${escapeHtml(t.id)}</span></label>`;
        })
        .join('');
      importTargetChips.querySelectorAll('[data-imp-target]').forEach((cb) => {
        cb.addEventListener('change', () => {
          const cid = cb.dataset.impTarget;
          if (cb.checked) pendingImport.selectedComplexIds.add(cid);
          else pendingImport.selectedComplexIds.delete(cid);
          renderImportAssignBar();
        });
      });
    }

    const selCount = pendingImport.selectedComplexIds.size;
    if (btnImportApply) {
      btnImportApply.disabled = selCount === 0;
      btnImportApply.textContent =
        selCount > 0 ? `Apply (${selCount} · +${selCount * lset.ligand_ids.length} pairs)` : 'Apply';
    }
  }

  function handleLigandsImported({ addedItems = [], sourceFiles = [], dockWorkflowMode = 'single' } = {}) {
    if (!Array.isArray(addedItems) || addedItems.length === 0) return;
    pruneStaleMembers();

    const firstSource =
      sourceFiles[0] || addedItems[0]?.source_file || `import_${seqCounter}`;
    const sourceKey =
      sourceFiles.length > 1
        ? `batch:${sourceFiles.slice().sort().join('|')}`
        : String(firstSource);
    const displayName =
      sourceFiles.length > 1
        ? `${sourceFiles[0].replace(/\.(sdf|mol2)$/i, '')} (+${sourceFiles.length - 1})`
        : String(firstSource).replace(/\.(sdf|mol2)$/i, '');

    const addedIds = addedItems.map((it) => it.ligand_id);
    const setId = `set_${slugify(displayName, 'ligs')}_${seqCounter++}`;
    const newSet = {
      set_id: setId,
      name: displayName || `Set ${seqCounter}`,
      origin: { kind: 'file', source_file: String(firstSource) },
      ligand_ids: addedIds,
      sourceKey,
    };
    // Remove these newly added IDs from any auto-fallback set created earlier in pruneStaleMembers
    for (const s of ligandSets) {
      s.ligand_ids = s.ligand_ids.filter((id) => !addedIds.includes(id));
    }
    ligandSets = ligandSets.filter((s) => s.ligand_ids.length > 0);
    ligandSets.push(newSet);

    const visibleTargets = getVisibleMultiTargets?.() || [];
    // Rule 1: Single Docking mode -> never prompt
    if (dockWorkflowMode !== 'batch') {
      hideImportBar();
      return;
    }
    // Rule 2: Wizard Step 3 open -> drops directly into matrix as a new row, no extra bar
    if (wizardOpen && currentStep === 3) {
      hideImportBar();
      renderStep3Matrix();
      refreshResolvedPlan();
      return;
    }
    // Rule 3: 0 target proteins -> keep unassigned quietly in library
    if (visibleTargets.length === 0) {
      hideImportBar();
      if (wizardOpen) renderCurrentStep();
      return;
    }
    // Rule 4: Exactly 1 target protein -> auto-assign + 1-line undo toast
    if (visibleTargets.length === 1) {
      const onlyId = visibleTargets[0].id;
      setAssignments.set(setId, new Set([onlyId]));
      pushAssignmentsToWorkbench();
      lastAutoAssignUndo = { setId, complexId: onlyId };
      showImportToast(
        `${addedIds.length} ligands (${newSet.name}) assigned to ${onlyId}.`,
        {
          undoFn: () => {
            if (lastAutoAssignUndo?.setId === setId) {
              setAssignments.delete(setId);
              pushAssignmentsToWorkbench();
              refreshResolvedPlan();
            }
          },
        }
      );
      if (wizardOpen) renderCurrentStep();
      refreshResolvedPlan();
      return;
    }

    // Rule 5: >= 2 target proteins -> non-blocking inline bar!
    // Default = Unassigned (Option A) unless user opted into folder memory and all remembered targets exist.
    const memory = readFolderMemory();
    const remembered = memory[sourceKey];
    const validTargetSet = new Set(visibleTargets.map((t) => t.id));
    let initialSelected = new Set();
    let preRemembered = false;
    if (remembered && Array.isArray(remembered.complex_ids) && remembered.complex_ids.length > 0) {
      const validRemembered = remembered.complex_ids.filter((id) => validTargetSet.has(id));
      if (validRemembered.length === remembered.complex_ids.length) {
        initialSelected = new Set(validRemembered);
        preRemembered = true;
      }
    }

    pendingImport = {
      setId,
      sourceKey,
      selectedComplexIds: initialSelected,
      ligandCount: addedIds.length,
    };
    if (importRememberChk) importRememberChk.checked = preRemembered;
    if (importToast) importToast.style.display = 'none';
    renderImportAssignBar();
    if (wizardOpen) renderCurrentStep();
    refreshResolvedPlan();
  }

  btnImportClose?.addEventListener('click', () => hideImportBar());
  btnImportLater?.addEventListener('click', () => {
    if (pendingImport) {
      const lset = ligandSets.find((s) => s.set_id === pendingImport.setId);
      if (lset && importSetNameInput?.value?.trim()) {
        lset.name = importSetNameInput.value.trim();
      }
    }
    hideImportBar();
    if (wizardOpen) renderCurrentStep();
    refreshResolvedPlan();
  });
  btnImportApply?.addEventListener('click', () => {
    if (!pendingImport || pendingImport.selectedComplexIds.size === 0) return;
    const lset = ligandSets.find((s) => s.set_id === pendingImport.setId);
    if (!lset) {
      hideImportBar();
      return;
    }
    const editedName = importSetNameInput?.value?.trim();
    if (editedName) lset.name = editedName;

    const chosen = new Set(pendingImport.selectedComplexIds);
    setAssignments.set(lset.set_id, chosen);

    if (importRememberChk?.checked && pendingImport.sourceKey) {
      const mem = readFolderMemory();
      mem[pendingImport.sourceKey] = { complex_ids: Array.from(chosen) };
      writeFolderMemory(mem);
    }

    const chosenCount = chosen.size;
    const setName = lset.name;
    const ligCount = lset.ligand_ids.length;
    hideImportBar();
    pushAssignmentsToWorkbench();
    showImportToast(
      `Assigned "${setName}" (${ligCount} ligands) → ${chosenCount} ${
        chosenCount === 1 ? 'protein' : 'proteins'
      } (+${chosenCount * ligCount} pairs).`
    );
    if (wizardOpen) renderCurrentStep();
    refreshResolvedPlan();
  });

  // ---- WIZARD STEP RENDERERS ----

  function renderStep1TargetsAndGroups() {
    pruneStaleMembers();
    const visible = getVisibleMultiTargets?.() || [];
    const selected = getSelectedTargetIds?.() || new Set();
    const activeCid = getActiveComplexId?.();

    if (wizCampaignNameInput && wizCampaignNameInput.value !== campaignName) {
      wizCampaignNameInput.value = campaignName;
    }

    if (wizStep1Targets) {
      if (!visible.length) {
        wizStep1Targets.innerHTML =
          '<div class="kite-wiz-empty">No target proteins loaded yet. Click <strong>+ Add Proteins</strong> above to add 1 or more .pdb / .cif receptors.</div>';
      } else {
        wizStep1Targets.innerHTML = visible
          .map((c) => {
            const checked = selected.has(c.id);
            const hasLig = c.ligand_atom_count !== undefined ? Number(c.ligand_atom_count) > 0 : true;
            const grpBadges = proteinGroups
              .filter((g) => g.complex_ids.includes(c.id))
              .map(
                (g) =>
                  `<span class="kite-wiz-grp-tag" style="border-color:${escapeHtml(g.color_hex)};color:${escapeHtml(g.color_hex)};">${escapeHtml(g.name)}</span>`
              )
              .join('');
            return `
              <div class="kite-wiz-row${c.id === activeCid ? ' is-active' : ''}" data-wiz1-row="${escapeHtml(c.id)}">
                <input type="checkbox" data-wiz1-select="${escapeHtml(c.id)}" ${checked ? 'checked' : ''} />
                <button type="button" class="kite-wiz-row-name" data-wiz1-focus="${escapeHtml(c.id)}" title="Inspect ${escapeHtml(c.id)} in 3D">${escapeHtml(c.id)}</button>
                <span class="kite-badge ${hasLig ? 'ok' : 'warn'}">${hasLig ? 'Holo' : 'Apo'}</span>
                <span class="kite-wiz-row-tags">${grpBadges}</span>
              </div>
            `;
          })
          .join('');

        wizStep1Targets.querySelectorAll('[data-wiz1-select]').forEach((cb) => {
          cb.addEventListener('change', () => {
            setTargetChecked?.(cb.dataset.wiz1Select, Boolean(cb.checked));
            renderStep1TargetsAndGroups();
            refreshResolvedPlan();
          });
        });
        wizStep1Targets.querySelectorAll('[data-wiz1-focus]').forEach((btn) => {
          btn.addEventListener('click', () => {
            onFocusProteinIn3D?.(btn.dataset.wiz1Focus);
            renderStep1TargetsAndGroups();
          });
        });
      }
    }

    if (wizGroupsCount) {
      wizGroupsCount.textContent = `${proteinGroups.length} ${proteinGroups.length === 1 ? 'group' : 'groups'}`;
    }
    if (wizGroupsList) {
      if (!proteinGroups.length) {
        wizGroupsList.innerHTML =
          '<div class="kite-empty-row">Optional: group proteins (e.g. Kinases, Off-Targets) to map ligand sets in one click.</div>';
      } else {
        wizGroupsList.innerHTML = proteinGroups
          .map((g) => {
            const memberChips = visible
              .map((c) => {
                const inGrp = g.complex_ids.includes(c.id);
                return `<button type="button" class="kite-chip sm${inGrp ? ' active' : ''}" data-wiz-grp-toggle="${escapeHtml(g.group_id)}::${escapeHtml(c.id)}">${escapeHtml(c.id)}</button>`;
              })
              .join('');
            return `
              <div class="kite-wiz-grp-card" data-wiz-grp-id="${escapeHtml(g.group_id)}">
                <div class="kite-wiz-grp-head">
                  <span class="kite-wiz-grp-dot" style="background:${escapeHtml(g.color_hex)};"></span>
                  <strong>${escapeHtml(g.name)}</strong>
                  <span class="kite-badge">${g.complex_ids.length}</span>
                  <button type="button" class="kite-icon-btn" data-wiz-grp-del="${escapeHtml(g.group_id)}" title="Delete group">&times;</button>
                </div>
                <div class="kite-wiz-grp-members">${memberChips || '<span class="kite-empty-row">Add proteins above</span>'}</div>
              </div>
            `;
          })
          .join('');

        wizGroupsList.querySelectorAll('[data-wiz-grp-toggle]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const [gid, cid] = String(btn.dataset.wizGrpToggle || '').split('::');
            const grp = proteinGroups.find((g) => g.group_id === gid);
            if (!grp || !cid) return;
            const idx = grp.complex_ids.indexOf(cid);
            if (idx >= 0) grp.complex_ids.splice(idx, 1);
            else grp.complex_ids.push(cid);
            renderStep1TargetsAndGroups();
            refreshResolvedPlan();
          });
        });
        wizGroupsList.querySelectorAll('[data-wiz-grp-del]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const gid = btn.dataset.wizGrpDel;
            proteinGroups = proteinGroups.filter((g) => g.group_id !== gid);
            renderStep1TargetsAndGroups();
            refreshResolvedPlan();
          });
        });
      }
    }
  }

  function syncStep2BoxEditorInputs(cid) {
    if (!wizStep2BoxEditor) return;
    if (!cid) {
      wizStep2BoxEditor.style.display = 'none';
      return;
    }
    const planTarget = (lastResolvedPlan?.targets || []).find((t) => t.complex_id === cid);
    const saved = getTargetBoxSummary?.(cid) || planTarget?.grid_box || null;
    const mode = getTargetBoxMode?.(cid) || 'auto';
    wizStep2BoxEditor.style.display = '';
    if (wizBoxEditorTitle) wizBoxEditorTitle.textContent = `3D Pocket Box · ${cid}`;
    if (wizBoxEditorBadge) {
      wizBoxEditorBadge.textContent =
        mode === 'blind' ? 'Blind' : mode === 'custom' ? 'Custom 3D' : 'Auto';
    }
    if (saved && Array.isArray(saved.center) && Array.isArray(saved.size)) {
      if (wizBoxCx) wizBoxCx.value = Number(saved.center[0] || 0).toFixed(1);
      if (wizBoxCy) wizBoxCy.value = Number(saved.center[1] || 0).toFixed(1);
      if (wizBoxCz) wizBoxCz.value = Number(saved.center[2] || 0).toFixed(1);
      if (wizBoxSx) wizBoxSx.value = Number(saved.size[0] || 20).toFixed(1);
      if (wizBoxSy) wizBoxSy.value = Number(saved.size[1] || 20).toFixed(1);
      if (wizBoxSz) wizBoxSz.value = Number(saved.size[2] || 20).toFixed(1);
    }
  }

  function renderStep2Pockets() {
    const plan = lastResolvedPlan || computeLocalFallbackPlan();
    const targets = plan.targets || [];
    const reviewCount = targets.filter((t) => t.needs_review).length;

    if (btnWizPocketsReview) {
      btnWizPocketsReview.textContent = `Needs Review (${reviewCount})`;
      btnWizPocketsReview.classList.toggle('active', pocketsFilterMode === 'review');
    }
    if (btnWizPocketsAll) {
      btnWizPocketsAll.textContent = `All Targets (${targets.length})`;
      btnWizPocketsAll.classList.toggle('active', pocketsFilterMode === 'all');
    }

    const filtered =
      pocketsFilterMode === 'review' ? targets.filter((t) => t.needs_review) : targets;

    if (wizStep2Pockets) {
      if (!targets.length) {
        wizStep2Pockets.innerHTML =
          '<div class="kite-wiz-empty">Go back to Step 1 and select at least one target protein.</div>';
      } else if (!filtered.length) {
        wizStep2Pockets.innerHTML =
          '<div class="kite-wiz-empty ok">✓ All selected proteins have valid crystal pockets. Switch to "All Targets" if you want to customize any box.</div>';
      } else {
        wizStep2Pockets.innerHTML = filtered
          .map((t) => {
            const isEditing = activeEditingComplexId === t.complex_id;
            const isApoBlocked = t.box_source === 'apo_unconfirmed';
            const badgeCls = isApoBlocked ? 'err' : t.needs_review ? 'warn' : 'ok';
            const badgeText = isApoBlocked
              ? 'Apo — Confirm Box'
              : t.box_source === 'custom'
                ? `${Math.round(t.grid_box.size[0])}×${Math.round(t.grid_box.size[1])}×${Math.round(t.grid_box.size[2])} Å`
                : t.box_source === 'blind'
                  ? 'Blind Confirmed'
                  : 'Crystal Auto';
            const reasonsHtml =
              t.review_reasons && t.review_reasons.length > 0
                ? `<div class="kite-wiz-row-note${isApoBlocked ? ' err' : ''}">${escapeHtml(t.review_reasons.join(' · '))}</div>`
                : '';
            return `
              <div class="kite-wiz-pocket-card${isEditing ? ' is-active' : ''}${isApoBlocked ? ' is-blocked' : ''}">
                <div class="kite-wiz-row">
                  <button type="button" class="kite-wiz-row-name" data-wiz2-inspect="${escapeHtml(t.complex_id)}">${escapeHtml(t.complex_id)}</button>
                  <select class="kite-select-xs" data-wiz2-mode="${escapeHtml(t.complex_id)}">
                    <option value="auto" ${t.box_mode === 'auto' ? 'selected' : ''}>Auto</option>
                    <option value="custom" ${t.box_mode === 'custom' ? 'selected' : ''}>Custom</option>
                    <option value="blind" ${t.box_mode === 'blind' ? 'selected' : ''}>Blind</option>
                  </select>
                  <span class="kite-badge ${badgeCls}">${escapeHtml(badgeText)}</span>
                  <button type="button" class="kite-btn sm" data-wiz2-edit="${escapeHtml(t.complex_id)}">Edit 3D</button>
                </div>
                ${reasonsHtml}
                ${
                  isApoBlocked
                    ? `<div class="kite-action-row" style="margin-top:5px;">
                         <button type="button" class="kite-btn soft sm" data-wiz2-edit="${escapeHtml(t.complex_id)}">Draw Custom 3D Box</button>
                         <button type="button" class="kite-btn sm" data-wiz2-confirm-blind="${escapeHtml(t.complex_id)}">Confirm Blind Mode</button>
                       </div>`
                    : ''
                }
              </div>
            `;
          })
          .join('');

        wizStep2Pockets.querySelectorAll('[data-wiz2-inspect]').forEach((btn) => {
          btn.addEventListener('click', () => {
            activeEditingComplexId = btn.dataset.wiz2Inspect;
            onFocusProteinIn3D?.(activeEditingComplexId);
            syncStep2BoxEditorInputs(activeEditingComplexId);
            renderStep2Pockets();
          });
        });
        wizStep2Pockets.querySelectorAll('[data-wiz2-mode]').forEach((sel) => {
          sel.addEventListener('change', () => {
            const cid = sel.dataset.wiz2Mode;
            const nextMode = sel.value || 'auto';
            setTargetBoxMode?.(cid, nextMode);
            if (nextMode === 'blind') onBlindBoxForProtein?.(cid);
            else if (nextMode === 'custom') {
              activeEditingComplexId = cid;
              onFocusProteinIn3D?.(cid);
            }
            lastResolvedPlan = computeLocalFallbackPlan();
            renderStep2Pockets();
            syncStep2BoxEditorInputs(activeEditingComplexId);
            refreshResolvedPlan();
          });
        });
        wizStep2Pockets.querySelectorAll('[data-wiz2-edit]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const cid = btn.dataset.wiz2Edit;
            activeEditingComplexId = cid;
            setTargetBoxMode?.(cid, 'custom');
            onFocusProteinIn3D?.(cid);
            lastResolvedPlan = computeLocalFallbackPlan();
            syncStep2BoxEditorInputs(cid);
            renderStep2Pockets();
            refreshResolvedPlan();
          });
        });
        wizStep2Pockets.querySelectorAll('[data-wiz2-confirm-blind]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const cid = btn.dataset.wiz2ConfirmBlind;
            setTargetBoxMode?.(cid, 'blind');
            onBlindBoxForProtein?.(cid);
            lastResolvedPlan = computeLocalFallbackPlan();
            renderStep2Pockets();
            syncStep2BoxEditorInputs(activeEditingComplexId);
            refreshResolvedPlan();
          });
        });
      }
    }
    syncStep2BoxEditorInputs(activeEditingComplexId);
  }

  function renderStep3Matrix() {
    pruneStaleMembers();
    const visible = getVisibleMultiTargets?.() || [];
    const selected = getSelectedTargetIds?.() || new Set();
    const targets = visible.filter((c) => selected.has(c.id));

    if (wizSetsCount) {
      wizSetsCount.textContent = `${ligandSets.length} ${ligandSets.length === 1 ? 'set' : 'sets'}`;
    }
    if (!wizStep3MatrixHost) return;

    if (!ligandSets.length) {
      wizStep3MatrixHost.innerHTML =
        '<div class="kite-wiz-empty">No ligand sets loaded yet. Click <strong>+ Add Ligands</strong> above to load .sdf or .mol2 libraries.</div>';
      return;
    }
    if (!targets.length) {
      wizStep3MatrixHost.innerHTML =
        '<div class="kite-wiz-empty">Select at least one target protein in Step 1 to assign ligand sets.</div>';
      return;
    }

    const compactMode = (getInspectorWidth?.() || 460) < 405;
    if (compactMode) {
      // Narrow-sidebar card view (no cramped horizontal scrolling)
      wizStep3MatrixHost.innerHTML = ligandSets
        .map((ls) => {
          const assigned = setAssignments.get(ls.set_id) || new Set();
          const allOn = targets.every((t) => assigned.has(t.id));
          const pills = targets
            .map((t) => {
              const on = assigned.has(t.id);
              return `<button type="button" class="kite-chip sm${on ? ' active' : ''}" data-wiz3-cell="${escapeHtml(ls.set_id)}::${escapeHtml(t.id)}">${escapeHtml(t.id)}</button>`;
            })
            .join('');
          return `
            <div class="kite-wiz-map-card">
              <div class="kite-wiz-row">
                <strong>${escapeHtml(ls.name)}</strong>
                <span class="kite-badge">${ls.ligand_ids.length}</span>
                <button type="button" class="kite-btn sm" data-wiz3-row-all="${escapeHtml(ls.set_id)}">${allOn ? 'None' : 'All'}</button>
              </div>
              <div class="kite-wiz-grp-members" style="margin-top:4px;">${pills}</div>
            </div>
          `;
        })
        .join('');
    } else {
      // Group tri-state bar (when protein groups exist)
      const groupBarHtml = proteinGroups.length
        ? `<div class="kite-wiz-map-groups">
             <span class="kite-wiz-map-grp-lbl">Groups:</span>
             ${proteinGroups
               .map((g) => {
                 const gTargets = targets.filter((t) => g.complex_ids.includes(t.id));
                 if (!gTargets.length) return '';
                 let checkedCells = 0;
                 const totalCells = gTargets.length * ligandSets.length;
                 for (const ls of ligandSets) {
                   const assigned = setAssignments.get(ls.set_id);
                   for (const t of gTargets) {
                     if (assigned?.has(t.id)) checkedCells += 1;
                   }
                 }
                 const glyph =
                   checkedCells === 0 ? '☐' : checkedCells === totalCells ? '☑' : '◩';
                 return `<button type="button" class="kite-chip sm${checkedCells > 0 ? ' active' : ''}" data-wiz3-group-toggle="${escapeHtml(g.group_id)}" title="Toggle all ligand sets for group ${escapeHtml(g.name)}">${glyph} ${escapeHtml(g.name)} (${gTargets.length})</button>`;
               })
               .join('')}
           </div>`
        : '';

      const headCols = targets
        .map((t) => {
          const colAll = ligandSets.every((ls) => setAssignments.get(ls.set_id)?.has(t.id));
          return `<th class="num"><button type="button" class="kite-wiz-col-btn${colAll ? ' all-on' : ''}" data-wiz3-col-all="${escapeHtml(t.id)}" title="Toggle all ligand sets for ${escapeHtml(t.id)}">${escapeHtml(t.id)}</button></th>`;
        })
        .join('');

      const rowsHtml = ligandSets
        .map((ls) => {
          const assigned = setAssignments.get(ls.set_id) || new Set();
          const rowAll = targets.every((t) => assigned.has(t.id));
          const assignedCount = targets.filter((t) => assigned.has(t.id)).length;
          const cells = targets
            .map((t) => {
              const checked = assigned.has(t.id);
              return `<td class="num"><input type="checkbox" data-wiz3-cell-chk="${escapeHtml(ls.set_id)}::${escapeHtml(t.id)}" ${checked ? 'checked' : ''} aria-label="Assign ${escapeHtml(ls.name)} to ${escapeHtml(t.id)}" /></td>`;
            })
            .join('');
          return `
            <tr>
              <td class="kite-wiz-set-cell">
                <button type="button" class="kite-wiz-row-toggle${rowAll ? ' all-on' : ''}" data-wiz3-row-all="${escapeHtml(ls.set_id)}" title="Toggle ${escapeHtml(ls.name)} across all proteins">${escapeHtml(ls.name)}</button>
                <span class="kite-badge${assignedCount === 0 ? '' : ' accent'}">${ls.ligand_ids.length}</span>
              </td>
              ${cells}
            </tr>
          `;
        })
        .join('');

      // Column totals footer
      const totalsHtml = targets
        .map((t) => {
          const seen = new Set();
          for (const ls of ligandSets) {
            if (setAssignments.get(ls.set_id)?.has(t.id)) {
              for (const lid of ls.ligand_ids) seen.add(lid);
            }
          }
          return `<td class="num"><span class="kite-badge ${seen.size > 0 ? 'ok' : 'err'}">${seen.size}</span></td>`;
        })
        .join('');

      wizStep3MatrixHost.innerHTML = `
        ${groupBarHtml}
        <div class="kite-table-wrap kite-wiz-map-table-wrap">
          <table class="kite-table kite-wiz-map-table">
            <thead>
              <tr>
                <th>Ligand Set</th>
                ${headCols}
              </tr>
            </thead>
            <tbody>
              ${rowsHtml}
            </tbody>
            <tfoot>
              <tr>
                <td><strong>Assigned / target</strong></td>
                ${totalsHtml}
              </tr>
            </tfoot>
          </table>
        </div>
      `;
    }

    // Bind matrix interactions
    const togglePair = (sid, cid, forceVal = null) => {
      let tset = setAssignments.get(sid);
      if (!tset) {
        tset = new Set();
        setAssignments.set(sid, tset);
      }
      const next = forceVal !== null ? forceVal : !tset.has(cid);
      if (next) tset.add(cid);
      else tset.delete(cid);
      pushAssignmentsToWorkbench();
      renderStep3Matrix();
      refreshResolvedPlan();
    };

    wizStep3MatrixHost.querySelectorAll('[data-wiz3-cell-chk]').forEach((cb) => {
      cb.addEventListener('change', () => {
        const [sid, cid] = String(cb.dataset.wiz3CellChk || '').split('::');
        if (sid && cid) togglePair(sid, cid, Boolean(cb.checked));
      });
    });
    wizStep3MatrixHost.querySelectorAll('[data-wiz3-cell]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const [sid, cid] = String(btn.dataset.wiz3Cell || '').split('::');
        if (sid && cid) togglePair(sid, cid);
      });
    });
    wizStep3MatrixHost.querySelectorAll('[data-wiz3-row-all]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sid = btn.dataset.wiz3RowAll;
        if (!sid) return;
        const cur = setAssignments.get(sid) || new Set();
        const allOn = targets.every((t) => cur.has(t.id));
        if (allOn) setAssignments.delete(sid);
        else setAssignments.set(sid, new Set(targets.map((t) => t.id)));
        pushAssignmentsToWorkbench();
        renderStep3Matrix();
        refreshResolvedPlan();
      });
    });
    wizStep3MatrixHost.querySelectorAll('[data-wiz3-col-all]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.dataset.wiz3ColAll;
        if (!cid) return;
        const colAll = ligandSets.every((ls) => setAssignments.get(ls.set_id)?.has(cid));
        for (const ls of ligandSets) {
          let tset = setAssignments.get(ls.set_id);
          if (!tset) {
            tset = new Set();
            setAssignments.set(ls.set_id, tset);
          }
          if (colAll) tset.delete(cid);
          else tset.add(cid);
        }
        pushAssignmentsToWorkbench();
        renderStep3Matrix();
        refreshResolvedPlan();
      });
    });
    wizStep3MatrixHost.querySelectorAll('[data-wiz3-group-toggle]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const gid = btn.dataset.wiz3GroupToggle;
        const grp = proteinGroups.find((g) => g.group_id === gid);
        if (!grp) return;
        const gTargets = targets.filter((t) => grp.complex_ids.includes(t.id));
        const allOn = gTargets.every((t) =>
          ligandSets.every((ls) => setAssignments.get(ls.set_id)?.has(t.id))
        );
        for (const ls of ligandSets) {
          let tset = setAssignments.get(ls.set_id);
          if (!tset) {
            tset = new Set();
            setAssignments.set(ls.set_id, tset);
          }
          for (const t of gTargets) {
            if (allOn) tset.delete(t.id);
            else tset.add(t.id);
          }
        }
        pushAssignmentsToWorkbench();
        renderStep3Matrix();
        refreshResolvedPlan();
      });
    });
  }

  function renderStep4EngineAndPreflight() {
    renderWizardFooterAndPreflight();
  }

  function renderWizardFooterAndPreflight() {
    const plan = lastResolvedPlan || computeLocalFallbackPlan();
    const errCount = (plan.errors || []).length;
    const warnCount = (plan.warnings || []).length;

    if (wizFooterSummary) {
      const statusPart = plan.ready
        ? warnCount > 0
          ? `✓ Ready (${warnCount} ${warnCount === 1 ? 'warning' : 'warnings'})`
          : '✓ Ready'
        : errCount > 0
          ? `⛔ ${errCount} ${errCount === 1 ? 'blocker' : 'blockers'}`
          : 'Select targets & ligands';
      wizFooterSummary.textContent = `${plan.total_targets} targets · ${ligandSets.length} sets · ${plan.total_pairs} pairs · ${statusPart}`;
      wizFooterSummary.className = `kite-wizard-summary-bar ${plan.ready ? 'ok' : errCount > 0 ? 'err' : ''}`;
    }

    if (wizPreflightBadge) {
      wizPreflightBadge.textContent = plan.ready
        ? 'Preflight Ready'
        : errCount > 0
          ? `${errCount} Blocking`
          : 'Incomplete';
      wizPreflightBadge.className = `kite-badge ${plan.ready ? 'ok' : errCount > 0 ? 'err' : 'warn'}`;
    }

    if (wizPreflightStats) {
      const shortHash = plan.campaign_sha256 ? plan.campaign_sha256.slice(0, 10) : 'draft';
      wizPreflightStats.innerHTML = `
        <div class="kite-wiz-stat"><span>Proteins</span><strong>${plan.total_targets}</strong></div>
        <div class="kite-wiz-stat"><span>Ligand Sets</span><strong>${ligandSets.length}</strong></div>
        <div class="kite-wiz-stat"><span>Unique Ligands</span><strong>${plan.total_unique_ligands}</strong></div>
        <div class="kite-wiz-stat accent"><span>Docking Pairs</span><strong>${plan.total_pairs}</strong></div>
        <div class="kite-wiz-stat"><span>Deduped</span><strong>${plan.duplicate_assignments_removed || 0}</strong></div>
        <div class="kite-wiz-stat"><span>Plan Digest</span><strong class="mono">${escapeHtml(shortHash)}</strong></div>
      `;
    }

    if (wizPreflightDiagnostics) {
      const items = [...(plan.errors || []), ...(plan.warnings || [])];
      if (!items.length && plan.ready) {
        wizPreflightDiagnostics.innerHTML =
          '<div class="kite-wiz-diag ok">✓ All target pockets, ligand assignments, and engine settings verified.</div>';
      } else {
        wizPreflightDiagnostics.innerHTML = items
          .map((d) => {
            const cls = d.severity === 'error' ? 'err' : d.severity === 'warning' ? 'warn' : 'info';
            const fixStep =
              d.code === 'CAMPAIGN_APO_BLIND_UNCONFIRMED' || d.code === 'INVALID_GRID_BOX'
                ? 2
                : d.code === 'CAMPAIGN_EMPTY_TARGET' || d.code === 'CAMPAIGN_UNRESOLVED_SET'
                  ? 3
                  : null;
            const fixBtn = fixStep
              ? `<button type="button" class="kite-btn sm" data-wiz-fix-step="${fixStep}" data-wiz-fix-complex="${escapeHtml(d.complex_id || '')}">Fix &rarr;</button>`
              : '';
            return `<div class="kite-wiz-diag ${cls}"><span>${escapeHtml(d.message)}</span>${fixBtn}</div>`;
          })
          .join('');
        wizPreflightDiagnostics.querySelectorAll('[data-wiz-fix-step]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const step = Number(btn.dataset.wizFixStep) || 2;
            const cid = btn.dataset.wizFixComplex || null;
            if (cid) activeEditingComplexId = cid;
            setStep(step);
          });
        });
      }
    }

    if (btnWizPrev) btnWizPrev.disabled = currentStep <= 1;
    if (btnWizNext) btnWizNext.style.display = currentStep < 4 ? '' : 'none';
    if (btnWizLaunch) {
      btnWizLaunch.style.display = currentStep === 4 ? '' : 'none';
      btnWizLaunch.disabled = busyLaunching || !plan.ready;
      btnWizLaunch.textContent = busyLaunching
        ? 'Launching...'
        : `▶ Launch Campaign (${plan.total_pairs} ${plan.total_pairs === 1 ? 'pair' : 'pairs'})`;
    }
  }

  function renderCurrentStep() {
    overlay?.querySelectorAll('[data-wiz-step]').forEach((btn) => {
      const n = Number(btn.dataset.wizStep);
      btn.classList.toggle('active', n === currentStep);
      btn.classList.toggle('done', n < currentStep);
      btn.setAttribute('aria-selected', n === currentStep ? 'true' : 'false');
    });
    overlay?.querySelectorAll('[data-wiz-pane]').forEach((pane) => {
      pane.style.display = Number(pane.dataset.wizPane) === currentStep ? '' : 'none';
    });
    onMountEngineCardInStep4?.(wizardOpen && currentStep === 4 ? wizStep4EngineSlot : null);
    if (currentStep === 1) renderStep1TargetsAndGroups();
    else if (currentStep === 2) renderStep2Pockets();
    else if (currentStep === 3) renderStep3Matrix();
    else if (currentStep === 4) renderStep4EngineAndPreflight();
    renderWizardFooterAndPreflight();
  }

  function setStep(step) {
    currentStep = Math.max(1, Math.min(4, Number(step) || 1));
    if (currentStep === 2) {
      const plan = lastResolvedPlan || computeLocalFallbackPlan();
      const reviewCount = (plan.targets || []).filter((t) => t.needs_review).length;
      pocketsFilterMode = reviewCount > 0 && (plan.targets || []).length > 3 ? 'review' : 'all';
    }
    renderCurrentStep();
    refreshResolvedPlan();
  }

  function openWizard(initialStep = 1) {
    if (!overlay) return;
    wizardOpen = true;
    preWizardInspectorWidth = getInspectorWidth?.() ?? 376;
    if (preWizardInspectorWidth < 460) {
      setInspectorWidth?.(Math.min(760, Math.max(460, preWizardInspectorWidth)));
    }
    overlay.style.display = '';
    onWizardToggle?.(true);
    setStep(initialStep);
  }

  function closeWizard() {
    if (!overlay) return;
    wizardOpen = false;
    onMountEngineCardInStep4?.(null);
    overlay.style.display = 'none';
    if (preWizardInspectorWidth != null) {
      setInspectorWidth?.(preWizardInspectorWidth);
      preWizardInspectorWidth = null;
    }
    onWizardToggle?.(false);
  }

  // ---- WIRE WIZARD EVENTS ----
  overlay?.querySelectorAll('[data-wiz-step]').forEach((btn) => {
    btn.addEventListener('click', () => setStep(Number(btn.dataset.wizStep)));
  });
  btnWizardExit?.addEventListener('click', () => closeWizard());
  btnWizPrev?.addEventListener('click', () => setStep(currentStep - 1));
  btnWizNext?.addEventListener('click', () => setStep(currentStep + 1));

  btnWizAddProteins?.addEventListener('click', () => onAddProteinsClick?.());
  btnWizAddLigands?.addEventListener('click', () => onAddLigandsClick?.());
  wizCampaignNameInput?.addEventListener('input', () => {
    campaignName = String(wizCampaignNameInput.value || '');
  });
  btnWizCreateGroup?.addEventListener('click', () => {
    const rawName = String(wizNewGroupName?.value || '').trim();
    if (!rawName) return;
    const gid = `grp_${slugify(rawName, 'group')}_${seqCounter++}`;
    const color = GROUP_PALETTE[proteinGroups.length % GROUP_PALETTE.length];
    proteinGroups.push({ group_id: gid, name: rawName, complex_ids: [], color_hex: color });
    if (wizNewGroupName) wizNewGroupName.value = '';
    renderStep1TargetsAndGroups();
    refreshResolvedPlan();
  });

  btnWizPocketsReview?.addEventListener('click', () => {
    pocketsFilterMode = 'review';
    renderStep2Pockets();
  });
  btnWizPocketsAll?.addEventListener('click', () => {
    pocketsFilterMode = 'all';
    renderStep2Pockets();
  });

  const commitWizBoxInputs = () => {
    if (!activeEditingComplexId) return;
    const gb = {
      center: [
        Number(wizBoxCx?.value || 0),
        Number(wizBoxCy?.value || 0),
        Number(wizBoxCz?.value || 0),
      ],
      size: [
        Math.max(6, Math.min(200, Number(wizBoxSx?.value || 20))),
        Math.max(6, Math.min(200, Number(wizBoxSy?.value || 20))),
        Math.max(6, Math.min(200, Number(wizBoxSz?.value || 20))),
      ],
      padding_angstrom: 4.0,
    };
    setTargetBoxMode?.(activeEditingComplexId, 'custom');
    onCustomBoxEdit?.(activeEditingComplexId, gb);
    refreshResolvedPlan().then(() => renderStep2Pockets());
  };
  [wizBoxCx, wizBoxCy, wizBoxCz, wizBoxSx, wizBoxSy, wizBoxSz].forEach((inp) => {
    inp?.addEventListener('change', commitWizBoxInputs);
  });
  btnWizBoxAuto?.addEventListener('click', () => {
    if (!activeEditingComplexId) return;
    setTargetBoxMode?.(activeEditingComplexId, 'auto');
    onAutoBoxForProtein?.(activeEditingComplexId);
    refreshResolvedPlan().then(() => {
      renderStep2Pockets();
      syncStep2BoxEditorInputs(activeEditingComplexId);
    });
  });
  btnWizBoxBlind?.addEventListener('click', () => {
    if (!activeEditingComplexId) return;
    setTargetBoxMode?.(activeEditingComplexId, 'blind');
    onBlindBoxForProtein?.(activeEditingComplexId);
    refreshResolvedPlan().then(() => {
      renderStep2Pockets();
      syncStep2BoxEditorInputs(activeEditingComplexId);
    });
  });

  btnWizMapAll?.addEventListener('click', () => {
    pruneStaleMembers();
    const visible = getVisibleMultiTargets?.() || [];
    const selected = getSelectedTargetIds?.() || new Set();
    const targetIds = visible.filter((c) => selected.has(c.id)).map((c) => c.id);
    for (const ls of ligandSets) {
      setAssignments.set(ls.set_id, new Set(targetIds));
    }
    pushAssignmentsToWorkbench();
    renderStep3Matrix();
    refreshResolvedPlan();
  });
  btnWizMapClear?.addEventListener('click', () => {
    setAssignments.clear();
    pushAssignmentsToWorkbench();
    renderStep3Matrix();
    refreshResolvedPlan();
  });

  btnWizOutBrowse?.addEventListener('click', async () => {
    const picked = await onPickOutputDir?.();
    if (typeof picked === 'string' && picked.trim() && wizOutDir) {
      wizOutDir.value = picked.trim();
      try {
        globalThis.localStorage?.setItem(OUTPUT_DIR_STORAGE_KEY, wizOutDir.value);
      } catch {
        // ignore
      }
      syncOutputSummaryUi();
    }
  });
  wizOutDir?.addEventListener('change', () => {
    try {
      globalThis.localStorage?.setItem(OUTPUT_DIR_STORAGE_KEY, String(wizOutDir.value || '').trim());
    } catch {
      // ignore
    }
  });
  wizOutPresets?.querySelectorAll('[data-wiz-out-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      applyOutputPreset(btn.dataset.wizOutPreset || 'publication');
    });
  });
  [
    wizOutEnabled,
    wizOutTopK,
    wizOutPdb,
    wizOutSdf,
    wizOutAllSdf,
    wizOutPockets,
    wizOutMatrix,
    wizOutPerProtein,
    wizOutInteractions,
    wizOutHtml,
    wizOutManifest,
    wizOut2dSvg,
    wizOut2dPng,
    wizOut2dJson,
    wizOut2dTheme,
    wizOut3dMolstar,
    wizOut3dStudio,
    wizOut3dGlb,
    wizOut3dClay,
    wizOut3dLabels,
    wizOutScripts,
    wizOutKiteproj,
  ].forEach((el) => {
    el?.addEventListener('change', () => syncOutputSummaryUi());
  });
  syncOutputSummaryUi();

  btnWizLaunch?.addEventListener('click', async () => {
    if (busyLaunching) return;
    busyLaunching = true;
    renderWizardFooterAndPreflight();
    try {
      const plan = await refreshResolvedPlan();
      if (!plan?.ready) return;
      const camp = buildCampaignSpec({ enforceExplicitApoBox: true });
      closeWizard();
      await onLaunchCampaign?.(camp);
    } finally {
      busyLaunching = false;
      renderWizardFooterAndPreflight();
    }
  });

  btnWizardExportJson?.addEventListener('click', () => {
    const camp = buildCampaignSpec({ enforceExplicitApoBox: true });
    const slug = slugify(camp.name || camp.campaign_id, 'campaign');
    onExportCampaignFile?.({
      filename: `${slug}.kitecampaign.json`,
      mimeType: 'application/json;charset=utf-8',
      content: JSON.stringify(camp, null, 2),
      filterName: 'KITE Campaign JSON',
      extensions: ['json'],
    });
  });
  btnWizardImportJson?.addEventListener('click', () => inputWizardCampaignJson?.click());
  inputWizardCampaignJson?.addEventListener('change', async () => {
    const file = inputWizardCampaignJson.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      loadCampaignSpec(parsed);
    } catch {
      // Malformed JSON ignored safely
    } finally {
      inputWizardCampaignJson.value = '';
    }
  });

  function loadCampaignSpec(raw) {
    if (!raw || typeof raw !== 'object') return;
    campaignId = String(raw.campaign_id || `camp_${Date.now().toString(36)}`);
    campaignName = String(raw.name || '');
    proteinGroups = Array.isArray(raw.protein_groups)
      ? raw.protein_groups.map((g, idx) => ({
          group_id: String(g.group_id || `grp_${idx + 1}`),
          name: String(g.name || `Group ${idx + 1}`),
          complex_ids: Array.isArray(g.complex_ids) ? [...g.complex_ids] : [],
          color_hex: g.color_hex || GROUP_PALETTE[idx % GROUP_PALETTE.length],
        }))
      : [];
    if (Array.isArray(raw.ligand_sets) && raw.ligand_sets.length > 0) {
      ligandSets = raw.ligand_sets.map((s, idx) => ({
        set_id: String(s.set_id || `set_${idx + 1}`),
        name: String(s.name || `Set ${idx + 1}`),
        origin: s.origin || { kind: 'manual' },
        ligand_ids: Array.isArray(s.ligand_ids) ? [...s.ligand_ids] : [],
      }));
    }
    setAssignments.clear();
    const visibleIds = (getVisibleMultiTargets?.() || []).map((c) => c.id);
    const grpMap = new Map(proteinGroups.map((g) => [g.group_id, g.complex_ids]));
    for (const a of Array.isArray(raw.assignments) ? raw.assignments : []) {
      const sid = String(a?.set_id || '');
      if (!sid) continue;
      let tset = setAssignments.get(sid);
      if (!tset) {
        tset = new Set();
        setAssignments.set(sid, tset);
      }
      if (a.targets?.kind === 'all_targets') {
        for (const id of visibleIds) tset.add(id);
      } else if (a.targets?.kind === 'protein_group') {
        for (const id of grpMap.get(a.targets.group_id) || []) tset.add(id);
      } else if (a.targets?.kind === 'complex_ids') {
        for (const id of a.targets.complex_ids || []) tset.add(id);
      }
    }
    if (raw.output && typeof raw.output === 'object') {
      applyOutputConfig(raw.output);
    }
    pushAssignmentsToWorkbench();
    if (wizardOpen) renderCurrentStep();
    refreshResolvedPlan();
  }

  return {
    openWizard,
    closeWizard,
    isWizardOpen: () => wizardOpen,
    getCurrentStep: () => currentStep,
    setStep,
    handleLigandsImported,
    buildCampaignSpec,
    loadCampaignSpec,
    getOutputConfig,
    applyOutputConfig,
    getLastResolvedPlan: () => lastResolvedPlan,
    refresh() {
      pruneStaleMembers();
      if (pendingImport) renderImportAssignBar();
      if (wizardOpen) {
        renderCurrentStep();
        refreshResolvedPlan();
      }
    },
    onGridBoxUpdated(cid) {
      if (wizardOpen && currentStep === 2) {
        if (cid) activeEditingComplexId = cid;
        syncStep2BoxEditorInputs(activeEditingComplexId);
        refreshResolvedPlan();
      }
    },
    onEngineChanged() {
      if (wizardOpen && currentStep === 4) {
        renderStep4EngineAndPreflight();
        refreshResolvedPlan();
      }
    },
  };
}
