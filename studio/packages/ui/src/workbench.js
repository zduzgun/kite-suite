import {
  renderAffinityConfigHtml,
  renderDockingAffinityResultsHtml,
  renderTierCapabilitiesHtml,
  bindAffinityPanel,
} from './panels/affinityPanel.js';
import {
  renderTab5InspectorHtml,
  renderTab5WorkbenchDockHtml,
  bindTab5AffinityPanel,
} from './panels/tab5AffinityPanel.js';
import {
  renderPoseComparisonCardHtml,
  bindPoseComparisonPanel,
} from './panels/poseComparisonPanel.js';
import {
  renderProjectTopbarControlsHtml,
  renderProjectModalHtml,
  bindProjectPanel,
} from './panels/projectPanel.js';
import { bindCopilotPanel } from './panels/copilotPanel.js';
import {
  renderImportAssignBarHtml,
  renderBatchWizardOverlayHtml,
  createCampaignWizardController,
} from './panels/campaignWizardPanel.js';
import {
  DEFAULT_DIAGRAM_2D_THEME_ID,
  DIAGRAM_2D_THEME_LIST,
  DIAGRAM_2D_THEMES,
  bindInteractionDiagram2dEvents,
  diagramSvgToBytes,
  downloadDiagramPng,
  downloadDiagramSvg,
  renderInteractionDiagram2dSvg,
  svgMarkupToPngBytes,
} from './diagram2d.js';
import {
  DEFAULT_WELCOME_SCENE_ID,
  WELCOME_SCENES,
  WELCOME_SCENE_STORAGE_KEY,
  getWelcomeSceneById,
} from './welcomeScenes.js';
import {
  renderMdContactsChartSvg,
  renderMdRgSasaChartSvg,
  renderMdRmsdChartSvg,
  renderMdRmsfChartSvg,
  updateMdChartCursor,
} from './mdCharts.js';
import {
  SideViewHud,
} from './panels/sideViewHud.js';
import {
  renderViewOpticsCardHtml,
  createViewOpticsPanelController,
} from './panels/viewOpticsPanel.js';
import {
  renderResidueSelectionCardHtml,
  createResidueSelectionController,
} from './panels/residueSelectionPanel.js';
import {
  renderManualLightRigHtml,
  createManualLightRigController,
} from './panels/lightRigPanel.js';
import {
  CARTOON_QUALITY_OPTIONS,
  CRYSTAL_LIGAND_STYLE_OPTIONS,
  DEFAULT_RESIDUE_LABEL_CONFIG,
  LIGAND_STYLE_OPTIONS,
  LIGAND_SURFACE_COLOR_OPTIONS,
  LIGAND_SURFACE_MODE_OPTIONS,
  MATERIAL_TEXTURE_DEFINITIONS,
  MATERIAL_TEXTURE_LIST,
  RESIDUE_LABEL_FORMATS,
  SCENE_COMPONENT_IDS,
  SCENE_COMPONENT_META,
  STUDIO_BACKGROUND_OPTIONS,
  STUDIO_LIGHTING_OPTIONS,
  SURFACE_MODE_OPTIONS,
  SURFACE_QUALITY_OPTIONS,
  applyMaterialSubPresetToComponent,
  createDefaultLightRig,
  createDefaultResidueOverrides,
  createDefaultSceneAppearance,
  createDefaultViewOptics,
  extractRepresentationsFromAppearance,
  getMaterialSubPresets,
  mergeRepresentationsIntoAppearance,
  normalizeResidueKey,
  normalizeResidueLabelConfig,
  normalizeResidueOverrides,
  normalizeSceneAppearance,
  normalizeViewOptics,
  resolveCartoonQualitySpec,
  resolveMaterialSubPreset,
} from '@kite-studio/scene';

function readStoredWelcomeSceneId() {
  try {
    const val = typeof localStorage !== 'undefined' ? localStorage.getItem(WELCOME_SCENE_STORAGE_KEY) : null;
    return getWelcomeSceneById(val || DEFAULT_WELCOME_SCENE_ID).id;
  } catch {
    return DEFAULT_WELCOME_SCENE_ID;
  }
}

function writeStoredWelcomeSceneId(sceneId) {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(WELCOME_SCENE_STORAGE_KEY, String(sceneId || DEFAULT_WELCOME_SCENE_ID));
    }
  } catch {
    // Ignore storage restriction errors in headless tests or restricted webviews
  }
}

function formatBytesMiB(bytes) {
  if (!bytes) return '0 B';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

function transportBadgeLabel(kind) {
  if (kind === 'tauri-ipc') return { text: 'Tauri IPC', cls: 'ok' };
  if (kind === 'ws-daemon') return { text: 'WS Daemon', cls: 'accent' };
  if (kind === 'vite-static') return { text: 'Web Edition · Client-Side', cls: 'accent' };
  return { text: 'Vite Dev', cls: 'warn' };
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function triggerTextDownload(filename, mimeType, text) {
  if (
    typeof document === 'undefined' ||
    typeof document.createElement !== 'function' ||
    typeof Blob === 'undefined' ||
    typeof URL === 'undefined' ||
    typeof URL.createObjectURL !== 'function'
  ) {
    return;
  }
  const blob = new Blob([String(text ?? '')], { type: mimeType || 'text/plain;charset=utf-8' });
  const href = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = href;
  a.download = filename;
  document.body?.appendChild?.(a);
  a.click();
  a.remove?.();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}

function normalizeInteractionKind(kind) {
  const raw = String(kind || '').toLowerCase().replace(/[^a-z]/g, '');
  if (raw.includes('hydrogen') || raw === 'hbond') {
    return { key: 'HydrogenBond', label: 'H-Bond', cls: 'hbond' };
  }
  if (raw.includes('halogen')) {
    return { key: 'HalogenBond', label: 'Halogen', cls: 'halogen' };
  }
  if (raw.includes('hydrophobic')) {
    return { key: 'Hydrophobic', label: 'Hydroph.', cls: 'hydrophobic' };
  }
  if (raw.includes('salt')) {
    return { key: 'SaltBridge', label: 'Salt Br.', cls: 'salt' };
  }
  if (raw.includes('metal')) {
    return { key: 'MetalCoordination', label: 'Metal', cls: 'metal' };
  }
  if (raw.includes('pistack') || raw === 'pipi') {
    return { key: 'PiStacking', label: 'π-Stack', cls: 'pi' };
  }
  return { key: String(kind || 'Other'), label: String(kind || 'Other'), cls: 'hydrophobic' };
}

const PROFILE_ENGINE_PRESETS = Object.freeze({
  hop: Object.freeze({
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: false,
    gnina_physics_search: false,
    kite_ga_chemplp: false,
  }),
  cruise: Object.freeze({
    kite3_grid_lbfgs: false,
    qvina_mc_bfgs: true,
    gnina_physics_search: false,
    kite_ga_chemplp: true,
  }),
  soar: Object.freeze({
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: false,
    kite_ga_chemplp: true,
  }),
  apex: Object.freeze({
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: true,
    kite_ga_chemplp: true,
  }),
  apex_plus: Object.freeze({
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: true,
    kite_ga_chemplp: true,
  }),
});

const PROFILE_GENERATOR_NAMES = Object.freeze({
  hop: ['kite_ga'],
  cruise: ['qvina2', 'kite_ga'],
  soar: ['qvina2', 'gnina', 'kite_ga'],
  apex: ['kite3', 'qvina2', 'gnina', 'kite_ga'],
  apex_plus: ['kite3', 'qvina2', 'gnina', 'kite_ga', 'kite2'],
});

function formatSourceEngineBadge(sourceEngine) {
  const raw = String(sourceEngine || '').trim();
  const upper = raw.toUpperCase();
  if (upper === 'KITE3' || upper.startsWith('KITE3')) return 'K3';
  if (upper === 'QVINA2' || upper.startsWith('QVINA')) return 'QV';
  if (upper.startsWith('GNINA')) return 'GN';
  if (upper === 'KITE_GA' || upper === 'KITE-GA' || upper.includes('GA')) return 'GA';
  if (upper === 'VINARDO') return 'VR';
  if (upper === 'VINA' || upper.startsWith('VINA')) return 'VN';
  if (upper.includes('ENSEMBLE')) return 'ENS';
  if (upper === 'EXTERNAL-KITE' || upper.startsWith('EXTERNAL')) return 'EXT';
  return raw ? raw.slice(0, 3).toUpperCase() : '—';
}

const TARGET_SELECTED_LIBRARY_BATCH = '__selected_library_batch__';

function dockIdleRunLabel(pipeline) {
  switch (pipeline) {
    case 'dock_native':
      return 'Run KITE Native Search';
    case 'gnina_original':
      return 'Run GNINA v1.3.3 Original';
    case 'vina':
      return 'Run AutoDock Vina';
    default:
      return 'Run KITE Apex Docking';
  }
}

function dockBusyRunLabel(pipeline) {
  switch (pipeline) {
    case 'dock_native':
      return 'Running KITE Native...';
    case 'gnina_original':
      return 'Running GNINA v1.3.3...';
    case 'vina':
      return 'Running AutoDock Vina...';
    default:
      return 'Running KITE Apex CLI...';
  }
}

function dockInitialStageLabel(pipeline) {
  switch (pipeline) {
    case 'dock_native':
      return 'Starting KITE Native Search...';
    case 'gnina_original':
      return 'Starting GNINA v1.3.3 Original...';
    case 'vina':
      return 'Starting AutoDock Vina...';
    default:
      return 'Starting KITE Apex CLI...';
  }
}

function parseResidueList(rawText) {
  return String(rawText ?? '')
    .split(/[\s,;]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

export function createWorkbenchUI({
  mount,
  complexes,
  presets,
  initialComplex,
  initialPreset,
  initialTab = 'docking',
  transportKind,
  hideHud = false,
  onTabChange,
  onComplexChange,
  onPresetChange,
  onPrepConfigChange,
  onAutoGridBox,
  onBlindGridBox,
  onGridBoxChange,
  onExportPocketFile,
  onRunDocking,
  onSelectPose,
  onToggleCrystalOverlay,
  onSelectAnalyzeLigandTarget,
  onApexDoctor,
  onApexCalibrate,
  onApexCite,
  onApexLicenses,
  onApexScore,
  onApexTypeRaw,
  onApexVerifyScores,
  onDownloadArtifact,
  onPickBinaryFile,
  onBinaryPathChange,
  onUploadReceptor,
  onUploadLigands,
  onRemoveLigand,
  onClearLigands,
  onRunBatchDocking,
  onCancelBatchDocking,
  onSelectBatchLigand,
  onExportBatchCsv,
  onExportBatchXlsx,
  onExportBatchAffinityCsv,
  onRunBatchRescoreTop,
  onRunMultiProteinBatch,
  onCancelMultiProteinBatch,
  onExportMultiProteinCsv,
  onExportMultiProteinXlsx,
  onExportCampaignBundle,
  onPickCampaignOutputDir,
  onOpenOutputFolder,
  onEditMultiProteinTargetBox,
  onSelectMultiProteinCell,
  onResolveCampaign,
  onLayoutResize,
  onRunApexRescore,
  onTab5Doctor,
  onPickAffinityPath,
  onTab5RunApexPlus,
  onTab5RunUniversalScoreBatch,
  onTab5RescoreActiveRun,
  onTab5RunKite2Diffusion,
  onTab5RunExternalDocker,
  onTab5EvaluateBenchmark,
  onTab5SelectTelemetryTarget,
  onComparePoses,
  onSelectComparisonCandidate,
  onRepresentationChange,
  onViewShortcut,
  onFocusLigand,
  onFocusInteraction,
  onHoverSequenceResidue,
  onSelectSequenceResidue,
  onResidueSelectionChange,
  onResidueOverridesChange,
  onFocusResidues,
  onResidueLabelConfigChange,
  onDiagram2dThemeChange,
  onDiagram2dContactClick,
  onDiagram2dWaterClick,
  onMeasurementModeChange,
  onAddManualMeasurement,
  onFocusMeasurement,
  onRemoveMeasurement,
  onClearMeasurements,
  onRunSuperpose,
  onClearSuperpose,
  onSuperposeStyleChange,
  onExportAlignedPdb,
  onFocusSuperposePair,
  onUploadMobileReceptor,
  onSendToStudio,
  onSyncFromMolstar,
  onLevelStudioCamera,
  onOpenStudioInBrowser,
  onDetectBlender,
  onBrowseBlenderBin,
  onBlenderPathChange,
  onOpenBlenderStudio,
  onRunBlenderRender,
  onCancelBlenderRender,
  onSaveBlenderPng,
  onOpenBlenderResultWindow,
  onSceneAppearanceChange,
  onViewOpticsChange,
  onAutoPocketSlab,
  onToggleSideView,
  onTogglePoseStream,
  onRunBench,
  onExportPng,
  onExportGlb,
  onMdPickFile,
  onMdOpenSession,
  onMdUploadSession,
  onMdCloseSession,
  onMdSeekFrame,
  onMdPlayToggle,
  onMdPlaybackSettingsChange,
  onMdAnalyze,
  onMdExportCsv,
  onMdFocusResidue,
  onMdSnapshotToStudio,
  onMdSnapshotToAnalyze,
  onToggleAiBridge,
  onSaveProject,
  onOpenProject,
  onRequestProjectAudit,
  onToggleCopilot,
  onSaveCopilotConfig,
  onSetCopilotApiKey,
  onClearCopilotApiKey,
  onTestCopilotProvider,
  onListCopilotModels,
  onSendCopilotMessage,
  onCancelCopilotTurn,
  onClearCopilotHistory,
  onPickCopilotPath,
  onSelectCopilotResult,
  onResolveAgentApproval,
  copilotKeyTarget,
}) {
  const badge = transportBadgeLabel(transportKind);
  const isWebEdition = transportKind === 'vite-static';
  const desktopOnly = isWebEdition ? ' hidden' : '';
  let activeTab = initialTab;
  let aiBridgeEnabled = false;
  let gridBoxState = {
    center: [0, 0, 0],
    size: [20, 20, 20],
    padding_angstrom: 4.0,
    visible: true,
  };
  let sceneAppearanceState = createDefaultSceneAppearance();
  let repState = extractRepresentationsFromAppearance(sceneAppearanceState);
  let activeTuneComponent = 'pocket';
  let activeTuneRenderedMatId = null;
  const tuneApplyColorOverrides = new Map();
  let residueLabelConfig = { ...DEFAULT_RESIDUE_LABEL_CONFIG };
  let residueLabelCount = 0;
  let dockPipeline = 'dock';
  let dockUserTouchedPipeline = false;
  let dockProfile = 'apex';
  let dockTargetLigandId = null;
  let dockExportAllPoses = false;
  let preparedInputsState = {
    vina_receptor_pdbqt: null,
    vina_ligand_pdbqt: null,
    ga_receptor_pdbqt: null,
    gnina_reference_sdf: null,
    ga_reference_sdf: null,
    pass_cnn_receptor_pdb: true,
  };
  let diagPosesSdfPayload = null;
  let diagRecPdbqtPayload = null;
  let prepMaxResidues = 4;
  let execProtocol = 'kite_cli';
  let execTimeoutSecs = 600;
  let lastDockingResult = null;
  let lastApexScoreRawJson = '';
  let currentPoses = [];
  let selectedPoseId = null;
  let crystalOverlayVisible = true;
  let analyzeLigandTarget = 'pose';
  let allInteractions = [];
  let interactionFilter = 'ALL';
  let selectedInteractionIdx = -1;
  let lastCapabilities = null;
  let ligandLibraryItems = [];
  const selectedLigandIds = new Set();
  const knownLigandIds = new Set();
  let activeReceptorHasCrystalLigand = true;
  let dockingBusy = false;
  let batchBusy = false;
  let currentBatchReport = null;
  let selectedBatchLigandId = null;
  let dockWorkflowMode = 'single';
  let batchScreeningMode = 'single';
  let multiBatchBusy = false;
  let currentMultiProteinReport = null;
  let selectedMultiCellKey = null;
  const BUILTIN_EXAMPLE_COMPLEX_IDS = new Set(['2HYY', '3HTB', '4DFR']);
  const multiPoolTargetIds = new Set();
  const dismissedMultiTargetIds = new Set();
  const multiSelectedTargetIds = new Set();
  const knownComplexTargetIds = new Set();
  const multiTargetBoxModes = new Map();
  let multiTargetBoxSummaryMap = new Map();
  /** @type {Map<string, Set<string>>} Per-protein custom ligand_id sets (absent = inherit shared library selection). */
  const multiTargetLigandOverrides = new Map();
  let activeMultiLigandPickerComplexId = null;
  let multiLigandPickerFilter = '';
  let campaignWizard = null;

  let sequenceReport = null;
  let diagram2dReport = null;
  let diagram2dThemeId = DEFAULT_DIAGRAM_2D_THEME_ID;
  let diagram2dDistanceMode = 'polar';
  const diagram2dPinnedContacts = new Set();
  let diagram2dSelectedContactId = null;
  let diagram2dShowBackbone = true;
  let diagram2dShowPocketLinks = false;
  let diagram2dShowSolventHalo = false;
  let diagram2dPrint85mm = false;
  let diagram2dFilter = null;
  let diagram2dExpanded = false;
  const DEFAULT_D2_DOCK_HEIGHT = 360;
  const MIN_D2_DOCK_HEIGHT = 220;
  let diagram2dDockHeight = DEFAULT_D2_DOCK_HEIGHT;
  let sequenceResidueMap = new Map();
  let seqChainFilter = 'ALL';
  let seqPocketOnly = false;
  let seqSearchQuery = '';
  let seqCollapsed = false;
  let selectedSeqKey = null;
  let hoveredSeqKey = null;
  let selectedResiduesList = [];
  let selectedResiduesSet = new Set();
  let multiSelectMode = true;
  let lastClickedSeqKey = null;
  let orderedSeqKeys = [];
  let residueSelectionCtrl = null;

  let measurementMode = 'off';
  let pendingMeasureAtoms = [];
  let measurementsList = [];
  let complexInventoryState = Array.isArray(complexes) ? [...complexes] : [];
  let activeReferenceComplexId = initialComplex || complexInventoryState[0]?.id || '2HYY';
  let superposeBusy = false;
  let superposeResultState = null;
  let superposeSortByDeviation = true;
  let surfaceMetricsState = null;
  let dockStartWallMs = 0;
  let dockElapsedTimer = null;
  let dockProgressStepsList = [];
  let dockCurrentPercent = 0;
  let mdSessionState = null;
  let mdFrameState = { frameIndex: 0, totalFrames: 0, timePs: 0, rmsdAngstrom: null, rgAngstrom: null };
  let mdPlaying = false;
  let mdBusy = false;
  let mdChartTab = 'rmsd';
  let mdReportState = null;
  let mdSelectedResKey = null;
  let mdPickedTopoUpload = null;
  let mdPickedTrajUpload = null;
  const DEFAULT_MD_DOCK_HEIGHT = 280;
  const MIN_MD_DOCK_HEIGHT = 180;
  let mdDockHeight = DEFAULT_MD_DOCK_HEIGHT;
  const defaultMobileComplex =
    complexInventoryState.find((c) => c.id !== activeReferenceComplexId)?.id ||
    activeReferenceComplexId;
  let activeWelcomeSceneId = readStoredWelcomeSceneId();
  const initialWelcomeScene = getWelcomeSceneById(activeWelcomeSceneId);
  activeWelcomeSceneId = initialWelcomeScene.id;

  mount.innerHTML = `
    <div class="kite-shell ${hideHud ? 'hud-hidden' : ''}${isWebEdition ? ' kite-web-edition' : ''}">
      <header class="kite-topbar">
        <div class="kite-brand">
          <span class="kite-logo">KS</span>
          <span class="kite-title">KITE Studio</span>
          <span class="kite-badge ${badge.cls}" id="transport-badge"${isWebEdition ? ' title="Files are processed locally in this browser."' : ''}>${badge.text}</span>
          ${isWebEdition ? '<a class="kite-site-link" href="../">&larr; kite.assayhub.app</a>' : ''}
        </div>

        <nav class="kite-tabbar" role="tablist" aria-label="Workbench Modes">
          <button class="kite-tab" role="tab" data-tab="docking" id="tab-btn-docking">
            <span class="kite-tab-num">1</span>
            <span>Docking</span>
          </button>
          <button class="kite-tab" role="tab" data-tab="analyze" id="tab-btn-analyze">
            <span class="kite-tab-num">2</span>
            <span>Analyze &amp; 3D</span>
          </button>
          <button class="kite-tab" role="tab" data-tab="studio" id="tab-btn-studio">
            <span class="kite-tab-num">3</span>
            <span>Studio Render</span>
          </button>
          <button class="kite-tab" role="tab" data-tab="md" id="tab-btn-md">
            <span class="kite-tab-num">4</span>
            <span>MD Analysis</span>
          </button>
          <button class="kite-tab" role="tab" data-tab="affinity" id="tab-btn-affinity">
            <span class="kite-tab-num">5</span>
            <span>Affinity</span>
          </button>
        </nav>

        <div class="kite-toolbar-controls">
          <select id="complex-select" class="kite-select" aria-label="Protein-Ligand Complex">
            ${complexes
              .map(
                (c) =>
                  `<option value="${escapeHtml(c.id)}" ${c.id === initialComplex ? 'selected' : ''}>${escapeHtml(c.title || c.id)}</option>`
              )
              .join('')}
          </select>

          ${renderProjectTopbarControlsHtml({ desktopOnly })}

          <button id="btn-copilot-chat" data-testid="topbar-copilot-btn" class="kite-btn kite-copilot-top-btn"${desktopOnly} type="button" aria-pressed="false" title="Toggle integrated AI Co-Pilot bottom chat bar (Ctrl+K)">✦ AI Chat</button>
          <button id="btn-ai-bridge" class="kite-btn kite-ai-bridge-btn"${desktopOnly} type="button" aria-pressed="false" title="Toggle local AI Harness &amp; MCP Co-Pilot Bridge (defaults OFF)">AI Bridge: OFF</button>
          <button id="btn-png" class="kite-btn primary" title="Export high-resolution Studio PNG">PNG Export</button>
          <button id="btn-glb" class="kite-btn" title="Export molecular scene as .glb">Export .glb</button>
        </div>
      </header>

      <div class="kite-workspace" id="kite-workspace">
        <aside class="kite-inspector" id="kite-inspector">
          <!-- TAB 1: DOCKING (PyRx workflow) -->
          <div class="kite-tab-panel" data-panel="docking" id="panel-docking">
            <div class="kite-dock-mode-bar" id="dock-workflow-mode-bar" role="tablist" aria-label="Docking Workflow Mode">
              <button id="btn-dock-mode-single" class="kite-dock-mode-btn active" type="button" role="tab" aria-selected="true">Single Docking</button>
              <button id="btn-dock-mode-batch" class="kite-dock-mode-btn"${desktopOnly} type="button" role="tab" aria-selected="false">Batch Docking <span class="kite-dock-mode-pill" id="dock-mode-batch-pill">0</span></button>
            </div>
            <div class="kite-wizard-entry-bar" id="batch-wizard-launch-row" style="display:none;"${desktopOnly}>
              <button id="btn-open-batch-wizard" class="kite-btn soft sm kite-wizard-entry-btn" type="button" title="Step-by-step guided multi-protein batch docking wizard">&#10022; Setup Wizard</button>
              <span class="kite-wizard-entry-hint">Proteins &rarr; Pockets &rarr; Ligand Groups &rarr; Preflight</span>
            </div>
            ${renderBatchWizardOverlayHtml()}

            <section class="kite-card" id="card-dock-inputs">
              <div class="kite-card-header">
                <span class="kite-card-title" id="dock-inputs-title">Receptor &amp; Target Ligand</span>
                <span class="kite-badge" id="ligand-lib-badge">0 ligands</span>
              </div>
              <div class="kite-upload-actions">
                <button id="btn-upload-receptor" class="kite-btn soft sm" type="button">Upload Receptor</button>
                <input id="input-receptor-file" type="file" accept=".pdb,.cif,.mmcif" multiple style="display:none" />
                <button id="btn-upload-ligands" class="kite-btn soft sm" type="button">Add Ligands</button>
                <input id="input-ligand-files" type="file" accept=".sdf,.mol2" multiple style="display:none" />
                <button id="btn-clear-ligands" class="kite-btn sm" type="button" disabled>Clear</button>
              </div>
              <div id="dropzone-files" class="kite-dropzone" tabindex="0">Drop .pdb / .cif receptor or .sdf / .mol2 ligands here</div>
              <div id="dock-single-ligand-row" style="margin-top:6px;">
                <div class="kite-field">
                  <label for="dock-ligand-select">Target Ligand</label>
                  <select id="dock-ligand-select" class="kite-select-sm">
                    <option value="">Bound Crystal Ligand</option>
                  </select>
                </div>
              </div>
              ${renderImportAssignBarHtml()}
              <div class="kite-table-wrap" id="ligand-lib-table-wrap" style="display:none;">
                <table class="kite-table" id="ligand-lib-table">
                  <thead>
                    <tr>
                      <th class="chk"><input id="ligand-select-all" type="checkbox" checked aria-label="Select all ligands" /></th>
                      <th>Ligand</th>
                      <th>Fmt</th>
                      <th class="num">Atoms/Rot</th>
                      <th class="num">MW</th>
                      <th></th>
                    </tr>
                  </thead>
                  <tbody id="ligand-lib-tbody">
                    <tr><td colspan="6" class="kite-empty-row">Add .sdf or .mol2 ligands for batch virtual screening.</td></tr>
                  </tbody>
                </table>
              </div>
            </section>

            <section class="kite-card" id="card-dock-prep">
              <div class="kite-card-header">
                <span class="kite-card-title">Receptor &amp; Ligand Prep</span>
                <span class="kite-badge" id="prep-status-badge">Inspecting...</span>
              </div>
              <div class="kite-kv-grid">
                <span class="kite-kv-k">protein heavy atoms</span>
                <span class="kite-kv-v" id="prep-protein-atoms">—</span>
                <span class="kite-kv-k">bound ligand atoms</span>
                <span class="kite-kv-v" id="prep-ligand-atoms">—</span>
                <span class="kite-kv-k">crystal waters (HOH)</span>
                <span class="kite-kv-v" id="prep-water-count">—</span>
                <span class="kite-kv-k">metals / cofactors</span>
                <span class="kite-kv-v" id="prep-metals">None</span>
              </div>
              <div class="kite-callout" id="prep-callout">Waiting for Rust receptor inspection...</div>

              <details id="prep-advanced-details" class="kite-details" style="margin-top:6px;">
                <summary>Prep Options (Waters, Metals, pH, Flex)</summary>
                <div class="kite-prep-details">
                  <div class="kite-prep-grid">
                    <div class="kite-field">
                      <label for="prep-water-mode">Waters (HOH)</label>
                      <select id="prep-water-mode" class="kite-select-sm">
                        <option value="strip_bulk" selected>Strip Bulk</option>
                        <option value="retain_bridging">Retain Bridging</option>
                        <option value="retain_all">Retain All</option>
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="prep-cofactor-mode">Cofactors</label>
                      <select id="prep-cofactor-mode" class="kite-select-sm">
                        <option value="retain_all" selected>Retain All</option>
                        <option value="retain_pocket_only">Pocket Only</option>
                        <option value="strip_all">Strip All</option>
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="prep-metal-mode">Metals</label>
                      <select id="prep-metal-mode" class="kite-select-sm">
                        <option value="retain_and_coordinate" selected>Retain &amp; Coord</option>
                        <option value="retain_passive">Retain Passive</option>
                        <option value="strip_all">Strip All</option>
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="prep-protonation-mode">Protonation</label>
                      <select id="prep-protonation-mode" class="kite-select-sm">
                        <option value="physiological_ph74" selected>pH 7.4 (Physiol.)</option>
                        <option value="crystal_as_is">Crystal As-Is</option>
                        <option value="acidic_ph55">Acidic pH 5.5</option>
                        <option value="basic_ph85">Basic pH 8.5</option>
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="prep-flex-mode">Flex Side Chains</label>
                      <select id="prep-flex-mode" class="kite-select-sm">
                        <option value="rigid" selected>Rigid</option>
                        <option value="pocket_polar_auto">Pocket Polar Auto</option>
                        <option value="explicit_residues">Explicit Residues</option>
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="prep-flex-residues">Flex Residues</label>
                      <input id="prep-flex-residues" class="kite-text-input mono" type="text" placeholder="A:25, B:82" disabled />
                    </div>
                  </div>
                  <div class="kite-check-row">
                    <label class="kite-check-label">
                      <input id="prep-lig-strip-h" type="checkbox" checked />
                      <span>Strip H</span>
                    </label>
                    <label class="kite-check-label">
                      <input id="prep-lig-charges" type="checkbox" checked />
                      <span>Partial Charges</span>
                    </label>
                    <label class="kite-check-label">
                      <input id="prep-lig-torsion" type="checkbox" checked />
                      <span>Torsions</span>
                    </label>
                  </div>
                  <div class="kite-summary-meta" id="prep-summary-meta">Waters kept: — · Flex res: none · Rot. bonds: —</div>
                </div>
              </details>
            </section>

            <section class="kite-card" id="card-dock-gridbox">
              <div class="kite-card-header">
                <span class="kite-card-title">3D Grid Box (&Aring;)</span>
                <button id="btn-gridbox-toggle" class="kite-btn sm active" type="button">Box: Visible</button>
              </div>
              <div class="kite-action-row">
                <button id="btn-autobox" class="kite-btn soft sm" type="button">Auto-Box Ligand</button>
                <button id="btn-blindbox" class="kite-btn soft sm" type="button" title="Enclose whole receptor for blind docking">Whole-Receptor (Blind)</button>
                <input id="gridbox-padding" class="kite-num-input" type="number" step="0.5" min="1" max="40" value="4.0" title="Padding (&Aring;) around ligand/receptor" />
              </div>
              <div class="kite-mono-meta" id="gridbox-summary-line" style="margin-top:5px;">Center (0.0, 0.0, 0.0) &middot; Size 20.0 &times; 20.0 &times; 20.0 &Aring;</div>

              <details id="gridbox-coords-details" class="kite-details" style="margin-top:6px;">
                <summary>Fine-Tune Coordinates &amp; Export</summary>
                <div class="kite-action-row" style="margin-bottom:6px;">
                  <button id="btn-export-box-json" class="kite-btn sm" type="button">Export box.json</button>
                  <button id="btn-export-config-txt" class="kite-btn sm" type="button">Export config.txt</button>
                </div>

                <div class="kite-gridbox-section">
                  <div class="kite-gridbox-group-label">Center (Crystal &Aring;)</div>
                  <div class="kite-axis-row">
                    <span class="kite-axis-label x">X</span>
                    <input id="gb-cx-range" class="kite-range" type="range" min="-80" max="80" step="0.2" value="0" />
                    <input id="gb-cx-num" class="kite-num-input" type="number" step="0.2" value="0.0" />
                  </div>
                  <div class="kite-axis-row">
                    <span class="kite-axis-label y">Y</span>
                    <input id="gb-cy-range" class="kite-range" type="range" min="-80" max="80" step="0.2" value="0" />
                    <input id="gb-cy-num" class="kite-num-input" type="number" step="0.2" value="0.0" />
                  </div>
                  <div class="kite-axis-row">
                    <span class="kite-axis-label z">Z</span>
                    <input id="gb-cz-range" class="kite-range" type="range" min="-80" max="80" step="0.2" value="0" />
                    <input id="gb-cz-num" class="kite-num-input" type="number" step="0.2" value="0.0" />
                  </div>

                  <div class="kite-gridbox-group-label">Dimensions (Size &Aring;, up to 200 &Aring;)</div>
                  <div class="kite-axis-row">
                    <span class="kite-axis-label x">X</span>
                    <input id="gb-sx-range" class="kite-range" type="range" min="12" max="150" step="0.5" value="20" />
                    <input id="gb-sx-num" class="kite-num-input" type="number" min="12" max="200" step="0.5" value="20.0" />
                  </div>
                  <div class="kite-axis-row">
                    <span class="kite-axis-label y">Y</span>
                    <input id="gb-sy-range" class="kite-range" type="range" min="12" max="150" step="0.5" value="20" />
                    <input id="gb-sy-num" class="kite-num-input" type="number" min="12" max="200" step="0.5" value="20.0" />
                  </div>
                  <div class="kite-axis-row">
                    <span class="kite-axis-label z">Z</span>
                    <input id="gb-sz-range" class="kite-range" type="range" min="12" max="150" step="0.5" value="20" />
                    <input id="gb-sz-num" class="kite-num-input" type="number" min="12" max="200" step="0.5" value="20.0" />
                  </div>
                </div>
              </details>
            </section>

            ${isWebEdition ? `
              <section class="kite-card highlight" id="web-docking-guide">
                <h2 class="kite-web-guide-title">Desktop App or Local Companion Required for Docking Execution</h2>
                <p class="kite-hint">Prepare your files and define or export the search box here. Use KITE Studio Desktop or a connected local companion to run docking, batch screening and engine diagnostics.</p>
              </section>
            ` : ''}
            <div id="card-dock-engine-home" style="display:none;" aria-hidden="true"></div>
            <section class="kite-card" id="card-dock-engine"${desktopOnly}>
              <div class="kite-card-header">
                <span class="kite-card-title" id="dock-engine-title">Docking Engine</span>
                <span class="kite-badge accent" id="dock-engine-badge">KITE Apex</span>
              </div>

              <div class="kite-chip-row compact" id="dock-engine-chips" style="display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-bottom:8px;">
                <button class="kite-chip sm active" data-dock-pipeline="dock" type="button">KITE Apex</button>
                <button class="kite-chip sm" data-dock-pipeline="dock_native" type="button">KITE Native</button>
                <button class="kite-chip sm" data-dock-pipeline="gnina_original" type="button">GNINA v1.3.3</button>
                <button class="kite-chip sm" data-dock-pipeline="vina" type="button">Vina 1.2.7</button>
              </div>
              <select id="dock-pipeline-select" class="kite-select-sm" style="display:none;" aria-hidden="true">
                <option value="dock" selected>KITE Apex Ensemble (dock)</option>
                <option value="dock_native">Native Search Only (dock-native)</option>
                <option value="gnina_original">GNINA v1.3.3 Original (gnina-original)</option>
                <option value="vina">AutoDock Vina v1.2.7 (vina)</option>
              </select>

              <div id="dock-mode-preset-section">
                <div class="kite-section-label">Mode Preset (dock)</div>
                <div class="kite-chip-row compact" id="dock-profile-chips">
                  <button class="kite-chip sm" data-dock-profile="hop" type="button">Hop</button>
                  <button class="kite-chip sm" data-dock-profile="cruise" type="button">Cruise</button>
                  <button class="kite-chip sm" data-dock-profile="soar" type="button">Soar</button>
                  <button class="kite-chip sm active" data-dock-profile="apex" type="button">Apex</button>
                  <button class="kite-chip sm" data-dock-profile="apex_plus" type="button">Apex+</button>
                </div>
                <div class="kite-section-label" style="margin-top:6px;">Search Components (Preset Ensemble)</div>
                <div class="kite-chip-row compact kite-comp-pill-row" id="dock-component-chips">
                  <button class="kite-chip sm active" data-dock-comp="kite3" type="button" title="KITE3 grid+L-BFGS physical search (Apex / Apex+)">KITE3</button>
                  <button class="kite-chip sm active" data-dock-comp="qvina2" type="button" title="QVina2 Monte Carlo + BFGS (Cruise / Soar / Apex / Apex+)">QVina2</button>
                  <button class="kite-chip sm active" data-dock-comp="gnina" type="button" title="GNINA physics search (Soar / Apex / Apex+)">GNINA</button>
                  <button class="kite-chip sm active" data-dock-comp="kite_ga" type="button" title="KITE-GA ChemPLP genetic search (all Apex presets)">KITE-GA</button>
                  <button class="kite-chip sm" data-dock-comp="kite2" type="button" title="KITE2 diffusion support (Apex+)">KITE2 (Apex+)</button>
                </div>
              </div>
              <div class="kite-gen-row">
                <span>Active Generators</span>
                <span class="kite-badge accent mono" id="dock-active-generators">kite3 + qvina2 + gnina + kite_ga</span>
              </div>

              <div id="dock-scorer-section" class="kite-scorer-section">
                <div class="kite-section-label">Pose Scorer &amp; Affinity</div>
                <div class="kite-chip-row compact kite-scorer-row" id="dock-scorer-chips">
                  <button class="kite-chip sm active" data-dock-scorer="base" id="btn-dock-scorer-base" type="button">3-CNN Ensemble</button>
                  <button class="kite-chip sm" data-dock-scorer="vinardo" id="btn-dock-scorer-vinardo" type="button" style="display:none;">Vinardo</button>
                  <button class="kite-chip sm" data-dock-scorer="boltz2_hybrid" id="btn-dock-scorer-boltz-hybrid" type="button">+ Boltz-2 Hybrid</button>
                  <button class="kite-chip sm" data-dock-scorer="boltz2_standard" id="btn-dock-scorer-boltz-std" type="button">+ Boltz-2 Std</button>
                </div>
              </div>

              <div id="dock-vina-controls" style="display:none;margin-top:4px;margin-bottom:6px;">
                <div class="kite-param-grid three">
                  <div class="kite-field">
                    <label for="dock-vina-scoring-select">Vina Scoring</label>
                    <select id="dock-vina-scoring-select" class="kite-select-sm">
                      <option value="vina_empirical" selected>Vina</option>
                      <option value="vinardo">Vinardo</option>
                    </select>
                  </div>
                  <div class="kite-field">
                    <label for="dock-exhaustiveness-input">Exhaustiveness</label>
                    <input id="dock-exhaustiveness-input" type="number" min="1" max="64" value="8" />
                  </div>
                  <div class="kite-field">
                    <label for="dock-threads-select">CPUs / Job</label>
                    <select id="dock-threads-select" class="kite-select-sm" title="CPU threads per Vina job (0 = Auto)">
                      <option value="0" selected>Auto</option>
                      <option value="1">1 CPU</option>
                      <option value="2">2 CPUs</option>
                      <option value="4">4 CPUs</option>
                      <option value="8">8 CPUs</option>
                      <option value="16">16 CPUs</option>
                    </select>
                  </div>
                </div>
              </div>

              <div class="kite-param-grid three" style="margin-bottom:6px;">
                <div class="kite-field">
                  <label for="dock-modes-input">Top N Poses</label>
                  <input id="dock-modes-input" type="number" min="1" max="500" value="10" />
                </div>
                <div class="kite-field" id="dock-cnn-device-field">
                  <label for="dock-device-select">CNN Device</label>
                  <select id="dock-device-select" class="kite-select-sm">
                    <option value="auto" selected>Auto (CUDA/CPU)</option>
                    <option value="cpu">CPU</option>
                    <option value="cuda">CUDA</option>
                  </select>
                </div>
                <div class="kite-field" id="dock-cpu-budget-field">
                  <label for="dock-resources-select">CPU Budget</label>
                  <select id="dock-resources-select" class="kite-select-sm">
                    <option value="60">60%</option>
                    <option value="80" selected>80% (Balanced)</option>
                    <option value="100">100% (Max)</option>
                  </select>
                </div>
              </div>

              <div id="dock-batch-tuning-wrap" style="display:none;">
                <div class="kite-param-grid three" style="margin-bottom:6px;">
                  <div class="kite-field" id="dock-batch-jobs-field">
                    <label for="batch-jobs-select">Parallel Jobs</label>
                    <select id="batch-jobs-select" class="kite-select-sm" title="Parallel ligand jobs (--jobs)">
                      <option value="" selected>Auto</option>
                      <option value="1">1 job</option>
                      <option value="2">2 jobs</option>
                      <option value="3">3 jobs</option>
                      <option value="4">4 jobs</option>
                    </select>
                  </div>
                  <div class="kite-field">
                    <label for="dock-seed-input">Ref Seed</label>
                    <input id="dock-seed-input" type="number" min="0" value="42" />
                  </div>
                  <div class="kite-field">
                    <label for="dock-timeout-input">Timeout (s)</label>
                    <input id="dock-timeout-input" type="number" min="5" max="7200" value="600" />
                  </div>
                </div>
                <div class="kite-batch-plan-pill" id="dock-batch-engine-summary">Batch Plan: KITE Apex (apex) &middot; Auto &middot; 80% CPU &middot; Top 10</div>
              </div>

              ${renderAffinityConfigHtml()}

              <details id="dock-advanced-details" class="kite-details">
                <summary>Advanced Engine, Paths &amp; Diagnostics</summary>
                <div class="kite-mono-meta" id="dock-cap-info" style="margin-bottom:6px;">Probing docking binaries...</div>
                ${renderTierCapabilitiesHtml()}

                <div class="kite-check-row" style="margin-bottom:6px;align-items:center;justify-content:space-between;">
                  <label class="kite-check-label">
                    <input id="dock-all-poses-chk" type="checkbox" />
                    <span>All Pool (<code>--output-poses all</code>)</span>
                  </label>
                  <label class="kite-check-label">
                    <input id="dock-use-calibration" type="checkbox" />
                    <span>Use Host Calibration</span>
                  </label>
                </div>
                <div class="kite-field" id="dock-calibration-wrap" style="margin-bottom:6px;display:none;">
                  <label for="dock-calibration-path">Calibration JSON Path (optional override)</label>
                  <input id="dock-calibration-path" class="kite-text-input mono" type="text" placeholder="Leave blank for cached host calibration" />
                </div>

                <div class="kite-prep-grid" style="margin-bottom:6px;">
                  <div class="kite-field">
                    <label for="dock-pocket-format">Pocket File</label>
                    <select id="dock-pocket-format" class="kite-select-sm">
                      <option value="box_json" selected>box.json</option>
                      <option value="config_txt">config.txt</option>
                    </select>
                  </div>
                  <div class="kite-field" id="dock-vina-bin-field">
                    <label for="dock-vina-bin-path">Vina Binary Override</label>
                    <div style="display:flex;gap:4px;align-items:center;">
                      <input id="dock-vina-bin-path" class="kite-text-input mono" style="flex:1;min-width:0;" type="text" placeholder="Auto (Vina v1.2.7)" />
                      <button id="btn-browse-vina-bin" class="kite-btn sm" type="button" title="Browse for vina executable">Browse</button>
                    </div>
                  </div>
                </div>

                <div id="dock-kite-bin-section">
                  <div class="kite-prep-grid" style="margin-bottom:6px;">
                    <div class="kite-field">
                      <label for="dock-discovered-bin">Discovered KITE Binary</label>
                      <select id="dock-discovered-bin" class="kite-select-sm">
                        <option value="">Auto-resolve default</option>
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="dock-kite-bin-path">KITE Path / bin Override</label>
                      <div style="display:flex;gap:4px;align-items:center;">
                        <input id="dock-kite-bin-path" class="kite-text-input mono" style="flex:1;min-width:0;" type="text" placeholder="Optional kite.exe or ...\bin dir" />
                        <button id="btn-browse-kite-bin" class="kite-btn sm" type="button" title="Browse for kite executable">Browse</button>
                      </div>
                    </div>
                  </div>

                  <div class="kite-action-row" style="margin-bottom:6px;">
                    <button id="btn-apex-doctor" class="kite-btn sm soft" type="button">Doctor</button>
                    <button id="btn-apex-calibrate" class="kite-btn sm soft" type="button">Calibrate Host</button>
                    <button id="btn-apex-cite" class="kite-btn sm" type="button">Citations</button>
                    <button id="btn-apex-licenses" class="kite-btn sm" type="button">Licenses</button>
                  </div>
                  <details id="apex-diag-details" class="kite-details" style="display:none">
                    <summary id="apex-diag-summary">CLI Diagnostics</summary>
                    <div id="apex-diag-output" class="kite-diag-box"></div>
                  </details>
                </div>

                <details id="dock-prepared-details" class="kite-details">
                  <summary>Prepared PDBQT &amp; Reference Overrides</summary>
                  <div class="kite-callout" id="dock-gnina-pdbqt-hint" style="margin-bottom:6px;display:none;">gnina-original: optional prepared Vina receptor .pdbqt override (or auto-generated from receptor).</div>
                  <div class="kite-inline-file-row">
                    <span>Vina Receptor .pdbqt</span>
                    <div>
                      <span class="kite-badge" id="pi-vina-rec-badge">Auto</span>
                      <button id="btn-pi-vina-rec" class="kite-btn sm" type="button">Upload</button>
                      <button id="btn-pi-vina-rec-clear" class="kite-btn sm" type="button">Clear</button>
                      <input id="pi-vina-rec-input" type="file" accept=".pdbqt" style="display:none" />
                    </div>
                  </div>
                  <div class="kite-inline-file-row">
                    <span>Vina Ligand .pdbqt</span>
                    <div>
                      <span class="kite-badge" id="pi-vina-lig-badge">Auto</span>
                      <button id="btn-pi-vina-lig" class="kite-btn sm" type="button">Upload</button>
                      <button id="btn-pi-vina-lig-clear" class="kite-btn sm" type="button">Clear</button>
                      <input id="pi-vina-lig-input" type="file" accept=".pdbqt" style="display:none" />
                    </div>
                  </div>
                  <div class="kite-inline-file-row">
                    <span>GA Receptor .pdbqt</span>
                    <div>
                      <span class="kite-badge" id="pi-ga-rec-badge">Auto</span>
                      <button id="btn-pi-ga-rec" class="kite-btn sm" type="button">Upload</button>
                      <button id="btn-pi-ga-rec-clear" class="kite-btn sm" type="button">Clear</button>
                      <input id="pi-ga-rec-input" type="file" accept=".pdbqt" style="display:none" />
                    </div>
                  </div>
                  <div class="kite-inline-file-row">
                    <span>GNINA Ref .sdf</span>
                    <div>
                      <span class="kite-badge" id="pi-gnina-ref-badge">None</span>
                      <button id="btn-pi-gnina-ref" class="kite-btn sm" type="button">Upload</button>
                      <button id="btn-pi-gnina-ref-clear" class="kite-btn sm" type="button">Clear</button>
                      <input id="pi-gnina-ref-input" type="file" accept=".sdf" style="display:none" />
                    </div>
                  </div>
                  <div class="kite-inline-file-row">
                    <span>GA Ref .sdf</span>
                    <div>
                      <span class="kite-badge" id="pi-ga-ref-badge">None</span>
                      <button id="btn-pi-ga-ref" class="kite-btn sm" type="button">Upload</button>
                      <button id="btn-pi-ga-ref-clear" class="kite-btn sm" type="button">Clear</button>
                      <input id="pi-ga-ref-input" type="file" accept=".sdf" style="display:none" />
                    </div>
                  </div>
                  <label class="kite-check-label" style="margin-top:4px;">
                    <input id="dock-pass-cnn-pdb" type="checkbox" checked />
                    <span>Pass <code>--cnn-receptor-pdb</code> in gnina-original</span>
                  </label>
                </details>

                <details id="dock-env-details" class="kite-details">
                  <summary>Advanced Runtime Environment</summary>
                  <div class="kite-prep-grid">
                    <div class="kite-field">
                      <label for="dock-ort-dylib">ORT_DYLIB_PATH</label>
                      <input id="dock-ort-dylib" class="kite-text-input mono" type="text" placeholder="onnxruntime.dll / .so" />
                    </div>
                    <div class="kite-field">
                      <label for="dock-cuda-devices">CUDA_VISIBLE_DEVICES</label>
                      <input id="dock-cuda-devices" class="kite-text-input mono" type="text" placeholder="e.g. 0" />
                    </div>
                    <div class="kite-field">
                      <label for="dock-cnn-model-dir">KITE_CNN_MODEL_DIR</label>
                      <input id="dock-cnn-model-dir" class="kite-text-input mono" type="text" placeholder="Optional ONNX models dir" />
                    </div>
                    <div class="kite-field">
                      <label for="dock-mmff94-data">KITE_MMFF94_DATA</label>
                      <input id="dock-mmff94-data" class="kite-text-input mono" type="text" placeholder="Optional MMFF94 params" />
                    </div>
                  </div>
                </details>

                <details id="diag-3cnn-details" class="kite-details">
                  <summary>
                    <span>3-CNN Rescoring &amp; Voxel Diagnostics</span>
                    <span class="kite-badge" id="apex-score-badge">Ready</span>
                  </summary>
                  <div class="kite-inline-file-row">
                    <span>Poses .sdf (or active ligand)</span>
                    <div>
                      <span class="kite-badge" id="diag-poses-sdf-badge">Current</span>
                      <button id="btn-diag-poses-sdf" class="kite-btn sm" type="button">Upload .sdf</button>
                      <button id="btn-diag-poses-clear" class="kite-btn sm" type="button">Reset</button>
                      <input id="diag-poses-sdf-input" type="file" accept=".sdf" style="display:none" />
                    </div>
                  </div>
                  <div class="kite-inline-file-row">
                    <span>Optional Receptor .pdbqt</span>
                    <div>
                      <span class="kite-badge" id="diag-rec-pdbqt-badge">PDB</span>
                      <button id="btn-diag-rec-pdbqt" class="kite-btn sm" type="button">Upload .pdbqt</button>
                      <button id="btn-diag-rec-clear" class="kite-btn sm" type="button">Reset</button>
                      <input id="diag-rec-pdbqt-input" type="file" accept=".pdbqt" style="display:none" />
                    </div>
                  </div>
                  <div class="kite-action-row" style="margin-bottom:6px;">
                    <button id="btn-apex-score" class="kite-btn soft sm" type="button">3-CNN Score</button>
                    <button id="btn-apex-score-ref" class="kite-btn soft sm" type="button">Score Reference</button>
                    <button id="btn-apex-type-raw" class="kite-btn sm" type="button">28-Ch Voxel Typing</button>
                  </div>
                  <details id="diag-verify-details" class="kite-details">
                    <summary>Verify Score Parity (<code>verify-scores</code>)</summary>
                    <div class="kite-field" style="margin-bottom:5px;">
                      <label for="diag-expected-json">Reference Score JSON</label>
                      <textarea id="diag-expected-json" class="kite-textarea-sm" placeholder="Paste reference kite score JSON..."></textarea>
                    </div>
                    <div class="kite-field" style="margin-bottom:5px;">
                      <label for="diag-actual-json">Candidate Score JSON (defaults to latest Score output)</label>
                      <textarea id="diag-actual-json" class="kite-textarea-sm" placeholder="Paste candidate kite score JSON..."></textarea>
                    </div>
                    <div class="kite-action-row">
                      <input id="diag-score-tol" class="kite-num-input" type="number" step="0.0001" min="0" value="0.0001" title="Max score/affinity tolerance" />
                      <button id="btn-apex-verify-scores" class="kite-btn soft sm" type="button">Verify Parity</button>
                    </div>
                  </details>
                  <div id="apex-score-results" class="kite-mono-meta">Run 3-CNN Score or 28-Ch Voxel Typing without re-docking.</div>
                </details>
              </details>

              <div id="dock-single-run-wrap">
                <button id="btn-run-docking" class="kite-btn primary lg" type="button">Run KITE Apex Docking</button>
                <div class="kite-dock-progress" id="dock-progress-panel" style="display:none">
                  <div class="kite-dock-progress-head">
                    <span class="kite-dock-progress-stage" id="dock-progress-stage">Starting KITE Apex CLI...</span>
                    <span class="kite-dock-progress-meta">
                      <strong id="dock-progress-pct">0%</strong>
                      <span id="dock-progress-elapsed">0.0s</span>
                    </span>
                  </div>
                  <div class="kite-dock-progress-track">
                    <div class="kite-dock-progress-fill" id="dock-progress-fill" style="width:0%"></div>
                  </div>
                  <div class="kite-dock-progress-note" id="dock-progress-note" style="display:none"></div>
                  <div class="kite-dock-progress-steps" id="dock-progress-steps"></div>
                </div>
              </div>
            </section>

            <section class="kite-card" id="card-dock-batch" style="display:none;"${desktopOnly}>
              <div class="kite-card-header">
                <span class="kite-card-title">Batch Virtual Screening</span>
                <span class="kite-badge" id="batch-status-badge">Idle</span>
              </div>
              <div class="kite-batch-mode-tabs" role="tablist" aria-label="Screening Mode">
                <button id="btn-batch-mode-single" class="kite-batch-mode-btn active" type="button" role="tab" aria-selected="true">Single Protein (1&times;N)</button>
                <button id="btn-batch-mode-multi" class="kite-batch-mode-btn" type="button" role="tab" aria-selected="false">Multi-Protein Matrix (M&times;N)</button>
              </div>
              <div id="batch-single-pane">
                <div class="kite-action-row">
                  <button id="btn-run-batch" class="kite-btn primary sm" type="button" disabled>Screen Library (0)</button>
                  <button id="btn-cancel-batch" class="kite-btn sm" type="button" disabled>Cancel</button>
                </div>
                <div id="batch-progress-wrap" class="kite-progress-wrap">
                  <div id="batch-progress-fill" class="kite-progress-fill" style="width:0%"></div>
                </div>
                <div class="kite-summary-meta" id="batch-status-text">Select ligands above to run batch virtual screening.</div>
                <div class="kite-action-row" style="margin-top:6px;">
                  <label class="kite-inline-num-label" for="batch-rescore-top-n">Top N</label>
                  <input id="batch-rescore-top-n" class="kite-num-input" style="width:56px;" type="number" min="1" max="500" value="10" title="Stage B top N screening hits to rescore on Boltz-2 GPU" />
                  <button id="btn-batch-rescore-top" class="kite-btn soft sm" type="button" disabled>Rescore Top-N (GPU)</button>
                </div>
                <div class="kite-action-row" style="margin-top:6px;">
                  <button id="btn-export-csv" class="kite-btn sm" type="button" disabled>CSV</button>
                  <button id="btn-export-affinity-csv" class="kite-btn sm" type="button" disabled>Affinity CSV</button>
                  <button id="btn-export-xlsx" class="kite-btn sm" type="button" disabled>Excel .xlsx</button>
                </div>
                <div class="kite-table-wrap">
                  <table class="kite-table" id="batch-results-table">
                    <thead>
                      <tr>
                        <th>Rank</th>
                        <th>Ligand</th>
                        <th class="num">CNN</th>
                        <th class="num">pK</th>
                        <th class="num">kcal/mol</th>
                        <th>Src</th>
                      </tr>
                    </thead>
                    <tbody id="batch-results-tbody">
                      <tr><td colspan="6" class="kite-empty-row">No batch screening results yet.</td></tr>
                    </tbody>
                  </table>
                </div>
              </div>
              <div id="batch-multi-pane" style="display:none;">
                <div class="kite-multi-toolbar">
                  <button id="btn-multi-add-receptors" class="kite-btn soft sm" type="button">+ Add Proteins</button>
                  <button id="btn-multi-open-wizard" class="kite-btn sm" type="button" title="Open step-by-step Batch Setup Wizard">&#10022; Wizard</button>
                  <button id="btn-multi-clear-receptors" class="kite-btn sm" type="button" title="Clear target protein list" disabled>Clear</button>
                  <label class="kite-multi-select-all-lbl">
                    <input id="multi-target-select-all" type="checkbox" />
                    <span>All</span>
                  </label>
                  <span class="kite-badge" id="multi-target-count-badge">0 proteins</span>
                </div>
                <div class="kite-table-wrap kite-multi-targets-wrap">
                  <table class="kite-table kite-multi-targets-table" id="multi-targets-table">
                    <thead>
                      <tr>
                        <th class="chk"></th>
                        <th>Protein</th>
                        <th>Pocket</th>
                        <th>Box</th>
                        <th>Ligands</th>
                        <th></th>
                      </tr>
                    </thead>
                    <tbody id="multi-targets-tbody">
                      <tr><td colspan="6" class="kite-empty-row">No target proteins added. Click + Add Proteins to load .pdb / .cif receptors.</td></tr>
                    </tbody>
                  </table>
                </div>
                <div id="multi-target-ligand-picker" class="kite-multi-lig-picker" style="display:none;">
                  <div class="kite-multi-lig-picker-head">
                    <span class="kite-multi-lig-picker-title" id="multi-lig-picker-title">Ligands</span>
                    <span class="kite-badge" id="multi-lig-picker-badge">Shared</span>
                    <button id="btn-multi-lig-picker-close" class="kite-icon-btn" type="button" title="Close ligand selector">&times;</button>
                  </div>
                  <div class="kite-multi-lig-picker-modes">
                    <button id="btn-multi-lig-mode-shared" class="kite-chip sm active" type="button">Use Shared</button>
                    <button id="btn-multi-lig-mode-custom" class="kite-chip sm" type="button">Custom</button>
                    <button id="btn-multi-lig-select-all" class="kite-btn sm" type="button" title="Select all library ligands for this protein">All</button>
                    <button id="btn-multi-lig-select-none" class="kite-btn sm" type="button" title="Clear ligand selection for this protein">None</button>
                  </div>
                  <input id="multi-lig-picker-search" class="kite-text-input" type="text" placeholder="Filter ligands..." aria-label="Filter ligands for protein" />
                  <div id="multi-lig-picker-list" class="kite-multi-lig-picker-list"></div>
                </div>
                <div class="kite-action-row" style="margin-top:6px;">
                  <button id="btn-run-multi-batch" class="kite-btn primary sm" type="button" disabled>Screen Matrix (0×0)</button>
                  <button id="btn-cancel-multi-batch" class="kite-btn sm" type="button" disabled>Cancel</button>
                </div>
                <div id="multi-progress-wrap" class="kite-progress-wrap">
                  <div id="multi-progress-fill" class="kite-progress-fill" style="width:0%"></div>
                </div>
                <div class="kite-summary-meta" id="multi-status-text">Select target proteins and ligands to screen each protein in its own pocket.</div>
                <div class="kite-action-row" style="margin-top:6px;">
                  <button id="btn-export-multi-csv" class="kite-btn sm" type="button" disabled>Matrix CSV</button>
                  <button id="btn-export-multi-xlsx" class="kite-btn sm" type="button" disabled>Excel .xlsx (3 Sheets)</button>
                  <button id="btn-export-multi-bundle" class="kite-btn soft sm" type="button" disabled title="Export full folder with Top-1 PDB complexes, single SDF ligands, data tables, 2D/3D figures, and HTML report">Output Folder&hellip;</button>
                </div>
                <div id="multi-bundle-status-bar" class="kite-bundle-status-bar" style="display:none;">
                  <span id="multi-bundle-status-text"></span>
                  <button id="btn-multi-open-bundle-dir" class="kite-btn sm" type="button" style="display:none;">Open Folder</button>
                </div>
                <div class="kite-matrix-wrap" id="multi-matrix-wrap">
                  <table class="kite-table kite-matrix-table" id="multi-matrix-table">
                    <thead id="multi-matrix-thead">
                      <tr>
                        <th class="kite-matrix-sticky">Ligand</th>
                        <th>Best</th>
                        <th class="num">Δ</th>
                      </tr>
                    </thead>
                    <tbody id="multi-matrix-tbody">
                      <tr><td colspan="3" class="kite-empty-row">No multi-protein matrix results yet.</td></tr>
                    </tbody>
                  </table>
                </div>
              </div>
            </section>

            <section class="kite-card"${desktopOnly}>
              <div class="kite-card-header">
                <span class="kite-card-title">Docking Results (Ranked)</span>
                <span class="kite-badge" id="dock-poses-badge">0 poses</span>
              </div>
              <div class="kite-summary-meta" id="dock-run-meta" style="margin-top:0;margin-bottom:4px;">Ready · Run KITE Apex CLI to inspect CNN scores &amp; poses.</div>
              <div class="kite-callout warn" id="dock-fallback-banner" style="display:none;margin-bottom:6px;"></div>
              <div class="kite-breakdown-row" id="dock-pool-counts" style="margin-bottom:6px;"></div>
              <div class="kite-redock-bar" id="dock-redock-bar" style="display:none;">
                <div class="kite-redock-legend" id="dock-redock-legend">
                  <span class="kite-redock-swatch-wrap">
                    <input type="color" id="dock-crystal-color" class="kite-mini-color-swatch" value="${escapeHtml(sceneAppearanceState.components.crystalLigand.color)}" title="Crystal reference ligand color" aria-label="Crystal Ligand Color" />
                    <span id="dock-redock-crystal-label">Crystal</span>
                  </span>
                  <span class="kite-redock-swatch-wrap">
                    <input type="color" id="dock-pose-color" class="kite-mini-color-swatch" value="${escapeHtml(sceneAppearanceState.components.ligand.color)}" title="Redocked ligand color" aria-label="Redocked Ligand Color" />
                    <span id="dock-redock-pose-label">Redocked #1</span>
                  </span>
                </div>
                <div class="kite-redock-controls">
                  <span class="kite-badge" id="dock-redock-rmsd">—</span>
                  <select id="dock-ligand-style-select" class="kite-select-sm kite-dock-lig-style" aria-label="Ligand 3D Style" title="Ligand 3D representation style">
                    ${LIGAND_STYLE_OPTIONS.map(
                      (opt) =>
                        `<option value="${escapeHtml(opt.id)}" ${opt.id === sceneAppearanceState.ligandStyle ? 'selected' : ''}>${escapeHtml(opt.label)}</option>`
                    ).join('')}
                  </select>
                  <button type="button" class="kite-chip sm active" id="btn-toggle-crystal-overlay" aria-pressed="true" title="Show crystal reference ligand alongside redocked pose">Crystal Overlay</button>
                </div>
              </div>
              <div class="kite-table-wrap">
                <table class="kite-table" id="dock-poses-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Src</th>
                      <th class="num">CNN</th>
                      <th class="num">pK</th>
                      <th class="num">Native</th>
                      <th class="num" id="dock-rmsd-th" title="RMSD lower-bound relative to top-ranked Pose #1 (Å)">RMSD</th>
                      <th class="num">H-B</th>
                    </tr>
                  </thead>
                  <tbody id="dock-poses-tbody">
                    <tr><td colspan="7" class="kite-empty-row">Run KITE Apex Docking to generate ranked binding poses.</td></tr>
                  </tbody>
                </table>
              </div>
              <div class="kite-breakdown-row" id="dock-pose-breakdown"></div>
              ${renderDockingAffinityResultsHtml()}
              <div class="kite-artifacts-bar" id="dock-artifacts-bar"></div>
            </section>
          </div>

          <!-- TAB 2: ANALYZE & 3D (ChimeraX / Mol* workflow) -->
          <div class="kite-tab-panel" data-panel="analyze" id="panel-analyze">
            ${isWebEdition ? `
              <section class="kite-card">
                <div class="kite-card-header">
                  <span class="kite-card-title">Local Structure</span>
                  <button id="btn-analyze-upload-receptor" class="kite-btn soft sm" type="button">Open .pdb / .mmCIF</button>
                </div>
                <p class="kite-hint">File contents stay in this browser. The diagram uses browser-calculated contacts.</p>
              </section>
            ` : ''}
            <section class="kite-card highlight">
              <div class="kite-card-header">
                <span class="kite-card-title">Publication Handoff</span>
                <div class="kite-header-actions">
                  <button type="button" class="kite-chip sm active" id="btn-analyze-crystal-overlay" aria-pressed="true" style="display:none;" title="Show crystal reference ligand alongside redocked pose">Crystal Overlay</button>
                  <span class="kite-badge accent" id="analyze-pose-badge">Crystal Pose</span>
                </div>
              </div>
              <button id="btn-send-to-studio" class="kite-btn primary lg" type="button">
                Send View to Studio Render &rarr;
              </button>
              <div class="kite-analyze-target-bar" id="analyze-ligand-target-bar" style="display:none;">
                <span class="kite-mini-label" style="margin-bottom:0;">Analysis Target</span>
                <div class="kite-chip-row compact" role="group" aria-label="Analysis Target Ligand">
                  <button type="button" class="kite-chip sm active" id="btn-analyze-target-pose" data-analyze-target="pose" aria-pressed="true">Redocked #1</button>
                  <button type="button" class="kite-chip sm" id="btn-analyze-target-crystal" data-analyze-target="crystal" aria-pressed="false">Crystal</button>
                </div>
              </div>
              <p class="kite-hint">
                Copies exact Mol* camera framing &amp; active ligand pose into the WebGPU Path Tracer + Intel OIDN renderer.
              </p>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">3D Representation</span>
                <button id="btn-focus-ligand" class="kite-btn sm" type="button">Focus Ligand</button>
              </div>
              <div class="kite-chip-row compact">
                <button class="kite-btn sm soft" id="btn-view-pocket-focus" data-view-shortcut="pocket-focus" type="button">Pocket Focus</button>
                <button class="kite-btn sm" id="btn-view-full-complex" data-view-shortcut="full-complex" type="button">Full Complex</button>
                <button class="kite-btn sm" id="btn-view-surface-pocket" data-view-shortcut="surface-pocket" type="button">Surface + Pocket</button>
              </div>
              <div class="kite-chip-row">
                <button class="kite-chip active" data-rep="cartoon" id="rep-cartoon" type="button">Cartoon</button>
                <button class="kite-chip" data-rep="surface" id="rep-surface" type="button">Surface</button>
                <button class="kite-chip active" data-rep="pocketSticks" id="rep-pocket" type="button">Pocket Sticks</button>
                <button class="kite-chip active" data-rep="ligand" id="rep-ligand" type="button">Ligand</button>
                <button class="kite-chip active" data-rep="crystalLigand" id="rep-crystal-ligand" type="button" style="display:none;">Crystal Ligand</button>
                <button class="kite-chip active" data-rep="hbonds" id="rep-hbonds" type="button">H-Bonds</button>
                <button class="kite-chip active" data-rep="metals" id="rep-metals" type="button">Metals</button>
              </div>
              <div class="kite-ligand-style-wrap">
                <span class="kite-mini-label" id="analyze-ligand-style-label">Ligand Style</span>
                <div class="kite-chip-row compact" id="ligand-style-row" role="group" aria-label="Ligand 3D Style">
                  ${LIGAND_STYLE_OPTIONS.map(
                    (opt) =>
                      `<button class="kite-chip sm${opt.id === sceneAppearanceState.ligandStyle ? ' active' : ''}" data-ligand-style="${escapeHtml(opt.id)}" type="button">${escapeHtml(opt.shortLabel)}</button>`
                  ).join('')}
                </div>
                <div class="kite-ligand-surface-controls" id="ligand-surface-controls" style="display:${sceneAppearanceState.ligandStyle === 'surface' ? 'grid' : 'none'};">
                  <div class="kite-field">
                    <label for="ligand-surface-mode">Envelope</label>
                    <select id="ligand-surface-mode" class="kite-select-sm">
                      ${LIGAND_SURFACE_MODE_OPTIONS.map(
                        (m) =>
                          `<option value="${escapeHtml(m.id)}" ${m.id === sceneAppearanceState.ligandSurfaceMode ? 'selected' : ''}>${escapeHtml(m.label)}</option>`
                      ).join('')}
                    </select>
                  </div>
                  <div class="kite-field">
                    <label for="ligand-surface-colormode">Coloring</label>
                    <select id="ligand-surface-colormode" class="kite-select-sm">
                      ${LIGAND_SURFACE_COLOR_OPTIONS.map(
                        (c) =>
                          `<option value="${escapeHtml(c.id)}" ${c.id === sceneAppearanceState.ligandSurfaceColorMode ? 'selected' : ''}>${escapeHtml(c.label)}</option>`
                      ).join('')}
                    </select>
                  </div>
                  <div class="kite-field">
                    <label for="ligand-surface-opacity">Opacity (<span id="ligand-surface-opacity-val">${Math.round(Number(sceneAppearanceState.ligandSurfaceOpacity ?? 1.0) * 100)}%</span>)</label>
                    <input id="ligand-surface-opacity" class="kite-range" type="range" min="0.10" max="1.00" step="0.05" value="${Number(sceneAppearanceState.ligandSurfaceOpacity ?? 1.0).toFixed(2)}" />
                  </div>
                </div>
                <div class="kite-ligand-appear-row" id="analyze-ligand-appearance">
                  <div class="kite-field">
                    <label for="analyze-ligand-material">Texture</label>
                    <select id="analyze-ligand-material" class="kite-select-sm">
                      ${MATERIAL_TEXTURE_LIST.map(
                        (m) =>
                          `<option value="${escapeHtml(m.id)}" ${m.id === sceneAppearanceState.components.ligand.material ? 'selected' : ''}>${escapeHtml(m.label)}</option>`
                      ).join('')}
                    </select>
                  </div>
                  <div class="kite-field">
                    <label for="analyze-ligand-colormode">Coloring</label>
                    <select id="analyze-ligand-colormode" class="kite-select-sm">
                      <option value="cpk" ${sceneAppearanceState.components.ligand.colorMode === 'cpk' ? 'selected' : ''}>CPK</option>
                      <option value="uniform" ${sceneAppearanceState.components.ligand.colorMode === 'uniform' ? 'selected' : ''}>Uniform</option>
                    </select>
                  </div>
                  <div class="kite-field kite-color-field">
                    <label for="analyze-ligand-color">Color</label>
                    <input type="color" id="analyze-ligand-color" class="kite-color-swatch" value="${escapeHtml(sceneAppearanceState.components.ligand.color)}" title="Active ligand color" />
                  </div>
                </div>
                <div class="kite-crystal-appear-wrap" id="analyze-crystal-appearance" style="display:none;">
                  <span class="kite-mini-label" id="analyze-crystal-style-label">Crystal Reference</span>
                  <div class="kite-ligand-appear-row crystal">
                    <div class="kite-field">
                      <label for="analyze-crystal-style">Style</label>
                      <select id="analyze-crystal-style" class="kite-select-sm">
                        ${CRYSTAL_LIGAND_STYLE_OPTIONS.map(
                          (opt) =>
                            `<option value="${escapeHtml(opt.id)}" ${opt.id === sceneAppearanceState.crystalLigandStyle ? 'selected' : ''}>${escapeHtml(opt.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="analyze-crystal-material">Texture</label>
                      <select id="analyze-crystal-material" class="kite-select-sm">
                        ${MATERIAL_TEXTURE_LIST.map(
                          (m) =>
                            `<option value="${escapeHtml(m.id)}" ${m.id === sceneAppearanceState.components.crystalLigand.material ? 'selected' : ''}>${escapeHtml(m.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="analyze-crystal-colormode">Coloring</label>
                      <select id="analyze-crystal-colormode" class="kite-select-sm">
                        <option value="uniform" ${sceneAppearanceState.components.crystalLigand.colorMode === 'uniform' ? 'selected' : ''}>Uniform</option>
                        <option value="cpk" ${sceneAppearanceState.components.crystalLigand.colorMode === 'cpk' ? 'selected' : ''}>CPK</option>
                      </select>
                    </div>
                    <div class="kite-field kite-color-field">
                      <label for="analyze-crystal-color">Color</label>
                      <input type="color" id="analyze-crystal-color" class="kite-color-swatch" value="${escapeHtml(sceneAppearanceState.components.crystalLigand.color)}" title="Crystal reference ligand color" />
                    </div>
                  </div>
                </div>
              </div>
              <div class="kite-surface-row">
                <div class="kite-field">
                  <label for="surface-mode-select">Surface Model</label>
                  <select id="surface-mode-select" class="kite-select-sm">
                    ${SURFACE_MODE_OPTIONS.map(
                      (m) =>
                        `<option value="${escapeHtml(m.id)}" ${m.id === sceneAppearanceState.surfaceMode ? 'selected' : ''}>${escapeHtml(m.label)}</option>`
                    ).join('')}
                  </select>
                </div>
                    <div class="kite-field">
                      <label for="surface-quality-select">Resolution</label>
                      <select id="surface-quality-select" class="kite-select-sm">
                        ${SURFACE_QUALITY_OPTIONS.map(
                          (q) =>
                            `<option value="${escapeHtml(q.id)}" ${q.id === (sceneAppearanceState.surfaceQuality || 'high') ? 'selected' : ''}>${escapeHtml(q.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="surface-probe-input">Probe (&Aring;)</label>
                      <input id="surface-probe-input" type="number" min="0.8" max="2.0" step="0.1" value="${sceneAppearanceState.surfaceProbeRadius.toFixed(1)}" />
                    </div>
                  </div>
                  <div class="kite-field kite-smooth-row">
                    <label for="surface-smooth-input">Smoothness (<span id="surface-smooth-val">${Number(sceneAppearanceState.surfaceSmoothness ?? 6)}</span>)</label>
                    <input id="surface-smooth-input" class="kite-range" type="range" min="0" max="10" step="1" value="${Number(sceneAppearanceState.surfaceSmoothness ?? 6)}" />
                  </div>
                  <div class="kite-sasa-readout" id="surface-sasa-readout"${desktopOnly}>Surface standby · SES (Connolly) 1.4 &Aring; · High (0.35 &Aring;) · Smooth 6</div>
                  <div class="kite-prep-grid" style="margin-top:8px;padding-top:8px;border-top:1px solid #e2e8f0;">
                    <div class="kite-field">
                      <label for="cartoon-quality-select">Cartoon Resolution</label>
                      <select id="cartoon-quality-select" class="kite-select-sm">
                        ${CARTOON_QUALITY_OPTIONS.map(
                          (q) =>
                            `<option value="${escapeHtml(q.id)}" ${q.id === (sceneAppearanceState.cartoonQuality || 'high') ? 'selected' : ''}>${escapeHtml(q.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="cartoon-smooth-input">Cartoon Smooth (<span id="cartoon-smooth-val">${Number(sceneAppearanceState.cartoonSmoothness ?? 5)}</span>)</label>
                      <input id="cartoon-smooth-input" class="kite-range" type="range" min="0" max="10" step="1" value="${Number(sceneAppearanceState.cartoonSmoothness ?? 5)}" />
                    </div>
                  </div>
                  ${isWebEdition ? '<p class="kite-hint">Mol* surface preview. Rust EDT surfaces and quantitative SASA are desktop only.</p>' : ''}
            </section>

            ${renderResidueSelectionCardHtml({ escapeHtml })}

            <section class="kite-card" id="residue-labels-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Residue Labels</span>
                <span class="kite-badge" id="res-labels-badge">Off</span>
              </div>
              <div class="kite-chip-row compact">
                <button class="kite-chip sm active" id="btn-rlabel-off" data-rlabel-scope="off" type="button">Off</button>
                <button class="kite-chip sm" id="btn-rlabel-interacting" data-rlabel-scope="interacting" type="button">Contacts</button>
                <button class="kite-chip sm" id="btn-rlabel-pocket" data-rlabel-scope="pocket" type="button">Pocket 5&Aring;</button>
                <button class="kite-chip sm" id="btn-rlabel-pinned" data-rlabel-scope="pinned" type="button">Pinned</button>
              </div>
              <div class="kite-label-grid">
                <div class="kite-field">
                  <label for="res-label-format">Format</label>
                  <select id="res-label-format" class="kite-select-sm">
                    ${RESIDUE_LABEL_FORMATS.map(
                      (f) =>
                        `<option value="${escapeHtml(f.id)}" ${f.id === DEFAULT_RESIDUE_LABEL_CONFIG.format ? 'selected' : ''}>${escapeHtml(f.label)}</option>`
                    ).join('')}
                  </select>
                </div>
                <div class="kite-field">
                  <label for="res-label-style">Style</label>
                  <select id="res-label-style" class="kite-select-sm">
                    <option value="halo" selected>Halo Text</option>
                    <option value="pill">Badge Pill</option>
                  </select>
                </div>
                <div class="kite-field">
                  <label for="res-label-size">Size</label>
                  <input id="res-label-size" type="number" min="9" max="20" value="12" />
                </div>
              </div>
              <div class="kite-custom-tpl-wrap" id="res-label-custom-wrap" style="display:none">
                <div class="kite-field">
                  <label for="res-label-custom-template">Template ({Res}, {RES}, {1}, {num}, {chain})</label>
                  <input id="res-label-custom-template" class="kite-text-input mono" type="text" value="{Res}{num}" placeholder="{Res}{num}" />
                </div>
              </div>
              <div class="kite-check-row" style="margin-top:6px;align-items:center;justify-content:space-between;">
                <label class="kite-check-label">
                  <input id="res-label-studio-sync" type="checkbox" checked />
                  <span>Show in Studio &amp; PNG</span>
                </label>
                <div class="kite-label-pin-btns">
                  <button id="btn-rlabel-pin-selected" class="kite-btn sm soft" type="button">Pin Selected</button>
                  <button id="btn-rlabel-clear-pinned" class="kite-btn sm" type="button">Clear Pins</button>
                </div>
              </div>
            </section>

            ${renderViewOpticsCardHtml({ prefix: 'analyze', escapeHtml, initialOptics: sceneAppearanceState.viewOptics })}

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Geometry Measurements</span>
                <span class="kite-badge" id="measurements-count-badge">0</span>
              </div>
              <div class="kite-chip-row">
                <button class="kite-chip active" id="btn-measure-off" data-measure-mode="off" type="button">Inspect</button>
                <button class="kite-chip" id="btn-measure-dist" data-measure-mode="distance" type="button">Distance 2pt</button>
                <button class="kite-chip" id="btn-measure-angle" data-measure-mode="angle" type="button">Angle 3pt</button>
                <button class="kite-btn sm" id="btn-measure-clear" type="button">Clear</button>
              </div>
              <div class="kite-measure-banner" id="measure-pending-banner">Inspect mode · Select Distance 2pt or Angle 3pt to pick atoms in 3D or below.</div>
              <div class="kite-measure-manual" id="measure-manual-row">
                <select id="measure-atom-a" class="kite-select-sm" aria-label="Atom A"></select>
                <select id="measure-atom-b" class="kite-select-sm" aria-label="Atom B"></select>
                <select id="measure-atom-c" class="kite-select-sm" aria-label="Atom C" disabled style="display:none"></select>
                <button id="btn-measure-add" class="kite-btn soft sm" type="button" disabled>Measure</button>
              </div>
              <div class="kite-table-wrap">
                <table class="kite-table" id="measurements-table">
                  <thead>
                    <tr>
                      <th>Type</th>
                      <th>Atoms</th>
                      <th class="num">Value</th>
                      <th></th>
                    </tr>
                  </thead>
                  <tbody id="measurements-tbody">
                    <tr><td colspan="4" class="kite-empty-row">No geometry measurements yet. Pick atoms in 3D or select below.</td></tr>
                  </tbody>
                </table>
              </div>
            </section>

            ${isWebEdition ? '<p class="kite-hint">Structural superposition is desktop only.</p>' : ''}
            <section class="kite-card" id="superpose-card"${desktopOnly}>
              <div class="kite-card-header">
                <span class="kite-card-title">Structural Alignment (Superpose)</span>
                <span class="kite-badge" id="superpose-badge">Idle</span>
              </div>
              <div class="kite-superpose-ref-row">
                <span class="kite-kv-k">Ref</span>
                <span class="kite-badge accent" id="superpose-ref-label">${escapeHtml(activeReferenceComplexId)}</span>
                <div class="kite-superpose-mobile-wrap">
                  <select id="superpose-mobile-select" class="kite-select-sm" aria-label="Mobile Complex">
                    ${complexInventoryState
                      .map(
                        (c) =>
                          `<option value="${escapeHtml(c.id)}" ${c.id === defaultMobileComplex ? 'selected' : ''}>${escapeHtml(c.title || c.id)}</option>`
                      )
                      .join('')}
                  </select>
                  <button id="btn-superpose-upload-mobile" class="kite-btn sm" type="button" title="Upload mobile .pdb or .cif">+ PDB/CIF</button>
                  <input id="superpose-mobile-file-input" type="file" accept=".pdb,.ent,.cif,.mmcif" style="display:none" />
                </div>
              </div>
              <div class="kite-prep-grid">
                <div class="kite-field">
                  <label for="superpose-mode-select">Mode</label>
                  <select id="superpose-mode-select" class="kite-select-sm">
                    <option value="ca_sequence" selected>C&#945; Sequence (BLOSUM62)</option>
                    <option value="backbone">Backbone (N, CA, C, O)</option>
                    <option value="pocket_5a">Binding Pocket (5 &Aring;)</option>
                  </select>
                </div>
                <div class="kite-field">
                  <label for="superpose-prune-cutoff">Prune (&Aring;)</label>
                  <input id="superpose-prune-cutoff" type="number" min="0.5" max="20" step="0.5" value="2.0" />
                </div>
                <div class="kite-field">
                  <label for="superpose-ref-chain">Ref Chain</label>
                  <input id="superpose-ref-chain" class="kite-text-input" type="text" maxlength="8" placeholder="Auto" />
                </div>
                <div class="kite-field">
                  <label for="superpose-mob-chain">Mob Chain</label>
                  <input id="superpose-mob-chain" class="kite-text-input" type="text" maxlength="8" placeholder="Auto" />
                </div>
              </div>
              <div class="kite-check-row" style="margin-top:6px;">
                <label class="kite-check-label">
                  <input id="superpose-prune-check" type="checkbox" checked />
                  <span>Iterative ChimeraX Outlier Pruning</span>
                </label>
              </div>
              <div class="kite-action-row" style="margin-top:6px;">
                <button id="btn-superpose-run" class="kite-btn primary sm" type="button">Align &amp; Overlay</button>
                <button id="btn-superpose-clear" class="kite-btn sm" type="button" disabled>Clear Overlay</button>
                <button id="btn-superpose-export-pdb" class="kite-btn sm" type="button" disabled>Export .pdb</button>
              </div>
              <div class="kite-superpose-overlay-row" id="superpose-overlay-controls" style="display:none">
                <label class="kite-check-label">
                  <input id="superpose-overlay-visible" type="checkbox" checked />
                  <span>Overlay</span>
                </label>
                <input id="superpose-overlay-color" class="kite-color-swatch" type="color" value="#d97706" title="Aligned Mobile Color" />
                <input id="superpose-overlay-opacity" class="kite-range" type="range" min="0.2" max="1" step="0.05" value="0.88" aria-label="Overlay Opacity" />
                <span class="kite-mono-meta" id="superpose-overlay-opacity-val">0.88</span>
              </div>
              <div class="kite-superpose-metrics" id="superpose-metrics" style="display:none"></div>
              <div class="kite-hint" id="superpose-status" style="margin-top:6px;">Select a mobile structure and click Align &amp; Overlay to inspect 3D fit.</div>
              <div id="superpose-pairs-wrap" style="display:none">
                <div class="kite-superpose-pairs-head">
                  <span class="kite-section-label">Residue C&#945; Deviations</span>
                  <button id="superpose-sort-dev" class="kite-chip sm active" type="button">Highest &Delta;</button>
                </div>
                <div class="kite-table-wrap">
                  <table class="kite-table" id="superpose-pairs-table">
                    <thead>
                      <tr>
                        <th>Ref</th>
                        <th>Mob</th>
                        <th class="num">&Delta; (&Aring;)</th>
                        <th>Fit</th>
                      </tr>
                    </thead>
                    <tbody id="superpose-pairs-tbody"></tbody>
                  </table>
                </div>
              </div>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Rust Interactions Table</span>
                <span class="kite-badge ok" id="interactions-count-badge">0 contacts</span>
              </div>
              <div class="kite-chip-row" id="interaction-filter-row">
                <button class="kite-chip active" data-ifilter="ALL" type="button">All</button>
                <button class="kite-chip" data-ifilter="HydrogenBond" type="button">H-Bond</button>
                <button class="kite-chip" data-ifilter="HalogenBond" type="button">Halogen</button>
                <button class="kite-chip" data-ifilter="Hydrophobic" type="button">Hydroph.</button>
                <button class="kite-chip" data-ifilter="SaltBridge" type="button">Salt</button>
                <button class="kite-chip" data-ifilter="PiStacking" type="button">&pi;-Stack</button>
                <button class="kite-chip" data-ifilter="MetalCoordination" type="button">Metal</button>
              </div>
              <div class="kite-table-wrap tall">
                <table class="kite-table" id="interactions-table">
                  <thead>
                    <tr>
                      <th>Type</th>
                      <th>Residue</th>
                      <th>Atoms</th>
                      <th class="num">Dist (&Aring;)</th>
                    </tr>
                  </thead>
                  <tbody id="interactions-tbody">
                    <tr><td colspan="4" class="kite-empty-row">Loading deterministic Rust contacts...</td></tr>
                  </tbody>
                </table>
              </div>
              <p class="kite-hint">Click any contact row to focus the interacting residue in Mol*.</p>
            </section>

            <section class="kite-card" id="diagram-2d-card">
              <div class="kite-card-header">
                <span class="kite-card-title">2D Pocket Interaction Diagram</span>
                <span class="kite-badge" id="diagram-2d-badge">Standby</span>
              </div>
              <div class="kite-d2-theme-row" id="diagram-2d-themes" role="group" aria-label="2D Pastel Themes">
                ${DIAGRAM_2D_THEME_LIST.map(
                  (t) =>
                    `<button type="button" class="kite-chip kite-d2-theme-btn ${t.id === diagram2dThemeId ? 'active' : ''}" data-d2-theme="${escapeHtml(t.id)}" title="${escapeHtml(t.subtitle)}">${escapeHtml(t.label)}</button>`
                ).join('')}
              </div>
              <div class="kite-d2-toolbar">
                <div class="kite-d2-seg-group" id="diagram-2d-dist-mode" role="group" aria-label="Distance Mode">
                  <button type="button" class="kite-chip sm kite-d2-dist-btn" data-d2-dist="off">Off</button>
                  <button type="button" class="kite-chip sm kite-d2-dist-btn active" data-d2-dist="polar">Polar</button>
                  <button type="button" class="kite-chip sm kite-d2-dist-btn" data-d2-dist="all">All</button>
                </div>
                <details class="kite-d2-layers-menu" id="diagram-2d-layers-menu">
                  <summary class="kite-btn sm">Layers ▾</summary>
                  <div class="kite-d2-layers-panel">
                    <label class="kite-d2-check">
                      <input id="diagram-2d-layer-ribbon" type="checkbox" checked />
                      <span>Backbone ribbon</span>
                    </label>
                    <label class="kite-d2-check">
                      <input id="diagram-2d-layer-links" type="checkbox" />
                      <span>Pocket links</span>
                    </label>
                    <label class="kite-d2-check">
                      <input id="diagram-2d-layer-solvent" type="checkbox" />
                      <span>Solvent halo</span>
                    </label>
                  </div>
                </details>
                <div class="kite-d2-actions">
                  <button id="btn-diagram-2d-print85" class="kite-btn sm" type="button" aria-pressed="false" title="85 mm single-column publication preview">85 mm</button>
                  <button id="btn-diagram-2d-expand" class="kite-btn sm" type="button" aria-expanded="false">Expand 2D</button>
                  <button id="btn-diagram-2d-svg" class="kite-btn sm" type="button">.svg</button>
                  <button id="btn-diagram-2d-png" class="kite-btn sm" type="button">.png</button>
                </div>
              </div>
              <div class="kite-d2-status" id="diagram-2d-status">Click a residue or contact edge to focus in 3D and pin distances.</div>
              <div class="kite-d2-stage" id="diagram-2d-host"></div>
            </section>

            ${renderPoseComparisonCardHtml()}
          </div>

          <!-- TAB 3: STUDIO RENDER (WebGPU Path Tracer + OIDN) -->
          <div class="kite-tab-panel" data-panel="studio" id="panel-studio">
            <section class="kite-card highlight">
              <div class="kite-card-header">
                <span class="kite-card-title">Active Scene &amp; Camera Sync</span>
                <span class="kite-badge" id="studio-sync-badge">Default View</span>
              </div>
              <div class="kite-action-row">
                <button id="btn-sync-from-molstar" class="kite-btn soft" type="button">Sync Camera &amp; Active Scene</button>
                <button id="btn-level-studio-camera" class="kite-btn sm" type="button" title="Align camera horizon upright without moving target or distance">Level</button>
              </div>
              <div class="kite-prep-grid" style="margin-top:6px;">
                <div class="kite-field">
                  <label for="studio-bg-select">Background</label>
                  <select id="studio-bg-select" class="kite-select-sm">
                    ${STUDIO_BACKGROUND_OPTIONS.map(
                      (b) =>
                        `<option value="${escapeHtml(b.id)}" ${b.id === sceneAppearanceState.background ? 'selected' : ''}>${escapeHtml(b.label)}</option>`
                    ).join('')}
                  </select>
                </div>
                <div class="kite-field">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
                    <label for="studio-lighting-select" style="margin:0;">Lighting</label>
                    <button id="btn-toggle-light-rig" type="button" class="kite-chip xs" title="Open or close interactive 3-Point Light Dome controls" aria-expanded="false">☀ 3-Point Dome</button>
                  </div>
                  <select id="studio-lighting-select" class="kite-select-sm">
                    ${STUDIO_LIGHTING_OPTIONS.map(
                      (l) =>
                        `<option value="${escapeHtml(l.id)}" ${l.id === sceneAppearanceState.lighting ? 'selected' : ''}>${escapeHtml(l.label)}</option>`
                    ).join('')}
                  </select>
                </div>
              </div>
              <div class="kite-prep-grid" style="margin-top:6px;">
                <div class="kite-field">
                  <label for="studio-ao-slider">Ambient Occlusion (<span id="studio-ao-val">${Math.round((sceneAppearanceState.ambientOcclusion ?? 0.62) * 100)}%</span>)</label>
                  <input id="studio-ao-slider" type="range" min="0" max="1" step="0.05" value="${(sceneAppearanceState.ambientOcclusion ?? 0.62).toFixed(2)}" />
                </div>
                <div class="kite-field" style="gap:4px;">
                  <label class="kite-check-label" style="margin-top:2px;">
                    <input id="studio-cast-shadows" type="checkbox" ${sceneAppearanceState.castShadows !== false ? 'checked' : ''} />
                    <span>Cast Shadows</span>
                  </label>
                  <label for="studio-shadow-strength" style="font-size:11px;color:#475569;">Shadow Strength (<span id="studio-shadow-strength-val">${Math.round((sceneAppearanceState.shadowStrength ?? 0.50) * 100)}%</span>)</label>
                  <input id="studio-shadow-strength" class="kite-range" type="range" min="0" max="1" step="0.05" value="${(sceneAppearanceState.shadowStrength ?? 0.50).toFixed(2)}" ${sceneAppearanceState.castShadows === false ? 'disabled' : ''} />
                </div>
              </div>
              <div class="kite-check-row" style="margin-top:4px;">
                <label class="kite-check-label">
                  <input id="studio-include-labels" type="checkbox" checked />
                  <span>Include Residue &amp; Measurement Labels</span>
                </label>
              </div>
              ${renderManualLightRigHtml({ escapeHtml, initialAppearance: sceneAppearanceState })}
              <div id="studio-browser-handoff-box" style="display:none;margin-top:8px;padding-top:8px;border-top:1px solid #d6dde8;">
                <div style="font-size:11px;color:#475569;margin-bottom:6px;line-height:1.35;">
                  WebGPU Path Tracer + Intel OIDN requires Chromium/Edge on Linux. Launch full GPU raytracing using this shared local session:
                </div>
                <div class="kite-action-row">
                  <button id="btn-open-browser-studio" class="kite-btn primary sm" type="button">Open WebGPU Studio in Browser &#8599;</button>
                </div>
                <div id="studio-browser-url-row" style="display:none;margin-top:6px;">
                  <div style="display:flex;gap:4px;align-items:center;">
                    <input id="studio-browser-url-input" class="kite-text-input mono" type="text" readonly aria-label="Local WebGPU Studio URL" style="font-size:10px;padding:3px 6px;" />
                    <button id="btn-copy-browser-url" class="kite-chip sm" type="button">Copy</button>
                  </div>
                  <div id="studio-browser-status" style="font-size:11px;color:#0f766e;margin-top:4px;"></div>
                </div>
              </div>
            </section>

            ${renderViewOpticsCardHtml({ prefix: 'studio', escapeHtml, initialOptics: sceneAppearanceState.viewOptics })}

            <section class="kite-card" id="blender-bridge-card"${desktopOnly}>
              <div class="kite-card-header">
                <span class="kite-card-title">External Render with Blender (Cycles / EEVEE)</span>
                <span class="kite-badge" id="blender-status-badge">Detecting…</span>
              </div>
              <div class="kite-cap-info" id="blender-path-info">Probing installed Blender executables...</div>
              <div class="kite-blender-path-row">
                <input id="blender-bin-path" class="kite-text-input mono" type="text" placeholder="Auto-detect blender.exe or browse..." aria-label="Blender executable path" />
                <button id="btn-browse-blender-bin" class="kite-btn sm" type="button">Browse…</button>
                <button id="btn-detect-blender" class="kite-btn sm" type="button">Detect</button>
              </div>
              <div class="kite-cap-info" style="margin-top:6px;">
                Assign native Cycles/EEVEE shaders (Porcelain, Random-Walk SSS, Ghost/Glass, AO), Studio lights &amp; DPI print framing in KITE&#8217;s external Blender render window.
              </div>
              <div class="kite-action-row" style="margin-top:8px;">
                <button id="btn-open-blender-studio" class="kite-btn primary sm" type="button" title="Stage scene geometry &amp; camera and open KITE Render with Blender window">Render with Blender&#8230; &#8599;</button>
                <button id="btn-blender-open-viewport" class="kite-btn soft sm" type="button" title="Open synced .blend scene directly in external Blender GUI">Open in Blender GUI</button>
              </div>
              <div class="kite-dock-progress" id="blender-progress-box" style="display:none">
                <div class="kite-dock-progress-head">
                  <span class="kite-dock-progress-stage" id="blender-progress-stage">Staging .glb for external Blender...</span>
                  <span class="kite-dock-progress-meta" id="blender-progress-pct">0%</span>
                </div>
                <div class="kite-dock-progress-track">
                  <div class="kite-dock-progress-fill" id="blender-progress-fill" style="width:0%"></div>
                </div>
              </div>
            </section>

            <section class="kite-card" id="component-materials-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Component Materials &amp; Textures</span>
                <span class="kite-badge accent" id="comp-mat-badge">${SCENE_COMPONENT_IDS.length} layers</span>
              </div>
              <div class="kite-comp-list" id="comp-mat-list">
                ${SCENE_COMPONENT_IDS.map((cid) => {
                  const meta = SCENE_COMPONENT_META[cid];
                  const c = sceneAppearanceState.components[cid];
                  return `
                    <div class="kite-comp-row" data-comp-row="${cid}">
                      <label class="kite-comp-vis-wrap" title="Toggle ${escapeHtml(meta.label)}">
                        <input type="checkbox" data-comp-vis="${cid}" ${c.visible ? 'checked' : ''} />
                        <span class="kite-comp-name">${escapeHtml(meta.label)}</span>
                      </label>
                      <select class="kite-select-sm kite-comp-mat" data-comp-mat="${cid}" aria-label="${escapeHtml(meta.label)} texture">
                        ${MATERIAL_TEXTURE_LIST.map(
                          (m) =>
                            `<option value="${escapeHtml(m.id)}" ${m.id === c.material ? 'selected' : ''}>${escapeHtml(m.label)}</option>`
                        ).join('')}
                      </select>
                      <input type="color" class="kite-color-swatch" data-comp-color="${cid}" value="${escapeHtml(c.color)}" title="${escapeHtml(meta.label)} color" />
                      <button type="button" class="kite-chip sm ${cid === activeTuneComponent ? 'active' : ''}" data-comp-tune="${cid}">Tune</button>
                    </div>
                  `;
                }).join('')}
              </div>
              <div class="kite-tune-panel" id="comp-tune-panel">
                <div class="kite-section-label" id="comp-tune-title">Pocket Residues · Satin Studio</div>
                <div class="kite-tune-subpresets" id="comp-tune-subpresets" style="margin:6px 0 10px 0;padding:8px;border:1px solid #d6dde8;border-radius:8px;background:#f8fafc;">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;">
                    <span class="kite-section-label" id="comp-tune-subpreset-title" style="margin:0;">Real-World Finishes</span>
                    <label class="kite-check-label" style="font-size:11px;gap:4px;" title="Also apply this real-world finish's characteristic tint color">
                      <input id="comp-tune-apply-color" type="checkbox" checked />
                      <span>Apply tint</span>
                    </label>
                  </div>
                  <div class="kite-field" style="margin-bottom:6px;">
                    <select id="comp-tune-subpreset-select" class="kite-select-sm" aria-label="Material Sub-Preset"></select>
                  </div>
                  <div class="kite-chip-row compact" id="comp-tune-subpreset-chips" style="flex-wrap:wrap;gap:4px;"></div>
                </div>
                <div class="kite-tune-grid">
                  <div class="kite-field span-2">
                    <label for="comp-tune-colormode">Color Mode</label>
                    <select id="comp-tune-colormode" class="kite-select-sm">
                      <option value="cpk" selected>CPK Elements</option>
                      <option value="uniform">Uniform Color</option>
                    </select>
                  </div>
                  <div class="kite-field">
                    <label for="comp-tune-roughness">Roughness (<span id="comp-tune-roughness-val">0.34</span>)</label>
                    <input id="comp-tune-roughness" class="kite-range" type="range" min="0" max="1" step="0.02" value="0.34" />
                  </div>
                  <div class="kite-field">
                    <label for="comp-tune-metalness">Metalness (<span id="comp-tune-metalness-val">0.04</span>)</label>
                    <input id="comp-tune-metalness" class="kite-range" type="range" min="0" max="1" step="0.02" value="0.04" />
                  </div>
                  <div class="kite-field">
                    <label for="comp-tune-opacity">Opacity (<span id="comp-tune-opacity-val">1.00</span>)</label>
                    <input id="comp-tune-opacity" class="kite-range" type="range" min="0.05" max="1" step="0.05" value="1.00" />
                  </div>
                  <div class="kite-field">
                    <label for="comp-tune-scale">Tex Scale (<span id="comp-tune-scale-val">1.5</span>)</label>
                    <input id="comp-tune-scale" class="kite-range" type="range" min="0.25" max="8" step="0.25" value="1.5" />
                  </div>
                  <div class="kite-field span-2" id="comp-tune-ior-field" style="display:none">
                    <label for="comp-tune-ior">IOR · Refractive Index (<span id="comp-tune-ior-val">1.24 · Lab Glass</span>)</label>
                    <input id="comp-tune-ior" class="kite-range" type="range" min="1.00" max="2.40" step="0.02" value="1.24" />
                  </div>
                </div>
                <div class="kite-tune-surface-geom" id="comp-tune-glass-optics" style="display:none">
                  <div class="kite-section-label">Glass Optics &amp; Fresnel Falloff</div>
                  <div class="kite-tune-grid">
                    <div class="kite-field">
                      <label for="comp-tune-fresnel">Fresnel Falloff (<span id="comp-tune-fresnel-val">72%</span>)</label>
                      <input id="comp-tune-fresnel" class="kite-range" type="range" min="0" max="1" step="0.02" value="0.72" />
                    </div>
                    <div class="kite-field">
                      <label for="comp-tune-transmission">Transmission (<span id="comp-tune-transmission-val">94%</span>)</label>
                      <input id="comp-tune-transmission" class="kite-range" type="range" min="0" max="1" step="0.02" value="0.94" />
                    </div>
                    <div class="kite-field">
                      <label for="comp-tune-thickness">Volume (<span id="comp-tune-thickness-val">Thin-Wall</span>)</label>
                      <input id="comp-tune-thickness" class="kite-range" type="range" min="0" max="6" step="0.2" value="0.0" />
                    </div>
                    <div class="kite-field">
                      <label for="comp-tune-dispersion">Prism Dispersion (<span id="comp-tune-dispersion-val">0.00</span>)</label>
                      <input id="comp-tune-dispersion" class="kite-range" type="range" min="0" max="3" step="0.05" value="0.00" />
                    </div>
                  </div>
                </div>
                <div class="kite-tune-surface-geom" id="comp-tune-cartoon-geom" style="display:none">
                  <div class="kite-section-label">Cartoon Geometry &amp; Smoothness</div>
                  <div class="kite-prep-grid">
                    <div class="kite-field">
                      <label for="studio-cartoon-quality">Resolution</label>
                      <select id="studio-cartoon-quality" class="kite-select-sm">
                        ${CARTOON_QUALITY_OPTIONS.map(
                          (q) =>
                            `<option value="${escapeHtml(q.id)}" ${q.id === (sceneAppearanceState.cartoonQuality || 'high') ? 'selected' : ''}>${escapeHtml(q.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="studio-cartoon-smooth">Smoothness (<span id="studio-cartoon-smooth-val">${Number(sceneAppearanceState.cartoonSmoothness ?? 5)}</span>)</label>
                      <input id="studio-cartoon-smooth" class="kite-range" type="range" min="0" max="10" step="1" value="${Number(sceneAppearanceState.cartoonSmoothness ?? 5)}" />
                    </div>
                  </div>
                  <div class="kite-sasa-readout" id="studio-cartoon-readout">Ribbon · High (Smooth) · 8&times;20 segs · Smooth 5</div>
                </div>
                <div class="kite-tune-surface-geom" id="comp-tune-surface-geom" style="display:none">
                  <div class="kite-section-label">Surface Geometry &amp; Smoothness</div>
                  <div class="kite-surface-row">
                    <div class="kite-field">
                      <label for="studio-surface-mode">Surface Model</label>
                      <select id="studio-surface-mode" class="kite-select-sm">
                        ${SURFACE_MODE_OPTIONS.map(
                          (m) =>
                            `<option value="${escapeHtml(m.id)}" ${m.id === sceneAppearanceState.surfaceMode ? 'selected' : ''}>${escapeHtml(m.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="studio-surface-quality">Resolution</label>
                      <select id="studio-surface-quality" class="kite-select-sm">
                        ${SURFACE_QUALITY_OPTIONS.map(
                          (q) =>
                            `<option value="${escapeHtml(q.id)}" ${q.id === (sceneAppearanceState.surfaceQuality || 'high') ? 'selected' : ''}>${escapeHtml(q.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="studio-surface-probe">Probe (&Aring;)</label>
                      <input id="studio-surface-probe" type="number" min="0.8" max="2.0" step="0.1" value="${sceneAppearanceState.surfaceProbeRadius.toFixed(1)}" />
                    </div>
                  </div>
                  <div class="kite-field kite-smooth-row">
                    <label for="studio-surface-smooth">Smoothness (<span id="studio-surface-smooth-val">${Number(sceneAppearanceState.surfaceSmoothness ?? 6)}</span>)</label>
                    <input id="studio-surface-smooth" class="kite-range" type="range" min="0" max="10" step="1" value="${Number(sceneAppearanceState.surfaceSmoothness ?? 6)}" />
                  </div>
                  <div class="kite-sasa-readout" id="studio-surface-readout"${desktopOnly}>Surface standby · SES (Connolly) 1.4 &Aring; · High (0.35 &Aring;) · Smooth 6</div>
                  ${isWebEdition ? '<p class="kite-hint">Browser surface preview. Rust EDT surfaces and quantitative SASA are desktop only.</p>' : ''}
                </div>
                <div class="kite-tune-surface-geom" id="comp-tune-ligand-geom" style="display:none">
                  <div class="kite-section-label">Ligand Geometry &amp; Surface</div>
                  <div class="kite-prep-grid">
                    <div class="kite-field">
                      <label for="studio-ligand-style">Ligand Style</label>
                      <select id="studio-ligand-style" class="kite-select-sm">
                        ${LIGAND_STYLE_OPTIONS.map(
                          (opt) =>
                            `<option value="${escapeHtml(opt.id)}" ${opt.id === sceneAppearanceState.ligandStyle ? 'selected' : ''}>${escapeHtml(opt.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="studio-ligand-surface-mode">Envelope Model</label>
                      <select id="studio-ligand-surface-mode" class="kite-select-sm">
                        ${LIGAND_SURFACE_MODE_OPTIONS.map(
                          (m) =>
                            `<option value="${escapeHtml(m.id)}" ${m.id === sceneAppearanceState.ligandSurfaceMode ? 'selected' : ''}>${escapeHtml(m.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="studio-ligand-surface-colormode">Surface Color</label>
                      <select id="studio-ligand-surface-colormode" class="kite-select-sm">
                        ${LIGAND_SURFACE_COLOR_OPTIONS.map(
                          (c) =>
                            `<option value="${escapeHtml(c.id)}" ${c.id === sceneAppearanceState.ligandSurfaceColorMode ? 'selected' : ''}>${escapeHtml(c.label)}</option>`
                        ).join('')}
                      </select>
                    </div>
                    <div class="kite-field">
                      <label for="studio-ligand-surface-opacity">Surface Opacity (<span id="studio-ligand-surface-opacity-val">${Math.round(Number(sceneAppearanceState.ligandSurfaceOpacity ?? 1.0) * 100)}%</span>)</label>
                      <input id="studio-ligand-surface-opacity" class="kite-range" type="range" min="0.10" max="1.00" step="0.05" value="${Number(sceneAppearanceState.ligandSurfaceOpacity ?? 1.0).toFixed(2)}" />
                    </div>
                  </div>
                </div>
                <div class="kite-tune-surface-geom" id="comp-tune-crystal-geom" style="display:none">
                  <div class="kite-section-label">Crystal Reference Geometry</div>
                  <div class="kite-field">
                    <label for="studio-crystal-ligand-style">Crystal Ligand Style</label>
                    <select id="studio-crystal-ligand-style" class="kite-select-sm">
                      ${CRYSTAL_LIGAND_STYLE_OPTIONS.map(
                        (opt) =>
                          `<option value="${escapeHtml(opt.id)}" ${opt.id === sceneAppearanceState.crystalLigandStyle ? 'selected' : ''}>${escapeHtml(opt.label)}</option>`
                      ).join('')}
                    </select>
                  </div>
                </div>
              </div>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Style Presets</span>
                <span class="kite-badge accent" id="preset-badge">${escapeHtml(initialPreset)}</span>
              </div>
              <div class="kite-preset-list" id="inspector-presets">
                ${presets
                  .map(
                    (p) =>
                      `<button class="kite-preset-item ${p.id === initialPreset ? 'active' : ''}" data-preset="${escapeHtml(p.id)}">${escapeHtml(p.label)}</button>`
                  )
                  .join('')}
              </div>
              <div class="kite-check-row" style="margin-top:8px;">
                <label class="kite-check-label">
                  <input id="studio-preset-apply-vis" type="checkbox" />
                  <span>Override component visibility</span>
                </label>
              </div>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Live Rust Pose Stream (30 Hz)</span>
                <span class="kite-badge" id="pose-status-badge">Idle</span>
              </div>
              <div class="kite-action-row">
                <button id="btn-pose-stream" class="kite-btn primary">Start Pose Stream</button>
                <input id="pose-count-input" class="kite-input-sm" type="number" min="5" max="600" value="60" title="Pose frame count" />
              </div>
              <div class="kite-kv-grid">
                <span class="kite-kv-k">run_id / pose_id</span>
                <span class="kite-kv-v" id="pose-id-val">—</span>
                <span class="kite-kv-k">score (kcal/mol)</span>
                <span class="kite-kv-v" id="pose-score-val">—</span>
                <span class="kite-kv-k">coalesced / applied</span>
                <span class="kite-kv-v" id="pose-stats-val">—</span>
                <span class="kite-kv-k">update latency</span>
                <span class="kite-kv-v" id="pose-latency-val">—</span>
              </div>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">4 MiB Binary IPC Bench</span>
                <span class="kite-badge" id="bench-status-badge">Ready</span>
              </div>
              <div class="kite-action-row">
                <button id="btn-ipc-bench" class="kite-btn">Run 4 MiB Binary IPC Bench</button>
              </div>
              <div class="kite-kv-grid">
                <span class="kite-kv-k">round-trip (target &lt;10ms)</span>
                <span class="kite-kv-v" id="bench-ms-val">—</span>
                <span class="kite-kv-k">throughput</span>
                <span class="kite-kv-v" id="bench-rate-val">—</span>
                <span class="kite-kv-k">FNV-1a checksum</span>
                <span class="kite-kv-v" id="bench-crc-val">—</span>
              </div>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">WebGPU + OIDN Diagnostics</span>
                <span class="kite-badge ok" id="oidn-badge">OIDN Ready</span>
              </div>
              <div class="kite-feature-row" id="webgpu-features-row">
                <span class="kite-badge">Detecting GPU...</span>
              </div>
              <div class="kite-kv-grid">
                <span class="kite-kv-k">adapter</span>
                <span class="kite-kv-v" id="diag-adapter">—</span>
                <span class="kite-kv-k">vendor / arch</span>
                <span class="kite-kv-v" id="diag-vendor">—</span>
                <span class="kite-kv-k">maxStorageBuffer</span>
                <span class="kite-kv-v" id="diag-storage">—</span>
                <span class="kite-kv-k">maxWorkgroupStorage</span>
                <span class="kite-kv-v" id="diag-workgroup">—</span>
                <span class="kite-kv-k">maxTex2D</span>
                <span class="kite-kv-v" id="diag-tex2d">—</span>
                <span class="kite-kv-k">crossOriginIsolated</span>
                <span class="kite-kv-v" id="diag-coi">—</span>
                <span class="kite-kv-k">triangles</span>
                <span class="kite-kv-v" id="diag-tris">—</span>
                <span class="kite-kv-k">geom / bvh init</span>
                <span class="kite-kv-v" id="diag-init-ms">—</span>
                <span class="kite-kv-k">samples / spp&middot;s&#8315;&sup1;</span>
                <span class="kite-kv-v" id="diag-spp">—</span>
                <span class="kite-kv-k">render + OIDN</span>
                <span class="kite-kv-v" id="diag-elapsed">—</span>
                <span class="kite-kv-k">deviceLostCount</span>
                <span class="kite-kv-v" id="diag-devlost">0</span>
              </div>
            </section>
          </div>

          <!-- TAB 4: MD ANALYSIS (Phase 3 - Rust Trajectory Streaming & Analytics) -->
          <div class="kite-tab-panel" data-panel="md" id="panel-md">
            ${isWebEdition ? `
              <section class="kite-card highlight" id="web-md-guide">
                <h2 class="kite-web-guide-title">Desktop App Required for MD Trajectory Streaming</h2>
                <p class="kite-hint">Open .xtc and .dcd trajectories in KITE Studio Desktop to stream frames and run analysis with the Rust kite-md backend.</p>
              </section>
            ` : ''}
            <div${desktopOnly} class="kite-md-controls">
            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Trajectory Session Loader</span>
                <span class="kite-badge" id="md-session-badge">Standby</span>
              </div>
              <div class="kite-upload-actions">
                <button id="btn-md-pick-topo" class="kite-btn soft sm" type="button">Topology .gro/.pdb</button>
                <input id="input-md-topo-file" type="file" accept=".gro,.pdb,.cif,.mmcif" style="display:none" />
                <button id="btn-md-pick-traj" class="kite-btn soft sm" type="button">Trajectory .xtc/.dcd</button>
                <input id="input-md-traj-file" type="file" accept=".xtc,.dcd,.pdb" style="display:none" />
              </div>
              <div class="kite-form-stack">
                <label class="kite-field">
                  <span>Topology Path / File</span>
                  <input id="md-topo-path" class="kite-text-input mono" type="text" placeholder="e.g. complex.gro or topology.pdb" />
                </label>
                <label class="kite-field">
                  <span>Trajectory Path / File (optional for multi-MODEL PDB)</span>
                  <input id="md-traj-path" class="kite-text-input mono" type="text" placeholder="e.g. md_fit.xtc or traj.dcd" />
                </label>
                <label class="kite-field">
                  <span>Ligand Residue Name (optional)</span>
                  <input id="md-ligand-res-input" class="kite-text-input mono" type="text" placeholder="Auto-detect non-solvent HETATM (e.g. LIG)" />
                </label>
              </div>
              <div class="kite-check-row" style="margin-top:8px;">
                <label class="kite-check"><input id="md-strip-solvent" type="checkbox" checked /> <span>Strip SOL/ions</span></label>
                <label class="kite-check"><input id="md-unwrap-pbc" type="checkbox" checked /> <span>Unwrap PBC</span></label>
              </div>
              <div class="kite-action-row" style="margin-top:10px;">
                <button id="btn-md-open" class="kite-btn primary" type="button">Open Trajectory</button>
                <button id="btn-md-close" class="kite-btn" type="button" disabled>Close</button>
              </div>
              <div class="kite-md-meta-box" id="md-session-meta">No trajectory session loaded.</div>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Trajectory Analytics</span>
                <span class="kite-badge" id="md-analyze-badge">Idle</span>
              </div>
              <div class="kite-form-grid-2">
                <label class="kite-field">
                  <span>Align Mode</span>
                  <select id="md-align-select" class="kite-select-sm">
                    <option value="backbone" selected>Backbone (N,CA,C)</option>
                    <option value="ca">Cα Only</option>
                    <option value="none">Unaligned</option>
                  </select>
                </label>
                <label class="kite-field">
                  <span>Reference Frame</span>
                  <input id="md-ref-frame" class="kite-text-input mono" type="number" min="0" value="0" />
                </label>
                <label class="kite-field">
                  <span>Stride</span>
                  <input id="md-stride" class="kite-text-input mono" type="number" min="1" value="1" />
                </label>
                <label class="kite-field">
                  <span>Start Frame</span>
                  <input id="md-start-frame" class="kite-text-input mono" type="number" min="0" value="0" />
                </label>
                <label class="kite-field">
                  <span>End Frame</span>
                  <input id="md-end-frame" class="kite-text-input mono" type="number" min="0" placeholder="End (all)" />
                </label>
                <label class="kite-field">
                  <span>SASA Max Frames</span>
                  <input id="md-sasa-samples" class="kite-text-input mono" type="number" min="5" max="500" value="40" />
                </label>
                <label class="kite-field">
                  <span>H-Bond Cutoff (Å)</span>
                  <input id="md-hbond-cutoff" class="kite-text-input mono" type="number" min="2.0" max="6.0" step="0.1" value="3.5" />
                </label>
                <label class="kite-field">
                  <span>Metal Cutoff (Å)</span>
                  <input id="md-metal-cutoff" class="kite-text-input mono" type="number" min="1.8" max="4.5" step="0.1" value="2.8" />
                </label>
              </div>
              <div class="kite-check-row" style="margin-top:8px;">
                <label class="kite-check"><input id="md-compute-sasa" type="checkbox" checked /> <span>Shrake-Rupley SASA &amp; ΔSASA</span></label>
              </div>
              <div class="kite-action-row" style="margin-top:10px;">
                <button id="btn-md-analyze" class="kite-btn primary" type="button" disabled>Run Trajectory Analytics</button>
              </div>
              <div class="kite-kpi-grid" id="md-kpi-grid">
                <div class="kite-kpi"><span class="k">Backbone RMSD</span><span class="v" id="md-kpi-bb">—</span></div>
                <div class="kite-kpi"><span class="k">Ligand RMSD</span><span class="v" id="md-kpi-lig">—</span></div>
                <div class="kite-kpi"><span class="k">Mean Rg</span><span class="v" id="md-kpi-rg">—</span></div>
                <div class="kite-kpi"><span class="k">Mean SASA / ΔSASA</span><span class="v" id="md-kpi-sasa">—</span></div>
                <div class="kite-kpi"><span class="k">Top H-Bond %</span><span class="v" id="md-kpi-hb">—</span></div>
                <div class="kite-kpi"><span class="k">Mean Metal CN</span><span class="v" id="md-kpi-metal">—</span></div>
              </div>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Contacts &amp; Metal Coordination</span>
              </div>
              <div class="kite-table-wrap">
                <table class="kite-table" id="md-hbonds-table">
                  <thead>
                    <tr>
                      <th>Protein</th>
                      <th>Partner</th>
                      <th class="num">Occ %</th>
                      <th class="num">Dist</th>
                    </tr>
                  </thead>
                  <tbody id="md-hbonds-tbody">
                    <tr><td colspan="4" class="kite-empty">Run Trajectory Analytics to populate contacts.</td></tr>
                  </tbody>
                </table>
              </div>
              <div id="md-metals-list" class="kite-md-metals-list"></div>
            </section>

            <section class="kite-card">
              <div class="kite-card-header">
                <span class="kite-card-title">Export &amp; Studio Handoff</span>
              </div>
              <div class="kite-md-export-grid">
                <button id="btn-md-export-ts" class="kite-btn sm" type="button" disabled>Time-Series .csv</button>
                <button id="btn-md-export-rmsf" class="kite-btn sm" type="button" disabled>RMSF .csv</button>
                <button id="btn-md-export-hbonds" class="kite-btn sm" type="button" disabled>H-Bonds .csv</button>
                <button id="btn-md-export-metals" class="kite-btn sm" type="button" disabled>Metals .csv</button>
                <button id="btn-md-export-chart-svg" class="kite-btn sm" type="button" disabled>Active Chart .svg</button>
              </div>
              <div class="kite-action-row" style="margin-top:8px;">
                <button id="btn-md-send-studio" class="kite-btn primary sm" type="button" disabled>Send Frame to Studio Render</button>
                <button id="btn-md-open-analyze" class="kite-btn sm" type="button" disabled>Inspect Frame in Analyze &amp; 3D</button>
              </div>
            </section>
            </div>
          </div>

          <!-- TAB 5: AFFINITY (Boltz-2 GPU Affinity, Universal Rescore, kite2 Diffusion & Benchmark) -->
          <div class="kite-tab-panel" data-panel="affinity" id="panel-affinity">
            ${renderTab5InspectorHtml({ isWebEdition, desktopOnly })}
          </div>
        </aside>
        <div
          id="kite-inspector-resizer"
          class="kite-inspector-resizer"
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize left inspector panel"
          aria-valuemin="280"
          aria-valuemax="760"
          aria-valuenow="376"
          tabindex="0"
          title="Drag to resize left panel (double-click to reset)"
        ></div>

        <main class="kite-viewport-wrap">
          <!-- Shared Mol* Viewport (Tab 1 Docking + Tab 2 Analyze & 3D — single WebGL2 context!) -->
          <div class="kite-viewport-pane" id="pane-molstar">
            <div id="sequence-strip-bar" class="kite-seq-bar">
              <div class="kite-seq-header">
                <div class="kite-seq-controls">
                  <span class="kite-seq-title">Sequence</span>
                  <select id="seq-chain-select" class="kite-select-sm kite-seq-chain-select" aria-label="Sequence Chain">
                    <option value="ALL">All Chains</option>
                  </select>
                  <button id="btn-seq-pocket-only" class="kite-chip sm" type="button" aria-pressed="false">Pocket 5Å</button>
                  <input id="seq-search-input" class="kite-text-input mono kite-seq-search" type="text" placeholder="Filter res (25, ASP)..." aria-label="Filter sequence residues" />
                </div>
                <div class="kite-seq-meta">
                  <span class="kite-badge" id="seq-status-badge">0 res · 0 pocket</span>
                  <div class="kite-seq-legend">
                    <span class="kite-seq-legend-item"><i class="kite-seq-bar-swatch helix"></i>H</span>
                    <span class="kite-seq-legend-item"><i class="kite-seq-bar-swatch sheet"></i>E</span>
                    <span class="kite-seq-legend-item"><i class="kite-seq-pocket-dot"></i>Pocket</span>
                  </div>
                  <button id="btn-seq-toggle" class="kite-btn sm" type="button" aria-expanded="true">Hide</button>
                </div>
              </div>
              <div class="kite-seq-body" id="sequence-residues" role="list" aria-label="Residue Sequence Strip">
                <span class="kite-seq-empty">Loading sequence...</span>
              </div>
            </div>
            <div class="kite-molstar-stage">
              <div id="molstar-host"></div>
              <div class="kite-viewport-top-actions">
                <button type="button" class="kite-sideview-pill-btn" id="btn-molstar-sideview" aria-pressed="false" title="Toggle Chimera-style interactive Side View Slab &amp; Depth Fog HUD">Side View</button>
                <div class="kite-viewport-pill" id="molstar-pill">Initializing Mol*...</div>
              </div>
              <div class="kite-sideview-mount" id="molstar-sideview-mount"></div>
              <div class="kite-viewport-legend" id="molstar-legend">
                <span><i class="kite-legend-dot" style="background:#0f766e;"></i>Chain A</span>
                <span><i class="kite-legend-dot" style="background:#c28b4e;"></i>Chain B</span>
                <span><i class="kite-legend-dot" style="background:#0b63ce;"></i>Ligand</span>
                <span><i class="kite-legend-dot" style="background:#0284c7;"></i>Grid Box</span>
              </div>
              <div class="kite-d2-dock" id="diagram-2d-dock" style="display:none">
                <div
                  class="kite-d2-dock-resizer"
                  id="diagram-2d-dock-resizer"
                  role="separator"
                  aria-orientation="horizontal"
                  aria-label="Resize 2D diagram panel"
                  tabindex="0"
                  title="Drag up to enlarge 2D diagram (double-click to expand/reset)"
                >
                  <span class="kite-d2-dock-grip" aria-hidden="true"></span>
                </div>
                <div class="kite-d2-dock-head">
                  <div class="kite-d2-dock-title-wrap">
                    <span class="kite-card-title">2D Pocket Interaction Diagram · Expanded View</span>
                    <span class="kite-d2-dock-status" id="diagram-2d-dock-status"></span>
                  </div>
                  <div class="kite-d2-dock-actions">
                    <div class="kite-d2-theme-row compact" id="diagram-2d-dock-themes">
                      ${DIAGRAM_2D_THEME_LIST.map(
                        (t) =>
                          `<button type="button" class="kite-chip sm kite-d2-theme-btn ${t.id === diagram2dThemeId ? 'active' : ''}" data-d2-theme="${escapeHtml(t.id)}">${escapeHtml(t.label)}</button>`
                      ).join('')}
                    </div>
                    <div class="kite-d2-seg-group" id="diagram-2d-dock-dist-mode" role="group" aria-label="Distance Mode">
                      <button type="button" class="kite-chip sm kite-d2-dist-btn" data-d2-dist="off">Off</button>
                      <button type="button" class="kite-chip sm kite-d2-dist-btn active" data-d2-dist="polar">Polar</button>
                      <button type="button" class="kite-chip sm kite-d2-dist-btn" data-d2-dist="all">All</button>
                    </div>
                    <div class="kite-d2-inline-layers">
                      <label class="kite-d2-check">
                        <input id="diagram-2d-dock-layer-ribbon" type="checkbox" checked />
                        <span>Ribbon</span>
                      </label>
                      <label class="kite-d2-check">
                        <input id="diagram-2d-dock-layer-links" type="checkbox" />
                        <span>Links</span>
                      </label>
                      <label class="kite-d2-check">
                        <input id="diagram-2d-dock-layer-solvent" type="checkbox" />
                        <span>Solvent</span>
                      </label>
                    </div>
                    <button id="btn-diagram-2d-dock-print85" class="kite-btn sm" type="button" aria-pressed="false" title="85 mm single-column publication preview">85 mm</button>
                    <button id="btn-diagram-2d-dock-svg" class="kite-btn sm" type="button">.svg</button>
                    <button id="btn-diagram-2d-dock-png" class="kite-btn sm" type="button">.png</button>
                    <button id="btn-diagram-2d-dock-close" class="kite-btn sm" type="button">Close</button>
                  </div>
                </div>
                <div class="kite-d2-dock-stage" id="diagram-2d-dock-host"></div>
              </div>
              <div class="kite-md-dock" id="md-workbench-dock" style="display:none">
                <div
                  class="kite-md-dock-resizer"
                  id="md-dock-resizer"
                  role="separator"
                  aria-orientation="horizontal"
                  aria-label="Resize MD timeline and analytics panel"
                  tabindex="0"
                  title="Drag up to enlarge MD charts (double-click to expand/reset)"
                >
                  <span class="kite-d2-dock-grip" aria-hidden="true"></span>
                </div>
                <div class="kite-md-transport">
                  <div class="kite-md-transport-left">
                    <button id="btn-md-play" class="kite-btn primary sm" type="button" disabled>Play</button>
                    <button id="btn-md-prev" class="kite-btn sm" type="button" disabled>Prev</button>
                    <button id="btn-md-next" class="kite-btn sm" type="button" disabled>Next</button>
                  </div>
                  <input id="md-frame-slider" class="kite-md-slider" type="range" min="0" max="0" value="0" aria-label="MD Trajectory Frame" disabled />
                  <div class="kite-md-transport-right">
                    <span class="kite-md-frame-readout" id="md-frame-readout">Frame 0 / 0 · 0.0 ps</span>
                    <label class="kite-md-smooth-ctl" title="VMD-style trajectory coordinate smoothing window (frames)">
                      <span>Smooth</span>
                      <input id="md-smooth-input" type="range" min="0" max="10" step="1" value="0" aria-label="Trajectory smooth window" />
                      <strong id="md-smooth-value">0</strong>
                    </label>
                    <select id="md-step-select" class="kite-select-sm" aria-label="Playback step stride">
                      <option value="1" selected>1x</option>
                      <option value="2">2x</option>
                      <option value="5">5x</option>
                      <option value="10">10x</option>
                    </select>
                    <select id="md-fps-select" class="kite-select-sm" aria-label="Playback FPS">
                      <option value="10">10 fps</option>
                      <option value="15">15 fps</option>
                      <option value="24" selected>24 fps</option>
                      <option value="30">30 fps</option>
                      <option value="60">60 fps</option>
                    </select>
                    <label class="kite-check compact"><input id="md-loop-check" type="checkbox" checked /> <span>Loop</span></label>
                    <label class="kite-check compact"><input id="md-live-align-check" type="checkbox" checked /> <span>Align</span></label>
                  </div>
                </div>
                <div class="kite-md-chart-bar">
                  <div class="kite-md-chart-tabs" id="md-chart-tabs" role="tablist">
                    <button type="button" class="kite-chip sm kite-md-chart-tab active" data-md-chart="rmsd">RMSD</button>
                    <button type="button" class="kite-chip sm kite-md-chart-tab" data-md-chart="rmsf">RMSF</button>
                    <button type="button" class="kite-chip sm kite-md-chart-tab" data-md-chart="rg_sasa">Rg &amp; SASA</button>
                    <button type="button" class="kite-chip sm kite-md-chart-tab" data-md-chart="contacts">H-Bond &amp; Metal</button>
                  </div>
                  <span class="kite-md-chart-note" id="md-chart-note">Click any time column to seek frame or residue bar to focus 3D.</span>
                </div>
                <div class="kite-md-chart-host" id="md-chart-host"></div>
              </div>
            </div>
            ${renderTab5WorkbenchDockHtml()}
          </div>

          <!-- WebGPU Studio Render Viewport (Tab 3 Studio Render) -->
          <div class="kite-viewport-pane" id="pane-studio">
            <canvas id="viewport"></canvas>
            <div id="studio-label-layer" class="kite-studio-label-layer"></div>
            <div class="kite-viewport-top-actions">
              <button type="button" class="kite-sideview-pill-btn" id="btn-studio-sideview" aria-pressed="false" title="Toggle Chimera-style interactive Side View Slab &amp; Depth Fog HUD">Side View</button>
              <div class="kite-viewport-pill" id="viewport-pill">Studio Render standby</div>
            </div>
            <div class="kite-sideview-mount" id="studio-sideview-mount"></div>
          </div>

          <div class="kite-viewport-pane" id="pane-md"></div>

          <div class="kite-welcome-overlay is-paused" id="kite-welcome-overlay" style="display:none">
            <div class="kite-welcome-art" id="kite-welcome-art">${initialWelcomeScene.svg}</div>
            ${
              WELCOME_SCENES.length > 1
                ? `<div class="kite-welcome-switcher" id="kite-welcome-switcher" role="radiogroup" aria-label="Welcome animation scene">
              ${WELCOME_SCENES.map(
                (s) =>
                  `<button type="button" role="radio" class="kite-welcome-scene-btn${s.id === initialWelcomeScene.id ? ' active' : ''}" data-welcome-scene="${s.id}" aria-checked="${s.id === initialWelcomeScene.id ? 'true' : 'false'}" title="${escapeHtml(s.caption)}"><span class="kite-welcome-scene-dot"></span><span>${escapeHtml(s.model)}</span><span class="kite-welcome-scene-tag">${escapeHtml(s.title)}</span></button>`
              ).join('')}
            </div>
            <p class="kite-welcome-scene-caption" id="kite-welcome-scene-caption">${escapeHtml(initialWelcomeScene.caption)}</p>`
                : ''
            }
            <h2 class="kite-welcome-title">KITE Studio</h2>
            <p class="kite-welcome-sub">
              Drop a structure (<code>.pdb</code> / <code>.cif</code>), ligand library (<code>.sdf</code> / <code>.mol2</code>), or project (<code>.kiteproj</code>) here — or open a file to begin.
            </p>
            <div class="kite-welcome-actions">
              <button id="btn-welcome-open-receptor" class="kite-btn primary" type="button">Open Structure (.pdb / .cif)</button>
              <button id="btn-welcome-open-project" class="kite-btn"${desktopOnly} type="button">Open Project (.kiteproj)</button>
              <button id="btn-welcome-add-ligands" class="kite-btn" type="button">Add Ligands (.sdf / .mol2)</button>
            </div>
            <div class="kite-welcome-samples">
              <span>Quick Examples:</span>
              <button type="button" class="kite-chip sm" data-welcome-sample="2HYY">ABL1 Kinase + Imatinib (2HYY)</button>
              <button type="button" class="kite-chip sm" data-welcome-sample="3HTB">T4 Lysozyme (3HTB)</button>
              <button type="button" class="kite-chip sm" data-welcome-sample="4DFR">DHFR + Methotrexate (4DFR)</button>
            </div>
          </div>

          <div class="kite-error-banner" id="error-banner"></div>
          <div id="copilot-floating-approvals" class="kite-copilot-floating-approvals"></div>
          <div id="copilot-dock-host" class="kite-copilot-dock-host"></div>
        </main>
      </div>
      ${renderProjectModalHtml({ desktopOnly })}
      <div id="copilot-modal-host"></div>
    </div>
  `;

  const canvas = mount.querySelector('#viewport');
  const studioLabelLayer = mount.querySelector('#studio-label-layer');
  const molstarHost = mount.querySelector('#molstar-host');
  const welcomeOverlay = mount.querySelector('#kite-welcome-overlay');
  const welcomeArtEl = mount.querySelector('#kite-welcome-art');
  const welcomeSwitcherEl = mount.querySelector('#kite-welcome-switcher');
  const welcomeSceneCaptionEl = mount.querySelector('#kite-welcome-scene-caption');
  if (welcomeOverlay) {
    welcomeOverlay.hidden = true;
    welcomeOverlay.style.display = 'none';
    welcomeOverlay.classList.add('is-paused');
  }
  const setWelcomeScene = (sceneId, { persist = true } = {}) => {
    const scene = getWelcomeSceneById(sceneId);
    const changed = activeWelcomeSceneId !== scene.id;
    activeWelcomeSceneId = scene.id;
    if (welcomeArtEl && (changed || !welcomeArtEl.innerHTML)) {
      welcomeArtEl.innerHTML = scene.svg;
      welcomeArtEl.classList.remove('scene-enter');
      void welcomeArtEl.offsetWidth;
      welcomeArtEl.classList.add('scene-enter');
    }
    if (welcomeSceneCaptionEl) {
      welcomeSceneCaptionEl.textContent = scene.caption;
    }
    welcomeSwitcherEl?.querySelectorAll('[data-welcome-scene]').forEach((btn) => {
      const isActive = btn.dataset.welcomeScene === scene.id;
      btn.classList.toggle('active', isActive);
      btn.setAttribute('aria-checked', isActive ? 'true' : 'false');
    });
    if (persist) {
      writeStoredWelcomeSceneId(scene.id);
    }
    return scene.id;
  };
  const btnWelcomeOpenReceptor = mount.querySelector('#btn-welcome-open-receptor');
  const btnWelcomeOpenProject = mount.querySelector('#btn-welcome-open-project');
  const btnWelcomeAddLigands = mount.querySelector('#btn-welcome-add-ligands');
  const complexSelect = mount.querySelector('#complex-select');
  const poseBtn = mount.querySelector('#btn-pose-stream');
  const poseCountInput = mount.querySelector('#pose-count-input');
  const benchBtn = mount.querySelector('#btn-ipc-bench');
  const pngBtn = mount.querySelector('#btn-png');
  const glbBtn = mount.querySelector('#btn-glb');
  const btnAiBridge = mount.querySelector('#btn-ai-bridge');
  const btnCopilotChat = mount.querySelector('#btn-copilot-chat');
  const workspaceEl = mount.querySelector('#kite-workspace');
  const inspectorEl = mount.querySelector('#kite-inspector');
  const inspectorResizer = mount.querySelector('#kite-inspector-resizer');
  const viewportWrap = mount.querySelector('.kite-viewport-wrap');
  const copilotFloatingApprovals = mount.querySelector('#copilot-floating-approvals');
  const copilotDockHost = mount.querySelector('#copilot-dock-host');
  const copilotModalHost = mount.querySelector('#copilot-modal-host');
  const errorBanner = mount.querySelector('#error-banner');
  const presetBadge = mount.querySelector('#preset-badge');

  const btnGridBoxToggle = mount.querySelector('#btn-gridbox-toggle');
  const btnAutoBox = mount.querySelector('#btn-autobox');
  const btnBlindBox = mount.querySelector('#btn-blindbox');
  const btnExportBoxJson = mount.querySelector('#btn-export-box-json');
  const btnExportConfigTxt = mount.querySelector('#btn-export-config-txt');
  const paddingInput = mount.querySelector('#gridbox-padding');
  const gridboxSummaryLine = mount.querySelector('#gridbox-summary-line');
  const gridboxCoordsDetails = mount.querySelector('#gridbox-coords-details');

  const btnDockModeSingle = mount.querySelector('#btn-dock-mode-single');
  const btnDockModeBatch = mount.querySelector('#btn-dock-mode-batch');
  const dockModeBatchPill = mount.querySelector('#dock-mode-batch-pill');
  const dockInputsTitle = mount.querySelector('#dock-inputs-title');
  const dockSingleLigandRow = mount.querySelector('#dock-single-ligand-row');
  const ligandLibTableWrap = mount.querySelector('#ligand-lib-table-wrap');
  const dockEngineTitle = mount.querySelector('#dock-engine-title');
  const dockCnnDeviceField = mount.querySelector('#dock-cnn-device-field');
  const dockCpuBudgetField = mount.querySelector('#dock-cpu-budget-field');
  const dockThreadsSelect = mount.querySelector('#dock-threads-select');
  const dockBatchTuningWrap = mount.querySelector('#dock-batch-tuning-wrap');
  const dockBatchJobsField = mount.querySelector('#dock-batch-jobs-field');
  const dockBatchEngineSummary = mount.querySelector('#dock-batch-engine-summary');
  const dockAdvancedDetails = mount.querySelector('#dock-advanced-details');
  const dockSingleRunWrap = mount.querySelector('#dock-single-run-wrap');
  const cardDockBatch = mount.querySelector('#card-dock-batch');

  const btnRunDocking = mount.querySelector('#btn-run-docking');
  const dockProgressPanel = mount.querySelector('#dock-progress-panel');
  const dockProgressStage = mount.querySelector('#dock-progress-stage');
  const dockProgressPct = mount.querySelector('#dock-progress-pct');
  const dockProgressElapsed = mount.querySelector('#dock-progress-elapsed');
  const dockProgressFill = mount.querySelector('#dock-progress-fill');
  const dockProgressNote = mount.querySelector('#dock-progress-note');
  const dockProgressSteps = mount.querySelector('#dock-progress-steps');
  const dockKiteBinSection = mount.querySelector('#dock-kite-bin-section');
  const dockDiscoveredBinSelect = mount.querySelector('#dock-discovered-bin');
  const dockKiteBinInput = mount.querySelector('#dock-kite-bin-path');
  const btnBrowseKiteBin = mount.querySelector('#btn-browse-kite-bin');
  const dockCapInfo = mount.querySelector('#dock-cap-info');
  const btnApexDoctor = mount.querySelector('#btn-apex-doctor');
  const btnApexCalibrate = mount.querySelector('#btn-apex-calibrate');
  const btnApexCite = mount.querySelector('#btn-apex-cite');
  const btnApexLicenses = mount.querySelector('#btn-apex-licenses');
  const apexDiagDetails = mount.querySelector('#apex-diag-details');
  const apexDiagSummary = mount.querySelector('#apex-diag-summary');
  const apexDiagOutput = mount.querySelector('#apex-diag-output');
  const cardDockEngineHome = mount.querySelector('#card-dock-engine-home');
  const cardDockEngine = mount.querySelector('#card-dock-engine');
  const dockLigandSelect = mount.querySelector('#dock-ligand-select');
  const dockPipelineSelect = mount.querySelector('#dock-pipeline-select');
  const dockModePresetSection = mount.querySelector('#dock-mode-preset-section');
  const dockActiveGenerators = mount.querySelector('#dock-active-generators');
  const btnDockScorerBase = mount.querySelector('#btn-dock-scorer-base');
  const btnDockScorerVinardo = mount.querySelector('#btn-dock-scorer-vinardo');
  const btnDockScorerBoltzHybrid = mount.querySelector('#btn-dock-scorer-boltz-hybrid');
  const btnDockScorerBoltzStd = mount.querySelector('#btn-dock-scorer-boltz-std');
  const dockVinaControls = mount.querySelector('#dock-vina-controls');
  const dockVinaScoringSelect = mount.querySelector('#dock-vina-scoring-select');
  const dockExhaustivenessInput = mount.querySelector('#dock-exhaustiveness-input');
  const dockVinaBinInput = mount.querySelector('#dock-vina-bin-path');
  const btnBrowseVinaBin = mount.querySelector('#btn-browse-vina-bin');
  const dockModesInput = mount.querySelector('#dock-modes-input');
  const dockAllPosesChk = mount.querySelector('#dock-all-poses-chk');
  const dockSeedInput = mount.querySelector('#dock-seed-input');
  const dockDeviceSelect = mount.querySelector('#dock-device-select');
  const dockResourcesSelect = mount.querySelector('#dock-resources-select');
  const dockPocketFormatSelect = mount.querySelector('#dock-pocket-format');
  const dockTimeoutInput = mount.querySelector('#dock-timeout-input');
  const dockUseCalibrationChk = mount.querySelector('#dock-use-calibration');
  const dockCalibrationWrap = mount.querySelector('#dock-calibration-wrap');
  const dockCalibrationPathInput = mount.querySelector('#dock-calibration-path');
  const dockGninaPdbqtHint = mount.querySelector('#dock-gnina-pdbqt-hint');
  const dockPassCnnPdbChk = mount.querySelector('#dock-pass-cnn-pdb');
  const dockOrtDylibInput = mount.querySelector('#dock-ort-dylib');
  const dockCudaDevicesInput = mount.querySelector('#dock-cuda-devices');
  const dockCnnModelDirInput = mount.querySelector('#dock-cnn-model-dir');
  const dockMmff94DataInput = mount.querySelector('#dock-mmff94-data');

  const apexScoreBadge = mount.querySelector('#apex-score-badge');
  const diagPosesSdfBadge = mount.querySelector('#diag-poses-sdf-badge');
  const btnDiagPosesSdf = mount.querySelector('#btn-diag-poses-sdf');
  const btnDiagPosesClear = mount.querySelector('#btn-diag-poses-clear');
  const diagPosesSdfInput = mount.querySelector('#diag-poses-sdf-input');
  const diagRecPdbqtBadge = mount.querySelector('#diag-rec-pdbqt-badge');
  const btnDiagRecPdbqt = mount.querySelector('#btn-diag-rec-pdbqt');
  const btnDiagRecClear = mount.querySelector('#btn-diag-rec-clear');
  const diagRecPdbqtInput = mount.querySelector('#diag-rec-pdbqt-input');
  const btnApexScore = mount.querySelector('#btn-apex-score');
  const btnApexScoreRef = mount.querySelector('#btn-apex-score-ref');
  const btnApexTypeRaw = mount.querySelector('#btn-apex-type-raw');
  const diagExpectedJsonInput = mount.querySelector('#diag-expected-json');
  const diagActualJsonInput = mount.querySelector('#diag-actual-json');
  const diagScoreTolInput = mount.querySelector('#diag-score-tol');
  const btnApexVerifyScores = mount.querySelector('#btn-apex-verify-scores');
  const apexScoreResults = mount.querySelector('#apex-score-results');

  const dockRunMeta = mount.querySelector('#dock-run-meta');
  const dockFallbackBanner = mount.querySelector('#dock-fallback-banner');
  const dockPoolCounts = mount.querySelector('#dock-pool-counts');
  const dockRedockBar = mount.querySelector('#dock-redock-bar');
  const dockRedockCrystalLabel = mount.querySelector('#dock-redock-crystal-label');
  const dockRedockPoseLabel = mount.querySelector('#dock-redock-pose-label');
  const dockCrystalColor = mount.querySelector('#dock-crystal-color');
  const dockPoseColor = mount.querySelector('#dock-pose-color');
  const dockRedockRmsdBadge = mount.querySelector('#dock-redock-rmsd');
  const dockLigandStyleSelect = mount.querySelector('#dock-ligand-style-select');
  const dockRmsdTh = mount.querySelector('#dock-rmsd-th');
  const btnToggleCrystalOverlay = mount.querySelector('#btn-toggle-crystal-overlay');
  const btnAnalyzeCrystalOverlay = mount.querySelector('#btn-analyze-crystal-overlay');
  const analyzeLigandTargetBar = mount.querySelector('#analyze-ligand-target-bar');
  const btnAnalyzeTargetPose = mount.querySelector('#btn-analyze-target-pose');
  const btnAnalyzeTargetCrystal = mount.querySelector('#btn-analyze-target-crystal');
  const repLigandBtn = mount.querySelector('#rep-ligand');
  const repCrystalLigandBtn = mount.querySelector('#rep-crystal-ligand');
  const analyzeLigandStyleLabel = mount.querySelector('#analyze-ligand-style-label');
  const analyzeLigandMaterial = mount.querySelector('#analyze-ligand-material');
  const analyzeLigandColormode = mount.querySelector('#analyze-ligand-colormode');
  const analyzeLigandColor = mount.querySelector('#analyze-ligand-color');
  const analyzeCrystalAppearance = mount.querySelector('#analyze-crystal-appearance');
  const analyzeCrystalStyle = mount.querySelector('#analyze-crystal-style');
  const analyzeCrystalMaterial = mount.querySelector('#analyze-crystal-material');
  const analyzeCrystalColormode = mount.querySelector('#analyze-crystal-colormode');
  const analyzeCrystalColor = mount.querySelector('#analyze-crystal-color');
  const dockPoseBreakdown = mount.querySelector('#dock-pose-breakdown');
  const dockArtifactsBar = mount.querySelector('#dock-artifacts-bar');
  const molstarLegendEl = mount.querySelector('#molstar-legend');

  const prepWaterMode = mount.querySelector('#prep-water-mode');
  const prepCofactorMode = mount.querySelector('#prep-cofactor-mode');
  const prepMetalMode = mount.querySelector('#prep-metal-mode');
  const prepProtonationMode = mount.querySelector('#prep-protonation-mode');
  const prepFlexMode = mount.querySelector('#prep-flex-mode');
  const prepFlexResidues = mount.querySelector('#prep-flex-residues');
  const prepLigStripH = mount.querySelector('#prep-lig-strip-h');
  const prepLigCharges = mount.querySelector('#prep-lig-charges');
  const prepLigTorsion = mount.querySelector('#prep-lig-torsion');
  const prepSummaryMeta = mount.querySelector('#prep-summary-meta');

  const btnSendToStudio = mount.querySelector('#btn-send-to-studio');
  const btnSyncFromMolstar = mount.querySelector('#btn-sync-from-molstar');
  const btnLevelStudioCamera = mount.querySelector('#btn-level-studio-camera');
  const studioBrowserHandoffBox = mount.querySelector('#studio-browser-handoff-box');
  const btnOpenBrowserStudio = mount.querySelector('#btn-open-browser-studio');
  const studioBrowserUrlRow = mount.querySelector('#studio-browser-url-row');
  const studioBrowserUrlInput = mount.querySelector('#studio-browser-url-input');
  const btnCopyBrowserUrl = mount.querySelector('#btn-copy-browser-url');
  const studioBrowserStatus = mount.querySelector('#studio-browser-status');
  const blenderStatusBadge = mount.querySelector('#blender-status-badge');
  const blenderPathInfo = mount.querySelector('#blender-path-info');
  const blenderBinInput = mount.querySelector('#blender-bin-path');
  const btnBrowseBlenderBin = mount.querySelector('#btn-browse-blender-bin');
  const btnDetectBlender = mount.querySelector('#btn-detect-blender');
  const btnOpenBlenderStudio = mount.querySelector('#btn-open-blender-studio');
  const btnBlenderOpenViewport = mount.querySelector('#btn-blender-open-viewport');
  const blenderProgressBox = mount.querySelector('#blender-progress-box');
  const blenderProgressStage = mount.querySelector('#blender-progress-stage');
  const blenderProgressPct = mount.querySelector('#blender-progress-pct');
  const blenderProgressFill = mount.querySelector('#blender-progress-fill');
  let detectedBlenderPath = null;
  const btnFocusLigand = mount.querySelector('#btn-focus-ligand');

  const resLabelsBadge = mount.querySelector('#res-labels-badge');
  const resLabelFormat = mount.querySelector('#res-label-format');
  const resLabelStyle = mount.querySelector('#res-label-style');
  const resLabelSize = mount.querySelector('#res-label-size');
  const resLabelCustomWrap = mount.querySelector('#res-label-custom-wrap');
  const resLabelCustomTemplate = mount.querySelector('#res-label-custom-template');
  const resLabelStudioSync = mount.querySelector('#res-label-studio-sync');
  const btnRlabelPinSelected = mount.querySelector('#btn-rlabel-pin-selected');
  const btnRlabelClearPinned = mount.querySelector('#btn-rlabel-clear-pinned');

  const studioBgSelect = mount.querySelector('#studio-bg-select');
  const studioLightingSelect = mount.querySelector('#studio-lighting-select');
  const studioAoSlider = mount.querySelector('#studio-ao-slider');
  const studioAoVal = mount.querySelector('#studio-ao-val');
  const studioCastShadows = mount.querySelector('#studio-cast-shadows');
  const studioShadowStrength = mount.querySelector('#studio-shadow-strength');
  const studioShadowStrengthVal = mount.querySelector('#studio-shadow-strength-val');
  const studioIncludeLabels = mount.querySelector('#studio-include-labels');
  const manualLightRigCtrl = createManualLightRigController({
    mount,
    getAppearance: () => sceneAppearanceState,
    onUpdateLightRig: (nextRig) => {
      sceneAppearanceState.lightRig = nextRig;
      emitSceneAppearanceChange();
    },
  });
  const surfaceModeSelect = mount.querySelector('#surface-mode-select');
  const surfaceQualitySelect = mount.querySelector('#surface-quality-select');
  const surfaceProbeInput = mount.querySelector('#surface-probe-input');
  const surfaceSmoothInput = mount.querySelector('#surface-smooth-input');
  const surfaceSmoothVal = mount.querySelector('#surface-smooth-val');
  const surfaceSasaReadout = mount.querySelector('#surface-sasa-readout');
  const cartoonQualitySelect = mount.querySelector('#cartoon-quality-select');
  const cartoonSmoothInput = mount.querySelector('#cartoon-smooth-input');
  const cartoonSmoothVal = mount.querySelector('#cartoon-smooth-val');
  const ligandSurfaceControls = mount.querySelector('#ligand-surface-controls');
  const ligandSurfaceMode = mount.querySelector('#ligand-surface-mode');
  const ligandSurfaceColormode = mount.querySelector('#ligand-surface-colormode');
  const ligandSurfaceOpacity = mount.querySelector('#ligand-surface-opacity');
  const ligandSurfaceOpacityVal = mount.querySelector('#ligand-surface-opacity-val');
  const studioPresetApplyVis = mount.querySelector('#studio-preset-apply-vis');
  const compTuneTitle = mount.querySelector('#comp-tune-title');
  const compTuneSubpresetTitle = mount.querySelector('#comp-tune-subpreset-title');
  const compTuneApplyColor = mount.querySelector('#comp-tune-apply-color');
  const compTuneSubpresetSelect = mount.querySelector('#comp-tune-subpreset-select');
  const compTuneSubpresetChips = mount.querySelector('#comp-tune-subpreset-chips');
  const compTuneColormode = mount.querySelector('#comp-tune-colormode');
  const compTuneRoughness = mount.querySelector('#comp-tune-roughness');
  const compTuneRoughnessVal = mount.querySelector('#comp-tune-roughness-val');
  const compTuneMetalness = mount.querySelector('#comp-tune-metalness');
  const compTuneMetalnessVal = mount.querySelector('#comp-tune-metalness-val');
  const compTuneOpacity = mount.querySelector('#comp-tune-opacity');
  const compTuneOpacityVal = mount.querySelector('#comp-tune-opacity-val');
  const compTuneScale = mount.querySelector('#comp-tune-scale');
  const compTuneScaleVal = mount.querySelector('#comp-tune-scale-val');
  const compTuneIorField = mount.querySelector('#comp-tune-ior-field');
  const compTuneIor = mount.querySelector('#comp-tune-ior');
  const compTuneIorVal = mount.querySelector('#comp-tune-ior-val');
  const compTuneGlassOptics = mount.querySelector('#comp-tune-glass-optics');
  const compTuneFresnel = mount.querySelector('#comp-tune-fresnel');
  const compTuneFresnelVal = mount.querySelector('#comp-tune-fresnel-val');
  const compTuneTransmission = mount.querySelector('#comp-tune-transmission');
  const compTuneTransmissionVal = mount.querySelector('#comp-tune-transmission-val');
  const compTuneThickness = mount.querySelector('#comp-tune-thickness');
  const compTuneThicknessVal = mount.querySelector('#comp-tune-thickness-val');
  const compTuneDispersion = mount.querySelector('#comp-tune-dispersion');
  const compTuneDispersionVal = mount.querySelector('#comp-tune-dispersion-val');
  const compTuneCartoonGeom = mount.querySelector('#comp-tune-cartoon-geom');
  const studioCartoonQuality = mount.querySelector('#studio-cartoon-quality');
  const studioCartoonSmooth = mount.querySelector('#studio-cartoon-smooth');
  const studioCartoonSmoothVal = mount.querySelector('#studio-cartoon-smooth-val');
  const studioCartoonReadout = mount.querySelector('#studio-cartoon-readout');
  const compTuneSurfaceGeom = mount.querySelector('#comp-tune-surface-geom');
  const studioSurfaceMode = mount.querySelector('#studio-surface-mode');
  const studioSurfaceQuality = mount.querySelector('#studio-surface-quality');
  const studioSurfaceProbe = mount.querySelector('#studio-surface-probe');
  const studioSurfaceSmooth = mount.querySelector('#studio-surface-smooth');
  const studioSurfaceSmoothVal = mount.querySelector('#studio-surface-smooth-val');
  const studioSurfaceReadout = mount.querySelector('#studio-surface-readout');
  const compTuneLigandGeom = mount.querySelector('#comp-tune-ligand-geom');
  const studioLigandStyle = mount.querySelector('#studio-ligand-style');
  const studioLigandSurfaceMode = mount.querySelector('#studio-ligand-surface-mode');
  const studioLigandSurfaceColormode = mount.querySelector('#studio-ligand-surface-colormode');
  const studioLigandSurfaceOpacity = mount.querySelector('#studio-ligand-surface-opacity');
  const studioLigandSurfaceOpacityVal = mount.querySelector('#studio-ligand-surface-opacity-val');
  const compTuneCrystalGeom = mount.querySelector('#comp-tune-crystal-geom');
  const studioCrystalLigandStyle = mount.querySelector('#studio-crystal-ligand-style');

  const sequenceStripBar = mount.querySelector('#sequence-strip-bar');
  const seqChainSelect = mount.querySelector('#seq-chain-select');
  const btnSeqPocketOnly = mount.querySelector('#btn-seq-pocket-only');
  const seqSearchInput = mount.querySelector('#seq-search-input');
  const seqStatusBadge = mount.querySelector('#seq-status-badge');
  const btnSeqToggle = mount.querySelector('#btn-seq-toggle');
  const sequenceResiduesEl = mount.querySelector('#sequence-residues');

  const btnMeasureOff = mount.querySelector('#btn-measure-off');
  const btnMeasureDist = mount.querySelector('#btn-measure-dist');
  const btnMeasureAngle = mount.querySelector('#btn-measure-angle');
  const btnMeasureClear = mount.querySelector('#btn-measure-clear');
  const measurePendingBanner = mount.querySelector('#measure-pending-banner');
  const measureManualRow = mount.querySelector('#measure-manual-row');
  const measureAtomA = mount.querySelector('#measure-atom-a');
  const measureAtomB = mount.querySelector('#measure-atom-b');
  const measureAtomC = mount.querySelector('#measure-atom-c');
  const btnMeasureAdd = mount.querySelector('#btn-measure-add');
  const measurementsCountBadge = mount.querySelector('#measurements-count-badge');

  const superposeBadge = mount.querySelector('#superpose-badge');
  const superposeRefLabel = mount.querySelector('#superpose-ref-label');
  const superposeMobileSelect = mount.querySelector('#superpose-mobile-select');
  const btnSuperposeUploadMobile = mount.querySelector('#btn-superpose-upload-mobile');
  const superposeMobileFileInput = mount.querySelector('#superpose-mobile-file-input');
  const superposeModeSelect = mount.querySelector('#superpose-mode-select');
  const superposePruneCutoff = mount.querySelector('#superpose-prune-cutoff');
  const superposeRefChain = mount.querySelector('#superpose-ref-chain');
  const superposeMobChain = mount.querySelector('#superpose-mob-chain');
  const superposePruneCheck = mount.querySelector('#superpose-prune-check');
  const btnSuperposeRun = mount.querySelector('#btn-superpose-run');
  const btnSuperposeClear = mount.querySelector('#btn-superpose-clear');
  const btnSuperposeExportPdb = mount.querySelector('#btn-superpose-export-pdb');
  const superposeOverlayControls = mount.querySelector('#superpose-overlay-controls');
  const superposeOverlayVisible = mount.querySelector('#superpose-overlay-visible');
  const superposeOverlayColor = mount.querySelector('#superpose-overlay-color');
  const superposeOverlayOpacity = mount.querySelector('#superpose-overlay-opacity');
  const superposeOverlayOpacityVal = mount.querySelector('#superpose-overlay-opacity-val');
  const superposeMetricsEl = mount.querySelector('#superpose-metrics');
  const superposeStatusEl = mount.querySelector('#superpose-status');
  const superposePairsWrap = mount.querySelector('#superpose-pairs-wrap');
  const superposeSortDevBtn = mount.querySelector('#superpose-sort-dev');
  const superposePairsTbody = mount.querySelector('#superpose-pairs-tbody');

  const btnUploadReceptor = mount.querySelector('#btn-upload-receptor');
  const inputReceptorFile = mount.querySelector('#input-receptor-file');
  const btnUploadLigands = mount.querySelector('#btn-upload-ligands');
  const inputLigandFiles = mount.querySelector('#input-ligand-files');
  const btnClearLigands = mount.querySelector('#btn-clear-ligands');
  const dropzoneFiles = mount.querySelector('#dropzone-files');
  const ligandSelectAll = mount.querySelector('#ligand-select-all');
  const ligandLibBadge = mount.querySelector('#ligand-lib-badge');

  const btnRunBatch = mount.querySelector('#btn-run-batch');
  const btnCancelBatch = mount.querySelector('#btn-cancel-batch');
  const batchJobsSelect = mount.querySelector('#batch-jobs-select');
  const batchStatusBadge = mount.querySelector('#batch-status-badge');
  const batchProgressFill = mount.querySelector('#batch-progress-fill');
  const batchStatusText = mount.querySelector('#batch-status-text');
  const batchRescoreTopNInput = mount.querySelector('#batch-rescore-top-n');
  const btnBatchRescoreTop = mount.querySelector('#btn-batch-rescore-top');
  const btnExportCsv = mount.querySelector('#btn-export-csv');
  const btnExportAffinityCsv = mount.querySelector('#btn-export-affinity-csv');
  const btnExportXlsx = mount.querySelector('#btn-export-xlsx');

  const panelDockingEl = mount.querySelector('#panel-docking');
  const batchWizardLaunchRow = mount.querySelector('#batch-wizard-launch-row');
  const btnOpenBatchWizard = mount.querySelector('#btn-open-batch-wizard');
  const btnMultiOpenWizard = mount.querySelector('#btn-multi-open-wizard');
  const btnBatchModeSingle = mount.querySelector('#btn-batch-mode-single');
  const btnBatchModeMulti = mount.querySelector('#btn-batch-mode-multi');
  const batchSinglePane = mount.querySelector('#batch-single-pane');
  const batchMultiPane = mount.querySelector('#batch-multi-pane');
  const btnMultiAddReceptors = mount.querySelector('#btn-multi-add-receptors');
  const btnMultiClearReceptors = mount.querySelector('#btn-multi-clear-receptors');
  const multiTargetSelectAll = mount.querySelector('#multi-target-select-all');
  const multiTargetCountBadge = mount.querySelector('#multi-target-count-badge');
  const multiTargetsTbody = mount.querySelector('#multi-targets-tbody');
  const multiTargetLigandPicker = mount.querySelector('#multi-target-ligand-picker');
  const multiLigPickerTitle = mount.querySelector('#multi-lig-picker-title');
  const multiLigPickerBadge = mount.querySelector('#multi-lig-picker-badge');
  const btnMultiLigPickerClose = mount.querySelector('#btn-multi-lig-picker-close');
  const btnMultiLigModeShared = mount.querySelector('#btn-multi-lig-mode-shared');
  const btnMultiLigModeCustom = mount.querySelector('#btn-multi-lig-mode-custom');
  const btnMultiLigSelectAll = mount.querySelector('#btn-multi-lig-select-all');
  const btnMultiLigSelectNone = mount.querySelector('#btn-multi-lig-select-none');
  const multiLigPickerSearch = mount.querySelector('#multi-lig-picker-search');
  const multiLigPickerList = mount.querySelector('#multi-lig-picker-list');
  const btnRunMultiBatch = mount.querySelector('#btn-run-multi-batch');
  const btnCancelMultiBatch = mount.querySelector('#btn-cancel-multi-batch');
  const multiProgressFill = mount.querySelector('#multi-progress-fill');
  const multiStatusText = mount.querySelector('#multi-status-text');
  const btnExportMultiCsv = mount.querySelector('#btn-export-multi-csv');
  const btnExportMultiXlsx = mount.querySelector('#btn-export-multi-xlsx');
  const btnExportMultiBundle = mount.querySelector('#btn-export-multi-bundle');
  const multiBundleStatusBar = mount.querySelector('#multi-bundle-status-bar');
  const multiBundleStatusText = mount.querySelector('#multi-bundle-status-text');
  const btnMultiOpenBundleDir = mount.querySelector('#btn-multi-open-bundle-dir');
  let lastCampaignBundleDir = '';
  const multiMatrixThead = mount.querySelector('#multi-matrix-thead');
  const multiMatrixTbody = mount.querySelector('#multi-matrix-tbody');

  let lastDoctorReport = null;
  const affinityPanel = bindAffinityPanel({
    mount,
    escapeHtml,
    onPickBinaryFile,
    onRunApexRescore,
    onOpenPoseComparison: () => {
      applyTabVisuals('analyze');
      onTabChange?.('analyze');
      onComparePoses?.();
    },
    onAffinityChange: () => {
      syncScorerChips();
      syncBatchEngineSummary();
      campaignWizard?.onEngineChanged?.();
    },
  });
  const tab5AffinityPanel = bindTab5AffinityPanel({
    mount,
    escapeHtml,
    onRunDoctor: onTab5Doctor || onApexDoctor,
    onPickAffinityPath,
    onPickBinaryFile,
    onRunApexPlusAffinity: onTab5RunApexPlus,
    onRunUniversalScoreBatch: onTab5RunUniversalScoreBatch,
    onRescoreActiveRun: onTab5RescoreActiveRun || onRunApexRescore,
    onRunKite2Diffusion: onTab5RunKite2Diffusion,
    onRunExternalDocker: onTab5RunExternalDocker,
    onEvaluateBenchmark: onTab5EvaluateBenchmark,
    onExportAffinityCsv: onExportBatchAffinityCsv,
    onExportXlsx: onExportBatchXlsx,
    onSaveProject,
    onDownloadArtifact,
    onSelectTelemetryTarget: onTab5SelectTelemetryTarget,
  });
  const poseComparisonPanel = bindPoseComparisonPanel({
    mount,
    escapeHtml,
    onComparePoses,
    onSelectComparisonCandidate,
    onFocusSequenceResidue: (res) => onSelectSequenceResidue?.(res),
  });
  const projectPanel = bindProjectPanel({
    mount,
    transportKind,
    escapeHtml,
    onSaveProject,
    onOpenProject,
    onRequestProjectAudit,
  });
  const copilotPanel = bindCopilotPanel({
    mount,
    viewportWrap,
    topbarBtn: btnCopilotChat,
    dockHost: copilotDockHost,
    modalHost: copilotModalHost,
    floatingApprovalHost: copilotFloatingApprovals,
    transportKind,
    keyTarget: copilotKeyTarget,
    callbacks: {
      onToggleCopilot,
      onSaveCopilotConfig,
      onSetCopilotApiKey,
      onClearCopilotApiKey,
      onTestCopilotProvider,
      onListCopilotModels,
      onSendCopilotMessage,
      onCancelCopilotTurn,
      onClearCopilotHistory,
      onPickCopilotPath,
      onSelectCopilotResult,
      onResolveAgentApproval,
    },
  });

  const gbControls = {
    cx: [mount.querySelector('#gb-cx-range'), mount.querySelector('#gb-cx-num')],
    cy: [mount.querySelector('#gb-cy-range'), mount.querySelector('#gb-cy-num')],
    cz: [mount.querySelector('#gb-cz-range'), mount.querySelector('#gb-cz-num')],
    sx: [mount.querySelector('#gb-sx-range'), mount.querySelector('#gb-sx-num')],
    sy: [mount.querySelector('#gb-sy-range'), mount.querySelector('#gb-sy-num')],
    sz: [mount.querySelector('#gb-sz-range'), mount.querySelector('#gb-sz-num')],
  };

  function applyTabVisuals(tab) {
    activeTab = tab;
    mount.querySelectorAll('.kite-tab').forEach((btn) => {
      const isActive = btn.dataset.tab === tab;
      btn.classList.toggle('active', isActive);
      btn.setAttribute('aria-selected', String(isActive));
    });
    mount.querySelectorAll('.kite-tab-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.dataset.panel === tab);
    });

    const showMolstar =
      tab === 'docking' ||
      tab === 'analyze' ||
      (tab === 'md' && !isWebEdition) ||
      tab === 'affinity';
    mount.querySelector('#pane-molstar').classList.toggle('active', showMolstar);
    mount.querySelector('#pane-studio').classList.toggle('active', tab === 'studio');
    mount.querySelector('#pane-md')?.classList.toggle('active', false);
    sequenceStripBar.classList.toggle('visible', tab === 'analyze');
    if (diagram2dDock) {
      diagram2dDock.style.display = tab === 'analyze' && diagram2dExpanded ? 'flex' : 'none';
    }
    const mdDock = mount.querySelector('#md-workbench-dock');
    if (mdDock) {
      mdDock.style.display = tab === 'md' && !isWebEdition ? 'flex' : 'none';
      if (tab === 'md' && !isWebEdition) {
        mdDock.style.height = `${mdDockHeight}px`;
      }
    }
    const affDock = mount.querySelector('#affinity-workbench-dock');
    if (affDock) {
      affDock.style.display = tab === 'affinity' ? 'flex' : 'none';
    }
  }

  function syncPresetButtons(activePreset) {
    presetBadge.textContent = activePreset;
    mount.querySelectorAll('[data-preset]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.preset === activePreset);
    });
  }

  function syncGridBoxInputs(box) {
    gridBoxState = {
      center: [Number(box.center[0]), Number(box.center[1]), Number(box.center[2])],
      size: [Number(box.size[0]), Number(box.size[1]), Number(box.size[2])],
      padding_angstrom: Number(box.padding_angstrom ?? gridBoxState.padding_angstrom ?? 4.0),
      visible: box.visible !== undefined ? Boolean(box.visible) : gridBoxState.visible,
    };

    // Expand range slider bounds cleanly around crystal coordinates (which can be anywhere in [-200, 200])
    const setAxis = (pair, val, isCenter) => {
      const [rangeEl, numEl] = pair;
      if (isCenter) {
        const minBound = Math.min(-60, Math.floor(val - 40));
        const maxBound = Math.max(60, Math.ceil(val + 40));
        if (val < Number(rangeEl.min) + 5 || val > Number(rangeEl.max) - 5) {
          rangeEl.min = String(minBound);
          rangeEl.max = String(maxBound);
        }
      }
      rangeEl.value = val.toFixed(2);
      numEl.value = val.toFixed(1);
    };

    setAxis(gbControls.cx, gridBoxState.center[0], true);
    setAxis(gbControls.cy, gridBoxState.center[1], true);
    setAxis(gbControls.cz, gridBoxState.center[2], true);
    setAxis(gbControls.sx, gridBoxState.size[0], false);
    setAxis(gbControls.sy, gridBoxState.size[1], false);
    setAxis(gbControls.sz, gridBoxState.size[2], false);
    paddingInput.value = gridBoxState.padding_angstrom.toFixed(1);

    btnGridBoxToggle.textContent = gridBoxState.visible ? 'Box: Visible' : 'Box: Hidden';
    btnGridBoxToggle.classList.toggle('active', gridBoxState.visible);
    if (gridboxSummaryLine) {
      const c = gridBoxState.center.map((v) => Number(v).toFixed(1)).join(', ');
      const s = gridBoxState.size.map((v) => Number(v).toFixed(1)).join(' × ');
      gridboxSummaryLine.textContent = `Center (${c}) · Size ${s} Å`;
    }
  }

  function emitGridBoxFromInputs() {
    const next = {
      center: [
        parseFloat(gbControls.cx[1].value) || 0,
        parseFloat(gbControls.cy[1].value) || 0,
        parseFloat(gbControls.cz[1].value) || 0,
      ],
      size: [
        Math.max(12, Math.min(200, parseFloat(gbControls.sx[1].value) || 20)),
        Math.max(12, Math.min(200, parseFloat(gbControls.sy[1].value) || 20)),
        Math.max(12, Math.min(200, parseFloat(gbControls.sz[1].value) || 20)),
      ],
      padding_angstrom: Math.max(0, Math.min(40, parseFloat(paddingInput.value) || 4.0)),
      visible: gridBoxState.visible,
    };
    gridBoxState = next;
    if (gridboxSummaryLine) {
      const c = next.center.map((v) => Number(v).toFixed(1)).join(', ');
      const s = next.size.map((v) => Number(v).toFixed(1)).join(' × ');
      gridboxSummaryLine.textContent = `Center (${c}) · Size ${s} Å`;
    }
    onGridBoxChange?.({ ...next, center: [...next.center], size: [...next.size] });
  }

  function wireAxisPair([rangeEl, numEl]) {
    rangeEl.addEventListener('input', () => {
      numEl.value = Number(rangeEl.value).toFixed(1);
      emitGridBoxFromInputs();
    });
    numEl.addEventListener('change', () => {
      const val = parseFloat(numEl.value);
      if (Number.isFinite(val)) {
        if (val < Number(rangeEl.min)) rangeEl.min = String(Math.floor(val - 20));
        if (val > Number(rangeEl.max)) rangeEl.max = String(Math.ceil(val + 20));
        rangeEl.value = String(val);
        emitGridBoxFromInputs();
      }
    });
  }

  Object.values(gbControls).forEach(wireAxisPair);

  function syncFlexResiduesState() {
    const isExplicit = prepFlexMode.value === 'explicit_residues';
    prepFlexResidues.disabled = !isExplicit;
  }

  function readPrepConfig() {
    return {
      water_retention: prepWaterMode.value || 'strip_bulk',
      cofactor_retention: prepCofactorMode.value || 'retain_all',
      metal_retention: prepMetalMode.value || 'retain_and_coordinate',
      protonation_mode: prepProtonationMode.value || 'physiological_ph74',
      flexible_side_chains: {
        mode: prepFlexMode.value || 'rigid',
        residues: parseResidueList(prepFlexResidues.value),
        max_residues: prepMaxResidues,
      },
      ligand: {
        strip_explicit_h: Boolean(prepLigStripH.checked),
        assign_partial_charges: Boolean(prepLigCharges.checked),
        allow_torsion_sampling: Boolean(prepLigTorsion.checked),
      },
    };
  }

  function applyPrepConfig(prep) {
    if (!prep || typeof prep !== 'object') return;
    if (prep.water_retention !== undefined) prepWaterMode.value = String(prep.water_retention);
    if (prep.cofactor_retention !== undefined) prepCofactorMode.value = String(prep.cofactor_retention);
    if (prep.metal_retention !== undefined) prepMetalMode.value = String(prep.metal_retention);
    if (prep.protonation_mode !== undefined) prepProtonationMode.value = String(prep.protonation_mode);
    const flex = prep.flexible_side_chains || prep.flexibleSideChains;
    if (flex && typeof flex === 'object') {
      if (flex.mode !== undefined) prepFlexMode.value = String(flex.mode);
      if (Array.isArray(flex.residues)) {
        prepFlexResidues.value = flex.residues.join(', ');
      } else if (typeof flex.residues === 'string') {
        prepFlexResidues.value = flex.residues;
      }
      if (flex.max_residues !== undefined) {
        prepMaxResidues = Number(flex.max_residues);
      } else if (flex.maxResidues !== undefined) {
        prepMaxResidues = Number(flex.maxResidues);
      }
    }
    const lig = prep.ligand;
    if (lig && typeof lig === 'object') {
      if (lig.strip_explicit_h !== undefined) prepLigStripH.checked = Boolean(lig.strip_explicit_h);
      if (lig.assign_partial_charges !== undefined) {
        prepLigCharges.checked = Boolean(lig.assign_partial_charges);
      }
      if (lig.allow_torsion_sampling !== undefined) {
        prepLigTorsion.checked = Boolean(lig.allow_torsion_sampling);
      }
    }
    syncFlexResiduesState();
  }

  function getEffectiveBinPath() {
    const manual = String(dockKiteBinInput?.value ?? '').trim();
    if (manual.length > 0) return manual;
    const picked = String(dockDiscoveredBinSelect?.value ?? '').trim();
    return picked.length > 0 ? picked : null;
  }

  function syncScorerChips() {
    const isVina = dockPipeline === 'vina';
    const isNative = dockPipeline === 'dock_native';
    const isGnina = dockPipeline === 'gnina_original';
    const vinaSf = dockVinaScoringSelect?.value === 'vinardo' ? 'vinardo' : 'vina_empirical';
    const affCfg = affinityPanel.getAffinityConfig();
    const affOn = Boolean(affCfg?.enabled);
    const affMode = affCfg?.mode === 'standard' ? 'standard' : 'hybrid';

    if (btnDockScorerBase) {
      btnDockScorerBase.textContent = isVina
        ? 'Vina Empirical'
        : isNative
          ? 'KITE3 Physical'
          : isGnina
            ? 'GNINA 3-CNN'
            : '3-CNN Ensemble';
      btnDockScorerBase.classList.toggle('active', isVina ? vinaSf !== 'vinardo' : !affOn);
    }
    if (btnDockScorerVinardo) {
      btnDockScorerVinardo.style.display = isVina ? '' : 'none';
      btnDockScorerVinardo.classList.toggle('active', isVina && vinaSf === 'vinardo');
    }
    if (btnDockScorerBoltzHybrid) {
      btnDockScorerBoltzHybrid.classList.toggle('active', affOn && affMode === 'hybrid');
    }
    if (btnDockScorerBoltzStd) {
      btnDockScorerBoltzStd.classList.toggle('active', affOn && affMode === 'standard');
    }
  }

  function syncDockProfileAndPipeline() {
    const isDock = dockPipeline === 'dock';
    const isVina = dockPipeline === 'vina';
    mount.querySelectorAll('[data-dock-pipeline]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.dockPipeline === dockPipeline);
    });
    mount.querySelectorAll('[data-dock-profile]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.dockProfile === dockProfile);
      btn.disabled = !isDock;
    });
    const capMatchForComps = Array.isArray(lastCapabilities?.profiles_detail)
      ? lastCapabilities.profiles_detail.find((p) => p.id === dockProfile)
      : null;
    const activeGenList = isDock
      ? capMatchForComps?.engines?.length > 0
        ? capMatchForComps.engines
        : PROFILE_GENERATOR_NAMES[dockProfile] || PROFILE_GENERATOR_NAMES.apex
      : [];
    const activeGenSet = new Set(activeGenList.map((g) => String(g).toLowerCase()));
    mount.querySelectorAll('[data-dock-comp]').forEach((btn) => {
      const compKey = String(btn.dataset.dockComp || '').toLowerCase();
      btn.classList.toggle('active', isDock && activeGenSet.has(compKey));
      btn.disabled = !isDock;
    });
    if (dockPipelineSelect) {
      dockPipelineSelect.value = dockPipeline;
    }
    if (dockKiteBinSection) {
      dockKiteBinSection.style.display = isVina ? 'none' : 'block';
    }
    if (dockModePresetSection) {
      dockModePresetSection.style.display = isDock ? 'block' : 'none';
    }
    if (dockVinaControls) {
      dockVinaControls.style.display = isVina ? 'block' : 'none';
    }
    if (dockCnnDeviceField) {
      dockCnnDeviceField.style.display = isVina || dockPipeline === 'dock_native' ? 'none' : '';
    }
    if (dockCpuBudgetField) {
      dockCpuBudgetField.style.display = isDock ? '' : 'none';
    }
    if (dockActiveGenerators) {
      if (dockPipeline === 'dock_native') {
        dockActiveGenerators.textContent = 'kite3 (physical)';
      } else if (dockPipeline === 'gnina_original') {
        dockActiveGenerators.textContent = 'gnina v1.3.3 (original parity)';
      } else if (isVina) {
        const sf = dockVinaScoringSelect?.value === 'vinardo' ? 'vinardo' : 'vina';
        const exh = readNumericInput(dockExhaustivenessInput, 8);
        dockActiveGenerators.textContent = `AutoDock Vina (${sf} · exh ${exh})`;
      } else {
        const capMatch = Array.isArray(lastCapabilities?.profiles_detail)
          ? lastCapabilities.profiles_detail.find((p) => p.id === dockProfile)
          : null;
        const gens =
          capMatch?.engines?.length > 0
            ? capMatch.engines
            : PROFILE_GENERATOR_NAMES[dockProfile] || PROFILE_GENERATOR_NAMES.apex;
        dockActiveGenerators.textContent = gens.join(' + ');
      }
    }
    if (dockGninaPdbqtHint) {
      dockGninaPdbqtHint.style.display = dockPipeline === 'gnina_original' ? 'block' : 'none';
    }
    if (dockModesInput) {
      dockModesInput.disabled = Boolean(dockExportAllPoses);
    }
    if (dockCalibrationWrap) {
      dockCalibrationWrap.style.display = dockUseCalibrationChk?.checked ? 'flex' : 'none';
    }
    if (btnRunDocking && !dockingBusy) {
      syncRunDockingButtonLabel();
    }
    const badgeEl = mount.querySelector('#dock-engine-badge');
    if (badgeEl && !lastDockingResult && !btnRunDocking?.disabled) {
      if (isVina) {
        const hasVina = Boolean(
          readOptionalText(dockVinaBinInput) || lastCapabilities?.resolved_vina_bin_path
        );
        badgeEl.textContent =
          lastCapabilities?.vina_binary_version || (hasVina ? 'Vina Ready' : 'No Vina');
        badgeEl.className = `kite-badge ${hasVina ? 'ok' : 'warn'}`;
      } else {
        const manualKite = getEffectiveBinPath();
        if (lastCapabilities?.binary_version) {
          badgeEl.textContent = lastCapabilities.binary_version;
          badgeEl.className = 'kite-badge ok';
        } else if (manualKite) {
          badgeEl.textContent = 'Custom KITE Path';
          badgeEl.className = 'kite-badge ok';
        } else if (lastCapabilities?.resolved_kite_bin_path) {
          badgeEl.textContent = 'CLI Ready';
          badgeEl.className = 'kite-badge ok';
        } else {
          badgeEl.textContent = 'KITE CLI Missing';
          badgeEl.className = 'kite-badge warn';
        }
      }
    }
    syncScorerChips();
    syncBatchEngineSummary();
    campaignWizard?.onEngineChanged?.();
  }

  function syncBatchEngineSummary() {
    if (!dockBatchEngineSummary) return;
    const posesLabel = dockExportAllPoses
      ? 'All poses'
      : `Top ${readNumericInput(dockModesInput, 10)}`;
    const jobsRaw = String(batchJobsSelect?.value ?? '').trim();
    const jobsLabel = jobsRaw ? `${jobsRaw} job${jobsRaw === '1' ? '' : 's'}` : 'Auto jobs';
    const devRaw = String(dockDeviceSelect?.value || 'auto').toUpperCase();
    const resPct = Number(dockResourcesSelect?.value || 80);
    const threadsVal = Math.max(0, Math.trunc(readNumericInput(dockThreadsSelect, 0)));
    const affCfg = affinityPanel.getAffinityConfig();
    const affTag = affCfg?.enabled ? ` · Boltz-2 ${affCfg.mode === 'standard' ? 'Std' : 'Hybrid'}` : '';

    if (dockPipeline === 'vina') {
      const sf = dockVinaScoringSelect?.value === 'vinardo' ? 'Vinardo' : 'Vina';
      const exh = readNumericInput(dockExhaustivenessInput, 8);
      const thrLabel = threadsVal > 0 ? `${threadsVal} CPUs/job` : 'Auto CPUs';
      dockBatchEngineSummary.textContent = `Batch Plan: Vina 1.2.7 (${sf}) · exh ${exh} · ${jobsLabel} × ${thrLabel} · ${posesLabel}${affTag}`;
    } else if (dockPipeline === 'dock_native') {
      dockBatchEngineSummary.textContent = `Batch Plan: KITE3 Native (physical) · ${posesLabel} · per-ligand search${affTag}`;
    } else if (dockPipeline === 'gnina_original') {
      dockBatchEngineSummary.textContent = `Batch Plan: GNINA v1.3.3 Original · ${devRaw} · --cnn-receptor-pdb · ${posesLabel}${affTag}`;
    } else {
      const prof = dockProfile === 'apex_plus' ? 'Apex+' : dockProfile;
      const calTag = dockUseCalibrationChk?.checked ? ' · Calibrated' : '';
      const runnerTag =
        dockProfile === 'apex_plus' || devRaw === 'CUDA' || dockUseCalibrationChk?.checked || resPct <= 60
          ? `per-ligand (${devRaw} · ${resPct}% CPU)`
          : `${jobsLabel} · ${resPct}% CPU`;
      dockBatchEngineSummary.textContent = `Batch Plan: KITE Apex (${prof}) · ${runnerTag} · ${posesLabel}${calTag}${affTag}`;
    }
  }

  function applyDockWorkflowMode(mode) {
    dockWorkflowMode = mode === 'batch' && !isWebEdition ? 'batch' : 'single';
    const isBatch = dockWorkflowMode === 'batch';

    if (btnDockModeSingle) {
      btnDockModeSingle.classList.toggle('active', !isBatch);
      btnDockModeSingle.setAttribute('aria-selected', !isBatch ? 'true' : 'false');
    }
    if (btnDockModeBatch) {
      btnDockModeBatch.classList.toggle('active', isBatch);
      btnDockModeBatch.setAttribute('aria-selected', isBatch ? 'true' : 'false');
    }
    if (dockInputsTitle) {
      dockInputsTitle.textContent = isBatch
        ? 'Ligand Screening Library'
        : 'Receptor & Target Ligand';
    }
    if (dockSingleLigandRow) {
      dockSingleLigandRow.style.display = isBatch ? 'none' : '';
    }
    if (ligandLibTableWrap) {
      ligandLibTableWrap.style.display = isBatch ? '' : 'none';
    }
    if (dockEngineTitle) {
      dockEngineTitle.textContent = isBatch ? 'Batch Docking Engine' : 'Docking Engine';
    }
    if (dockBatchJobsField) {
      dockBatchJobsField.style.display = isBatch ? '' : 'none';
    }
    if (dockBatchEngineSummary) {
      dockBatchEngineSummary.style.display = isBatch ? '' : 'none';
    }
    if (dockBatchTuningWrap) {
      dockBatchTuningWrap.style.display =
        isBatch || Boolean(dockAdvancedDetails?.open) ? '' : 'none';
    }
    if (dockSingleRunWrap) {
      dockSingleRunWrap.style.display = isBatch ? 'none' : '';
    }
    if (cardDockBatch && !isWebEdition) {
      cardDockBatch.style.display = isBatch ? '' : 'none';
    }
    if (batchWizardLaunchRow && !isWebEdition) {
      batchWizardLaunchRow.style.display = isBatch ? '' : 'none';
    }
    if (!isBatch && campaignWizard?.isWizardOpen?.()) {
      campaignWizard.closeWizard();
    }
    if (isBatch) {
      syncMultiTargetInventory();
      renderMultiTargetsTable();
      syncBatchEngineSummary();
    }
  }

  function readNumericInput(inputEl, fallback) {
    const raw = String(inputEl?.value ?? '').trim();
    if (raw === '') return fallback;
    const n = Number(raw);
    return Number.isFinite(n) ? n : fallback;
  }

  function readOptionalText(inputEl) {
    const raw = String(inputEl?.value ?? '').trim();
    return raw.length > 0 ? raw : null;
  }

  function readDockingConfig() {
    const binPath = getEffectiveBinPath();
    const resPct = Number(dockResourcesSelect?.value || 80);
    const timeoutVal = readNumericInput(dockTimeoutInput, execTimeoutSecs || 600);
    const presetSearch =
      PROFILE_ENGINE_PRESETS[dockProfile] || PROFILE_ENGINE_PRESETS.apex;
    const isVina = dockPipeline === 'vina';
    const vinaBinPath = readOptionalText(dockVinaBinInput);
    return {
      ligand_id:
        dockTargetLigandId && dockTargetLigandId !== TARGET_SELECTED_LIBRARY_BATCH
          ? dockTargetLigandId
          : null,
      pipeline: dockPipeline,
      num_modes: readNumericInput(dockModesInput, 10),
      export_all_poses: Boolean(dockExportAllPoses),
      exhaustiveness: readNumericInput(dockExhaustivenessInput, 8),
      seed: readNumericInput(dockSeedInput, 42),
      profile: dockProfile,
      search: { ...presetSearch },
      scoring: {
        scoring_function: isVina
          ? dockVinaScoringSelect?.value || 'vina_empirical'
          : 'apex_consensus',
        vdw_dispersion: true,
        hbond: true,
        hydrophobic: true,
        electrostatic: true,
        metal_coordination: true,
        torsional_penalty: true,
      },
      runtime: {
        threads: Math.max(0, Math.min(64, Math.trunc(readNumericInput(dockThreadsSelect, 0)))),
        resources_pct: [60, 80, 100].includes(resPct) ? resPct : 80,
        compute_device: dockDeviceSelect?.value || 'auto',
        use_calibration: Boolean(dockUseCalibrationChk?.checked),
        calibration_file: readOptionalText(dockCalibrationPathInput),
        ort_dylib_path: readOptionalText(dockOrtDylibInput),
        cuda_visible_devices: readOptionalText(dockCudaDevicesInput),
        cnn_model_dir: readOptionalText(dockCnnModelDirInput),
        mmff94_data_path: readOptionalText(dockMmff94DataInput),
      },
      prep: readPrepConfig(),
      prepared_inputs: {
        vina_receptor_pdbqt: preparedInputsState.vina_receptor_pdbqt,
        vina_ligand_pdbqt: preparedInputsState.vina_ligand_pdbqt,
        ga_receptor_pdbqt: preparedInputsState.ga_receptor_pdbqt,
        gnina_reference_sdf: preparedInputsState.gnina_reference_sdf,
        ga_reference_sdf: preparedInputsState.ga_reference_sdf,
        pass_cnn_receptor_pdb: Boolean(dockPassCnnPdbChk?.checked ?? true),
      },
      execution: {
        profile: binPath ? 'external_binary' : 'auto',
        kite_bin_path: binPath,
        vina_bin_path: vinaBinPath,
        protocol: execProtocol || 'kite_cli',
        timeout_secs: timeoutVal,
        pocket_format: dockPocketFormatSelect?.value || 'box_json',
      },
      affinity: affinityPanel.getAffinityConfig(),
    };
  }

  function applyPreparedBadge(badgeId, payload, fallbackLabel) {
    const el = mount.querySelector(badgeId);
    if (!el) return;
    if (payload && payload.filename) {
      el.textContent = payload.filename;
      el.className = 'kite-badge ok';
    } else {
      el.textContent = fallbackLabel;
      el.className = 'kite-badge';
    }
  }

  function applyDockingConfig(cfg) {
    if (!cfg || typeof cfg !== 'object') return;
    if (cfg.ligand_id !== undefined || cfg.ligandId !== undefined) {
      const lid = cfg.ligand_id !== undefined ? cfg.ligand_id : cfg.ligandId;
      dockTargetLigandId = lid ? String(lid).trim() || null : null;
      if (dockLigandSelect) dockLigandSelect.value = dockTargetLigandId || '';
    }
    if (cfg.pipeline !== undefined) {
      dockPipeline = String(cfg.pipeline).trim().toLowerCase() || 'dock';
    }
    if (cfg.num_modes !== undefined) dockModesInput.value = String(cfg.num_modes);
    else if (cfg.numModes !== undefined) dockModesInput.value = String(cfg.numModes);
    if (cfg.export_all_poses !== undefined || cfg.exportAllPoses !== undefined) {
      dockExportAllPoses = Boolean(
        cfg.export_all_poses !== undefined ? cfg.export_all_poses : cfg.exportAllPoses
      );
      if (dockAllPosesChk) dockAllPosesChk.checked = dockExportAllPoses;
    }
    if (cfg.seed !== undefined && dockSeedInput) dockSeedInput.value = String(cfg.seed);
    if (cfg.exhaustiveness !== undefined && dockExhaustivenessInput) {
      dockExhaustivenessInput.value = String(cfg.exhaustiveness);
    }

    if (cfg.profile !== undefined) {
      const nextProf = String(cfg.profile).trim().toLowerCase();
      if (PROFILE_ENGINE_PRESETS[nextProf]) {
        dockProfile = nextProf;
      }
    }

    if (cfg.scoring && typeof cfg.scoring === 'object') {
      const rawSf = cfg.scoring.scoring_function ?? cfg.scoring.scoringFunction;
      if (rawSf !== undefined && dockVinaScoringSelect) {
        const sf = String(rawSf).trim().toLowerCase();
        if (sf === 'vina_empirical' || sf === 'vinardo') {
          dockVinaScoringSelect.value = sf;
        }
      }
    }

    if (cfg.runtime && typeof cfg.runtime === 'object') {
      if (cfg.runtime.threads !== undefined && dockThreadsSelect) {
        const t = Math.max(0, Math.min(64, Math.trunc(Number(cfg.runtime.threads) || 0)));
        dockThreadsSelect.value = String(t);
      }
      if (cfg.runtime.resources_pct !== undefined && dockResourcesSelect) {
        dockResourcesSelect.value = String(cfg.runtime.resources_pct);
      }
      if (cfg.runtime.compute_device !== undefined && dockDeviceSelect) {
        const dev = String(cfg.runtime.compute_device).toLowerCase();
        dockDeviceSelect.value = dev === 'gpu' ? 'cuda' : dev;
      }
      if (cfg.runtime.use_calibration !== undefined && dockUseCalibrationChk) {
        dockUseCalibrationChk.checked = Boolean(cfg.runtime.use_calibration);
      }
      if (cfg.runtime.calibration_file !== undefined && dockCalibrationPathInput) {
        dockCalibrationPathInput.value = cfg.runtime.calibration_file || '';
      }
      if (cfg.runtime.ort_dylib_path !== undefined && dockOrtDylibInput) {
        dockOrtDylibInput.value = cfg.runtime.ort_dylib_path || '';
      }
      if (cfg.runtime.cuda_visible_devices !== undefined && dockCudaDevicesInput) {
        dockCudaDevicesInput.value = cfg.runtime.cuda_visible_devices || '';
      }
      if (cfg.runtime.cnn_model_dir !== undefined && dockCnnModelDirInput) {
        dockCnnModelDirInput.value = cfg.runtime.cnn_model_dir || '';
      }
      if (cfg.runtime.mmff94_data_path !== undefined && dockMmff94DataInput) {
        dockMmff94DataInput.value = cfg.runtime.mmff94_data_path || '';
      }
    }

    if (cfg.prep && typeof cfg.prep === 'object') {
      applyPrepConfig(cfg.prep);
    }

    if (cfg.prepared_inputs && typeof cfg.prepared_inputs === 'object') {
      const pi = cfg.prepared_inputs;
      for (const k of [
        'vina_receptor_pdbqt',
        'vina_ligand_pdbqt',
        'ga_receptor_pdbqt',
        'gnina_reference_sdf',
        'ga_reference_sdf',
      ]) {
        if (pi[k] !== undefined) preparedInputsState[k] = pi[k];
      }
      if (pi.pass_cnn_receptor_pdb !== undefined) {
        preparedInputsState.pass_cnn_receptor_pdb = Boolean(pi.pass_cnn_receptor_pdb);
        if (dockPassCnnPdbChk) dockPassCnnPdbChk.checked = preparedInputsState.pass_cnn_receptor_pdb;
      }
      applyPreparedBadge('#pi-vina-rec-badge', preparedInputsState.vina_receptor_pdbqt, 'Auto');
      applyPreparedBadge('#pi-vina-lig-badge', preparedInputsState.vina_ligand_pdbqt, 'Auto');
      applyPreparedBadge('#pi-ga-rec-badge', preparedInputsState.ga_receptor_pdbqt, 'Auto');
      applyPreparedBadge('#pi-gnina-ref-badge', preparedInputsState.gnina_reference_sdf, 'None');
      applyPreparedBadge('#pi-ga-ref-badge', preparedInputsState.ga_reference_sdf, 'None');
    }

    if (cfg.execution && typeof cfg.execution === 'object') {
      if (cfg.execution.kite_bin_path !== undefined) {
        dockKiteBinInput.value = cfg.execution.kite_bin_path || '';
      } else if (cfg.execution.kiteBinPath !== undefined) {
        dockKiteBinInput.value = cfg.execution.kiteBinPath || '';
      }
      if (dockVinaBinInput) {
        if (cfg.execution.vina_bin_path !== undefined) {
          dockVinaBinInput.value = cfg.execution.vina_bin_path || '';
        } else if (cfg.execution.vinaBinPath !== undefined) {
          dockVinaBinInput.value = cfg.execution.vinaBinPath || '';
        }
      }
      if (cfg.execution.protocol !== undefined) {
        execProtocol = String(cfg.execution.protocol);
      }
      if (cfg.execution.timeout_secs !== undefined) {
        execTimeoutSecs = Number(cfg.execution.timeout_secs);
        if (dockTimeoutInput) dockTimeoutInput.value = String(execTimeoutSecs);
      } else if (cfg.execution.timeoutSecs !== undefined) {
        execTimeoutSecs = Number(cfg.execution.timeoutSecs);
        if (dockTimeoutInput) dockTimeoutInput.value = String(execTimeoutSecs);
      }
      if (cfg.execution.pocket_format !== undefined && dockPocketFormatSelect) {
        dockPocketFormatSelect.value = String(cfg.execution.pocket_format);
      }
    }

    if (cfg.affinity !== undefined) {
      affinityPanel.setAffinityConfig(cfg.affinity);
    }

    syncDockProfileAndPipeline();
  }

  function renderPoseBreakdown(pose) {
    if (!dockPoseBreakdown) return;
    if (!pose) {
      dockPoseBreakdown.innerHTML = '';
      return;
    }
    const pills = [];
    if (pose.crystal_rmsd_angstrom != null && Number.isFinite(Number(pose.crystal_rmsd_angstrom))) {
      const cryVal = Number(pose.crystal_rmsd_angstrom);
      const rawNote =
        pose.crystal_rmsd_raw_angstrom != null && Number.isFinite(Number(pose.crystal_rmsd_raw_angstrom))
          ? ` (1:1 ${Number(pose.crystal_rmsd_raw_angstrom).toFixed(2)} Å)`
          : '';
      pills.push(
        `<span class="kite-breakdown-pill" title="Heavy-atom symmetry-corrected RMSD vs crystal ligand${escapeHtml(rawNote)}"><span>Crystal RMSD</span>${cryVal.toFixed(2)} Å</span>`
      );
    }
    if (Array.isArray(pose.model_scores) && pose.model_scores.length === 3) {
      const modelNames = ['dense_1_3', 'PT_KD_3', 'crossdock_KD_4'];
      pose.model_scores.forEach((sc, idx) => {
        const pk = Array.isArray(pose.model_affinities_pk) ? pose.model_affinities_pk[idx] : null;
        const pkStr = pk != null && Number.isFinite(Number(pk)) ? ` / pK ${Number(pk).toFixed(2)}` : '';
        pills.push(
          `<span class="kite-breakdown-pill"><span>${modelNames[idx]}</span>${Number(sc).toFixed(3)}${pkStr}</span>`
        );
      });
    }
    if (pose.native_score != null && Number.isFinite(Number(pose.native_score))) {
      pills.push(`<span class="kite-breakdown-pill"><span>Native</span>${Number(pose.native_score).toFixed(2)} kcal</span>`);
    }
    if (pose.ligand_efficiency != null && Number.isFinite(Number(pose.ligand_efficiency))) {
      pills.push(`<span class="kite-breakdown-pill"><span>LE</span>${Number(pose.ligand_efficiency).toFixed(2)}</span>`);
    }
    if (pose.boltz2_affinity && typeof pose.boltz2_affinity === 'object') {
      const b2 = pose.boltz2_affinity;
      if (b2.est_pk != null && Number.isFinite(Number(b2.est_pk))) {
        pills.push(`<span class="kite-breakdown-pill"><span>Boltz-2 pK</span>${Number(b2.est_pk).toFixed(3)}</span>`);
      }
      if (b2.s_rank != null && Number.isFinite(Number(b2.s_rank))) {
        pills.push(`<span class="kite-breakdown-pill"><span>S_rank</span>${Number(b2.s_rank).toFixed(3)}</span>`);
      }
      if (b2.p_bind != null && Number.isFinite(Number(b2.p_bind))) {
        pills.push(`<span class="kite-breakdown-pill"><span>P(bind)</span>${(Number(b2.p_bind) * 100).toFixed(1)}%</span>`);
      }
      if (b2.in_anchor_basin) {
        pills.push('<span class="kite-breakdown-pill"><span>Basin</span>2.0 Å Anchor</span>');
      }
    }
    if (pills.length === 0 && pose.breakdown) {
      const b = pose.breakdown;
      const fmt = (v) => (Number.isFinite(Number(v)) ? Number(v).toFixed(2) : '0.00');
      dockPoseBreakdown.innerHTML = `
        <span class="kite-breakdown-pill"><span>vdW</span>${fmt(b.vdw_kcal)}</span>
        <span class="kite-breakdown-pill"><span>H-B</span>${fmt(b.hbond_kcal)}</span>
        <span class="kite-breakdown-pill"><span>Hyd</span>${fmt(b.hydrophobic_kcal)}</span>
        <span class="kite-breakdown-pill"><span>Elec</span>${fmt(b.electrostatic_kcal)}</span>
        <span class="kite-breakdown-pill"><span>Met</span>${fmt(b.metal_kcal)}</span>
      `;
      return;
    }
    dockPoseBreakdown.innerHTML = pills.join('');
  }

  function renderDockProgressSteps() {
    if (!dockProgressSteps) return;
    dockProgressSteps.innerHTML = dockProgressStepsList
      .map(
        (step) => `
          <div class="kite-dock-progress-step ${step.done ? 'is-done' : 'is-active'}">
            <span>${step.done ? '&#10003;' : '&#9679;'} ${escapeHtml(step.stage)}</span>
            <span class="kite-mono-meta">${escapeHtml(step.elapsedSec)}</span>
          </div>`
      )
      .join('');
  }

  function renderDockingArtifactsBar(artifacts) {
    if (!dockArtifactsBar) return;
    if (!artifacts || typeof artifacts !== 'object') {
      dockArtifactsBar.innerHTML = '';
      return;
    }
    const entries = [
      { key: 'poses_sdf', label: 'poses.sdf', filename: 'poses.sdf', mime: 'chemical/x-mdl-sdfile' },
      { key: 'poses_pdbqt', label: 'poses.pdbqt', filename: 'poses.pdbqt', mime: 'text/plain' },
      { key: 'results_csv', label: 'results.csv', filename: 'results.csv', mime: 'text/csv' },
      { key: 'results_txt', label: 'results.txt', filename: 'results.txt', mime: 'text/plain' },
      { key: 'complex_top1_pdb', label: 'complex_top1.pdb', filename: 'complex_top1.pdb', mime: 'chemical/x-pdb' },
      { key: 'run_json', label: 'run.json', filename: 'run.json', mime: 'application/json' },
      {
        key: 'pocket_text',
        label: String(artifacts.pocket_text || '').trim().startsWith('{') ? 'box.json' : 'config.txt',
        filename: String(artifacts.pocket_text || '').trim().startsWith('{') ? 'box.json' : 'config.txt',
        mime: String(artifacts.pocket_text || '').trim().startsWith('{') ? 'application/json' : 'text/plain',
      },
      { key: 'citations_txt', label: 'CITATIONS.txt', filename: 'CITATIONS.txt', mime: 'text/plain' },
    ].filter((it) => typeof artifacts[it.key] === 'string' && artifacts[it.key].length > 0);

    if (!entries.length) {
      dockArtifactsBar.innerHTML = '';
      return;
    }

    dockArtifactsBar.innerHTML = entries
      .map(
        (it) =>
          `<button class="kite-artifact-pill" type="button" data-artifact-key="${it.key}">${escapeHtml(it.label)}</button>`
      )
      .join('');

    dockArtifactsBar.querySelectorAll('[data-artifact-key]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const meta = entries.find((e) => e.key === btn.dataset.artifactKey);
        if (!meta) return;
        const content = artifacts[meta.key];
        onDownloadArtifact?.({ filename: meta.filename, mimeType: meta.mime, content });
        if (!onDownloadArtifact) {
          triggerTextDownload(meta.filename, meta.mime, content);
        }
      });
    });
  }

  function isRedockingActiveState() {
    const activePose = currentPoses.find((p) => p.pose_id === selectedPoseId) || currentPoses[0] || null;
    return Boolean(
      lastDockingResult &&
        !lastDockingResult.ligand_id &&
        activePose &&
        (lastDockingResult.is_redocking || activePose.crystal_rmsd_angstrom != null)
    );
  }

  function syncRedockingDisplay() {
    const activePose = currentPoses.find((p) => p.pose_id === selectedPoseId) || currentPoses[0] || null;
    const isRedocking = isRedockingActiveState();
    const crystalComp = sceneAppearanceState.components?.crystalLigand || {};
    const ligComp = sceneAppearanceState.components?.ligand || {};
    const crystColor = crystalComp.color || '#d97706';
    const rawLigColor = ligComp.color || '#d97706';
    const poseColor =
      isRedocking && rawLigColor.toLowerCase() === '#d97706' ? '#10b981' : rawLigColor;
    const isCrystalVis = Boolean(crystalComp.visible && crystalOverlayVisible);
    const isLigVis = Boolean(ligComp.visible);
    const crystalResName = lastDockingResult?.crystal_ligand_res
      ? String(lastDockingResult.crystal_ligand_res)
      : 'Ref';

    const analyzePoseBadge = mount.querySelector('#analyze-pose-badge');
    if (analyzePoseBadge) {
      if (activePose) {
        const topMetric =
          activePose.cnn_score != null
            ? `CNN ${Number(activePose.cnn_score).toFixed(3)}`
            : `${Number(activePose.affinity_kcal ?? 0).toFixed(2)} kcal/mol`;
        const rmsdSuffix =
          activePose.crystal_rmsd_angstrom != null &&
          Number.isFinite(Number(activePose.crystal_rmsd_angstrom))
            ? ` · RMSD ${Number(activePose.crystal_rmsd_angstrom).toFixed(2)} Å`
            : '';
        analyzePoseBadge.textContent = `Pose #${activePose.pose_id} (${topMetric}${rmsdSuffix})`;
      } else {
        analyzePoseBadge.textContent = 'Crystal Pose';
      }
    }

    for (const btn of [btnToggleCrystalOverlay, btnAnalyzeCrystalOverlay]) {
      if (!btn) continue;
      btn.classList.toggle('active', isCrystalVis);
      btn.setAttribute('aria-pressed', isCrystalVis ? 'true' : 'false');
    }

    if (analyzeLigandTargetBar) {
      analyzeLigandTargetBar.style.display = isRedocking ? 'flex' : 'none';
    }
    if (btnAnalyzeTargetPose) {
      btnAnalyzeTargetPose.textContent = activePose ? `Redocked #${activePose.pose_id}` : 'Redocked';
      const isPoseAct = analyzeLigandTarget !== 'crystal';
      btnAnalyzeTargetPose.classList.toggle('active', isPoseAct);
      btnAnalyzeTargetPose.setAttribute('aria-pressed', isPoseAct ? 'true' : 'false');
    }
    if (btnAnalyzeTargetCrystal) {
      btnAnalyzeTargetCrystal.textContent = `Crystal ${crystalResName}`;
      const isCrystAct = analyzeLigandTarget === 'crystal';
      btnAnalyzeTargetCrystal.classList.toggle('active', isCrystAct);
      btnAnalyzeTargetCrystal.setAttribute('aria-pressed', isCrystAct ? 'true' : 'false');
    }
    if (repLigandBtn) {
      repLigandBtn.textContent = isRedocking ? 'Redocked Ligand' : 'Ligand';
    }
    if (repCrystalLigandBtn) {
      repCrystalLigandBtn.style.display = isRedocking ? 'inline-flex' : 'none';
      repCrystalLigandBtn.classList.toggle('active', isCrystalVis);
      repCrystalLigandBtn.setAttribute('aria-pressed', isCrystalVis ? 'true' : 'false');
    }
    if (analyzeLigandStyleLabel) {
      analyzeLigandStyleLabel.textContent = isRedocking ? 'Redocked Ligand' : 'Ligand Style';
    }
    if (analyzeCrystalAppearance) {
      analyzeCrystalAppearance.style.display = isRedocking ? 'block' : 'none';
    }
    const tab3LigName = mount.querySelector('[data-comp-row="ligand"] .kite-comp-name');
    if (tab3LigName) {
      tab3LigName.textContent = isRedocking ? 'Redocked Ligand' : 'Ligand';
    }

    if (dockCrystalColor) dockCrystalColor.value = crystColor;
    if (dockPoseColor) dockPoseColor.value = poseColor;

    if (dockRedockBar) {
      if (isRedocking) {
        dockRedockBar.style.display = 'flex';
        const crystalRes = lastDockingResult?.crystal_ligand_res
          ? `Crystal ${lastDockingResult.crystal_ligand_res}`
          : 'Crystal Ref';
        if (dockRedockCrystalLabel) dockRedockCrystalLabel.textContent = crystalRes;
        if (dockRedockPoseLabel) dockRedockPoseLabel.textContent = `Redocked #${activePose.pose_id}`;
        if (btnAnalyzeCrystalOverlay) btnAnalyzeCrystalOverlay.style.display = 'inline-flex';
        if (dockRedockRmsdBadge) {
          const sym = activePose.crystal_rmsd_angstrom;
          if (sym != null && Number.isFinite(Number(sym))) {
            const val = Number(sym);
            dockRedockRmsdBadge.textContent = `RMSD ${val.toFixed(2)} Å`;
            dockRedockRmsdBadge.className = `kite-badge ${
              val <= 2.0 ? 'ok' : val <= 3.0 ? 'accent' : 'warn'
            }`;
            const rawPart =
              activePose.crystal_rmsd_raw_angstrom != null &&
              Number.isFinite(Number(activePose.crystal_rmsd_raw_angstrom))
                ? ` · 1:1 atom-order RMSD: ${Number(activePose.crystal_rmsd_raw_angstrom).toFixed(3)} Å`
                : '';
            const bestPart =
              lastDockingResult?.best_crystal_rmsd_angstrom != null &&
              Number.isFinite(Number(lastDockingResult.best_crystal_rmsd_angstrom))
                ? ` · Best pose: ${Number(lastDockingResult.best_crystal_rmsd_angstrom).toFixed(3)} Å`
                : '';
            dockRedockRmsdBadge.title = `Symmetry-corrected crystal RMSD: ${val.toFixed(3)} Å${rawPart}${bestPart}`;
          } else {
            dockRedockRmsdBadge.textContent = 'RMSD —';
            dockRedockRmsdBadge.className = 'kite-badge';
            dockRedockRmsdBadge.title = '';
          }
        }
      } else {
        dockRedockBar.style.display = 'none';
        if (btnAnalyzeCrystalOverlay) btnAnalyzeCrystalOverlay.style.display = 'none';
      }
    }

    if (molstarLegendEl) {
      if (isRedocking) {
        const cRes = lastDockingResult?.crystal_ligand_res
          ? ` ${escapeHtml(lastDockingResult.crystal_ligand_res)}`
          : '';
        const rItem =
          (isCrystalVis || isLigVis) &&
          activePose.crystal_rmsd_angstrom != null &&
          Number.isFinite(Number(activePose.crystal_rmsd_angstrom))
            ? `<span>RMSD ${Number(activePose.crystal_rmsd_angstrom).toFixed(2)} Å</span>`
            : '';
        molstarLegendEl.innerHTML = [
          '<span><i class="kite-legend-dot" style="background:#0f766e;"></i>Chain A</span>',
          '<span><i class="kite-legend-dot" style="background:#c28b4e;"></i>Chain B</span>',
          isCrystalVis
            ? `<span><i class="kite-legend-dot" style="background:${escapeHtml(crystColor)};"></i>Crystal${cRes}</span>`
            : '',
          isLigVis
            ? `<span><i class="kite-legend-dot" style="background:${escapeHtml(poseColor)};"></i>Redocked #${activePose.pose_id}</span>`
            : '',
          rItem,
          '<span><i class="kite-legend-dot" style="background:#0284c7;"></i>Grid Box</span>',
        ]
          .filter(Boolean)
          .join('');
      } else {
        const ligDot = rawLigColor.toLowerCase() === '#d97706' ? '#0b63ce' : rawLigColor;
        molstarLegendEl.innerHTML = [
          '<span><i class="kite-legend-dot" style="background:#0f766e;"></i>Chain A</span>',
          '<span><i class="kite-legend-dot" style="background:#c28b4e;"></i>Chain B</span>',
          isLigVis
            ? `<span><i class="kite-legend-dot" style="background:${escapeHtml(ligDot)};"></i>Ligand</span>`
            : '',
          '<span><i class="kite-legend-dot" style="background:#0284c7;"></i>Grid Box</span>',
        ]
          .filter(Boolean)
          .join('');
      }
    }
  }

  function renderDockingTable() {
    const tbody = mount.querySelector('#dock-poses-tbody');
    const countBadge = mount.querySelector('#dock-poses-badge');
    const hybridExtra = Number(lastDockingResult?.hybrid_extra_pose_count ?? 0);
    const appendedCount = currentPoses.filter((p) => p?.origin === 'appended_hybrid_candidate').length;
    const primaryCount = appendedCount > 0 ? Math.max(0, currentPoses.length - appendedCount) : currentPoses.length;
    const extraAnchors = appendedCount > 0 ? appendedCount : hybridExtra;
    countBadge.textContent =
      extraAnchors > 0
        ? `${primaryCount} poses + ${extraAnchors} hybrid anchor`
        : `${currentPoses.length} poses`;
    countBadge.className = `kite-badge ${currentPoses.length > 0 ? 'ok' : ''}`;

    const hasCrystalRmsdCol = currentPoses.some(
      (p) => p.crystal_rmsd_angstrom != null && Number.isFinite(Number(p.crystal_rmsd_angstrom))
    );
    if (dockRmsdTh) {
      dockRmsdTh.title = hasCrystalRmsdCol
        ? 'Heavy-atom symmetry-corrected RMSD vs. bound crystal reference pose (Å)'
        : 'RMSD lower-bound relative to top-ranked Pose #1 (Å)';
    }

    if (!currentPoses.length) {
      tbody.innerHTML =
        '<tr><td colspan="7" class="kite-empty-row">Run KITE Apex Docking to generate ranked binding poses.</td></tr>';
      renderPoseBreakdown(null);
      syncRedockingDisplay();
      return;
    }

    tbody.innerHTML = currentPoses
      .map((p) => {
        const isActive = p.pose_id === selectedPoseId;
        const srcBadge = formatSourceEngineBadge(p.source_engine);
        const cnnScore =
          p.cnn_score != null && Number.isFinite(Number(p.cnn_score))
            ? Number(p.cnn_score).toFixed(3)
            : '—';
        const cnnPk =
          p.cnn_affinity_pk != null && Number.isFinite(Number(p.cnn_affinity_pk))
            ? Number(p.cnn_affinity_pk).toFixed(2)
            : '—';
        const natScore =
          p.native_score != null && Number.isFinite(Number(p.native_score))
            ? Number(p.native_score).toFixed(2)
            : p.affinity_kcal != null
              ? Number(p.affinity_kcal).toFixed(2)
              : '—';
        const hasCry =
          p.crystal_rmsd_angstrom != null && Number.isFinite(Number(p.crystal_rmsd_angstrom));
        const rmsd = hasCry
          ? `${Number(p.crystal_rmsd_angstrom).toFixed(2)} Å`
          : `${Number(p.rmsd_lb || 0).toFixed(2)}`;
        const rmsdCls = hasCry && Number(p.crystal_rmsd_angstrom) <= 2.0 ? 'num kite-rmsd-ok' : 'num';
        const rmsdTitle = hasCry
          ? ` title="Crystal RMSD (sym): ${Number(p.crystal_rmsd_angstrom).toFixed(3)} Å${p.crystal_rmsd_raw_angstrom != null ? ` · raw 1:1: ${Number(p.crystal_rmsd_raw_angstrom).toFixed(3)} Å` : ''}"`
          : '';
        return `
          <tr data-pose-id="${p.pose_id}" class="${isActive ? 'active' : ''}">
            <td>#${p.pose_id}</td>
            <td><span class="kite-src-pill" title="${escapeHtml(p.source_engine || '')}">${escapeHtml(srcBadge)}</span></td>
            <td class="num kite-affinity-val">${cnnScore}</td>
            <td class="num">${cnnPk}</td>
            <td class="num">${natScore}</td>
            <td class="${rmsdCls}"${rmsdTitle}>${rmsd}</td>
            <td class="num">${p.hbond_count ?? 0}</td>
          </tr>
        `;
      })
      .join('');

    const activePose = currentPoses.find((p) => p.pose_id === selectedPoseId) || currentPoses[0];
    renderPoseBreakdown(activePose);
    syncRedockingDisplay();

    tbody.querySelectorAll('tr[data-pose-id]').forEach((row) => {
      row.addEventListener('click', () => {
        const poseId = parseInt(row.dataset.poseId, 10);
        const pose = currentPoses.find((p) => p.pose_id === poseId);
        if (pose) {
          selectedPoseId = poseId;
          renderDockingTable();
          onSelectPose?.(pose);
        }
      });
    });
  }

  function renderInteractionsTable() {
    const tbody = mount.querySelector('#interactions-tbody');
    const countBadge = mount.querySelector('#interactions-count-badge');

    const filtered = allInteractions.filter((row) => {
      if (interactionFilter === 'ALL') return true;
      return normalizeInteractionKind(row.kind).key === interactionFilter;
    });

    countBadge.textContent = `${filtered.length} / ${allInteractions.length} contacts`;
    countBadge.className = `kite-badge ${allInteractions.length > 0 ? 'ok' : ''}`;

    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="4" class="kite-empty-row">${
        allInteractions.length === 0
          ? 'No non-covalent interactions detected within cutoffs.'
          : 'No contacts match the selected filter.'
      }</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((row, idx) => {
        const meta = normalizeInteractionKind(row.kind);
        const resLabel = `${row.chain}:${row.res_name}${row.res_seq}`;
        const atomsLabel = `${row.protein_atom}–${row.ligand_atom}`;
        const dist = Number(row.distance_angstrom).toFixed(2);
        const isActive = idx === selectedInteractionIdx;
        return `
          <tr data-iidx="${idx}" class="${isActive ? 'active' : ''}">
            <td><span class="kite-kind-pill ${meta.cls}">${escapeHtml(meta.label)}</span></td>
            <td>${escapeHtml(resLabel)}</td>
            <td>${escapeHtml(atomsLabel)}</td>
            <td class="num">${dist}</td>
          </tr>
        `;
      })
      .join('');

    tbody.querySelectorAll('tr[data-iidx]').forEach((tr) => {
      tr.addEventListener('click', () => {
        const idx = parseInt(tr.dataset.iidx, 10);
        selectedInteractionIdx = idx;
        renderInteractionsTable();
        const item = filtered[idx];
        if (item) {
          const rk = normalizeResidueKey(`${item.chain}:${item.res_seq}`);
          if (rk) {
            if (!selectedResiduesSet.has(rk)) {
              const next = multiSelectMode ? [...selectedResiduesList, rk] : [rk];
              applySelectedResiduesList(next, { emit: true });
            }
            lastClickedSeqKey = rk;
          }
          onFocusInteraction?.(item);
        }
      });
    });
  }

  function getSelectedLibraryIds() {
    return ligandLibraryItems
      .filter((item) => selectedLigandIds.has(item.ligand_id))
      .map((item) => item.ligand_id);
  }

  function syncRunDockingButtonLabel() {
    if (!btnRunDocking) return;
    if (dockingBusy) {
      btnRunDocking.disabled = true;
      btnRunDocking.textContent = dockBusyRunLabel(dockPipeline);
      return;
    }
    const selCount = getSelectedLibraryIds().length;
    if (batchBusy && dockTargetLigandId === TARGET_SELECTED_LIBRARY_BATCH) {
      btnRunDocking.disabled = true;
      btnRunDocking.textContent = `Screening (${selCount} ligands)...`;
      return;
    }
    btnRunDocking.disabled = false;
    if (dockTargetLigandId === TARGET_SELECTED_LIBRARY_BATCH && selCount > 1) {
      btnRunDocking.textContent = `${dockIdleRunLabel(dockPipeline)} (${selCount} ligands)`;
    } else {
      btnRunDocking.textContent = dockIdleRunLabel(dockPipeline);
    }
  }

  function syncDockLigandSelector() {
    const selectedIds = getSelectedLibraryIds();
    if (dockLigandSelect) {
      const prevTarget = dockTargetLigandId || dockLigandSelect.value || '';
      const hasPrevSingle =
        Boolean(prevTarget) &&
        prevTarget !== TARGET_SELECTED_LIBRARY_BATCH &&
        ligandLibraryItems.some((it) => it.ligand_id === prevTarget);

      let nextTarget = null;
      if (hasPrevSingle) {
        nextTarget = prevTarget;
      } else if (prevTarget === TARGET_SELECTED_LIBRARY_BATCH) {
        if (selectedIds.length > 1) {
          nextTarget = TARGET_SELECTED_LIBRARY_BATCH;
        } else if (selectedIds.length === 1) {
          nextTarget = selectedIds[0];
        } else if (!activeReceptorHasCrystalLigand && ligandLibraryItems.length > 0) {
          nextTarget = ligandLibraryItems[0].ligand_id;
        }
      } else if (!activeReceptorHasCrystalLigand && ligandLibraryItems.length > 0) {
        if (selectedIds.length > 1) {
          nextTarget = TARGET_SELECTED_LIBRARY_BATCH;
        } else if (selectedIds.length === 1) {
          nextTarget = selectedIds[0];
        } else {
          nextTarget = ligandLibraryItems[0].ligand_id;
        }
      }

      const crystalLabel = activeReceptorHasCrystalLigand
        ? 'Bound Crystal Ligand'
        : 'Bound Crystal Ligand (None in receptor)';
      const optionsHtml = [`<option value="">${crystalLabel}</option>`];
      if (selectedIds.length > 1) {
        optionsHtml.push(
          `<option value="${TARGET_SELECTED_LIBRARY_BATCH}" ${
            nextTarget === TARGET_SELECTED_LIBRARY_BATCH ? 'selected' : ''
          }>Selected Library (${selectedIds.length} ligands · Batch)</option>`
        );
      }
      for (const it of ligandLibraryItems) {
        optionsHtml.push(
          `<option value="${escapeHtml(it.ligand_id)}" ${
            it.ligand_id === nextTarget ? 'selected' : ''
          }>${escapeHtml(it.name || it.ligand_id)} (${escapeHtml(String(it.format || 'sdf').toUpperCase())})</option>`
        );
      }
      dockLigandSelect.innerHTML = optionsHtml.join('');
      dockTargetLigandId = nextTarget;
      dockLigandSelect.value = dockTargetLigandId || '';
    }
    syncRunDockingButtonLabel();
  }

  function updateBatchActionButtons() {
    const selectedCount = getSelectedLibraryIds().length;
    btnRunBatch.textContent = batchBusy ? 'Screening...' : `Screen Library (${selectedCount})`;
    btnRunBatch.disabled = batchBusy || selectedCount === 0;
    btnCancelBatch.disabled = !batchBusy;
    const hasReport = Boolean(currentBatchReport && currentBatchReport.batch_id);
    btnExportCsv.disabled = !hasReport;
    if (btnExportAffinityCsv) btnExportAffinityCsv.disabled = !hasReport;
    btnExportXlsx.disabled = !hasReport;
    if (btnBatchRescoreTop) btnBatchRescoreTop.disabled = batchBusy || !hasReport;
    syncDockLigandSelector();
    syncMultiTargetLigandOverrides();
    renderMultiTargetsTable();
    renderMultiTargetLigandPicker();
    campaignWizard?.refresh?.();
  }

  function renderLigandLibrary() {
    const tbody = mount.querySelector('#ligand-lib-tbody');
    ligandLibBadge.textContent = `${ligandLibraryItems.length} ${
      ligandLibraryItems.length === 1 ? 'ligand' : 'ligands'
    }`;
    ligandLibBadge.className = `kite-badge ${ligandLibraryItems.length > 0 ? 'accent' : ''}`;
    if (dockModeBatchPill) {
      dockModeBatchPill.textContent = String(ligandLibraryItems.length);
      dockModeBatchPill.classList.toggle('has-items', ligandLibraryItems.length > 0);
    }
    btnClearLigands.disabled = ligandLibraryItems.length === 0;

    if (!ligandLibraryItems.length) {
      ligandSelectAll.checked = false;
      tbody.innerHTML =
        '<tr><td colspan="6" class="kite-empty-row">Add .sdf or .mol2 ligands for batch virtual screening.</td></tr>';
      updateBatchActionButtons();
      return;
    }

    const allChecked = ligandLibraryItems.every((item) => selectedLigandIds.has(item.ligand_id));
    ligandSelectAll.checked = allChecked;

    tbody.innerHTML = ligandLibraryItems
      .map((item) => {
        const lid = item.ligand_id;
        const isChecked = selectedLigandIds.has(lid);
        const fmt = String(item.format || 'sdf').toUpperCase();
        const mw = Number(item.molecular_weight || 0).toFixed(1);
        return `
          <tr data-ligand-id="${escapeHtml(lid)}">
            <td class="chk"><input type="checkbox" data-ligand-select="${escapeHtml(lid)}" ${isChecked ? 'checked' : ''} /></td>
            <td title="${escapeHtml(item.source_file || lid)}">${escapeHtml(item.name || lid)}</td>
            <td><span class="kite-src-pill">${escapeHtml(fmt)}</span></td>
            <td class="num">${Number(item.heavy_atom_count || 0)}/${Number(item.rotatable_bonds || 0)}</td>
            <td class="num">${mw}</td>
            <td class="num"><button class="kite-icon-btn" type="button" data-ligand-remove="${escapeHtml(lid)}" title="Remove ligand">&times;</button></td>
          </tr>
        `;
      })
      .join('');

    tbody.querySelectorAll('[data-ligand-select]').forEach((cb) => {
      cb.addEventListener('change', () => {
        const lid = cb.dataset.ligandSelect;
        if (cb.checked) selectedLigandIds.add(lid);
        else selectedLigandIds.delete(lid);
        ligandSelectAll.checked =
          ligandLibraryItems.length > 0 &&
          ligandLibraryItems.every((it) => selectedLigandIds.has(it.ligand_id));
        updateBatchActionButtons();
      });
    });

    tbody.querySelectorAll('[data-ligand-remove]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        ev?.stopPropagation?.();
        const lid = btn.dataset.ligandRemove;
        onRemoveLigand?.(lid);
      });
    });

    updateBatchActionButtons();
  }

  function renderBatchResultsTable() {
    const tbody = mount.querySelector('#batch-results-tbody');
    const results = Array.isArray(currentBatchReport?.results) ? currentBatchReport.results : [];
    updateBatchActionButtons();

    if (!results.length) {
      tbody.innerHTML =
        '<tr><td colspan="6" class="kite-empty-row">No batch screening results yet.</td></tr>';
      return;
    }

    tbody.innerHTML = results
      .map((row) => {
        const isActive = row.ligand_id === selectedBatchLigandId;
        const cnn =
          row.best_cnn_score != null && Number.isFinite(Number(row.best_cnn_score))
            ? Number(row.best_cnn_score).toFixed(3)
            : '—';
        const pk =
          row.best_cnn_affinity_pk != null && Number.isFinite(Number(row.best_cnn_affinity_pk))
            ? Number(row.best_cnn_affinity_pk).toFixed(2)
            : '—';
        const aff =
          row.best_affinity_kcal != null
            ? Number(row.best_affinity_kcal).toFixed(2)
            : row.status === 'failed'
              ? 'ERR'
              : '—';
        const src = formatSourceEngineBadge(row.best_source_engine);
        const b2Badge =
          row.boltz2_hybrid_pk != null && Number.isFinite(Number(row.boltz2_hybrid_pk))
            ? ` <span class="kite-src-pill" title="Boltz-2 Hybrid pK">B2 ${Number(row.boltz2_hybrid_pk).toFixed(2)}</span>`
            : '';
        return `
          <tr data-batch-ligand-id="${escapeHtml(row.ligand_id)}" class="${isActive ? 'active' : ''}">
            <td>#${row.rank}${row.boltz2_affinity_rank != null ? `/${row.boltz2_affinity_rank}` : ''}</td>
            <td title="${escapeHtml(row.source_file || row.ligand_id)}">${escapeHtml(row.ligand_name || row.ligand_id)}${b2Badge}</td>
            <td class="num">${cnn}</td>
            <td class="num">${pk}</td>
            <td class="num kite-affinity-val">${aff}</td>
            <td><span class="kite-src-pill">${escapeHtml(src)}</span></td>
          </tr>
        `;
      })
      .join('');

    tbody.querySelectorAll('tr[data-batch-ligand-id]').forEach((tr) => {
      tr.addEventListener('click', () => {
        const lid = tr.dataset.batchLigandId;
        const row = results.find((r) => r.ligand_id === lid);
        if (row) {
          selectedBatchLigandId = lid;
          renderBatchResultsTable();
          onSelectBatchLigand?.(row);
        }
      });
    });
  }

  function applyBatchScreeningMode(mode) {
    batchScreeningMode = mode === 'multi' ? 'multi' : 'single';
    const isMulti = batchScreeningMode === 'multi';
    if (isMulti && dockWorkflowMode !== 'batch' && !isWebEdition) {
      applyDockWorkflowMode('batch');
    }
    if (btnBatchModeSingle) {
      btnBatchModeSingle.classList.toggle('active', !isMulti);
      btnBatchModeSingle.setAttribute('aria-selected', !isMulti ? 'true' : 'false');
    }
    if (btnBatchModeMulti) {
      btnBatchModeMulti.classList.toggle('active', isMulti);
      btnBatchModeMulti.setAttribute('aria-selected', isMulti ? 'true' : 'false');
    }
    if (batchSinglePane) batchSinglePane.style.display = isMulti ? 'none' : '';
    if (batchMultiPane) batchMultiPane.style.display = isMulti ? '' : 'none';
    if (isMulti) {
      syncMultiTargetInventory();
      renderMultiTargetsTable();
      renderMultiMatrixTable();
    }
  }

  function getVisibleMultiTargets() {
    return complexInventoryState.filter((c) => multiPoolTargetIds.has(c.id));
  }

  function syncMultiTargetInventory() {
    const validIds = new Set(complexInventoryState.map((c) => c.id));
    for (const id of Array.from(multiPoolTargetIds)) {
      if (!validIds.has(id)) multiPoolTargetIds.delete(id);
    }
    for (const id of Array.from(multiSelectedTargetIds)) {
      if (!validIds.has(id) || !multiPoolTargetIds.has(id)) multiSelectedTargetIds.delete(id);
    }
    for (const id of Array.from(knownComplexTargetIds)) {
      if (!validIds.has(id)) knownComplexTargetIds.delete(id);
    }
    for (const id of Array.from(dismissedMultiTargetIds)) {
      if (!validIds.has(id)) dismissedMultiTargetIds.delete(id);
    }
    for (const c of complexInventoryState) {
      if (!knownComplexTargetIds.has(c.id)) {
        knownComplexTargetIds.add(c.id);
        if (!BUILTIN_EXAMPLE_COMPLEX_IDS.has(c.id) && !dismissedMultiTargetIds.has(c.id)) {
          multiPoolTargetIds.add(c.id);
          multiSelectedTargetIds.add(c.id);
        }
      }
      if (!multiTargetBoxModes.has(c.id)) {
        const saved = multiTargetBoxSummaryMap.get(c.id);
        multiTargetBoxModes.set(c.id, saved?.box_mode || 'auto');
      }
    }
  }

  function syncMultiTargetLigandOverrides() {
    const validLigandIds = new Set(ligandLibraryItems.map((it) => it.ligand_id));
    for (const [cid, set] of Array.from(multiTargetLigandOverrides.entries())) {
      if (!multiPoolTargetIds.has(cid)) {
        multiTargetLigandOverrides.delete(cid);
        continue;
      }
      for (const lid of Array.from(set)) {
        if (!validLigandIds.has(lid)) set.delete(lid);
      }
    }
    if (activeMultiLigandPickerComplexId && !multiPoolTargetIds.has(activeMultiLigandPickerComplexId)) {
      activeMultiLigandPickerComplexId = null;
    }
  }

  function getEffectiveLigandIdsForTarget(complexId) {
    const customSet = multiTargetLigandOverrides.get(complexId);
    if (customSet) {
      return ligandLibraryItems
        .filter((it) => customSet.has(it.ligand_id))
        .map((it) => it.ligand_id);
    }
    return getSelectedLibraryIds();
  }

  function buildMultiTargetSpec(complexId) {
    const mode = multiTargetBoxModes.get(complexId) || 'auto';
    const saved = multiTargetBoxSummaryMap.get(complexId) || null;
    const customSet = multiTargetLigandOverrides.get(complexId);
    const spec = {
      complex_id: complexId,
      box_mode: mode,
      grid_box:
        mode === 'custom' && saved && Array.isArray(saved.center) && Array.isArray(saved.size)
          ? {
              center: [...saved.center],
              size: [...saved.size],
              padding_angstrom: Number(saved.padding_angstrom ?? 4.0),
            }
          : null,
    };
    if (customSet) {
      spec.ligand_ids = ligandLibraryItems
        .filter((it) => customSet.has(it.ligand_id))
        .map((it) => it.ligand_id);
    }
    return spec;
  }

  function getMultiProteinTargetsSelection() {
    syncMultiTargetInventory();
    syncMultiTargetLigandOverrides();
    return getVisibleMultiTargets()
      .filter((c) => multiSelectedTargetIds.has(c.id))
      .map((c) => buildMultiTargetSpec(c.id));
  }

  function updateMultiBatchActionButtons() {
    if (!btnRunMultiBatch) return;
    const visible = getVisibleMultiTargets();
    const checkedTargets = visible.filter((c) => multiSelectedTargetIds.has(c.id));
    const nTargets = checkedTargets.length;
    const nSharedLigands = getSelectedLibraryIds().length;
    let hasCustom = false;
    let totalPairs = 0;
    let anyEmptyTarget = false;
    for (const c of checkedTargets) {
      if (multiTargetLigandOverrides.has(c.id)) hasCustom = true;
      const cnt = getEffectiveLigandIdsForTarget(c.id).length;
      totalPairs += cnt;
      if (cnt === 0) anyEmptyTarget = true;
    }
    if (multiTargetCountBadge) {
      multiTargetCountBadge.textContent = `${nTargets} ${nTargets === 1 ? 'protein' : 'proteins'}`;
      multiTargetCountBadge.className = `kite-badge ${nTargets >= 2 ? 'accent' : ''}`;
    }
    if (btnMultiClearReceptors) {
      btnMultiClearReceptors.disabled = multiBatchBusy || visible.length === 0;
    }
    btnRunMultiBatch.textContent = multiBatchBusy
      ? 'Screening Matrix...'
      : hasCustom
        ? `Screen Matrix (${nTargets} · ${totalPairs} ${totalPairs === 1 ? 'pair' : 'pairs'})`
        : `Screen Matrix (${nTargets}×${nSharedLigands})`;
    btnRunMultiBatch.disabled =
      multiBatchBusy || nTargets === 0 || totalPairs === 0 || anyEmptyTarget;
    if (btnCancelMultiBatch) btnCancelMultiBatch.disabled = !multiBatchBusy;
    const hasReport = Boolean(currentMultiProteinReport && currentMultiProteinReport.matrix_id);
    if (btnExportMultiCsv) btnExportMultiCsv.disabled = !hasReport;
    if (btnExportMultiXlsx) btnExportMultiXlsx.disabled = !hasReport;
    if (btnExportMultiBundle) btnExportMultiBundle.disabled = !hasReport || multiBatchBusy;
    if (multiTargetsTbody) {
      multiTargetsTbody.querySelectorAll('[data-multi-target-run]').forEach((btn) => {
        const cid = btn.dataset.multiTargetRun;
        const cnt = cid ? getEffectiveLigandIdsForTarget(cid).length : 0;
        btn.disabled = multiBatchBusy || cnt === 0;
      });
    }
  }

  function renderMultiTargetLigandPicker() {
    if (!multiTargetLigandPicker || !multiLigPickerList) return;
    syncMultiTargetLigandOverrides();
    const cid = activeMultiLigandPickerComplexId;
    if (!cid || !multiPoolTargetIds.has(cid)) {
      multiTargetLigandPicker.style.display = 'none';
      return;
    }
    multiTargetLigandPicker.style.display = '';
    const isCustom = multiTargetLigandOverrides.has(cid);
    const activeIds = new Set(getEffectiveLigandIdsForTarget(cid));
    if (multiLigPickerTitle) {
      multiLigPickerTitle.textContent = `Ligands · ${cid}`;
    }
    if (multiLigPickerBadge) {
      multiLigPickerBadge.textContent = isCustom
        ? `Custom (${activeIds.size}/${ligandLibraryItems.length})`
        : `Shared (${activeIds.size}/${ligandLibraryItems.length})`;
      multiLigPickerBadge.className = `kite-badge ${isCustom ? 'accent' : ''}`;
    }
    btnMultiLigModeShared?.classList.toggle('active', !isCustom);
    btnMultiLigModeCustom?.classList.toggle('active', isCustom);

    const q = multiLigandPickerFilter.trim().toLowerCase();
    const filtered = ligandLibraryItems.filter((it) => {
      if (!q) return true;
      return (
        String(it.name || '').toLowerCase().includes(q) ||
        String(it.ligand_id || '').toLowerCase().includes(q)
      );
    });
    if (!ligandLibraryItems.length) {
      multiLigPickerList.innerHTML =
        '<div class="kite-empty-row">Add .sdf / .mol2 ligands above to assign ligands per protein.</div>';
      return;
    }
    if (!filtered.length) {
      multiLigPickerList.innerHTML = '<div class="kite-empty-row">No matching ligands.</div>';
      return;
    }
    multiLigPickerList.innerHTML = filtered
      .map((it) => {
        const lid = it.ligand_id;
        const checked = activeIds.has(lid);
        return `
          <label class="kite-multi-lig-opt" title="${escapeHtml(it.source_file || lid)}">
            <input type="checkbox" data-multi-lig-item="${escapeHtml(lid)}" ${checked ? 'checked' : ''} />
            <span class="kite-multi-lig-opt-name">${escapeHtml(it.name || lid)}</span>
            <span class="kite-multi-lig-opt-meta">${Number(it.molecular_weight || 0).toFixed(0)} Da</span>
          </label>
        `;
      })
      .join('');

    multiLigPickerList.querySelectorAll('[data-multi-lig-item]').forEach((cb) => {
      cb.addEventListener('change', () => {
        const lid = cb.dataset.multiLigItem;
        if (!lid || !activeMultiLigandPickerComplexId) return;
        let set = multiTargetLigandOverrides.get(activeMultiLigandPickerComplexId);
        if (!set) {
          set = new Set(getSelectedLibraryIds());
          multiTargetLigandOverrides.set(activeMultiLigandPickerComplexId, set);
        }
        if (cb.checked) set.add(lid);
        else set.delete(lid);
        renderMultiTargetsTable();
        renderMultiTargetLigandPicker();
      });
    });
  }

  function formatTargetBoxSummary(id, mode) {
    const saved = multiTargetBoxSummaryMap.get(id);
    if (mode === 'blind') {
      return {
        label: 'Blind',
        cls: 'kite-multi-box-pill',
        title: 'Whole-receptor blind docking box',
      };
    }
    if (saved && Array.isArray(saved.size) && saved.size.length === 3) {
      const sz = saved.size.map((v) => Math.round(Number(v) || 0)).join('×');
      const ctr = Array.isArray(saved.center)
        ? saved.center.map((v) => Number(v).toFixed(1)).join(', ')
        : '0, 0, 0';
      return {
        label: `${sz} Å`,
        cls: `kite-multi-box-pill${mode === 'custom' ? ' custom' : ''}`,
        title: `Center (${ctr}) Å · Size (${sz}) Å`,
      };
    }
    return {
      label: mode === 'custom' ? 'Set Box' : 'Auto',
      cls: `kite-multi-box-pill${mode === 'custom' ? ' custom' : ''}`,
      title:
        mode === 'custom'
          ? 'Click Edit Box to adjust this receptor pocket in 3D'
          : 'Auto-box around crystal ligand (falls back to blind box for apo proteins)',
    };
  }

  function renderMultiTargetsTable() {
    if (!multiTargetsTbody) return;
    syncMultiTargetInventory();
    syncMultiTargetLigandOverrides();
    const visibleTargets = getVisibleMultiTargets();
    if (!visibleTargets.length) {
      if (multiTargetSelectAll) multiTargetSelectAll.checked = false;
      multiTargetsTbody.innerHTML =
        '<tr><td colspan="6" class="kite-empty-row">No target proteins added. Click + Add Proteins to load .pdb / .cif receptors.</td></tr>';
      renderMultiTargetLigandPicker();
      updateMultiBatchActionButtons();
      return;
    }

    if (multiTargetSelectAll) {
      multiTargetSelectAll.checked = visibleTargets.every((c) =>
        multiSelectedTargetIds.has(c.id)
      );
    }

    const totalLibCount = ligandLibraryItems.length;
    multiTargetsTbody.innerHTML = visibleTargets
      .map((c) => {
        const checked = multiSelectedTargetIds.has(c.id);
        const mode = multiTargetBoxModes.get(c.id) || 'auto';
        const isCurrent = c.id === activeReferenceComplexId;
        const boxInfo = formatTargetBoxSummary(c.id, mode);
        const isCustomLig = multiTargetLigandOverrides.has(c.id);
        const effLigIds = getEffectiveLigandIdsForTarget(c.id);
        const isPickerOpen = activeMultiLigandPickerComplexId === c.id;
        const ligLabel = isCustomLig
          ? `${effLigIds.length}/${totalLibCount}`
          : `All (${effLigIds.length})`;
        const ligTitle = isCustomLig
          ? `Custom ligand subset for ${c.id} (${effLigIds.length} selected) — click to edit`
          : `Using shared ligand library (${effLigIds.length} selected) — click to assign custom ligands for ${c.id}`;
        const runDisabled = multiBatchBusy || effLigIds.length === 0;
        return `
          <tr data-multi-target-row="${escapeHtml(c.id)}">
            <td class="chk"><input type="checkbox" data-multi-target-select="${escapeHtml(c.id)}" ${checked ? 'checked' : ''} /></td>
            <td title="${escapeHtml(c.title || c.id)}">
              <span class="kite-multi-target-id${isCurrent ? ' is-active' : ''}">${isCurrent ? '<span class="kite-multi-target-dot"></span>' : ''}${escapeHtml(c.id)}</span>
            </td>
            <td>
              <select class="kite-select-xs" data-multi-target-mode="${escapeHtml(c.id)}" aria-label="Pocket mode for ${escapeHtml(c.id)}">
                <option value="auto" ${mode === 'auto' ? 'selected' : ''}>Auto</option>
                <option value="custom" ${mode === 'custom' ? 'selected' : ''}>Custom</option>
                <option value="blind" ${mode === 'blind' ? 'selected' : ''}>Blind</option>
              </select>
            </td>
            <td><span class="${boxInfo.cls}" title="${escapeHtml(boxInfo.title)}">${escapeHtml(boxInfo.label)}</span></td>
            <td>
              <button type="button" class="kite-multi-lig-pill${isCustomLig ? ' custom' : ''}${isPickerOpen ? ' open' : ''}" data-multi-target-ligands="${escapeHtml(c.id)}" title="${escapeHtml(ligTitle)}">${escapeHtml(ligLabel)}</button>
            </td>
            <td class="num"><span class="kite-multi-row-actions"><button type="button" class="kite-btn sm" data-multi-target-edit="${escapeHtml(c.id)}" title="Open ${escapeHtml(c.id)} in 3D to edit its pocket box">Box</button><button type="button" class="kite-btn sm kite-multi-run-btn" data-multi-target-run="${escapeHtml(c.id)}" aria-label="Run only ${escapeHtml(c.id)}" title="Run screening on ONLY ${escapeHtml(c.id)} (${effLigIds.length} ligands)" ${runDisabled ? 'disabled' : ''}>▶</button><button type="button" class="kite-btn sm kite-multi-remove-btn" data-multi-target-remove="${escapeHtml(c.id)}" aria-label="Remove ${escapeHtml(c.id)}" title="Remove ${escapeHtml(c.id)} from matrix">×</button></span></td>
          </tr>
        `;
      })
      .join('');

    multiTargetsTbody.querySelectorAll('[data-multi-target-select]').forEach((cb) => {
      cb.addEventListener('change', () => {
        const cid = cb.dataset.multiTargetSelect;
        if (cb.checked) multiSelectedTargetIds.add(cid);
        else multiSelectedTargetIds.delete(cid);
        const currentVisible = getVisibleMultiTargets();
        if (multiTargetSelectAll) {
          multiTargetSelectAll.checked =
            currentVisible.length > 0 &&
            currentVisible.every((it) => multiSelectedTargetIds.has(it.id));
        }
        updateMultiBatchActionButtons();
      });
    });

    multiTargetsTbody.querySelectorAll('[data-multi-target-mode]').forEach((sel) => {
      sel.addEventListener('change', () => {
        const cid = sel.dataset.multiTargetMode;
        if (cid) {
          multiTargetBoxModes.set(cid, sel.value || 'auto');
          renderMultiTargetsTable();
        }
      });
    });

    multiTargetsTbody.querySelectorAll('[data-multi-target-ligands]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.dataset.multiTargetLigands;
        if (!cid) return;
        activeMultiLigandPickerComplexId = activeMultiLigandPickerComplexId === cid ? null : cid;
        multiLigandPickerFilter = '';
        if (multiLigPickerSearch) multiLigPickerSearch.value = '';
        renderMultiTargetsTable();
        renderMultiTargetLigandPicker();
      });
    });

    multiTargetsTbody.querySelectorAll('[data-multi-target-edit]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.dataset.multiTargetEdit;
        if (cid) {
          multiSelectedTargetIds.add(cid);
          multiTargetBoxModes.set(cid, 'custom');
          renderMultiTargetsTable();
          onEditMultiProteinTargetBox?.(cid);
        }
      });
    });

    multiTargetsTbody.querySelectorAll('[data-multi-target-run]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.dataset.multiTargetRun;
        if (!cid || multiBatchBusy) return;
        const effLigs = getEffectiveLigandIdsForTarget(cid);
        if (!effLigs.length) return;
        onRunMultiProteinBatch?.([buildMultiTargetSpec(cid)]);
      });
    });

    multiTargetsTbody.querySelectorAll('[data-multi-target-remove]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.dataset.multiTargetRemove;
        if (cid) {
          multiPoolTargetIds.delete(cid);
          multiSelectedTargetIds.delete(cid);
          multiTargetLigandOverrides.delete(cid);
          if (activeMultiLigandPickerComplexId === cid) activeMultiLigandPickerComplexId = null;
          dismissedMultiTargetIds.add(cid);
          renderMultiTargetsTable();
          renderMultiTargetLigandPicker();
        }
      });
    });

    updateMultiBatchActionButtons();
  }

  function renderMultiMatrixTable() {
    if (!multiMatrixThead || !multiMatrixTbody) return;
    updateMultiBatchActionButtons();
    const report = currentMultiProteinReport;
    const targets = Array.isArray(report?.targets) ? report.targets : [];
    const rows = Array.isArray(report?.matrix_rows) ? report.matrix_rows : [];

    if (!targets.length || !rows.length) {
      multiMatrixThead.innerHTML =
        '<tr><th class="kite-matrix-sticky">Ligand</th><th>Best</th><th class="num">Δ</th></tr>';
      multiMatrixTbody.innerHTML =
        '<tr><td colspan="3" class="kite-empty-row">No multi-protein matrix results yet.</td></tr>';
      return;
    }

    let minVal = Infinity;
    let maxVal = -Infinity;
    for (const r of rows) {
      for (const c of r.cells || []) {
        if (c.best_affinity_kcal != null && Number.isFinite(Number(c.best_affinity_kcal))) {
          const v = Number(c.best_affinity_kcal);
          if (v < minVal) minVal = v;
          if (v > maxVal) maxVal = v;
        }
      }
    }
    const span = maxVal > minVal ? maxVal - minVal : 1;

    multiMatrixThead.innerHTML = `
      <tr>
        <th class="kite-matrix-sticky">Ligand</th>
        <th>Best</th>
        <th class="num" title="Selectivity margin: second_best - best (kcal/mol)">Δ</th>
        ${targets
          .map(
            (t) =>
              `<th class="num" title="${escapeHtml(`${t.complex_id} · pocket: ${t.box_source || 'auto'}`)}">${escapeHtml(t.complex_id)}</th>`
          )
          .join('')}
      </tr>
    `;

    multiMatrixTbody.innerHTML = rows
      .map((row) => {
        const bestTarget = row.best_complex_id || '—';
        const deltaVal =
          row.selectivity_delta_kcal != null && Number.isFinite(Number(row.selectivity_delta_kcal))
            ? Number(row.selectivity_delta_kcal)
            : null;
        const covPct =
          row.coverage_pct != null && Number.isFinite(Number(row.coverage_pct))
            ? Math.round(Number(row.coverage_pct))
            : targets.length > 0
              ? Math.round(
                  ((row.cells || []).filter(
                    (c) => c.best_affinity_kcal != null && Number.isFinite(Number(c.best_affinity_kcal))
                  ).length /
                    targets.length) *
                    100
                )
              : 100;
        const covTag =
          covPct < 100
            ? ` <span class="kite-cov-pill" title="Scored in ${covPct}% of targets">${covPct}%</span>`
            : '';
        const deltaHtml =
          deltaVal != null
            ? `<span class="kite-matrix-delta${deltaVal >= 1.0 && covPct === 100 ? ' strong' : ''}${covPct < 100 ? ' partial' : ''}">+${deltaVal.toFixed(2)}</span>${covTag}`
            : `<span class="kite-matrix-delta">—</span>${covTag}`;

        const cellByTarget = new Map((row.cells || []).map((c) => [c.complex_id, c]));
        const cellsHtml = targets
          .map((t) => {
            const cell = cellByTarget.get(t.complex_id);
            const hasScore =
              cell &&
              cell.best_affinity_kcal != null &&
              Number.isFinite(Number(cell.best_affinity_kcal));
            const cellKey = `${t.complex_id}::${row.ligand_id}`;
            const isBest = Boolean(hasScore && row.best_complex_id === t.complex_id);
            const isSelected = selectedMultiCellKey === cellKey;
            if (!hasScore) {
              if (cell?.status === 'failed') {
                const errTitle = cell?.error ? ` title="${escapeHtml(cell.error)}"` : ' title="Docking failed for this pair"';
                return `<td class="kite-matrix-cell is-failed"${errTitle}>ERR</td>`;
              }
              return `<td class="kite-matrix-cell is-na" title="Not assigned to ${escapeHtml(t.complex_id)}">N/A</td>`;
            }
            const score = Number(cell.best_affinity_kcal);
            const strength = Math.max(0, Math.min(1, (maxVal - score) / span));
            const alpha = (0.05 + strength * 0.22).toFixed(3);
            const bgStyle = isBest
              ? `background:rgba(16,185,129,${(0.12 + strength * 0.16).toFixed(3)})`
              : `background:rgba(11,99,206,${alpha})`;
            const cls = [
              'kite-matrix-cell',
              isBest ? 'is-best' : '',
              isSelected ? 'is-selected' : '',
            ]
              .filter(Boolean)
              .join(' ');
            const tipParts = [
              `${row.ligand_name || row.ligand_id} @ ${t.complex_id}`,
              `${score.toFixed(2)} kcal/mol`,
            ];
            if (cell.best_cnn_score != null) {
              tipParts.push(`CNN ${Number(cell.best_cnn_score).toFixed(3)}`);
            }
            if (cell.best_hbond_count != null) {
              tipParts.push(`${cell.best_hbond_count} H-bonds`);
            }
            tipParts.push('Click to inspect 3D pose');
            return `<td class="${cls}" style="${bgStyle}" data-matrix-cell="1" data-matrix-complex="${escapeHtml(t.complex_id)}" data-matrix-ligand="${escapeHtml(row.ligand_id)}" title="${escapeHtml(tipParts.join(' · '))}">${score.toFixed(2)}</td>`;
          })
          .join('');

        return `
          <tr data-matrix-ligand-row="${escapeHtml(row.ligand_id)}">
            <td class="kite-matrix-sticky" title="${escapeHtml(row.ligand_name || row.ligand_id)}">${escapeHtml(row.ligand_name || row.ligand_id)}</td>
            <td>${bestTarget !== '—' ? `<span class="kite-matrix-best-pill">${escapeHtml(bestTarget)}</span>` : '—'}</td>
            <td class="num">${deltaHtml}</td>
            ${cellsHtml}
          </tr>
        `;
      })
      .join('');

    multiMatrixTbody.querySelectorAll('[data-matrix-cell]').forEach((td) => {
      td.addEventListener('click', () => {
        const cid = td.dataset.matrixComplex;
        const lid = td.dataset.matrixLigand;
        if (!cid || !lid || !currentMultiProteinReport) return;
        const targetReport = (currentMultiProteinReport.targets || []).find(
          (t) => t.complex_id === cid
        );
        const ligandResult = targetReport?.results?.find((r) => r.ligand_id === lid) || null;
        if (!targetReport || !ligandResult) return;
        selectedMultiCellKey = `${cid}::${lid}`;
        renderMultiMatrixTable();
        onSelectMultiProteinCell?.({
          matrixId: currentMultiProteinReport.matrix_id,
          complexId: cid,
          ligandId: lid,
          targetReport,
          ligandResult,
        });
      });
    });
  }

  async function readBrowserFile(file) {
    if (!file) return null;
    const content =
      typeof file.text === 'function' ? await file.text() : String(file.content ?? '');
    return {
      filename: file.name || file.filename || 'upload',
      content,
    };
  }

  async function handleDroppedOrSelectedFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const ligFiles = [];
    for (const f of files) {
      if (String(f?.name || f?.filename || '').toLowerCase().endsWith('.kiteproj')) {
        await onOpenProject?.(f);
        continue;
      }
      const parsed = await readBrowserFile(f);
      if (!parsed) continue;
      const lower = parsed.filename.toLowerCase();
      if (lower.endsWith('.pdb') || lower.endsWith('.cif') || lower.endsWith('.mmcif') || lower.endsWith('.ent')) {
        await onUploadReceptor?.(parsed);
      } else {
        ligFiles.push(parsed);
      }
    }
    if (ligFiles.length > 0) {
      await onUploadLigands?.(ligFiles);
    }
  }

  // Wire navigation tabs
  mount.querySelectorAll('.kite-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.tab;
      if (tab && tab !== activeTab) {
        applyTabVisuals(tab);
        onTabChange?.(tab);
      }
    });
  });

  // Wire Tab 4 MD Workbench controls, SVG charts, and bottom dock resizer
  const mdSessionBadge = mount.querySelector('#md-session-badge');
  const btnMdPickTopo = mount.querySelector('#btn-md-pick-topo');
  const inputMdTopoFile = mount.querySelector('#input-md-topo-file');
  const btnMdPickTraj = mount.querySelector('#btn-md-pick-traj');
  const inputMdTrajFile = mount.querySelector('#input-md-traj-file');
  const mdTopoPathInput = mount.querySelector('#md-topo-path');
  const mdTrajPathInput = mount.querySelector('#md-traj-path');
  const mdLigandResInput = mount.querySelector('#md-ligand-res-input');
  const mdStripSolvent = mount.querySelector('#md-strip-solvent');
  const mdUnwrapPbc = mount.querySelector('#md-unwrap-pbc');
  const btnMdOpen = mount.querySelector('#btn-md-open');
  const btnMdClose = mount.querySelector('#btn-md-close');
  const mdSessionMeta = mount.querySelector('#md-session-meta');

  const mdAnalyzeBadge = mount.querySelector('#md-analyze-badge');
  const mdAlignSelect = mount.querySelector('#md-align-select');
  const mdRefFrame = mount.querySelector('#md-ref-frame');
  const mdStride = mount.querySelector('#md-stride');
  const mdStartFrame = mount.querySelector('#md-start-frame');
  const mdEndFrame = mount.querySelector('#md-end-frame');
  const mdComputeSasa = mount.querySelector('#md-compute-sasa');
  const mdSasaSamples = mount.querySelector('#md-sasa-samples');
  const mdHbondCutoff = mount.querySelector('#md-hbond-cutoff');
  const mdMetalCutoff = mount.querySelector('#md-metal-cutoff');
  const btnMdAnalyze = mount.querySelector('#btn-md-analyze');

  const mdHbondsTbody = mount.querySelector('#md-hbonds-tbody');
  const mdMetalsList = mount.querySelector('#md-metals-list');
  const btnMdExportTs = mount.querySelector('#btn-md-export-ts');
  const btnMdExportRmsf = mount.querySelector('#btn-md-export-rmsf');
  const btnMdExportHbonds = mount.querySelector('#btn-md-export-hbonds');
  const btnMdExportMetals = mount.querySelector('#btn-md-export-metals');
  const btnMdExportChartSvg = mount.querySelector('#btn-md-export-chart-svg');
  const btnMdSendStudio = mount.querySelector('#btn-md-send-studio');
  const btnMdOpenAnalyze = mount.querySelector('#btn-md-open-analyze');

  const mdWorkbenchDock = mount.querySelector('#md-workbench-dock');
  const mdDockResizer = mount.querySelector('#md-dock-resizer');
  const btnMdPlay = mount.querySelector('#btn-md-play');
  const btnMdPrev = mount.querySelector('#btn-md-prev');
  const btnMdNext = mount.querySelector('#btn-md-next');
  const mdFrameSlider = mount.querySelector('#md-frame-slider');
  const mdFrameReadout = mount.querySelector('#md-frame-readout');
  const mdSmoothInput = mount.querySelector('#md-smooth-input');
  const mdSmoothValue = mount.querySelector('#md-smooth-value');
  const mdStepSelect = mount.querySelector('#md-step-select');
  const mdFpsSelect = mount.querySelector('#md-fps-select');
  const mdLoopCheck = mount.querySelector('#md-loop-check');
  const mdLiveAlignCheck = mount.querySelector('#md-live-align-check');
  const mdChartHost = mount.querySelector('#md-chart-host');

  function getMdDockMaxHeight() {
    const stage = mdWorkbenchDock?.parentElement;
    const measured = Number(stage?.clientHeight) || Number(stage?.getBoundingClientRect?.()?.height) || 0;
    const stageH =
      measured > 0
        ? measured
        : typeof globalThis.window?.innerHeight === 'number'
          ? Math.max(400, globalThis.window.innerHeight - 140)
          : 720;
    return Math.max(220, Math.round(stageH * 0.65));
  }

  function applyMdDockHeight(nextHeight) {
    const maxAllowed = getMdDockMaxHeight();
    const numeric = Number(nextHeight);
    const clamped = Math.max(
      MIN_MD_DOCK_HEIGHT,
      Math.min(maxAllowed, Number.isFinite(numeric) ? Math.round(numeric) : DEFAULT_MD_DOCK_HEIGHT)
    );
    mdDockHeight = clamped;
    if (mdWorkbenchDock) {
      mdWorkbenchDock.style.height = `${clamped}px`;
    }
    return clamped;
  }

  function buildMdChartSvgString(tab = mdChartTab) {
    const activeFrame = Number(mdFrameState.frameIndex ?? 0);
    if (tab === 'rmsf') {
      return renderMdRmsfChartSvg(mdReportState, { selectedResKey: mdSelectedResKey });
    }
    if (tab === 'rg_sasa') {
      return renderMdRgSasaChartSvg(mdReportState, { activeFrame });
    }
    if (tab === 'contacts') {
      return renderMdContactsChartSvg(mdReportState);
    }
    return renderMdRmsdChartSvg(mdReportState, { activeFrame });
  }

  function renderMdChartView() {
    mount.querySelectorAll('.kite-md-chart-tab[data-md-chart]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.mdChart === mdChartTab);
    });
    if (!mdChartHost) return;
    mdChartHost.innerHTML = buildMdChartSvgString(mdChartTab);
    mdChartHost.querySelectorAll('[data-md-frame]').forEach((el) => {
      el.addEventListener('click', () => {
        const idx = Number(el.getAttribute('data-md-frame'));
        if (Number.isFinite(idx)) {
          onMdSeekFrame?.(Math.max(0, Math.round(idx)));
        }
      });
    });
    mdChartHost.querySelectorAll('[data-md-res]').forEach((el) => {
      el.addEventListener('click', () => {
        const key = el.getAttribute('data-md-res') || '';
        const chain = el.getAttribute('data-md-chain') || '';
        const resSeq = Number(el.getAttribute('data-md-resseq'));
        if (key && chain && Number.isFinite(resSeq)) {
          mdSelectedResKey = key;
          renderMdChartView();
          onMdFocusResidue?.({ chain, res_seq: resSeq, key });
        }
      });
    });
  }

  function syncMdControlsState() {
    const hasSession = Boolean(mdSessionState);
    const totalFrames = Number(mdSessionState?.frame_count ?? mdFrameState.totalFrames ?? 0);
    const hasReport = Boolean(mdReportState && Array.isArray(mdReportState.frames) && mdReportState.frames.length);
    if (btnMdOpen) btnMdOpen.disabled = mdBusy;
    if (btnMdClose) btnMdClose.disabled = mdBusy || !hasSession;
    if (btnMdAnalyze) btnMdAnalyze.disabled = mdBusy || !hasSession;
    if (btnMdPlay) {
      btnMdPlay.disabled = mdBusy || !hasSession || totalFrames <= 1;
      btnMdPlay.textContent = mdPlaying ? 'Pause' : 'Play';
      btnMdPlay.classList.toggle('active', mdPlaying);
    }
    if (btnMdPrev) btnMdPrev.disabled = !hasSession || totalFrames <= 1;
    if (btnMdNext) btnMdNext.disabled = !hasSession || totalFrames <= 1;
    if (mdFrameSlider) {
      mdFrameSlider.disabled = !hasSession || totalFrames <= 1;
      mdFrameSlider.min = '0';
      mdFrameSlider.max = String(Math.max(0, totalFrames - 1));
      mdFrameSlider.value = String(Math.min(Math.max(0, totalFrames - 1), Number(mdFrameState.frameIndex ?? 0)));
    }
    if (btnMdExportTs) btnMdExportTs.disabled = mdBusy || !hasReport;
    if (btnMdExportRmsf) btnMdExportRmsf.disabled = mdBusy || !hasReport;
    if (btnMdExportHbonds) btnMdExportHbonds.disabled = mdBusy || !hasReport;
    if (btnMdExportMetals) btnMdExportMetals.disabled = mdBusy || !hasReport;
    if (btnMdExportChartSvg) btnMdExportChartSvg.disabled = !hasReport;
    if (btnMdSendStudio) btnMdSendStudio.disabled = mdBusy || !hasSession;
    if (btnMdOpenAnalyze) btnMdOpenAnalyze.disabled = mdBusy || !hasSession;
  }

  function readMdAnalyzeConfigUi() {
    const endRaw = mdEndFrame?.value?.trim() || '';
    return {
      session_id: mdSessionState?.session_id || '',
      align_mode: mdAlignSelect?.value || 'backbone',
      reference_frame: Math.max(0, parseInt(mdRefFrame?.value || '0', 10) || 0),
      stride: Math.max(1, parseInt(mdStride?.value || '1', 10) || 1),
      start_frame: Math.max(0, parseInt(mdStartFrame?.value || '0', 10) || 0),
      end_frame: endRaw ? Math.max(1, parseInt(endRaw, 10) || 1) : null,
      compute_sasa: Boolean(mdComputeSasa?.checked ?? true),
      sasa_max_samples: Math.max(5, Math.min(500, parseInt(mdSasaSamples?.value || '40', 10) || 40)),
      hbond_cutoff_angstrom: Math.max(2.0, Math.min(6.0, Number(mdHbondCutoff?.value || 3.5))),
      metal_cutoff_angstrom: Math.max(1.8, Math.min(4.5, Number(mdMetalCutoff?.value || 2.8))),
    };
  }

  function renderMdFrameReadout() {
    if (!mdFrameReadout) return;
    const total = Number(mdFrameState.totalFrames ?? mdSessionState?.frame_count ?? 0);
    const idx = Number(mdFrameState.frameIndex ?? 0);
    const dispFrame = total > 0 ? Math.min(total, idx + 1) : 0;
    const timeStr = Number(mdFrameState.timePs ?? 0).toFixed(1);
    const rmsdStr = mdFrameState.rmsdAngstrom != null ? ` · RMSD ${Number(mdFrameState.rmsdAngstrom).toFixed(2)} Å` : '';
    const rgStr = mdFrameState.rgAngstrom != null ? ` · Rg ${Number(mdFrameState.rgAngstrom).toFixed(2)} Å` : '';
    mdFrameReadout.textContent = `Frame ${dispFrame} / ${total} · ${timeStr} ps${rmsdStr}${rgStr}`;
  }

  function renderMdSessionInfo() {
    if (mdSessionBadge) {
      if (!mdSessionState) {
        mdSessionBadge.textContent = 'Standby';
        mdSessionBadge.className = 'kite-badge';
      } else {
        mdSessionBadge.textContent = `${mdSessionState.frame_count} frames`;
        mdSessionBadge.className = 'kite-badge ok';
      }
    }
    if (mdSessionMeta) {
      if (!mdSessionState) {
        mdSessionMeta.textContent = 'No trajectory session loaded.';
      } else {
        const spanPs = Math.max(0, Number(mdSessionState.end_time_ps ?? 0) - Number(mdSessionState.start_time_ps ?? 0));
        const ligTxt = mdSessionState.ligand_res ? ` · Ligand ${mdSessionState.ligand_res}` : '';
        const boxTxt = mdSessionState.has_box ? ' · PBC Box' : '';
        mdSessionMeta.textContent = `${mdSessionState.title || mdSessionState.session_id} · ${mdSessionState.solute_atoms} solute atoms (${mdSessionState.protein_atoms} protein, ${mdSessionState.ligand_atoms} lig, ${mdSessionState.metal_atoms} metals) · ${spanPs.toFixed(1)} ps${ligTxt}${boxTxt}`;
      }
    }
  }

  function renderMdReportDetails() {
    const r = mdReportState;
    mount.querySelector('#md-kpi-bb').textContent = r
      ? `${Number(r.mean_backbone_rmsd_angstrom ?? 0).toFixed(2)} / ${Number(r.max_backbone_rmsd_angstrom ?? 0).toFixed(2)} Å`
      : '—';
    mount.querySelector('#md-kpi-lig').textContent =
      r && r.mean_ligand_rmsd_angstrom != null ? `${Number(r.mean_ligand_rmsd_angstrom).toFixed(2)} Å` : '—';
    mount.querySelector('#md-kpi-rg').textContent = r ? `${Number(r.mean_rg_angstrom ?? 0).toFixed(2)} Å` : '—';
    mount.querySelector('#md-kpi-sasa').textContent =
      r && r.mean_sasa_angstrom2 != null
        ? `${Number(r.mean_sasa_angstrom2).toFixed(0)} / ${r.mean_buried_sasa_angstrom2 != null ? Number(r.mean_buried_sasa_angstrom2).toFixed(0) : '0'} Å²`
        : '—';
    const topHb = r?.hbonds?.[0];
    mount.querySelector('#md-kpi-hb').textContent = topHb ? `${Number(topHb.occupancy_pct).toFixed(0)}%` : '—';
    const firstMetal = r?.metals?.[0];
    mount.querySelector('#md-kpi-metal').textContent = firstMetal
      ? `${Number(firstMetal.mean_coord_number ?? 0).toFixed(1)} (${firstMetal.element})`
      : '—';

    if (mdAnalyzeBadge) {
      if (!r) {
        mdAnalyzeBadge.textContent = mdBusy ? 'Running...' : 'Idle';
        mdAnalyzeBadge.className = `kite-badge ${mdBusy ? 'accent' : ''}`;
      } else {
        mdAnalyzeBadge.textContent = `${r.analyzed_frames} frames · ${r.compute_ms} ms`;
        mdAnalyzeBadge.className = 'kite-badge ok';
      }
    }

    if (mdHbondsTbody) {
      if (!r?.hbonds?.length) {
        mdHbondsTbody.innerHTML = '<tr><td colspan="4" class="kite-empty">No persistent H-bonds found above cutoff.</td></tr>';
      } else {
        mdHbondsTbody.innerHTML = r.hbonds
          .slice(0, 24)
          .map((hb) => {
            const key = `${hb.protein_chain}:${hb.protein_res_seq}`;
            return `<tr data-md-res="${escapeHtml(key)}" data-md-chain="${escapeHtml(hb.protein_chain)}" data-md-resseq="${Number(hb.protein_res_seq)}" style="cursor:pointer">
              <td>${escapeHtml(hb.protein_res_name)} ${escapeHtml(hb.protein_chain)}:${Number(hb.protein_res_seq)} (${escapeHtml(hb.protein_atom)})</td>
              <td>${escapeHtml(hb.partner_label)}.${escapeHtml(hb.partner_atom)}</td>
              <td class="num">${Number(hb.occupancy_pct).toFixed(0)}%</td>
              <td class="num">${Number(hb.mean_distance_angstrom).toFixed(2)} Å</td>
            </tr>`;
          })
          .join('');
        mdHbondsTbody.querySelectorAll('tr[data-md-res]').forEach((row) => {
          row.addEventListener('click', () => {
            const key = row.getAttribute('data-md-res') || '';
            const chain = row.getAttribute('data-md-chain') || '';
            const resSeq = Number(row.getAttribute('data-md-resseq'));
            if (key && chain && Number.isFinite(resSeq)) {
              mdSelectedResKey = key;
              if (mdChartTab === 'rmsf') renderMdChartView();
              onMdFocusResidue?.({ chain, res_seq: resSeq, key });
            }
          });
        });
      }
    }

    if (mdMetalsList) {
      if (!r?.metals?.length) {
        mdMetalsList.innerHTML = '<div class="kite-md-metal-empty">No coordinated metals in solute.</div>';
      } else {
        mdMetalsList.innerHTML = r.metals
          .map((m) => {
            const donorChips = (m.donors || [])
              .slice(0, 6)
              .map((d) => {
                const match = String(d.donor_label || '').match(/([A-Za-z0-9]+):(-?\d+)/);
                const attrs = match
                  ? `data-md-res="${escapeHtml(match[1])}:${match[2]}" data-md-chain="${escapeHtml(match[1])}" data-md-resseq="${match[2]}"`
                  : '';
                return `<button type="button" class="kite-chip sm kite-md-donor-chip" ${attrs}>${escapeHtml(d.donor_label)}.${escapeHtml(d.donor_atom)} · ${Number(d.occupancy_pct).toFixed(0)}%</button>`;
              })
              .join('');
            return `<div class="kite-md-metal-item">
              <div class="kite-md-metal-head"><strong>${escapeHtml(m.metal_label)}</strong><span>Mean CN ${Number(m.mean_coord_number ?? 0).toFixed(2)}</span></div>
              <div class="kite-md-donor-row">${donorChips || '<span class="kite-muted">No donors within cutoff</span>'}</div>
            </div>`;
          })
          .join('');
        mdMetalsList.querySelectorAll('button[data-md-res]').forEach((btn) => {
          btn.addEventListener('click', () => {
            const key = btn.getAttribute('data-md-res') || '';
            const chain = btn.getAttribute('data-md-chain') || '';
            const resSeq = Number(btn.getAttribute('data-md-resseq'));
            if (key && chain && Number.isFinite(resSeq)) {
              mdSelectedResKey = key;
              onMdFocusResidue?.({ chain, res_seq: resSeq, key });
            }
          });
        });
      }
    }
  }

  btnMdPickTopo?.addEventListener('click', async () => {
    const picked = await onMdPickFile?.('topology');
    if (picked) {
      mdPickedTopoUpload = null;
      if (mdTopoPathInput) mdTopoPathInput.value = picked;
    } else if (picked === null) {
      inputMdTopoFile?.click?.();
    }
  });

  btnMdPickTraj?.addEventListener('click', async () => {
    const picked = await onMdPickFile?.('trajectory');
    if (picked) {
      mdPickedTrajUpload = null;
      if (mdTrajPathInput) mdTrajPathInput.value = picked;
    } else if (picked === null) {
      inputMdTrajFile?.click?.();
    }
  });

  inputMdTopoFile?.addEventListener('change', async () => {
    const file = inputMdTopoFile.files?.[0];
    if (!file) return;
    const text = typeof file.text === 'function' ? await file.text() : '';
    mdPickedTopoUpload = { filename: file.name, text };
    if (mdTopoPathInput) mdTopoPathInput.value = file.name;
    inputMdTopoFile.value = '';
  });

  inputMdTrajFile?.addEventListener('change', async () => {
    const file = inputMdTrajFile.files?.[0];
    if (!file) return;
    const buf = typeof file.arrayBuffer === 'function' ? await file.arrayBuffer() : new ArrayBuffer(0);
    mdPickedTrajUpload = { filename: file.name, bytes: new Uint8Array(buf) };
    if (mdTrajPathInput) mdTrajPathInput.value = file.name;
    inputMdTrajFile.value = '';
  });

  btnMdOpen?.addEventListener('click', () => {
    const topoVal = mdTopoPathInput?.value?.trim() || '';
    const trajVal = mdTrajPathInput?.value?.trim() || '';
    const ligandRes = mdLigandResInput?.value?.trim() || null;
    const stripSolvent = Boolean(mdStripSolvent?.checked ?? true);
    const unwrapPbc = Boolean(mdUnwrapPbc?.checked ?? true);
    if (mdPickedTopoUpload && (!topoVal || topoVal === mdPickedTopoUpload.filename)) {
      onMdUploadSession?.({
        topology_filename: mdPickedTopoUpload.filename,
        topology_text: mdPickedTopoUpload.text,
        trajectory_filename:
          mdPickedTrajUpload && (!trajVal || trajVal === mdPickedTrajUpload.filename)
            ? mdPickedTrajUpload.filename
            : null,
        trajectory_bytes:
          mdPickedTrajUpload && (!trajVal || trajVal === mdPickedTrajUpload.filename)
            ? mdPickedTrajUpload.bytes
            : null,
        strip_solvent: stripSolvent,
        ligand_res: ligandRes,
      });
    } else {
      onMdOpenSession?.({
        topology_path: topoVal,
        trajectory_path: trajVal || null,
        strip_solvent: stripSolvent,
        ligand_res: ligandRes,
      });
    }
    const playbackOpts = {
      fps: Number(mdFpsSelect?.value || 24),
      step: Math.max(1, Math.round(Number(mdStepSelect?.value || 1))),
      smoothWindow: Math.max(0, Math.min(15, Math.round(Number(mdSmoothInput?.value || 0)))),
      loop: Boolean(mdLoopCheck?.checked ?? true),
      liveAlign: Boolean(mdLiveAlignCheck?.checked ?? true),
      unwrapPbc,
    };
    if (mdSmoothValue) mdSmoothValue.textContent = String(playbackOpts.smoothWindow);
    onMdPlaybackSettingsChange?.(playbackOpts);
  });

  btnMdClose?.addEventListener('click', () => {
    onMdCloseSession?.();
  });

  btnMdAnalyze?.addEventListener('click', () => {
    onMdAnalyze?.(readMdAnalyzeConfigUi());
  });

  btnMdPlay?.addEventListener('click', () => {
    onMdPlayToggle?.(!mdPlaying);
  });

  btnMdPrev?.addEventListener('click', () => {
    const total = Number(mdFrameState.totalFrames ?? mdSessionState?.frame_count ?? 0);
    if (total <= 0) return;
    const prev = mdFrameState.frameIndex > 0 ? mdFrameState.frameIndex - 1 : total - 1;
    onMdSeekFrame?.(prev);
  });

  btnMdNext?.addEventListener('click', () => {
    const total = Number(mdFrameState.totalFrames ?? mdSessionState?.frame_count ?? 0);
    if (total <= 0) return;
    const next = (Number(mdFrameState.frameIndex ?? 0) + 1) % total;
    onMdSeekFrame?.(next);
  });

  const emitSliderSeek = () => {
    const idx = Math.max(0, Math.round(Number(mdFrameSlider?.value ?? 0)));
    onMdSeekFrame?.(idx);
  };
  mdFrameSlider?.addEventListener('input', emitSliderSeek);
  mdFrameSlider?.addEventListener('change', emitSliderSeek);

  const emitPlaybackOpts = () => {
    const smoothWindow = Math.max(0, Math.min(15, Math.round(Number(mdSmoothInput?.value || 0))));
    if (mdSmoothValue) mdSmoothValue.textContent = String(smoothWindow);
    onMdPlaybackSettingsChange?.({
      fps: Number(mdFpsSelect?.value || 24),
      step: Math.max(1, Math.round(Number(mdStepSelect?.value || 1))),
      smoothWindow,
      loop: Boolean(mdLoopCheck?.checked ?? true),
      liveAlign: Boolean(mdLiveAlignCheck?.checked ?? true),
      unwrapPbc: Boolean(mdUnwrapPbc?.checked ?? true),
    });
  };
  mdSmoothInput?.addEventListener('input', emitPlaybackOpts);
  mdSmoothInput?.addEventListener('change', emitPlaybackOpts);
  mdStepSelect?.addEventListener('change', emitPlaybackOpts);
  mdFpsSelect?.addEventListener('change', emitPlaybackOpts);
  mdLoopCheck?.addEventListener('change', emitPlaybackOpts);
  mdLiveAlignCheck?.addEventListener('change', emitPlaybackOpts);
  mdUnwrapPbc?.addEventListener('change', emitPlaybackOpts);

  mount.querySelectorAll('.kite-md-chart-tab[data-md-chart]').forEach((btn) => {
    btn.addEventListener('click', () => {
      mdChartTab = btn.dataset.mdChart || 'rmsd';
      renderMdChartView();
    });
  });

  btnMdExportTs?.addEventListener('click', () => onMdExportCsv?.('time_series'));
  btnMdExportRmsf?.addEventListener('click', () => onMdExportCsv?.('rmsf'));
  btnMdExportHbonds?.addEventListener('click', () => onMdExportCsv?.('hbonds'));
  btnMdExportMetals?.addEventListener('click', () => onMdExportCsv?.('metals'));
  btnMdExportChartSvg?.addEventListener('click', async () => {
    const svgText = buildMdChartSvgString(mdChartTab);
    const base = (mdSessionState?.title || mdSessionState?.session_id || 'md_trajectory')
      .replace(/[^A-Za-z0-9_-]+/g, '_');
    const filename = `${base}_${mdChartTab}.svg`;
    await onDownloadArtifact?.({
      filename,
      mimeType: 'image/svg+xml;charset=utf-8',
      bytes: new TextEncoder().encode(svgText),
      filterName: 'SVG Vector Image',
      extensions: ['svg'],
    });
  });
  btnMdSendStudio?.addEventListener('click', () => onMdSnapshotToStudio?.(Number(mdFrameState.frameIndex ?? 0)));
  btnMdOpenAnalyze?.addEventListener('click', () => onMdSnapshotToAnalyze?.(Number(mdFrameState.frameIndex ?? 0)));

  let activeMdDockDrag = false;
  const beginMdDockResize = (e) => {
    if (activeMdDockDrag) return;
    if (e?.button !== undefined && e.button !== 0) return;
    activeMdDockDrag = true;
    e?.preventDefault?.();
    const startY = Number(e?.clientY) || 0;
    const rectH = Number(mdWorkbenchDock?.getBoundingClientRect?.()?.height);
    const startHeight = Number.isFinite(rectH) && rectH > 0 ? rectH : mdDockHeight;
    mdWorkbenchDock?.classList?.add('is-resizing');
    const moveEvtName = e?.type === 'mousedown' ? 'mousemove' : 'pointermove';
    const upEvtName = e?.type === 'mousedown' ? 'mouseup' : 'pointerup';
    const targetWin =
      typeof window !== 'undefined' && typeof window.addEventListener === 'function'
        ? window
        : mount;
    const onMove = (moveEvt) => {
      const clientY = Number(moveEvt?.clientY);
      if (!Number.isFinite(clientY)) return;
      applyMdDockHeight(startHeight + (startY - clientY));
    };
    const finish = () => {
      if (!activeMdDockDrag) return;
      activeMdDockDrag = false;
      mdWorkbenchDock?.classList?.remove('is-resizing');
      targetWin?.removeEventListener?.(moveEvtName, onMove);
      targetWin?.removeEventListener?.(upEvtName, finish);
      targetWin?.removeEventListener?.('pointercancel', finish);
      targetWin?.removeEventListener?.('blur', finish);
    };
    targetWin?.addEventListener?.(moveEvtName, onMove);
    targetWin?.addEventListener?.(upEvtName, finish);
    targetWin?.addEventListener?.('pointercancel', finish);
    targetWin?.addEventListener?.('blur', finish);
  };
  mdDockResizer?.addEventListener('pointerdown', beginMdDockResize);
  mdDockResizer?.addEventListener('mousedown', beginMdDockResize);
  mdDockResizer?.addEventListener('dblclick', () => {
    const expandedTarget = getMdDockMaxHeight();
    if (mdDockHeight < expandedTarget - 32) {
      applyMdDockHeight(expandedTarget);
    } else {
      applyMdDockHeight(DEFAULT_MD_DOCK_HEIGHT);
    }
  });
  mdDockResizer?.addEventListener('keydown', (e) => {
    if (e?.key === 'ArrowUp') {
      e.preventDefault?.();
      applyMdDockHeight(mdDockHeight + 32);
    } else if (e?.key === 'ArrowDown') {
      e.preventDefault?.();
      applyMdDockHeight(mdDockHeight - 32);
    }
  });

  renderMdSessionInfo();
  renderMdFrameReadout();
  renderMdReportDetails();
  renderMdChartView();
  syncMdControlsState();

  // Complex selector
  complexSelect.addEventListener('change', () => {
    if (complexSelect.value) {
      onComplexChange?.(complexSelect.value);
    }
  });

  // Grid Box actions
  btnGridBoxToggle.addEventListener('click', () => {
    gridBoxState.visible = !gridBoxState.visible;
    btnGridBoxToggle.textContent = gridBoxState.visible ? 'Box: Visible' : 'Box: Hidden';
    btnGridBoxToggle.classList.toggle('active', gridBoxState.visible);
    onGridBoxChange?.({
      ...gridBoxState,
      center: [...gridBoxState.center],
      size: [...gridBoxState.size],
    });
  });

  btnAutoBox.addEventListener('click', () => {
    const pad = Math.max(0, Math.min(40, parseFloat(paddingInput.value) || 4.0));
    onAutoGridBox?.(pad);
  });

  btnBlindBox?.addEventListener('click', () => {
    const pad = Math.max(0, Math.min(40, parseFloat(paddingInput.value) || 4.0));
    onBlindGridBox?.(pad);
  });

  btnExportBoxJson?.addEventListener('click', () => {
    const content = `${JSON.stringify(
      {
        center_A: gridBoxState.center.map((v) => Number(v.toFixed(3))),
        size_A: gridBoxState.size.map((v) => Number(v.toFixed(3))),
      },
      null,
      2
    )}\n`;
    onExportPocketFile?.({
      format: 'box_json',
      filename: 'box.json',
      mimeType: 'application/json',
      content,
    });
    if (!onExportPocketFile) triggerTextDownload('box.json', 'application/json', content);
  });

  btnExportConfigTxt?.addEventListener('click', () => {
    const [cx, cy, cz] = gridBoxState.center.map((v) => Number(v).toFixed(3));
    const [sx, sy, sz] = gridBoxState.size.map((v) => Number(v).toFixed(3));
    const content = [
      `center_x = ${cx}`,
      `center_y = ${cy}`,
      `center_z = ${cz}`,
      `size_x = ${sx}`,
      `size_y = ${sy}`,
      `size_z = ${sz}`,
      '',
    ].join('\n');
    onExportPocketFile?.({
      format: 'config_txt',
      filename: 'config.txt',
      mimeType: 'text/plain',
      content,
    });
    if (!onExportPocketFile) triggerTextDownload('config.txt', 'text/plain', content);
  });

  // Prep Settings change wiring
  [
    prepWaterMode,
    prepCofactorMode,
    prepMetalMode,
    prepProtonationMode,
    prepFlexMode,
    prepFlexResidues,
    prepLigStripH,
    prepLigCharges,
    prepLigTorsion,
  ].forEach((el) => {
    el.addEventListener('change', () => {
      syncFlexResiduesState();
      onPrepConfigChange?.(readPrepConfig());
    });
  });

  // Discovered binary selector & explicit paths
  dockDiscoveredBinSelect?.addEventListener('change', () => {
    syncDockProfileAndPipeline();
  });

  dockKiteBinInput?.addEventListener('change', () => {
    onBinaryPathChange?.('kite', readOptionalText(dockKiteBinInput));
    syncDockProfileAndPipeline();
  });

  dockVinaBinInput?.addEventListener('change', () => {
    onBinaryPathChange?.('vina', readOptionalText(dockVinaBinInput));
    syncDockProfileAndPipeline();
  });

  btnBrowseKiteBin?.addEventListener('click', async () => {
    const picked = await onPickBinaryFile?.('kite');
    if (typeof picked === 'string' && picked.trim().length > 0 && dockKiteBinInput) {
      dockKiteBinInput.value = picked.trim();
      onBinaryPathChange?.('kite', picked.trim());
      syncDockProfileAndPipeline();
    }
  });

  btnBrowseVinaBin?.addEventListener('click', async () => {
    const picked = await onPickBinaryFile?.('vina');
    if (typeof picked === 'string' && picked.trim().length > 0 && dockVinaBinInput) {
      dockVinaBinInput.value = picked.trim();
      onBinaryPathChange?.('vina', picked.trim());
      syncDockProfileAndPipeline();
    }
  });

  dockLigandSelect?.addEventListener('change', () => {
    const val = String(dockLigandSelect.value || '').trim();
    dockTargetLigandId = val.length > 0 ? val : null;
    syncRunDockingButtonLabel();
  });

  mount.querySelectorAll('[data-dock-pipeline]').forEach((btn) => {
    btn.addEventListener('click', () => {
      dockUserTouchedPipeline = true;
      dockPipeline = btn.dataset.dockPipeline || 'dock';
      syncDockProfileAndPipeline();
    });
  });

  dockPipelineSelect?.addEventListener('change', () => {
    dockUserTouchedPipeline = true;
    dockPipeline = dockPipelineSelect.value || 'dock';
    syncDockProfileAndPipeline();
  });

  dockVinaScoringSelect?.addEventListener('change', () => {
    syncDockProfileAndPipeline();
  });

  dockExhaustivenessInput?.addEventListener('input', () => {
    syncDockProfileAndPipeline();
  });

  dockExhaustivenessInput?.addEventListener('change', () => {
    syncDockProfileAndPipeline();
  });

  dockAllPosesChk?.addEventListener('change', () => {
    dockExportAllPoses = Boolean(dockAllPosesChk.checked);
    syncDockProfileAndPipeline();
  });

  dockUseCalibrationChk?.addEventListener('change', () => {
    syncDockProfileAndPipeline();
  });

  dockThreadsSelect?.addEventListener('change', () => {
    syncScorerChips();
    syncBatchEngineSummary();
    campaignWizard?.onEngineChanged?.();
  });
  dockDeviceSelect?.addEventListener('change', () => {
    syncScorerChips();
    syncBatchEngineSummary();
    campaignWizard?.onEngineChanged?.();
  });
  dockResourcesSelect?.addEventListener('change', () => {
    syncScorerChips();
    syncBatchEngineSummary();
    campaignWizard?.onEngineChanged?.();
  });
  dockModesInput?.addEventListener('input', () => {
    syncScorerChips();
    syncBatchEngineSummary();
    campaignWizard?.onEngineChanged?.();
  });
  dockModesInput?.addEventListener('change', () => {
    syncScorerChips();
    syncBatchEngineSummary();
    campaignWizard?.onEngineChanged?.();
  });
  batchJobsSelect?.addEventListener('change', () => {
    syncScorerChips();
    syncBatchEngineSummary();
    campaignWizard?.onEngineChanged?.();
  });
  mount.querySelector('#dock-affinity-enabled')?.addEventListener('change', () => {
    syncScorerChips();
    syncBatchEngineSummary();
    campaignWizard?.onEngineChanged?.();
  });
  mount.querySelector('#dock-affinity-mode')?.addEventListener('change', () => {
    syncScorerChips();
    syncBatchEngineSummary();
    campaignWizard?.onEngineChanged?.();
  });

  btnDockModeSingle?.addEventListener('click', () => applyDockWorkflowMode('single'));
  btnDockModeBatch?.addEventListener('click', () => applyDockWorkflowMode('batch'));
  dockAdvancedDetails?.addEventListener('toggle', () => {
    if (dockWorkflowMode !== 'batch' && dockBatchTuningWrap) {
      dockBatchTuningWrap.style.display = dockAdvancedDetails.open ? '' : 'none';
    }
  });

  // Docking profile preset chips
  mount.querySelectorAll('[data-dock-profile]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = btn.dataset.dockProfile;
      if (!PROFILE_ENGINE_PRESETS[p]) return;
      dockProfile = p;
      affinityPanel.onProfileSelected(p);
      syncDockProfileAndPipeline();
    });
  });

  // Search component chips -> map cleanly to the matching KITE Apex --mode preset
  mount.querySelectorAll('[data-dock-comp]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (dockPipeline !== 'dock') return;
      const comp = String(btn.dataset.dockComp || '').toLowerCase();
      let nextProf = dockProfile;
      if (comp === 'kite2') {
        nextProf = dockProfile === 'apex_plus' ? 'apex' : 'apex_plus';
      } else if (comp === 'kite3') {
        nextProf = dockProfile === 'apex' || dockProfile === 'apex_plus' ? 'soar' : 'apex';
      } else if (comp === 'gnina') {
        nextProf =
          dockProfile === 'soar' || dockProfile === 'apex' || dockProfile === 'apex_plus'
            ? 'cruise'
            : 'soar';
      } else if (comp === 'qvina2') {
        nextProf = dockProfile === 'hop' ? 'cruise' : 'hop';
      } else if (comp === 'kite_ga') {
        nextProf = 'hop';
      }
      if (!PROFILE_ENGINE_PRESETS[nextProf]) return;
      dockProfile = nextProf;
      affinityPanel.onProfileSelected(nextProf);
      syncDockProfileAndPipeline();
    });
  });

  // Pose Scorer & Boltz-2 GPU Affinity quick chips
  mount.querySelectorAll('[data-dock-scorer]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const kind = btn.dataset.dockScorer;
      if (kind === 'base') {
        if (dockPipeline === 'vina' && dockVinaScoringSelect) {
          dockVinaScoringSelect.value = 'vina_empirical';
        } else {
          affinityPanel.setAffinityEnabledAndMode({ enabled: false, openDetails: false });
        }
        syncDockProfileAndPipeline();
      } else if (kind === 'vinardo') {
        if (dockPipeline === 'vina' && dockVinaScoringSelect) {
          dockVinaScoringSelect.value = 'vinardo';
        }
        syncDockProfileAndPipeline();
      } else if (kind === 'boltz2_hybrid' || kind === 'boltz2_standard') {
        const wantMode = kind === 'boltz2_standard' ? 'standard' : 'hybrid';
        const cur = affinityPanel.getAffinityConfig();
        const togglingOff = Boolean(cur?.enabled) && cur?.mode === wantMode;
        affinityPanel.setAffinityEnabledAndMode({
          enabled: !togglingOff,
          mode: wantMode,
          openDetails: !togglingOff,
        });
        syncDockProfileAndPipeline();
      }
    });
  });

  // Inline prepared PDBQT/SDF override upload pickers
  const wirePreparedPicker = (btnId, clrId, inputId, badgeId, stateKey, fallbackBadge) => {
    const pickBtn = mount.querySelector(btnId);
    const clrBtn = mount.querySelector(clrId);
    const fileIn = mount.querySelector(inputId);
    pickBtn?.addEventListener('click', () => fileIn?.click());
    clrBtn?.addEventListener('click', () => {
      preparedInputsState[stateKey] = null;
      applyPreparedBadge(badgeId, null, fallbackBadge);
    });
    fileIn?.addEventListener('change', async () => {
      const f = fileIn.files?.[0];
      if (f) {
        const payload = await readBrowserFile(f);
        if (payload) {
          preparedInputsState[stateKey] = payload;
          applyPreparedBadge(badgeId, payload, fallbackBadge);
        }
      }
      fileIn.value = '';
    });
  };
  wirePreparedPicker('#btn-pi-vina-rec', '#btn-pi-vina-rec-clear', '#pi-vina-rec-input', '#pi-vina-rec-badge', 'vina_receptor_pdbqt', 'Auto');
  wirePreparedPicker('#btn-pi-vina-lig', '#btn-pi-vina-lig-clear', '#pi-vina-lig-input', '#pi-vina-lig-badge', 'vina_ligand_pdbqt', 'Auto');
  wirePreparedPicker('#btn-pi-ga-rec', '#btn-pi-ga-rec-clear', '#pi-ga-rec-input', '#pi-ga-rec-badge', 'ga_receptor_pdbqt', 'Auto');
  wirePreparedPicker('#btn-pi-gnina-ref', '#btn-pi-gnina-ref-clear', '#pi-gnina-ref-input', '#pi-gnina-ref-badge', 'gnina_reference_sdf', 'None');
  wirePreparedPicker('#btn-pi-ga-ref', '#btn-pi-ga-ref-clear', '#pi-ga-ref-input', '#pi-ga-ref-badge', 'ga_reference_sdf', 'None');

  // CLI utility buttons (Doctor, Calibrate Host, Citations, Licenses)
  const buildUtilityReqBase = () => {
    const cfg = readDockingConfig();
    return {
      kite_bin_path: cfg.execution.kite_bin_path,
      compute_device: cfg.runtime.compute_device,
      resources_pct: cfg.runtime.resources_pct,
      ort_dylib_path: cfg.runtime.ort_dylib_path,
      cuda_visible_devices: cfg.runtime.cuda_visible_devices,
      cnn_model_dir: cfg.runtime.cnn_model_dir,
      mmff94_data_path: cfg.runtime.mmff94_data_path,
    };
  };

  btnApexDoctor?.addEventListener('click', () => {
    const base = buildUtilityReqBase();
    onApexDoctor?.({
      kite_bin_path: base.kite_bin_path,
      compute_device: base.compute_device,
      resources_pct: base.resources_pct,
      ort_dylib_path: base.ort_dylib_path,
      cuda_visible_devices: base.cuda_visible_devices,
      cnn_model_dir: base.cnn_model_dir,
    });
  });

  btnApexCalibrate?.addEventListener('click', () => {
    const cfg = readDockingConfig();
    const base = buildUtilityReqBase();
    onApexCalibrate?.({
      complex_id: complexSelect.value,
      ligand_id: cfg.ligand_id,
      grid_box: {
        center: [...gridBoxState.center],
        size: [...gridBoxState.size],
        padding_angstrom: gridBoxState.padding_angstrom,
      },
      profile: cfg.profile,
      prep: cfg.prep,
      prepared_inputs: cfg.prepared_inputs,
      kite_bin_path: base.kite_bin_path,
      compute_device: base.compute_device,
      output_path: cfg.runtime.calibration_file,
      ort_dylib_path: base.ort_dylib_path,
      cuda_visible_devices: base.cuda_visible_devices,
      cnn_model_dir: base.cnn_model_dir,
      mmff94_data_path: base.mmff94_data_path,
      timeout_secs: cfg.execution.timeout_secs,
    });
  });

  btnApexCite?.addEventListener('click', () => {
    const cfg = readDockingConfig();
    onApexCite?.({
      mode: cfg.pipeline === 'dock' ? cfg.profile : null,
      kite_bin_path: cfg.execution.kite_bin_path,
    });
  });

  btnApexLicenses?.addEventListener('click', () => {
    const cfg = readDockingConfig();
    onApexLicenses?.({
      full: false,
      kite_bin_path: cfg.execution.kite_bin_path,
    });
  });

  // 3-CNN Rescoring & Voxel Diagnostics controls
  btnDiagPosesSdf?.addEventListener('click', () => diagPosesSdfInput?.click());
  btnDiagPosesClear?.addEventListener('click', () => {
    diagPosesSdfPayload = null;
    applyPreparedBadge('#diag-poses-sdf-badge', null, 'Current');
  });
  diagPosesSdfInput?.addEventListener('change', async () => {
    const f = diagPosesSdfInput.files?.[0];
    if (f) {
      const payload = await readBrowserFile(f);
      if (payload) {
        diagPosesSdfPayload = payload;
        applyPreparedBadge('#diag-poses-sdf-badge', payload, 'Current');
      }
    }
    diagPosesSdfInput.value = '';
  });

  btnDiagRecPdbqt?.addEventListener('click', () => diagRecPdbqtInput?.click());
  btnDiagRecClear?.addEventListener('click', () => {
    diagRecPdbqtPayload = null;
    applyPreparedBadge('#diag-rec-pdbqt-badge', null, 'PDB');
  });
  diagRecPdbqtInput?.addEventListener('change', async () => {
    const f = diagRecPdbqtInput.files?.[0];
    if (f) {
      const payload = await readBrowserFile(f);
      if (payload) {
        diagRecPdbqtPayload = payload;
        applyPreparedBadge('#diag-rec-pdbqt-badge', payload, 'PDB');
      }
    }
    diagRecPdbqtInput.value = '';
  });

  const buildDiagScorePayload = (mode) => {
    const cfg = readDockingConfig();
    const fallbackSdf =
      !diagPosesSdfPayload && lastDockingResult?.artifacts?.poses_sdf
        ? { filename: 'poses.sdf', content: lastDockingResult.artifacts.poses_sdf }
        : null;
    return {
      complex_id: complexSelect.value,
      mode,
      ligand_id: cfg.ligand_id,
      poses_sdf: diagPosesSdfPayload || fallbackSdf,
      receptor_pdbqt: diagRecPdbqtPayload,
      prep: cfg.prep,
      runtime: cfg.runtime,
      kite_bin_path: cfg.execution.kite_bin_path,
    };
  };

  btnApexScore?.addEventListener('click', () => {
    onApexScore?.(buildDiagScorePayload('score'));
  });
  btnApexScoreRef?.addEventListener('click', () => {
    onApexScore?.(buildDiagScorePayload('score_reference'));
  });
  btnApexTypeRaw?.addEventListener('click', () => {
    const payload = buildDiagScorePayload('score');
    onApexTypeRaw?.({
      complex_id: payload.complex_id,
      ligand_id: payload.ligand_id,
      poses_sdf: payload.poses_sdf,
      receptor_pdbqt: payload.receptor_pdbqt,
      prep: payload.prep,
      runtime: payload.runtime,
      kite_bin_path: payload.kite_bin_path,
    });
  });

  btnApexVerifyScores?.addEventListener('click', () => {
    const cfg = readDockingConfig();
    const tol = parseFloat(diagScoreTolInput?.value || '0.0001');
    const actualText = String(diagActualJsonInput?.value || '').trim() || lastApexScoreRawJson;
    onApexVerifyScores?.({
      expected_json: String(diagExpectedJsonInput?.value || ''),
      actual_json: actualText,
      max_score_diff: Number.isFinite(tol) ? tol : 1e-4,
      max_affinity_diff: Number.isFinite(tol) ? tol : 1e-4,
      kite_bin_path: cfg.execution.kite_bin_path,
    });
  });

  // Run Docking
  btnRunDocking.addEventListener('click', () => {
    const selectedIds = getSelectedLibraryIds();
    if (
      dockTargetLigandId === TARGET_SELECTED_LIBRARY_BATCH ||
      (!dockTargetLigandId && !activeReceptorHasCrystalLigand && selectedIds.length > 1)
    ) {
      onRunBatchDocking?.();
      return;
    }
    const cfg = readDockingConfig();
    const resolvedLigandId =
      cfg.ligand_id ||
      (!activeReceptorHasCrystalLigand && ligandLibraryItems.length > 0
        ? selectedIds[0] || ligandLibraryItems[0].ligand_id
        : null);
    onRunDocking?.({
      complex_id: complexSelect.value,
      grid_box: {
        center: [...gridBoxState.center],
        size: [...gridBoxState.size],
        padding_angstrom: gridBoxState.padding_angstrom,
      },
      ...cfg,
      ligand_id: resolvedLigandId,
      gridBox: {
        center: [...gridBoxState.center],
        size: [...gridBoxState.size],
        padding_angstrom: gridBoxState.padding_angstrom,
      },
      numModes: cfg.num_modes,
    });
  });

  // Representation toggles
  mount.querySelectorAll('[data-rep]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.rep;
      const nextVal = !repState[key];
      const patch = { [key]: nextVal };
      if (key === 'pocketSticks') patch.pocket = nextVal;
      if (key === 'crystalLigand') crystalOverlayVisible = nextVal;
      sceneAppearanceState = mergeRepresentationsIntoAppearance(sceneAppearanceState, patch);
      repState = extractRepresentationsFromAppearance(sceneAppearanceState);
      syncAppearanceControls();
      onRepresentationChange?.({ ...repState });
    });
  });

  mount.querySelectorAll('[data-analyze-target]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.analyzeTarget === 'crystal' ? 'crystal' : 'pose';
      analyzeLigandTarget = target;
      syncRedockingDisplay();
      onSelectAnalyzeLigandTarget?.(target);
    });
  });

  // View shortcuts (Pocket Focus / Full Complex / Surface + Pocket)
  mount.querySelectorAll('[data-view-shortcut]').forEach((btn) => {
    btn.addEventListener('click', () => {
      onViewShortcut?.(btn.dataset.viewShortcut);
    });
  });

  function syncResidueLabelControls() {
    mount.querySelectorAll('[data-rlabel-scope]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.rlabelScope === residueLabelConfig.scope);
    });
    resLabelFormat.value = residueLabelConfig.format;
    resLabelStyle.value = residueLabelConfig.style;
    resLabelSize.value = String(residueLabelConfig.fontSize);
    resLabelCustomTemplate.value = residueLabelConfig.customTemplate;
    resLabelCustomWrap.style.display = residueLabelConfig.format === 'custom' ? 'block' : 'none';
    resLabelStudioSync.checked = Boolean(residueLabelConfig.showInStudio);
    if (residueLabelConfig.scope === 'off') {
      resLabelsBadge.textContent = 'Off';
      resLabelsBadge.className = 'kite-badge';
    } else {
      resLabelsBadge.textContent = `${residueLabelCount} labels`;
      resLabelsBadge.className = `kite-badge ${residueLabelCount > 0 ? 'ok' : 'accent'}`;
    }
  }

  function emitResidueLabelChange() {
    residueLabelConfig = normalizeResidueLabelConfig(residueLabelConfig);
    syncResidueLabelControls();
    renderDiagram2dViews();
    onResidueLabelConfigChange?.({ ...residueLabelConfig, pinnedKeys: [...residueLabelConfig.pinnedKeys] });
  }

  mount.querySelectorAll('[data-rlabel-scope]').forEach((btn) => {
    btn.addEventListener('click', () => {
      residueLabelConfig.scope = btn.dataset.rlabelScope || 'off';
      emitResidueLabelChange();
    });
  });
  resLabelFormat.addEventListener('change', () => {
    residueLabelConfig.format = resLabelFormat.value;
    emitResidueLabelChange();
  });
  resLabelStyle.addEventListener('change', () => {
    residueLabelConfig.style = resLabelStyle.value;
    emitResidueLabelChange();
  });
  resLabelSize.addEventListener('change', () => {
    residueLabelConfig.fontSize = Number(resLabelSize.value) || 12;
    emitResidueLabelChange();
  });
  resLabelCustomTemplate.addEventListener('input', () => {
    residueLabelConfig.customTemplate = resLabelCustomTemplate.value;
    if (residueLabelConfig.format === 'custom') {
      emitResidueLabelChange();
    }
  });
  resLabelStudioSync.addEventListener('change', () => {
    residueLabelConfig.showInStudio = Boolean(resLabelStudioSync.checked);
    emitResidueLabelChange();
  });
  btnRlabelPinSelected.addEventListener('click', () => {
    const targets = selectedResiduesList.length > 0
      ? selectedResiduesList
      : selectedSeqKey
        ? [selectedSeqKey]
        : [];
    if (targets.length === 0) return;
    const pinnedSet = new Set(residueLabelConfig.pinnedKeys);
    for (const rawK of targets) {
      const nk = normalizeResidueKey(rawK) || String(rawK);
      pinnedSet.add(nk);
    }
    residueLabelConfig.pinnedKeys = [...pinnedSet];
    if (residueLabelConfig.scope === 'off') {
      residueLabelConfig.scope = 'pinned';
    }
    emitResidueLabelChange();
  });
  btnRlabelClearPinned.addEventListener('click', () => {
    residueLabelConfig.pinnedKeys = [];
    emitResidueLabelChange();
  });

  function resolveTuneApplyColor(cid, comp) {
    if (tuneApplyColorOverrides.has(cid)) {
      return Boolean(tuneApplyColorOverrides.get(cid));
    }
    if (
      cid === 'ligand' &&
      sceneAppearanceState.ligandStyle === 'surface' &&
      sceneAppearanceState.ligandSurfaceColorMode === 'uniform'
    ) {
      return true;
    }
    return comp?.colorMode === 'uniform';
  }

  function applyTuneSubPreset(subId) {
    const cid = SCENE_COMPONENT_IDS.includes(activeTuneComponent) ? activeTuneComponent : 'surface';
    const comp = sceneAppearanceState.components[cid];
    if (!comp) return;
    const applyColor = compTuneApplyColor
      ? Boolean(compTuneApplyColor.checked)
      : resolveTuneApplyColor(cid, comp);
    sceneAppearanceState = applyMaterialSubPresetToComponent(sceneAppearanceState, cid, subId, {
      applyColor,
    });
    if (cid === 'ligand' && applyColor && sceneAppearanceState.ligandStyle === 'surface') {
      sceneAppearanceState.ligandSurfaceColorMode = 'uniform';
      sceneAppearanceState.components.ligand.colorMode = 'uniform';
    }
    emitSceneAppearanceChange();
  }

  function syncTunePanel() {
    const cid = SCENE_COMPONENT_IDS.includes(activeTuneComponent) ? activeTuneComponent : 'surface';
    const meta = SCENE_COMPONENT_META[cid];
    const comp = sceneAppearanceState.components[cid];
    const matDef = MATERIAL_TEXTURE_DEFINITIONS[comp.material] || MATERIAL_TEXTURE_DEFINITIONS['satin-studio'];
    const displayLabel =
      cid === 'ligand' && isRedockingActiveState() ? 'Redocked Ligand' : meta.label;
    compTuneTitle.textContent = `${displayLabel} · ${matDef.label}`;
    mount.querySelectorAll('[data-comp-tune]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.compTune === cid);
    });
    const subList = getMaterialSubPresets(comp.material);
    const activeSub = resolveMaterialSubPreset(
      comp.material,
      comp.subPresetId || (cid === 'surface' && comp.material === 'organic-sss' ? sceneAppearanceState.sssPresetId : null)
    );
    if (compTuneSubpresetTitle) {
      compTuneSubpresetTitle.textContent = `${matDef.label} Finishes (${subList.length})`;
    }
    if (compTuneApplyColor) {
      compTuneApplyColor.checked = resolveTuneApplyColor(cid, comp);
    }
    if (activeTuneRenderedMatId !== comp.material) {
      activeTuneRenderedMatId = comp.material;
      if (compTuneSubpresetSelect) {
        compTuneSubpresetSelect.innerHTML = subList
          .map(
            (p) =>
              `<option value="${escapeHtml(p.id)}" ${p.id === activeSub.id ? 'selected' : ''}>${escapeHtml(p.label)}</option>`
          )
          .join('');
      }
      if (compTuneSubpresetChips) {
        compTuneSubpresetChips.innerHTML = subList
          .map(
            (p) =>
              `<button type="button" class="kite-chip sm ${p.id === activeSub.id ? 'active' : ''}" data-mat-subpreset="${escapeHtml(p.id)}" title="${escapeHtml(p.label)}" style="display:inline-flex;align-items:center;gap:5px;"><span style="width:9px;height:9px;border-radius:999px;background:radial-gradient(circle at 35% 35%, ${escapeHtml(p.swatch)}, ${escapeHtml(p.accent)});border:1px solid rgba(22,32,46,0.25);display:inline-block;flex-shrink:0;"></span><span>${escapeHtml(p.shortLabel)}</span></button>`
          )
          .join('');
        compTuneSubpresetChips.querySelectorAll('[data-mat-subpreset]').forEach((btn) => {
          btn.addEventListener('click', () => {
            applyTuneSubPreset(btn.dataset.matSubpreset);
          });
        });
      }
    }
    if (compTuneSubpresetSelect) {
      compTuneSubpresetSelect.value = activeSub.id;
    }
    compTuneSubpresetChips?.querySelectorAll('[data-mat-subpreset]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.matSubpreset === activeSub.id);
    });
    const modeLabels = {
      cpk: 'CPK Elements',
      chain: 'Chain Palette',
      uniform: 'Uniform Color',
      sasa: 'SASA Exposure',
    };
    compTuneColormode.innerHTML = meta.allowColorModes
      .map(
        (m) =>
          `<option value="${m}" ${m === comp.colorMode ? 'selected' : ''}>${modeLabels[m] || m}</option>`
      )
      .join('');
    compTuneColormode.value = comp.colorMode;
    compTuneRoughness.value = comp.roughness.toFixed(2);
    compTuneRoughnessVal.textContent = comp.roughness.toFixed(2);
    compTuneMetalness.value = comp.metalness.toFixed(2);
    compTuneMetalnessVal.textContent = comp.metalness.toFixed(2);
    compTuneOpacity.value = comp.opacity.toFixed(2);
    compTuneOpacityVal.textContent = comp.opacity.toFixed(2);
    compTuneScale.value = comp.textureScale.toFixed(2);
    compTuneScaleVal.textContent = comp.textureScale.toFixed(1);
    const showIor =
      comp.material === 'frosted-glass' ||
      comp.material === 'organic-sss' ||
      comp.material === 'iridescent-pearl';
    if (compTuneIorField) {
      compTuneIorField.style.display = showIor ? 'flex' : 'none';
    }
    if (showIor && compTuneIor) {
      const rawIor =
        comp.material === 'organic-sss'
          ? (comp.sssProfile?.ior ?? matDef.defaults?.ior ?? 1.38)
          : comp.material === 'iridescent-pearl'
            ? (comp.materialProfile?.iridescenceIOR ?? matDef.defaults?.iridescenceIOR ?? 1.42)
            : (comp.materialProfile?.ior ?? matDef.defaults?.ior ?? 1.48);
      const curIor = Math.round(Math.min(2.4, Math.max(1.0, Number(rawIor) || 1.48)) * 100) / 100;
      compTuneIor.value = curIor.toFixed(2);
      if (compTuneIorVal) {
        const tag =
          curIor <= 1.05
            ? 'Air'
            : curIor <= 1.24
              ? 'Veil'
              : curIor <= 1.35
                ? 'Ice/Water'
                : curIor <= 1.45
                  ? 'Wax/Gel'
                  : curIor <= 1.56
                    ? 'Glass/Quartz'
                    : curIor <= 1.85
                      ? 'Crystal'
                      : 'Diamond';
        compTuneIorVal.textContent = `${curIor.toFixed(2)} · ${tag}`;
      }
    }
    const isGlassMat = comp.material === 'frosted-glass';
    if (compTuneGlassOptics) {
      compTuneGlassOptics.style.display = isGlassMat ? 'block' : 'none';
    }
    if (isGlassMat) {
      const mp = comp.materialProfile || {};
      const defs = matDef.defaults || {};
      const curFres = Math.min(1, Math.max(0, Number(mp.fresnelFalloff ?? defs.fresnelFalloff ?? 0.72)));
      const curTrans = Math.min(1, Math.max(0, Number(mp.transmission ?? defs.transmission ?? 0.94)));
      const curThick = Math.min(6, Math.max(0, Number(mp.thickness ?? defs.thickness ?? 0.0)));
      const curDisp = Math.min(3, Math.max(0, Number(mp.dispersion ?? defs.dispersion ?? 0.0)));
      if (compTuneFresnel) compTuneFresnel.value = curFres.toFixed(2);
      if (compTuneFresnelVal) compTuneFresnelVal.textContent = `${Math.round(curFres * 100)}%`;
      if (compTuneTransmission) compTuneTransmission.value = curTrans.toFixed(2);
      if (compTuneTransmissionVal) compTuneTransmissionVal.textContent = `${Math.round(curTrans * 100)}%`;
      if (compTuneThickness) compTuneThickness.value = curThick.toFixed(1);
      if (compTuneThicknessVal) {
        compTuneThicknessVal.textContent = curThick <= 0.05 ? 'Thin-Wall' : `${curThick.toFixed(1)} Solid`;
      }
      if (compTuneDispersion) compTuneDispersion.value = curDisp.toFixed(2);
      if (compTuneDispersionVal) compTuneDispersionVal.textContent = curDisp.toFixed(2);
    }
    if (compTuneCartoonGeom) {
      compTuneCartoonGeom.style.display = cid === 'cartoon' ? 'block' : 'none';
    }
    const cartQualId = sceneAppearanceState.cartoonQuality || 'high';
    const cartSmoothNum = Number(sceneAppearanceState.cartoonSmoothness ?? 5);
    const cartSpec = resolveCartoonQualitySpec(cartQualId);
    if (studioCartoonQuality) studioCartoonQuality.value = cartQualId;
    if (studioCartoonSmooth) studioCartoonSmooth.value = String(cartSmoothNum);
    if (studioCartoonSmoothVal) studioCartoonSmoothVal.textContent = String(cartSmoothNum);
    if (studioCartoonReadout) {
      studioCartoonReadout.textContent = `Ribbon · ${cartSpec.label} · ${cartSpec.subPerRes}×${cartSpec.ringSegs} segs · Smooth ${cartSmoothNum}`;
    }
    if (compTuneSurfaceGeom) {
      compTuneSurfaceGeom.style.display = cid === 'surface' ? 'block' : 'none';
    }
    if (studioSurfaceMode) studioSurfaceMode.value = sceneAppearanceState.surfaceMode || 'ses';
    if (studioSurfaceQuality) studioSurfaceQuality.value = sceneAppearanceState.surfaceQuality || 'high';
    if (studioSurfaceProbe) {
      studioSurfaceProbe.value = Number(sceneAppearanceState.surfaceProbeRadius ?? 1.4).toFixed(1);
      studioSurfaceProbe.disabled = sceneAppearanceState.surfaceMode === 'vdw';
    }
    const smoothStr = String(Number(sceneAppearanceState.surfaceSmoothness ?? 6));
    if (studioSurfaceSmooth) studioSurfaceSmooth.value = smoothStr;
    if (studioSurfaceSmoothVal) studioSurfaceSmoothVal.textContent = smoothStr;
    if (compTuneLigandGeom) {
      compTuneLigandGeom.style.display = cid === 'ligand' ? 'block' : 'none';
    }
    const curLigStyle = sceneAppearanceState.ligandStyle || 'ball-and-stick';
    const isLigSurf = curLigStyle === 'surface';
    if (studioLigandStyle) studioLigandStyle.value = curLigStyle;
    if (studioLigandSurfaceMode) {
      studioLigandSurfaceMode.value = sceneAppearanceState.ligandSurfaceMode || 'ses';
      studioLigandSurfaceMode.disabled = !isLigSurf;
    }
    if (studioLigandSurfaceColormode) {
      studioLigandSurfaceColormode.value = sceneAppearanceState.ligandSurfaceColorMode || 'polarity';
      studioLigandSurfaceColormode.disabled = !isLigSurf;
    }
    const ligOp = Number(sceneAppearanceState.ligandSurfaceOpacity ?? 1.0);
    if (studioLigandSurfaceOpacity) {
      studioLigandSurfaceOpacity.value = ligOp.toFixed(2);
      studioLigandSurfaceOpacity.disabled = !isLigSurf;
    }
    if (studioLigandSurfaceOpacityVal) {
      studioLigandSurfaceOpacityVal.textContent = `${Math.round(ligOp * 100)}%`;
    }
    if (compTuneCrystalGeom) {
      compTuneCrystalGeom.style.display = cid === 'crystalLigand' ? 'block' : 'none';
    }
    if (studioCrystalLigandStyle) {
      studioCrystalLigandStyle.value = sceneAppearanceState.crystalLigandStyle || 'sticks';
    }
  }

  function syncAppearanceControls() {
    repState = extractRepresentationsFromAppearance(sceneAppearanceState);
    crystalOverlayVisible = Boolean(sceneAppearanceState.components?.crystalLigand?.visible ?? true);
    mount.querySelectorAll('[data-rep]').forEach((btn) => {
      btn.classList.toggle('active', Boolean(repState[btn.dataset.rep]));
    });
    const curLigStyle = sceneAppearanceState.ligandStyle || 'ball-and-stick';
    if (dockLigandStyleSelect) dockLigandStyleSelect.value = curLigStyle;
    mount.querySelectorAll('[data-ligand-style]').forEach((btn) => {
      const isAct = btn.dataset.ligandStyle === curLigStyle;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-pressed', isAct ? 'true' : 'false');
    });
    if (ligandSurfaceControls) {
      ligandSurfaceControls.style.display = curLigStyle === 'surface' ? 'grid' : 'none';
    }
    if (ligandSurfaceMode) {
      ligandSurfaceMode.value = sceneAppearanceState.ligandSurfaceMode || 'ses';
    }
    if (ligandSurfaceColormode) {
      ligandSurfaceColormode.value = sceneAppearanceState.ligandSurfaceColorMode || 'polarity';
    }
    const ligOp = Number(sceneAppearanceState.ligandSurfaceOpacity ?? 1.0);
    if (ligandSurfaceOpacity) ligandSurfaceOpacity.value = ligOp.toFixed(2);
    if (ligandSurfaceOpacityVal) ligandSurfaceOpacityVal.textContent = `${Math.round(ligOp * 100)}%`;

    const ligComp = sceneAppearanceState.components.ligand;
    if (analyzeLigandMaterial) analyzeLigandMaterial.value = ligComp.material;
    if (analyzeLigandColormode) analyzeLigandColormode.value = ligComp.colorMode;
    if (analyzeLigandColor) analyzeLigandColor.value = ligComp.color;

    const crystComp = sceneAppearanceState.components.crystalLigand;
    if (analyzeCrystalStyle) {
      analyzeCrystalStyle.value = sceneAppearanceState.crystalLigandStyle || 'sticks';
    }
    if (analyzeCrystalMaterial) analyzeCrystalMaterial.value = crystComp.material;
    if (analyzeCrystalColormode) analyzeCrystalColormode.value = crystComp.colorMode;
    if (analyzeCrystalColor) analyzeCrystalColor.value = crystComp.color;
    studioBgSelect.value = sceneAppearanceState.background;
    studioLightingSelect.value = sceneAppearanceState.lighting;
    const aoNum = Number(sceneAppearanceState.ambientOcclusion ?? 0.62);
    if (studioAoSlider) studioAoSlider.value = aoNum.toFixed(2);
    if (studioAoVal) studioAoVal.textContent = `${Math.round(aoNum * 100)}%`;
    if (studioCastShadows) studioCastShadows.checked = sceneAppearanceState.castShadows !== false;
    const shStrNum = Number(sceneAppearanceState.shadowStrength ?? 0.5);
    if (studioShadowStrength) {
      studioShadowStrength.value = shStrNum.toFixed(2);
      studioShadowStrength.disabled = sceneAppearanceState.castShadows === false;
    }
    if (studioShadowStrengthVal) studioShadowStrengthVal.textContent = `${Math.round(shStrNum * 100)}%`;
    studioIncludeLabels.checked = Boolean(sceneAppearanceState.includeLabels);
    if (surfaceModeSelect) surfaceModeSelect.value = sceneAppearanceState.surfaceMode || 'ses';
    if (surfaceQualitySelect) surfaceQualitySelect.value = sceneAppearanceState.surfaceQuality || 'high';
    if (surfaceProbeInput) {
      surfaceProbeInput.value = Number(sceneAppearanceState.surfaceProbeRadius ?? 1.4).toFixed(1);
      surfaceProbeInput.disabled = sceneAppearanceState.surfaceMode === 'vdw';
    }
    const smoothStr = String(Number(sceneAppearanceState.surfaceSmoothness ?? 6));
    if (surfaceSmoothInput) surfaceSmoothInput.value = smoothStr;
    if (surfaceSmoothVal) surfaceSmoothVal.textContent = smoothStr;
    const cartQual = sceneAppearanceState.cartoonQuality || 'high';
    const cartSmoothStr = String(Number(sceneAppearanceState.cartoonSmoothness ?? 5));
    if (cartoonQualitySelect) cartoonQualitySelect.value = cartQual;
    if (cartoonSmoothInput) cartoonSmoothInput.value = cartSmoothStr;
    if (cartoonSmoothVal) cartoonSmoothVal.textContent = cartSmoothStr;
    renderSurfaceSasaReadout();
    for (const cid of SCENE_COMPONENT_IDS) {
      const comp = sceneAppearanceState.components[cid];
      const visEl = mount.querySelector(`[data-comp-vis="${cid}"]`);
      const matEl = mount.querySelector(`[data-comp-mat="${cid}"]`);
      const colEl = mount.querySelector(`[data-comp-color="${cid}"]`);
      if (visEl) visEl.checked = Boolean(comp.visible);
      if (matEl) matEl.value = comp.material;
      if (colEl) colEl.value = comp.color;
    }
    syncTunePanel();
    syncRedockingDisplay();
    syncViewOpticsAll();
    manualLightRigCtrl?.sync?.();
  }

  function renderSurfaceSasaReadout() {
    let text = '';
    let cls = 'kite-sasa-readout';
    if (!surfaceMetricsState) {
      const mOpt = SURFACE_MODE_OPTIONS.find((m) => m.id === sceneAppearanceState.surfaceMode);
      const qOpt = SURFACE_QUALITY_OPTIONS.find((q) => q.id === sceneAppearanceState.surfaceQuality);
      const label = mOpt ? mOpt.label : 'SES (Connolly)';
      const qLabel = qOpt ? qOpt.label : 'High (0.35 Å)';
      const smoothNum = Number(sceneAppearanceState.surfaceSmoothness ?? 6);
      const pStr =
        sceneAppearanceState.surfaceMode === 'vdw'
          ? '0.0 Å'
          : `${Number(sceneAppearanceState.surfaceProbeRadius ?? 1.4).toFixed(1)} Å`;
      text = `Surface standby · ${label} ${pStr} · ${qLabel} · Smooth ${smoothNum}`;
    } else {
      const m = surfaceMetricsState;
      const modeTag = String(m.mode || 'ses').toUpperCase();
      const total = Number(m.total_sasa_angstrom2 || 0).toFixed(0);
      const buried = Number(m.buried_sasa_angstrom2 || 0).toFixed(0);
      const clearStr =
        m.min_ligand_clearance_angstrom !== null && m.min_ligand_clearance_angstrom !== undefined
          ? ` · Clear ${Number(m.min_ligand_clearance_angstrom).toFixed(2)} Å (${m.clashing_ligand_atoms} clash)`
          : '';
      const triStr = Number(m.triangle_count) > 0 ? ` · ${Math.round(Number(m.triangle_count) / 1000)}k tris` : '';
      text = `${modeTag} ${Number(m.probe_radius_angstrom || 0).toFixed(1)} Å · SASA ${total} Å² · ΔSASA ${buried} Å²${clearStr}${triStr}`;
      cls = m.clashing_ligand_atoms > 0 ? 'kite-sasa-readout warn' : 'kite-sasa-readout ok';
    }
    for (const el of [surfaceSasaReadout, studioSurfaceReadout]) {
      if (el) {
        el.textContent = text;
        el.className = cls;
      }
    }
  }

  function emitSceneAppearanceChange() {
    sceneAppearanceState = normalizeSceneAppearance(sceneAppearanceState);
    syncAppearanceControls();
    syncSequenceResidueClasses(false);
    residueSelectionCtrl?.sync();
    onSceneAppearanceChange?.(normalizeSceneAppearance(sceneAppearanceState));
  }

  const updateSurfaceModeFromControl = (val) => {
    sceneAppearanceState.surfaceMode = val;
    surfaceMetricsState = null;
    emitSceneAppearanceChange();
  };
  const updateSurfaceQualityFromControl = (val) => {
    sceneAppearanceState.surfaceQuality = val;
    surfaceMetricsState = null;
    emitSceneAppearanceChange();
  };
  const updateSurfaceProbeFromControl = (val) => {
    sceneAppearanceState.surfaceProbeRadius = Number(val);
    surfaceMetricsState = null;
    emitSceneAppearanceChange();
  };
  const updateSurfaceSmoothFromControl = (val) => {
    sceneAppearanceState.surfaceSmoothness = Math.round(Number(val));
    surfaceMetricsState = null;
    emitSceneAppearanceChange();
  };
  const updateCartoonQualityFromControl = (val) => {
    sceneAppearanceState.cartoonQuality = val;
    emitSceneAppearanceChange();
  };
  const updateCartoonSmoothFromControl = (val) => {
    sceneAppearanceState.cartoonSmoothness = Math.max(0, Math.min(10, Math.round(Number(val))));
    emitSceneAppearanceChange();
  };

  let sideViewVisibleMolstar = false;
  let sideViewVisibleStudio = false;
  let sideViewProfileMolstar = null;
  let sideViewProfileStudio = null;

  const btnMolstarSideView = mount.querySelector('#btn-molstar-sideview');
  const btnStudioSideView = mount.querySelector('#btn-studio-sideview');
  const molstarSideViewHud = new SideViewHud(mount.querySelector('#molstar-sideview-mount'), {
    title: 'Side View',
    onOpticsChange: (nextVo) => applyViewOpticsFromUi(nextVo, { replace: true }),
    onAutoPocketSlab: () => onAutoPocketSlab?.(),
    onReset: () => applyViewOpticsFromUi(createDefaultViewOptics(), { replace: true }),
    onClose: () => setSideViewHudVisible(false, 'molstar'),
  });
  const studioSideViewHud = new SideViewHud(mount.querySelector('#studio-sideview-mount'), {
    title: 'Studio Side View',
    onOpticsChange: (nextVo) => applyViewOpticsFromUi(nextVo, { replace: true }),
    onAutoPocketSlab: () => onAutoPocketSlab?.(),
    onReset: () => applyViewOpticsFromUi(createDefaultViewOptics(), { replace: true }),
    onClose: () => setSideViewHudVisible(false, 'studio'),
  });

  function setSideViewHudVisible(visible, pane = 'all') {
    const show = Boolean(visible);
    if (pane === 'molstar' || pane === 'all') {
      sideViewVisibleMolstar = show;
      molstarSideViewHud.setVisible(show);
      if (btnMolstarSideView) {
        btnMolstarSideView.classList.toggle('active', show);
        btnMolstarSideView.setAttribute('aria-pressed', show ? 'true' : 'false');
      }
      analyzeViewOpticsCtrl.setSideViewActive(show);
    }
    if (pane === 'studio' || pane === 'all') {
      sideViewVisibleStudio = show;
      studioSideViewHud.setVisible(show);
      if (btnStudioSideView) {
        btnStudioSideView.classList.toggle('active', show);
        btnStudioSideView.setAttribute('aria-pressed', show ? 'true' : 'false');
      }
      studioViewOpticsCtrl.setSideViewActive(show);
    }
    if (show) {
      onToggleSideView?.({ visible: show, pane });
    }
  }

  function applyViewOpticsFromUi(patchOrFull, { replace = false } = {}) {
    const prevVo = normalizeViewOptics(sceneAppearanceState.viewOptics);
    const nextVo = normalizeViewOptics(
      replace ? patchOrFull : { ...prevVo, ...(patchOrFull || {}) }
    );
    sceneAppearanceState = normalizeSceneAppearance({
      ...sceneAppearanceState,
      viewOptics: nextVo,
    });
    syncViewOpticsAll();
    onViewOpticsChange?.({ ...nextVo }, { replace });
  }

  const analyzeViewOpticsCtrl = createViewOpticsPanelController({
    mount,
    prefix: 'analyze',
    getOptics: () => sceneAppearanceState.viewOptics,
    onPatchOptics: (patch, opts) => applyViewOpticsFromUi(patch, opts),
    onAutoPocketSlab: () => onAutoPocketSlab?.(),
    onToggleSideView: () => setSideViewHudVisible(!sideViewVisibleMolstar, 'molstar'),
  });
  const studioViewOpticsCtrl = createViewOpticsPanelController({
    mount,
    prefix: 'studio',
    getOptics: () => sceneAppearanceState.viewOptics,
    onPatchOptics: (patch, opts) => applyViewOpticsFromUi(patch, opts),
    onAutoPocketSlab: () => onAutoPocketSlab?.(),
    onToggleSideView: () => setSideViewHudVisible(!sideViewVisibleStudio, 'studio'),
  });
  analyzeViewOpticsCtrl.bind();
  studioViewOpticsCtrl.bind();

  btnMolstarSideView?.addEventListener('click', () => {
    setSideViewHudVisible(!sideViewVisibleMolstar, 'molstar');
  });
  btnStudioSideView?.addEventListener('click', () => {
    setSideViewHudVisible(!sideViewVisibleStudio, 'studio');
  });

  function syncViewOpticsAll() {
    const vo = normalizeViewOptics(sceneAppearanceState.viewOptics);
    analyzeViewOpticsCtrl.sync(vo);
    studioViewOpticsCtrl.sync(vo);
    molstarSideViewHud.setState(vo, sideViewProfileMolstar);
    studioSideViewHud.setState(vo, sideViewProfileStudio);
  }
  syncViewOpticsAll();

  surfaceModeSelect?.addEventListener('change', () => updateSurfaceModeFromControl(surfaceModeSelect.value));
  studioSurfaceMode?.addEventListener('change', () => updateSurfaceModeFromControl(studioSurfaceMode.value));
  surfaceQualitySelect?.addEventListener('change', () => updateSurfaceQualityFromControl(surfaceQualitySelect.value));
  studioSurfaceQuality?.addEventListener('change', () => updateSurfaceQualityFromControl(studioSurfaceQuality.value));
  surfaceProbeInput?.addEventListener('change', () => updateSurfaceProbeFromControl(surfaceProbeInput.value));
  studioSurfaceProbe?.addEventListener('change', () => updateSurfaceProbeFromControl(studioSurfaceProbe.value));
  surfaceSmoothInput?.addEventListener('input', () => {
    if (surfaceSmoothVal) surfaceSmoothVal.textContent = String(Math.round(Number(surfaceSmoothInput.value)));
    if (studioSurfaceSmoothVal) studioSurfaceSmoothVal.textContent = String(Math.round(Number(surfaceSmoothInput.value)));
  });
  studioSurfaceSmooth?.addEventListener('input', () => {
    if (studioSurfaceSmoothVal) studioSurfaceSmoothVal.textContent = String(Math.round(Number(studioSurfaceSmooth.value)));
    if (surfaceSmoothVal) surfaceSmoothVal.textContent = String(Math.round(Number(studioSurfaceSmooth.value)));
  });
  surfaceSmoothInput?.addEventListener('change', () => updateSurfaceSmoothFromControl(surfaceSmoothInput.value));
  studioSurfaceSmooth?.addEventListener('change', () => updateSurfaceSmoothFromControl(studioSurfaceSmooth.value));

  cartoonQualitySelect?.addEventListener('change', () => updateCartoonQualityFromControl(cartoonQualitySelect.value));
  studioCartoonQuality?.addEventListener('change', () => updateCartoonQualityFromControl(studioCartoonQuality.value));
  cartoonSmoothInput?.addEventListener('input', () => {
    const v = String(Math.round(Number(cartoonSmoothInput.value)));
    if (cartoonSmoothVal) cartoonSmoothVal.textContent = v;
    if (studioCartoonSmoothVal) studioCartoonSmoothVal.textContent = v;
  });
  studioCartoonSmooth?.addEventListener('input', () => {
    const v = String(Math.round(Number(studioCartoonSmooth.value)));
    if (studioCartoonSmoothVal) studioCartoonSmoothVal.textContent = v;
    if (cartoonSmoothVal) cartoonSmoothVal.textContent = v;
  });
  cartoonSmoothInput?.addEventListener('change', () => updateCartoonSmoothFromControl(cartoonSmoothInput.value));
  studioCartoonSmooth?.addEventListener('change', () => updateCartoonSmoothFromControl(studioCartoonSmooth.value));

  const updateLigandStyleFromControl = (val) => {
    sceneAppearanceState.ligandStyle = val;
    emitSceneAppearanceChange();
  };
  const updateLigandSurfModeFromControl = (val) => {
    sceneAppearanceState.ligandSurfaceMode = val;
    emitSceneAppearanceChange();
  };
  const updateLigandSurfColorFromControl = (val) => {
    sceneAppearanceState.ligandSurfaceColorMode = val;
    if (sceneAppearanceState.components?.ligand) {
      sceneAppearanceState.components.ligand.colorMode = val === 'uniform' ? 'uniform' : 'cpk';
    }
    emitSceneAppearanceChange();
  };
  const updateLigandSurfOpacityFromControl = (val) => {
    sceneAppearanceState.ligandSurfaceOpacity = Number(val);
    emitSceneAppearanceChange();
  };

  dockLigandStyleSelect?.addEventListener('change', () => updateLigandStyleFromControl(dockLigandStyleSelect.value));
  studioLigandStyle?.addEventListener('change', () => updateLigandStyleFromControl(studioLigandStyle.value));
  mount.querySelectorAll('[data-ligand-style]').forEach((btn) => {
    btn.addEventListener('click', () => updateLigandStyleFromControl(btn.dataset.ligandStyle));
  });

  const updateCrystalLigandStyleFromControl = (val) => {
    sceneAppearanceState.crystalLigandStyle = val;
    emitSceneAppearanceChange();
  };
  analyzeCrystalStyle?.addEventListener('change', () =>
    updateCrystalLigandStyleFromControl(analyzeCrystalStyle.value)
  );
  studioCrystalLigandStyle?.addEventListener('change', () =>
    updateCrystalLigandStyleFromControl(studioCrystalLigandStyle.value)
  );

  function setComponentMaterialKeepColor(cid, matId) {
    const matDef = MATERIAL_TEXTURE_DEFINITIONS[matId];
    if (!sceneAppearanceState.components[cid] || !matDef) return;
    const d = matDef.defaults;
    const defSub = resolveMaterialSubPreset(matId, null);
    const nextComp = {
      ...sceneAppearanceState.components[cid],
      material: matId,
      subPresetId: defSub?.id || null,
      roughness: d.roughness,
      metalness: d.metalness,
      opacity: d.opacity ?? 1.0,
      textureScale: d.textureScale ?? 1.5,
    };
    if (matId === 'organic-sss' && defSub?.surface?.sssProfile) {
      nextComp.sssProfile = { ...defSub.surface.sssProfile };
      delete nextComp.materialProfile;
    } else if (defSub?.materialProfile) {
      nextComp.materialProfile = { ...defSub.materialProfile };
      delete nextComp.sssProfile;
    } else {
      delete nextComp.sssProfile;
      delete nextComp.materialProfile;
    }
    sceneAppearanceState.components[cid] = nextComp;
    activeTuneComponent = cid;
    emitSceneAppearanceChange();
  }

  function bindComponentAppearanceControls(cid, { materialEl, colorModeEl, colorEl, extraColorEls = [] } = {}) {
    materialEl?.addEventListener('change', () => {
      setComponentMaterialKeepColor(cid, materialEl.value);
    });
    colorModeEl?.addEventListener('change', () => {
      if (sceneAppearanceState.components[cid]) {
        sceneAppearanceState.components[cid].colorMode = colorModeEl.value;
        activeTuneComponent = cid;
        emitSceneAppearanceChange();
      }
    });
    for (const el of [colorEl, ...extraColorEls].filter(Boolean)) {
      el.addEventListener('input', () => {
        if (sceneAppearanceState.components[cid]) {
          sceneAppearanceState.components[cid].color = el.value;
          activeTuneComponent = cid;
          emitSceneAppearanceChange();
        }
      });
    }
  }
  bindComponentAppearanceControls('ligand', {
    materialEl: analyzeLigandMaterial,
    colorModeEl: analyzeLigandColormode,
    colorEl: analyzeLigandColor,
    extraColorEls: [dockPoseColor],
  });
  bindComponentAppearanceControls('crystalLigand', {
    materialEl: analyzeCrystalMaterial,
    colorModeEl: analyzeCrystalColormode,
    colorEl: analyzeCrystalColor,
    extraColorEls: [dockCrystalColor],
  });
  ligandSurfaceMode?.addEventListener('change', () => updateLigandSurfModeFromControl(ligandSurfaceMode.value));
  studioLigandSurfaceMode?.addEventListener('change', () => updateLigandSurfModeFromControl(studioLigandSurfaceMode.value));
  ligandSurfaceColormode?.addEventListener('change', () => updateLigandSurfColorFromControl(ligandSurfaceColormode.value));
  studioLigandSurfaceColormode?.addEventListener('change', () => updateLigandSurfColorFromControl(studioLigandSurfaceColormode.value));
  ligandSurfaceOpacity?.addEventListener('input', () => {
    const pct = `${Math.round(Number(ligandSurfaceOpacity.value) * 100)}%`;
    if (ligandSurfaceOpacityVal) ligandSurfaceOpacityVal.textContent = pct;
    if (studioLigandSurfaceOpacityVal) studioLigandSurfaceOpacityVal.textContent = pct;
  });
  studioLigandSurfaceOpacity?.addEventListener('input', () => {
    const pct = `${Math.round(Number(studioLigandSurfaceOpacity.value) * 100)}%`;
    if (studioLigandSurfaceOpacityVal) studioLigandSurfaceOpacityVal.textContent = pct;
    if (ligandSurfaceOpacityVal) ligandSurfaceOpacityVal.textContent = pct;
  });
  ligandSurfaceOpacity?.addEventListener('change', () => updateLigandSurfOpacityFromControl(ligandSurfaceOpacity.value));
  studioLigandSurfaceOpacity?.addEventListener('change', () => updateLigandSurfOpacityFromControl(studioLigandSurfaceOpacity.value));

  studioBgSelect.addEventListener('change', () => {
    const opt = STUDIO_BACKGROUND_OPTIONS.find((b) => b.id === studioBgSelect.value);
    sceneAppearanceState.background = studioBgSelect.value;
    if (opt) sceneAppearanceState.backgroundHex = opt.hex;
    emitSceneAppearanceChange();
  });
  studioLightingSelect.addEventListener('change', () => {
    sceneAppearanceState.lighting = studioLightingSelect.value;
    sceneAppearanceState.lightRig = createDefaultLightRig(sceneAppearanceState.lighting);
    emitSceneAppearanceChange();
  });
  studioAoSlider?.addEventListener('input', () => {
    const v = Math.min(1, Math.max(0, Number(studioAoSlider.value) || 0));
    if (studioAoVal) studioAoVal.textContent = `${Math.round(v * 100)}%`;
  });
  studioAoSlider?.addEventListener('change', () => {
    const v = Math.min(1, Math.max(0, Number(studioAoSlider.value) || 0));
    sceneAppearanceState.ambientOcclusion = Math.round(v * 100) / 100;
    if (studioAoVal) studioAoVal.textContent = `${Math.round(v * 100)}%`;
    emitSceneAppearanceChange();
  });
  studioCastShadows?.addEventListener('change', () => {
    sceneAppearanceState.castShadows = Boolean(studioCastShadows.checked);
    emitSceneAppearanceChange();
  });
  studioShadowStrength?.addEventListener('input', () => {
    const v = Math.min(1, Math.max(0, Number(studioShadowStrength.value) || 0));
    if (studioShadowStrengthVal) studioShadowStrengthVal.textContent = `${Math.round(v * 100)}%`;
  });
  studioShadowStrength?.addEventListener('change', () => {
    const v = Math.min(1, Math.max(0, Number(studioShadowStrength.value) || 0));
    sceneAppearanceState.shadowStrength = Math.round(v * 100) / 100;
    if (studioShadowStrengthVal) studioShadowStrengthVal.textContent = `${Math.round(v * 100)}%`;
    emitSceneAppearanceChange();
  });
  compTuneApplyColor?.addEventListener('change', () => {
    const cid = SCENE_COMPONENT_IDS.includes(activeTuneComponent) ? activeTuneComponent : 'surface';
    tuneApplyColorOverrides.set(cid, Boolean(compTuneApplyColor.checked));
  });
  compTuneSubpresetSelect?.addEventListener('change', () => {
    applyTuneSubPreset(compTuneSubpresetSelect.value);
  });
  studioIncludeLabels.addEventListener('change', () => {
    sceneAppearanceState.includeLabels = Boolean(studioIncludeLabels.checked);
    emitSceneAppearanceChange();
  });

  mount.querySelectorAll('[data-comp-vis]').forEach((cb) => {
    cb.addEventListener('change', () => {
      const cid = cb.dataset.compVis;
      if (sceneAppearanceState.components[cid]) {
        sceneAppearanceState.components[cid].visible = Boolean(cb.checked);
        emitSceneAppearanceChange();
      }
    });
  });

  mount.querySelectorAll('[data-comp-mat]').forEach((sel) => {
    sel.addEventListener('change', () => {
      setComponentMaterialKeepColor(sel.dataset.compMat, sel.value);
    });
  });

  mount.querySelectorAll('[data-comp-color]').forEach((inp) => {
    inp.addEventListener('input', () => {
      const cid = inp.dataset.compColor;
      if (sceneAppearanceState.components[cid]) {
        sceneAppearanceState.components[cid].color = inp.value;
        emitSceneAppearanceChange();
      }
    });
  });

  mount.querySelectorAll('[data-comp-tune]').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeTuneComponent = btn.dataset.compTune;
      syncTunePanel();
    });
  });

  compTuneColormode.addEventListener('change', () => {
    sceneAppearanceState.components[activeTuneComponent].colorMode = compTuneColormode.value;
    emitSceneAppearanceChange();
  });
  compTuneRoughness.addEventListener('change', () => {
    sceneAppearanceState.components[activeTuneComponent].roughness = Number(compTuneRoughness.value);
    emitSceneAppearanceChange();
  });
  compTuneMetalness.addEventListener('change', () => {
    sceneAppearanceState.components[activeTuneComponent].metalness = Number(compTuneMetalness.value);
    emitSceneAppearanceChange();
  });
  compTuneOpacity.addEventListener('change', () => {
    sceneAppearanceState.components[activeTuneComponent].opacity = Number(compTuneOpacity.value);
    emitSceneAppearanceChange();
  });
  compTuneScale.addEventListener('change', () => {
    sceneAppearanceState.components[activeTuneComponent].textureScale = Number(compTuneScale.value);
    emitSceneAppearanceChange();
  });
  compTuneIor?.addEventListener('input', () => {
    const v = Math.round(Math.min(2.4, Math.max(1.0, Number(compTuneIor.value) || 1.48)) * 100) / 100;
    if (compTuneIorVal) {
      const tag =
        v <= 1.05
          ? 'Air'
          : v <= 1.24
            ? 'Veil'
            : v <= 1.35
              ? 'Ice/Water'
              : v <= 1.45
                ? 'Wax/Gel'
                : v <= 1.56
                  ? 'Glass/Quartz'
                  : v <= 1.85
                    ? 'Crystal'
                    : 'Diamond';
      compTuneIorVal.textContent = `${v.toFixed(2)} · ${tag}`;
    }
  });
  compTuneIor?.addEventListener('change', () => {
    const comp = sceneAppearanceState.components[activeTuneComponent];
    if (!comp) return;
    const v = Math.round(Math.min(2.4, Math.max(1.0, Number(compTuneIor.value) || 1.48)) * 100) / 100;
    if (comp.material === 'organic-sss') {
      comp.sssProfile = { ...(comp.sssProfile || {}), ior: v };
    } else if (comp.material === 'iridescent-pearl') {
      comp.materialProfile = { ...(comp.materialProfile || {}), iridescenceIOR: v };
    } else {
      comp.materialProfile = { ...(comp.materialProfile || {}), ior: v };
    }
    emitSceneAppearanceChange();
  });
  compTuneFresnel?.addEventListener('input', () => {
    const v = Math.min(1, Math.max(0, Number(compTuneFresnel.value) || 0));
    if (compTuneFresnelVal) compTuneFresnelVal.textContent = `${Math.round(v * 100)}%`;
  });
  compTuneFresnel?.addEventListener('change', () => {
    const comp = sceneAppearanceState.components[activeTuneComponent];
    if (!comp) return;
    const v = Math.round(Math.min(1, Math.max(0, Number(compTuneFresnel.value) || 0)) * 100) / 100;
    comp.materialProfile = { ...(comp.materialProfile || {}), fresnelFalloff: v };
    emitSceneAppearanceChange();
  });
  compTuneTransmission?.addEventListener('input', () => {
    const v = Math.min(1, Math.max(0, Number(compTuneTransmission.value) || 0));
    if (compTuneTransmissionVal) compTuneTransmissionVal.textContent = `${Math.round(v * 100)}%`;
  });
  compTuneTransmission?.addEventListener('change', () => {
    const comp = sceneAppearanceState.components[activeTuneComponent];
    if (!comp) return;
    const v = Math.round(Math.min(1, Math.max(0, Number(compTuneTransmission.value) || 0)) * 100) / 100;
    comp.materialProfile = { ...(comp.materialProfile || {}), transmission: v };
    emitSceneAppearanceChange();
  });
  compTuneThickness?.addEventListener('input', () => {
    const v = Math.min(6, Math.max(0, Number(compTuneThickness.value) || 0));
    if (compTuneThicknessVal) {
      compTuneThicknessVal.textContent = v <= 0.05 ? 'Thin-Wall' : `${v.toFixed(1)} Solid`;
    }
  });
  compTuneThickness?.addEventListener('change', () => {
    const comp = sceneAppearanceState.components[activeTuneComponent];
    if (!comp) return;
    const v = Math.round(Math.min(6, Math.max(0, Number(compTuneThickness.value) || 0)) * 10) / 10;
    comp.materialProfile = { ...(comp.materialProfile || {}), thickness: v };
    emitSceneAppearanceChange();
  });
  compTuneDispersion?.addEventListener('input', () => {
    const v = Math.min(3, Math.max(0, Number(compTuneDispersion.value) || 0));
    if (compTuneDispersionVal) compTuneDispersionVal.textContent = v.toFixed(2);
  });
  compTuneDispersion?.addEventListener('change', () => {
    const comp = sceneAppearanceState.components[activeTuneComponent];
    if (!comp) return;
    const v = Math.round(Math.min(3, Math.max(0, Number(compTuneDispersion.value) || 0)) * 100) / 100;
    comp.materialProfile = { ...(comp.materialProfile || {}), dispersion: v };
    emitSceneAppearanceChange();
  });

  // Interaction filter chips
  mount.querySelectorAll('[data-ifilter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      interactionFilter = btn.dataset.ifilter;
      selectedInteractionIdx = -1;
      mount.querySelectorAll('[data-ifilter]').forEach((b) => {
        b.classList.toggle('active', b.dataset.ifilter === interactionFilter);
      });
      renderInteractionsTable();
    });
  });

  function formatPickedAtomLabel(atom) {
    if (!atom || typeof atom !== 'object') return 'Atom';
    if (atom.label) return String(atom.label);
    const resPart = [atom.res_name || atom.resName || '', `${atom.chain ?? ''}:${atom.res_seq ?? atom.resSeq ?? ''}`]
      .filter(Boolean)
      .join(' ');
    const atomPart = atom.atom_name || atom.atomName || '';
    return atomPart ? `${resPart}.${atomPart}` : resPart || 'Atom';
  }

  function normalizeSsKind(ss) {
    const raw = String(ss || 'coil').toLowerCase();
    if (raw === 'helix' || raw === 'h') return 'helix';
    if (raw === 'sheet' || raw === 'e') return 'sheet';
    return 'coil';
  }

  function resolveSeqEntryByKey(rawKey) {
    if (!rawKey) return null;
    const direct = sequenceResidueMap.get(rawKey);
    if (direct) return direct;
    const norm = normalizeResidueKey(rawKey);
    if (!norm) return null;
    return sequenceResidueMap.get(norm) || null;
  }

  function applySelectedResiduesList(keys = [], { emit = true, scrollSelected = false } = {}) {
    const clean = [];
    const seen = new Set();
    for (const raw of Array.isArray(keys) ? keys : []) {
      const k = normalizeResidueKey(raw);
      if (k && !seen.has(k)) {
        seen.add(k);
        clean.push(k);
      }
    }
    selectedResiduesList = clean;
    selectedResiduesSet = seen;
    selectedSeqKey = clean.length > 0 ? clean[clean.length - 1] : null;
    syncSequenceResidueClasses(scrollSelected);
    updateSequenceStatusBadge();
    residueSelectionCtrl?.sync();
    if (emit) {
      onResidueSelectionChange?.([...clean]);
    }
    return [...clean];
  }

  function toggleOrSelectResidueKey(rawKey, { shift = false, ctrl = false, allowToggleOff = true, emitSelectCallback = true } = {}) {
    const normKey = normalizeResidueKey(rawKey);
    if (!normKey) return null;
    let nextKeys;
    if (shift && lastClickedSeqKey && orderedSeqKeys.includes(lastClickedSeqKey) && orderedSeqKeys.includes(normKey)) {
      const idxA = orderedSeqKeys.indexOf(lastClickedSeqKey);
      const idxB = orderedSeqKeys.indexOf(normKey);
      const [lo, hi] = idxA <= idxB ? [idxA, idxB] : [idxB, idxA];
      const rangeKeys = orderedSeqKeys.slice(lo, hi + 1);
      if (multiSelectMode || ctrl) {
        const union = new Set(selectedResiduesList);
        for (const rk of rangeKeys) union.add(rk);
        nextKeys = [...union];
      } else {
        nextKeys = rangeKeys;
      }
    } else if (multiSelectMode || ctrl) {
      if (selectedResiduesSet.has(normKey)) {
        nextKeys = allowToggleOff
          ? selectedResiduesList.filter((k) => k !== normKey)
          : [...selectedResiduesList];
      } else {
        nextKeys = [...selectedResiduesList, normKey];
      }
    } else {
      nextKeys = [normKey];
    }
    lastClickedSeqKey = normKey;
    applySelectedResiduesList(nextKeys, { emit: true, scrollSelected: false });
    const entry = resolveSeqEntryByKey(normKey);
    if (emitSelectCallback && entry) {
      onSelectSequenceResidue?.(entry);
    }
    return entry;
  }

  function applyResidueOverrideAction(action = {}) {
    const ro = normalizeResidueOverrides(sceneAppearanceState.residueOverrides);
    const hiddenSet = new Set(ro.hidden);
    const sticksSet = new Set(ro.sticks);
    const hiddenSticksSet = new Set(ro.hiddenSticks);
    const colors = { ...(ro.colors || {}) };
    const actionKeys = (Array.isArray(action.keys) ? action.keys : [])
      .map((k) => normalizeResidueKey(k))
      .filter(Boolean);

    switch (action.type) {
      case 'hide': {
        for (const k of actionKeys) hiddenSet.add(k);
        break;
      }
      case 'show': {
        for (const k of actionKeys) hiddenSet.delete(k);
        break;
      }
      case 'isolate': {
        if (actionKeys.length === 0) return;
        const keep = new Set(actionKeys);
        const allKeys = orderedSeqKeys.length > 0
          ? orderedSeqKeys
          : [...sequenceResidueMap.keys()].map((k) => normalizeResidueKey(k)).filter(Boolean);
        hiddenSet.clear();
        for (const k of allKeys) {
          if (!keep.has(k)) hiddenSet.add(k);
        }
        break;
      }
      case 'show-all': {
        hiddenSet.clear();
        break;
      }
      case 'sticks-on': {
        for (const k of actionKeys) {
          sticksSet.add(k);
          hiddenSticksSet.delete(k);
          hiddenSet.delete(k);
        }
        break;
      }
      case 'sticks-off': {
        for (const k of actionKeys) {
          sticksSet.delete(k);
          hiddenSticksSet.add(k);
        }
        break;
      }
      case 'color': {
        const hex = String(action.color || '').trim();
        if (/^#[0-9a-fA-F]{6}$/.test(hex)) {
          for (const k of actionKeys) {
            colors[k] = hex.toLowerCase();
          }
        }
        break;
      }
      case 'color-reset': {
        for (const k of actionKeys) {
          delete colors[k];
        }
        break;
      }
      case 'reset-all': {
        sceneAppearanceState.residueOverrides = createDefaultResidueOverrides();
        emitSceneAppearanceChange();
        onResidueOverridesChange?.(normalizeResidueOverrides(sceneAppearanceState.residueOverrides));
        return;
      }
      default:
        return;
    }

    const nextOverrides = normalizeResidueOverrides({
      hidden: [...hiddenSet],
      sticks: [...sticksSet],
      hiddenSticks: [...hiddenSticksSet],
      colors,
    });
    sceneAppearanceState.residueOverrides = nextOverrides;
    emitSceneAppearanceChange();
    onResidueOverridesChange?.(nextOverrides);
  }

  function handleQuickSelectAction(kind) {
    if (kind === 'clear') {
      applySelectedResiduesList([], { emit: true });
      return;
    }
    const chains = Array.isArray(sequenceReport?.chains) ? sequenceReport.chains : [];
    if (kind === 'pocket') {
      const keys = [];
      for (const ch of chains) {
        for (const res of ch.residues || []) {
          if (res.is_pocket) {
            const k = normalizeResidueKey(`${res.chain}:${res.res_seq}`);
            if (k) keys.push(k);
          }
        }
      }
      applySelectedResiduesList(keys, { emit: true });
      return;
    }
    if (kind === 'contacts') {
      const keys = allInteractions
        .map((r) => normalizeResidueKey(`${r.chain}:${r.res_seq}`))
        .filter(Boolean);
      applySelectedResiduesList(keys, { emit: true });
      return;
    }
    if (kind === 'chain') {
      let targetChain = seqChainFilter !== 'ALL' ? seqChainFilter.toUpperCase() : null;
      if (!targetChain && selectedSeqKey) {
        const idx = selectedSeqKey.indexOf(':');
        if (idx > 0) targetChain = selectedSeqKey.slice(0, idx).toUpperCase();
      }
      if (!targetChain && chains[0]?.chain_id) {
        targetChain = String(chains[0].chain_id).toUpperCase();
      }
      const keys = [];
      for (const ch of chains) {
        for (const res of ch.residues || []) {
          if (String(res.chain || '').toUpperCase() === targetChain) {
            const k = normalizeResidueKey(`${res.chain}:${res.res_seq}`);
            if (k) keys.push(k);
          }
        }
      }
      applySelectedResiduesList(keys, { emit: true });
      return;
    }
    if (kind === 'invert') {
      const keys = orderedSeqKeys.filter((k) => !selectedResiduesSet.has(k));
      applySelectedResiduesList(keys, { emit: true });
    }
  }

  residueSelectionCtrl = createResidueSelectionController({
    mount,
    escapeHtml,
    getResidueMeta: (k) => resolveSeqEntryByKey(k),
    getSelectedKeys: () => selectedResiduesList,
    getOverrides: () => sceneAppearanceState.residueOverrides,
    getMultiSelect: () => multiSelectMode,
    onSetMultiSelect: (next) => {
      multiSelectMode = Boolean(next);
    },
    onQuickSelect: handleQuickSelectAction,
    onDeselectKey: (k) => {
      const nk = normalizeResidueKey(k);
      applySelectedResiduesList(
        selectedResiduesList.filter((item) => item !== nk),
        { emit: true }
      );
    },
    onOverrideAction: applyResidueOverrideAction,
    onPinLabels: (keys) => {
      const list = Array.isArray(keys) ? keys : [];
      if (list.length === 0) return;
      const pinnedSet = new Set(residueLabelConfig.pinnedKeys);
      for (const rawK of list) {
        const nk = normalizeResidueKey(rawK) || String(rawK);
        pinnedSet.add(nk);
      }
      residueLabelConfig.pinnedKeys = [...pinnedSet];
      if (residueLabelConfig.scope === 'off') {
        residueLabelConfig.scope = 'pinned';
      }
      emitResidueLabelChange();
    },
    onFocusSelected: (keys) => {
      const list = Array.isArray(keys) ? keys : selectedResiduesList;
      if (list.length === 0) return;
      if (onFocusResidues) {
        onFocusResidues([...list]);
      } else {
        const last = resolveSeqEntryByKey(list[list.length - 1]);
        if (last) onSelectSequenceResidue?.(last);
      }
    },
  });
  residueSelectionCtrl.bind();

  function updateSequenceStatusBadge() {
    const displayKey = hoveredSeqKey || selectedSeqKey;
    if (displayKey) {
      const res = resolveSeqEntryByKey(displayKey);
      const baseLabel = res ? `${res.res_name} ${res.chain}:${res.res_seq}` : displayKey;
      const label =
        !hoveredSeqKey && selectedResiduesList.length > 1
          ? `${baseLabel} (+${selectedResiduesList.length - 1})`
          : baseLabel;
      seqStatusBadge.textContent = label;
      seqStatusBadge.className = hoveredSeqKey ? 'kite-badge accent' : 'kite-badge ok';
      return;
    }
    const total = sequenceReport?.total_residues ?? sequenceResidueMap.size;
    const pocket = sequenceReport?.pocket_residue_count ?? 0;
    seqStatusBadge.textContent = `${total} res · ${pocket} pocket`;
    seqStatusBadge.className = `kite-badge ${pocket > 0 ? 'accent' : ''}`;
  }

  function syncSequenceResidueClasses(scrollSelected = false) {
    const ro = normalizeResidueOverrides(sceneAppearanceState.residueOverrides);
    const hiddenSet = new Set(ro.hidden);
    const sticksSet = new Set(ro.sticks);
    const colors = ro.colors || {};
    sequenceResiduesEl.querySelectorAll('.kite-seq-res').forEach((btn) => {
      const key = btn.dataset.seqKey;
      const normKey = normalizeResidueKey(key) || key;
      const isSelected = selectedResiduesSet.has(normKey) || Boolean(selectedSeqKey && key === selectedSeqKey);
      const isHovered = Boolean(hoveredSeqKey && (key === hoveredSeqKey || normKey === normalizeResidueKey(hoveredSeqKey)));
      const isHidden = hiddenSet.has(normKey);
      const hasSticks = sticksSet.has(normKey);
      const ovColor = colors[normKey] || '';
      btn.classList.toggle('active', isSelected);
      btn.classList.toggle('is-selected', isSelected);
      btn.classList.toggle('hovered', isHovered);
      btn.classList.toggle('is-hidden', isHidden);
      btn.classList.toggle('has-sticks', hasSticks);
      const ovBar = btn.querySelector('.kite-seq-ov-color');
      if (ovColor) {
        if (ovBar) {
          ovBar.style.background = ovColor;
          ovBar.style.display = 'block';
        }
      } else if (ovBar) {
        ovBar.style.display = 'none';
      }
      if (scrollSelected && isSelected) {
        btn.scrollIntoView?.({ block: 'nearest', inline: 'center' });
      }
    });
  }

  function renderSequenceStrip() {
    const chains = Array.isArray(sequenceReport?.chains) ? sequenceReport.chains : [];
    if (!chains.length) {
      sequenceResiduesEl.innerHTML = '<span class="kite-seq-empty">No sequence residues available for current complex.</span>';
      updateSequenceStatusBadge();
      return;
    }

    const q = seqSearchQuery;
    const visibleChains = seqChainFilter === 'ALL'
      ? chains
      : chains.filter((c) => c.chain_id === seqChainFilter);
    const showChainTags = seqChainFilter === 'ALL' && visibleChains.length > 1;
    const ro = normalizeResidueOverrides(sceneAppearanceState.residueOverrides);
    const hiddenSet = new Set(ro.hidden);
    const sticksSet = new Set(ro.sticks);
    const colors = ro.colors || {};
    const fragments = [];

    for (const ch of visibleChains) {
      const residues = Array.isArray(ch.residues) ? ch.residues : [];
      const filtered = residues.filter((res) => {
        if (seqPocketOnly && !res.is_pocket) return false;
        if (!q) return true;
        const seqStr = String(res.res_seq);
        const name3 = String(res.res_name || '').toLowerCase();
        const code1 = String(res.code1 || '').toLowerCase();
        const combo = `${res.chain}:${seqStr}`.toLowerCase();
        const resCombo = `${name3}${seqStr}`;
        return (
          seqStr.includes(q) ||
          name3.includes(q) ||
          code1 === q ||
          combo.includes(q) ||
          resCombo.includes(q)
        );
      });
      if (!filtered.length) continue;
      if (showChainTags) {
        fragments.push(`<span class="kite-seq-chain-tag">${escapeHtml(ch.chain_id)}</span>`);
      }
      for (const res of filtered) {
        const ss = normalizeSsKind(res.ss);
        const key = `${res.chain}:${res.res_seq}`;
        const normKey = normalizeResidueKey(key) || key;
        const showTick = res.res_seq === 1 || res.res_seq % 10 === 0;
        const isSelected = selectedResiduesSet.has(normKey) || Boolean(selectedSeqKey && key === selectedSeqKey);
        const isHovered = Boolean(hoveredSeqKey && key === hoveredSeqKey);
        const isHidden = hiddenSet.has(normKey);
        const hasSticks = sticksSet.has(normKey);
        const ovColor = colors[normKey] || '';
        const title = `${res.res_name} ${key} (${ss}${res.is_pocket ? ', 5Å pocket' : ''}${isHidden ? ', hidden' : ''})`;
        fragments.push(
          `<button type="button" class="kite-seq-res ss-${ss} ${res.is_pocket ? 'pocket' : ''} ${isSelected ? 'active is-selected' : ''} ${isHovered ? 'hovered' : ''} ${isHidden ? 'is-hidden' : ''} ${hasSticks ? 'has-sticks' : ''}" data-seq-chain="${escapeHtml(res.chain)}" data-seq-num="${res.res_seq}" data-seq-key="${escapeHtml(key)}" title="${escapeHtml(title)}">` +
            `<span class="kite-seq-tick">${showTick ? escapeHtml(String(res.res_seq)) : ''}</span>` +
            `<span class="kite-seq-code">${escapeHtml(res.code1 || '?')}</span>` +
            `${res.is_pocket ? '<span class="kite-seq-dot"></span>' : ''}` +
            `<span class="kite-seq-ss ss-${ss}"></span>` +
            `<span class="kite-seq-ov-color" style="${ovColor ? `background:${escapeHtml(ovColor)};display:block;` : 'display:none;'}"></span>` +
          `</button>`
        );
      }
    }

    if (!fragments.length) {
      sequenceResiduesEl.innerHTML = '<span class="kite-seq-empty">No residues match current filter.</span>';
      updateSequenceStatusBadge();
      return;
    }

    sequenceResiduesEl.innerHTML = fragments.join('');
    updateSequenceStatusBadge();

    sequenceResiduesEl.querySelectorAll('.kite-seq-res').forEach((btn) => {
      const key = btn.dataset.seqKey;
      const res = sequenceResidueMap.get(key);
      if (!res) return;
      btn.addEventListener('mouseenter', () => {
        hoveredSeqKey = key;
        syncSequenceResidueClasses(false);
        updateSequenceStatusBadge();
        onHoverSequenceResidue?.(res);
      });
      btn.addEventListener('mouseleave', () => {
        if (hoveredSeqKey === key) hoveredSeqKey = null;
        syncSequenceResidueClasses(false);
        updateSequenceStatusBadge();
        onHoverSequenceResidue?.(null);
      });
      btn.addEventListener('click', (ev) => {
        toggleOrSelectResidueKey(key, {
          shift: Boolean(ev?.shiftKey),
          ctrl: Boolean(ev?.ctrlKey || ev?.metaKey),
          allowToggleOff: true,
          emitSelectCallback: true,
        });
      });
    });
  }

  function renderPendingMeasureBanner() {
    if (measurementMode === 'off') {
      measurePendingBanner.textContent =
        'Inspect mode · Select Distance 2pt or Angle 3pt to pick atoms in 3D or below.';
      measurePendingBanner.classList.remove('active');
      return;
    }
    measurePendingBanner.classList.add('active');
    const pickedStr = pendingMeasureAtoms.map(formatPickedAtomLabel).join(', ');
    if (measurementMode === 'distance') {
      if (pendingMeasureAtoms.length === 0) {
        measurePendingBanner.textContent = 'Select 2 atoms in 3D or pick below';
      } else if (pendingMeasureAtoms.length === 1) {
        measurePendingBanner.textContent = `Picked: ${pickedStr} -> select 2nd atom`;
      } else {
        measurePendingBanner.textContent = `Measuring distance (${pickedStr})...`;
      }
    } else {
      if (pendingMeasureAtoms.length === 0) {
        measurePendingBanner.textContent = 'Select 3 atoms in 3D (A - vertex B - C) or pick below';
      } else if (pendingMeasureAtoms.length === 1) {
        measurePendingBanner.textContent = `Picked: ${pickedStr} -> select 2nd (vertex) atom`;
      } else if (pendingMeasureAtoms.length === 2) {
        measurePendingBanner.textContent = `Picked: ${pickedStr} -> select 3rd atom`;
      } else {
        measurePendingBanner.textContent = `Measuring angle (${pickedStr})...`;
      }
    }
  }

  function syncMeasurementControls() {
    const isAngle = measurementMode === 'angle';
    btnMeasureOff.classList.toggle('active', measurementMode === 'off');
    btnMeasureDist.classList.toggle('active', measurementMode === 'distance');
    btnMeasureAngle.classList.toggle('active', isAngle);

    measureAtomC.disabled = !isAngle;
    measureAtomC.style.display = isAngle ? '' : 'none';
    measureManualRow.classList.toggle('angle-mode', isAngle);

    const atoms = Array.isArray(sequenceReport?.selectable_atoms)
      ? sequenceReport.selectable_atoms
      : [];
    const needed = isAngle ? 3 : 2;
    btnMeasureAdd.disabled = atoms.length < needed;
    renderPendingMeasureBanner();
  }

  function populateSelectableAtoms(atoms) {
    const list = Array.isArray(atoms) ? atoms : [];
    const prevA = measureAtomA.value;
    const prevB = measureAtomB.value;
    const prevC = measureAtomC.value;
    const validKeys = new Set(list.map((a) => a.atom_key));

    const optionsHtml = list.length
      ? list
          .map(
            (a) =>
              `<option value="${escapeHtml(a.atom_key)}">${escapeHtml(
                a.label || formatPickedAtomLabel(a)
              )}</option>`
          )
          .join('')
      : '<option value="">No atoms loaded</option>';

    measureAtomA.innerHTML = optionsHtml;
    measureAtomB.innerHTML = optionsHtml;
    measureAtomC.innerHTML = optionsHtml;

    if (list.length > 0) {
      measureAtomA.value = validKeys.has(prevA) ? prevA : list[0].atom_key;
      measureAtomB.value = validKeys.has(prevB)
        ? prevB
        : list[Math.min(1, list.length - 1)].atom_key;
      measureAtomC.value = validKeys.has(prevC)
        ? prevC
        : list[Math.min(2, list.length - 1)].atom_key;
    }
  }

  function renderMeasurementsTable() {
    const tbody = mount.querySelector('#measurements-tbody');
    measurementsCountBadge.textContent = String(measurementsList.length);
    measurementsCountBadge.className = `kite-badge ${measurementsList.length > 0 ? 'ok' : ''}`;

    if (!measurementsList.length) {
      tbody.innerHTML =
        '<tr><td colspan="4" class="kite-empty-row">No geometry measurements yet. Pick atoms in 3D or select below.</td></tr>';
      return;
    }

    tbody.innerHTML = measurementsList
      .map((m) => {
        const isAngle = String(m.kind || '').toLowerCase() === 'angle';
        const kindLabel = isAngle ? 'Angle' : 'Dist';
        const kindCls = isAngle ? 'angle' : 'dist';
        const valText = isAngle
          ? `${Number(m.value).toFixed(1)}°`
          : `${Number(m.value).toFixed(2)} Å`;
        const atomsText =
          m.label ||
          (Array.isArray(m.atoms)
            ? m.atoms.map(formatPickedAtomLabel).join(isAngle ? ' – ' : ' ↔ ')
            : '');
        return `
          <tr data-measurement-id="${escapeHtml(m.measurement_id)}">
            <td><span class="kite-kind-pill ${kindCls}">${kindLabel}</span></td>
            <td title="${escapeHtml(atomsText)}">${escapeHtml(atomsText)}</td>
            <td class="num">${escapeHtml(valText)}</td>
            <td class="num kite-measure-actions">
              <button type="button" class="kite-icon-btn" data-measure-focus="${escapeHtml(m.measurement_id)}" title="Focus atoms in 3D">◎</button>
              <button type="button" class="kite-icon-btn" data-measure-remove="${escapeHtml(m.measurement_id)}" title="Remove measurement">&times;</button>
            </td>
          </tr>
        `;
      })
      .join('');

    tbody.querySelectorAll('[data-measure-focus]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        ev?.stopPropagation?.();
        const mid = btn.dataset.measureFocus;
        const item = measurementsList.find((m) => m.measurement_id === mid);
        if (item) onFocusMeasurement?.(item);
      });
    });

    tbody.querySelectorAll('[data-measure-remove]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        ev?.stopPropagation?.();
        const mid = btn.dataset.measureRemove;
        onRemoveMeasurement?.(mid);
      });
    });
  }

  const handleCrystalOverlayToggle = () => {
    crystalOverlayVisible = !crystalOverlayVisible;
    sceneAppearanceState = normalizeSceneAppearance({
      ...sceneAppearanceState,
      components: {
        ...sceneAppearanceState.components,
        crystalLigand: {
          ...sceneAppearanceState.components.crystalLigand,
          visible: crystalOverlayVisible,
        },
      },
    });
    syncAppearanceControls();
    onToggleCrystalOverlay?.(crystalOverlayVisible);
  };
  btnToggleCrystalOverlay?.addEventListener('click', handleCrystalOverlayToggle);
  btnAnalyzeCrystalOverlay?.addEventListener('click', handleCrystalOverlayToggle);
  syncRedockingDisplay();

  btnFocusLigand.addEventListener('click', () => onFocusLigand?.());
  btnSendToStudio.addEventListener('click', () => onSendToStudio?.());
  btnSyncFromMolstar.addEventListener('click', () => onSyncFromMolstar?.());
  btnLevelStudioCamera?.addEventListener('click', () => onLevelStudioCamera?.());
  btnOpenBrowserStudio?.addEventListener('click', () => onOpenStudioInBrowser?.());
  btnCopyBrowserUrl?.addEventListener('click', async () => {
    const urlVal = studioBrowserUrlInput?.value || '';
    if (!urlVal) return;
    try {
      if (navigator?.clipboard?.writeText) {
        await navigator.clipboard.writeText(urlVal);
        if (studioBrowserStatus) {
          studioBrowserStatus.textContent = 'Copied URL — open in Chrome or Edge with WebGPU.';
        }
        return;
      }
    } catch (_) {
      // fall back to text selection
    }
    studioBrowserUrlInput?.select?.();
  });

  function readBlenderConfigFromUI() {
    const manualPath = readOptionalText(blenderBinInput);
    return {
      engine: 'cycles',
      device: 'auto',
      width: 1920,
      height: 1080,
      samples: 64,
      denoise: true,
      transparent_bg: false,
      blender_bin_path: manualPath || detectedBlenderPath || null,
    };
  }

  blenderBinInput?.addEventListener('change', () => {
    onBlenderPathChange?.(readOptionalText(blenderBinInput));
  });
  btnBrowseBlenderBin?.addEventListener('click', async () => {
    const picked = await onBrowseBlenderBin?.();
    if (typeof picked === 'string' && picked.trim().length > 0 && blenderBinInput) {
      blenderBinInput.value = picked.trim();
      onBlenderPathChange?.(picked.trim());
    }
  });
  btnDetectBlender?.addEventListener('click', () => {
    onDetectBlender?.(readOptionalText(blenderBinInput));
  });
  btnOpenBlenderStudio?.addEventListener('click', () => {
    onOpenBlenderStudio?.();
  });
  btnBlenderOpenViewport?.addEventListener('click', () => {
    onRunBlenderRender?.('open_viewport');
  });

  // Sequence strip bar controls
  seqChainSelect.addEventListener('change', () => {
    seqChainFilter = seqChainSelect.value || 'ALL';
    renderSequenceStrip();
  });
  btnSeqPocketOnly.addEventListener('click', () => {
    seqPocketOnly = !seqPocketOnly;
    btnSeqPocketOnly.classList.toggle('active', seqPocketOnly);
    btnSeqPocketOnly.setAttribute('aria-pressed', String(seqPocketOnly));
    renderSequenceStrip();
  });
  seqSearchInput.addEventListener('input', () => {
    seqSearchQuery = String(seqSearchInput.value || '').trim().toLowerCase();
    renderSequenceStrip();
  });
  btnSeqToggle.addEventListener('click', () => {
    seqCollapsed = !seqCollapsed;
    sequenceStripBar.classList.toggle('collapsed', seqCollapsed);
    btnSeqToggle.textContent = seqCollapsed ? 'Show' : 'Hide';
    btnSeqToggle.setAttribute('aria-expanded', String(!seqCollapsed));
  });

  // Geometry measurement controls
  [btnMeasureOff, btnMeasureDist, btnMeasureAngle].forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextMode = btn.dataset.measureMode || 'off';
      measurementMode = nextMode;
      pendingMeasureAtoms = [];
      syncMeasurementControls();
      onMeasurementModeChange?.(nextMode);
    });
  });

  btnMeasureClear.addEventListener('click', () => {
    pendingMeasureAtoms = [];
    renderPendingMeasureBanner();
    onClearMeasurements?.();
  });

  btnMeasureAdd.addEventListener('click', () => {
    const kind = measurementMode === 'angle' ? 'angle' : 'distance';
    const atomKeys =
      kind === 'angle'
        ? [measureAtomA.value, measureAtomB.value, measureAtomC.value]
        : [measureAtomA.value, measureAtomB.value];
    onAddManualMeasurement?.({ kind, atomKeys });
  });

  function readSuperposeRequestFromUI() {
    const cutoffRaw = parseFloat(superposePruneCutoff.value || '2.0');
    const refChain = String(superposeRefChain.value || '').trim();
    const mobChain = String(superposeMobChain.value || '').trim();
    return {
      reference_id: activeReferenceComplexId,
      mobile_id: superposeMobileSelect.value || activeReferenceComplexId,
      reference_chain: refChain || null,
      mobile_chain: mobChain || null,
      mode: superposeModeSelect.value || 'ca_sequence',
      iterative_prune: Boolean(superposePruneCheck.checked),
      prune_cutoff_angstrom: Number.isFinite(cutoffRaw) ? cutoffRaw : 2.0,
    };
  }

  function renderSuperposeResult() {
    const res = superposeResultState;
    if (!res) {
      superposeBadge.textContent = superposeBusy ? 'Aligning...' : 'Idle';
      superposeBadge.className = `kite-badge ${superposeBusy ? 'accent' : ''}`;
      btnSuperposeClear.disabled = true;
      btnSuperposeExportPdb.disabled = true;
      superposeOverlayControls.style.display = 'none';
      superposeMetricsEl.style.display = 'none';
      superposeMetricsEl.innerHTML = '';
      superposePairsWrap.style.display = 'none';
      superposePairsTbody.innerHTML = '';
      return;
    }

    superposeBadge.textContent = `${res.rmsd_angstrom.toFixed(2)} Å`;
    superposeBadge.className = `kite-badge ${res.rmsd_angstrom <= 2.5 ? 'ok' : 'accent'}`;
    btnSuperposeClear.disabled = false;
    btnSuperposeExportPdb.disabled = !res.aligned_pdb_text;
    superposeOverlayControls.style.display = 'flex';
    superposeMetricsEl.style.display = 'grid';
    superposeMetricsEl.innerHTML = `
      <div class="kite-superpose-metric">
        <span class="kite-superpose-metric-label">Core RMSD</span>
        <span class="kite-superpose-metric-val">${res.rmsd_angstrom.toFixed(2)} &Aring;</span>
      </div>
      <div class="kite-superpose-metric">
        <span class="kite-superpose-metric-label">TM-score</span>
        <span class="kite-superpose-metric-val">${res.tm_score.toFixed(3)}</span>
      </div>
      <div class="kite-superpose-metric">
        <span class="kite-superpose-metric-label">Aligned / Pruned</span>
        <span class="kite-superpose-metric-val">${res.aligned_residues} / ${res.pruned_residues}</span>
      </div>
      <div class="kite-superpose-metric">
        <span class="kite-superpose-metric-label">${escapeHtml(res.mobile_chain)} &rarr; ${escapeHtml(res.reference_chain)}</span>
        <span class="kite-superpose-metric-val">${res.seq_identity_pct.toFixed(1)}% id</span>
      </div>
    `;

    const warnMsg = Array.isArray(res.warnings) && res.warnings.length > 0 ? res.warnings[0] : '';
    superposeStatusEl.textContent =
      warnMsg ||
      `${res.mobile_id}:${res.mobile_chain} -> ${res.reference_id}:${res.reference_chain} · ${res.fitted_atom_pairs} atoms · all-pair RMSD ${res.all_pairs_rmsd_angstrom.toFixed(2)} Å`;

    const pairs = Array.isArray(res.pairs) ? [...res.pairs] : [];
    if (superposeSortByDeviation) {
      pairs.sort((a, b) => b.ca_distance_angstrom - a.ca_distance_angstrom);
    }
    superposeSortDevBtn.textContent = superposeSortByDeviation ? 'Highest Δ' : 'Sequence';
    superposeSortDevBtn.classList.toggle('active', superposeSortByDeviation);

    if (pairs.length > 0) {
      superposePairsWrap.style.display = 'block';
      superposePairsTbody.innerHTML = pairs
        .map(
          (p, idx) => `
          <tr class="kite-superpose-pair-row ${p.included_in_fit ? '' : 'kite-superpose-pruned-row'}" data-superpose-idx="${idx}">
            <td>${escapeHtml(p.ref_res_name)} ${escapeHtml(p.ref_chain)}:${p.ref_res_seq}</td>
            <td>${escapeHtml(p.mob_res_name)} ${escapeHtml(p.mob_chain)}:${p.mob_res_seq}</td>
            <td class="num">${p.ca_distance_angstrom.toFixed(2)}</td>
            <td>${p.included_in_fit ? '&#10003;' : 'Pruned'}</td>
          </tr>`
        )
        .join('');
      superposePairsTbody.querySelectorAll('tr[data-superpose-idx]').forEach((row) => {
        row.addEventListener('click', () => {
          const i = parseInt(row.dataset.superposeIdx || '-1', 10);
          if (i >= 0 && pairs[i]) {
            onFocusSuperposePair?.(pairs[i]);
          }
        });
      });
    } else {
      superposePairsWrap.style.display = 'none';
      superposePairsTbody.innerHTML = '';
    }
  }

  btnSuperposeRun.addEventListener('click', () => {
    onRunSuperpose?.(readSuperposeRequestFromUI());
  });
  btnSuperposeClear.addEventListener('click', () => {
    onClearSuperpose?.();
  });
  btnSuperposeExportPdb.addEventListener('click', () => {
    onExportAlignedPdb?.();
  });
  btnSuperposeUploadMobile.addEventListener('click', () => superposeMobileFileInput.click());
  superposeMobileFileInput.addEventListener('change', async () => {
    const file = superposeMobileFileInput.files?.[0];
    if (file) {
      const parsed = await readBrowserFile(file);
      if (parsed) await onUploadMobileReceptor?.(parsed);
    }
    superposeMobileFileInput.value = '';
  });

  const emitSuperposeStyle = () => {
    const opacityVal = Math.min(1, Math.max(0.2, parseFloat(superposeOverlayOpacity.value || '0.88')));
    superposeOverlayOpacityVal.textContent = opacityVal.toFixed(2);
    onSuperposeStyleChange?.({
      visible: Boolean(superposeOverlayVisible.checked),
      colorHex: superposeOverlayColor.value || '#d97706',
      opacity: opacityVal,
    });
  };
  superposeOverlayVisible.addEventListener('change', emitSuperposeStyle);
  superposeOverlayColor.addEventListener('input', emitSuperposeStyle);
  superposeOverlayOpacity.addEventListener('input', emitSuperposeStyle);

  superposeSortDevBtn.addEventListener('click', () => {
    superposeSortByDeviation = !superposeSortByDeviation;
    renderSuperposeResult();
  });

  // Presets & Studio actions
  mount.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = btn.dataset.preset;
      syncPresetButtons(p);
      onPresetChange?.(p, { applyVisibility: Boolean(studioPresetApplyVis?.checked) });
    });
  });

  poseBtn.addEventListener('click', () => {
    const count = Math.max(5, Math.min(600, parseInt(poseCountInput.value || '60', 10)));
    onTogglePoseStream?.(count);
  });

  benchBtn.addEventListener('click', () => onRunBench?.());
  pngBtn.addEventListener('click', () => onExportPng?.());
  glbBtn.addEventListener('click', () => onExportGlb?.());
  btnAiBridge?.addEventListener('click', () => onToggleAiBridge?.(!aiBridgeEnabled));

  // Local receptor & ligand library upload wiring
  btnUploadReceptor.addEventListener('click', () => inputReceptorFile.click());
  mount.querySelector('#btn-analyze-upload-receptor')?.addEventListener('click', () => inputReceptorFile.click());
  inputReceptorFile.addEventListener('change', async () => {
    const files = Array.from(inputReceptorFile.files || []);
    for (const file of files) {
      const parsed = await readBrowserFile(file);
      if (parsed) await onUploadReceptor?.(parsed);
    }
    inputReceptorFile.value = '';
  });

  btnUploadLigands.addEventListener('click', () => inputLigandFiles.click());
  inputLigandFiles.addEventListener('change', async () => {
    const files = Array.from(inputLigandFiles.files || []);
    if (files.length > 0) {
      const parsedList = [];
      for (const f of files) {
        const parsed = await readBrowserFile(f);
        if (parsed) parsedList.push(parsed);
      }
      if (parsedList.length > 0) {
        await onUploadLigands?.(parsedList);
      }
    }
    inputLigandFiles.value = '';
  });

  btnClearLigands.addEventListener('click', () => onClearLigands?.());

  ligandSelectAll.addEventListener('change', () => {
    const checked = Boolean(ligandSelectAll.checked);
    for (const item of ligandLibraryItems) {
      if (checked) selectedLigandIds.add(item.ligand_id);
      else selectedLigandIds.delete(item.ligand_id);
    }
    renderLigandLibrary();
  });

  dropzoneFiles.addEventListener('click', () => inputLigandFiles.click());
  btnWelcomeOpenReceptor?.addEventListener('click', () => inputReceptorFile.click());
  btnWelcomeAddLigands?.addEventListener('click', () => inputLigandFiles.click());
  btnWelcomeOpenProject?.addEventListener('click', () => onOpenProject?.());
  mount.querySelectorAll('[data-welcome-sample]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const sampleId = btn.dataset.welcomeSample;
      if (sampleId) onComplexChange?.(sampleId);
    });
  });
  welcomeSwitcherEl?.querySelectorAll('[data-welcome-scene]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextId = btn.dataset.welcomeScene;
      if (nextId) setWelcomeScene(nextId);
    });
  });
  welcomeSwitcherEl?.addEventListener('keydown', (e) => {
    const key = e?.key;
    if (key !== 'ArrowRight' && key !== 'ArrowLeft') return;
    e.preventDefault?.();
    const idx = WELCOME_SCENES.findIndex((s) => s.id === activeWelcomeSceneId);
    const dir = key === 'ArrowRight' ? 1 : -1;
    const nextIdx = (idx + dir + WELCOME_SCENES.length) % WELCOME_SCENES.length;
    const nextScene = WELCOME_SCENES[nextIdx];
    if (nextScene) {
      setWelcomeScene(nextScene.id);
      welcomeSwitcherEl.querySelector(`[data-welcome-scene="${nextScene.id}"]`)?.focus?.();
    }
  });
  if (welcomeOverlay) {
    welcomeOverlay.addEventListener('dragenter', (e) => {
      e.preventDefault();
      welcomeOverlay.classList.add('dragover');
    });
    welcomeOverlay.addEventListener('dragover', (e) => {
      e.preventDefault();
      welcomeOverlay.classList.add('dragover');
    });
    welcomeOverlay.addEventListener('dragleave', (e) => {
      if (e.target === welcomeOverlay) {
        welcomeOverlay.classList.remove('dragover');
      }
    });
    welcomeOverlay.addEventListener('drop', (e) => {
      e.preventDefault();
      welcomeOverlay.classList.remove('dragover');
      void handleDroppedOrSelectedFiles(e.dataTransfer?.files);
    });
  }
  dropzoneFiles.addEventListener('dragover', (ev) => {
    ev?.preventDefault?.();
    dropzoneFiles.classList.add('dragover');
  });
  dropzoneFiles.addEventListener('dragleave', () => {
    dropzoneFiles.classList.remove('dragover');
  });
  dropzoneFiles.addEventListener('drop', async (ev) => {
    ev?.preventDefault?.();
    dropzoneFiles.classList.remove('dragover');
    const files = ev?.dataTransfer?.files;
    if (files && files.length > 0) {
      await handleDroppedOrSelectedFiles(files);
    }
  });

  btnRunBatch.addEventListener('click', () => {
    onRunBatchDocking?.();
  });
  btnCancelBatch.addEventListener('click', () => {
    onCancelBatchDocking?.();
  });
  btnExportCsv.addEventListener('click', () => onExportBatchCsv?.());
  btnExportAffinityCsv?.addEventListener('click', () => onExportBatchAffinityCsv?.());
  btnExportXlsx.addEventListener('click', () => onExportBatchXlsx?.());
  btnBatchRescoreTop?.addEventListener('click', () => {
    const topN = readNumericInput(batchRescoreTopNInput, 10);
    onRunBatchRescoreTop?.({
      batch_id: currentBatchReport?.batch_id || null,
      top_n_ligands: Math.max(1, Math.min(500, Math.trunc(topN))),
      affinity: affinityPanel.getAffinityConfig(true),
    });
  });

  btnBatchModeSingle?.addEventListener('click', () => applyBatchScreeningMode('single'));
  btnBatchModeMulti?.addEventListener('click', () => applyBatchScreeningMode('multi'));
  btnMultiAddReceptors?.addEventListener('click', () => inputReceptorFile.click());
  btnMultiClearReceptors?.addEventListener('click', () => {
    for (const id of multiPoolTargetIds) {
      dismissedMultiTargetIds.add(id);
    }
    multiPoolTargetIds.clear();
    multiSelectedTargetIds.clear();
    multiTargetLigandOverrides.clear();
    activeMultiLigandPickerComplexId = null;
    renderMultiTargetsTable();
    renderMultiTargetLigandPicker();
  });
  btnMultiLigPickerClose?.addEventListener('click', () => {
    activeMultiLigandPickerComplexId = null;
    renderMultiTargetsTable();
    renderMultiTargetLigandPicker();
  });
  btnMultiLigModeShared?.addEventListener('click', () => {
    if (!activeMultiLigandPickerComplexId) return;
    multiTargetLigandOverrides.delete(activeMultiLigandPickerComplexId);
    renderMultiTargetsTable();
    renderMultiTargetLigandPicker();
  });
  btnMultiLigModeCustom?.addEventListener('click', () => {
    if (!activeMultiLigandPickerComplexId) return;
    if (!multiTargetLigandOverrides.has(activeMultiLigandPickerComplexId)) {
      multiTargetLigandOverrides.set(
        activeMultiLigandPickerComplexId,
        new Set(getSelectedLibraryIds())
      );
    }
    renderMultiTargetsTable();
    renderMultiTargetLigandPicker();
  });
  btnMultiLigSelectAll?.addEventListener('click', () => {
    if (!activeMultiLigandPickerComplexId) return;
    multiTargetLigandOverrides.set(
      activeMultiLigandPickerComplexId,
      new Set(ligandLibraryItems.map((it) => it.ligand_id))
    );
    renderMultiTargetsTable();
    renderMultiTargetLigandPicker();
  });
  btnMultiLigSelectNone?.addEventListener('click', () => {
    if (!activeMultiLigandPickerComplexId) return;
    multiTargetLigandOverrides.set(activeMultiLigandPickerComplexId, new Set());
    renderMultiTargetsTable();
    renderMultiTargetLigandPicker();
  });
  multiLigPickerSearch?.addEventListener('input', () => {
    multiLigandPickerFilter = String(multiLigPickerSearch.value || '');
    renderMultiTargetLigandPicker();
  });
  multiTargetSelectAll?.addEventListener('change', () => {
    const checked = Boolean(multiTargetSelectAll.checked);
    for (const c of getVisibleMultiTargets()) {
      if (checked) multiSelectedTargetIds.add(c.id);
      else multiSelectedTargetIds.delete(c.id);
    }
    renderMultiTargetsTable();
  });
  btnRunMultiBatch?.addEventListener('click', () => {
    onRunMultiProteinBatch?.(getMultiProteinTargetsSelection());
  });
  btnCancelMultiBatch?.addEventListener('click', () => {
    onCancelMultiProteinBatch?.();
  });
  btnExportMultiCsv?.addEventListener('click', () => onExportMultiProteinCsv?.());
  btnExportMultiXlsx?.addEventListener('click', () => onExportMultiProteinXlsx?.());
  btnExportMultiBundle?.addEventListener('click', () => {
    const outCfg = campaignWizard?.getOutputConfig?.() || {};
    const campSpec = campaignWizard?.buildCampaignSpec?.({ enforceExplicitApoBox: false }) || null;
    onExportCampaignBundle?.({
      output: { ...outCfg, enabled: true },
      campaign: campSpec,
      pickFolderIfEmpty: true,
    });
  });
  btnMultiOpenBundleDir?.addEventListener('click', () => {
    if (lastCampaignBundleDir) onOpenOutputFolder?.(lastCampaignBundleDir);
  });

  // Mouse & keyboard draggable left inspector panel resizer
  const INSPECTOR_WIDTH_STORAGE_KEY = 'kite-studio.inspectorWidth';
  const INSPECTOR_DEFAULT_WIDTH = 376;
  const INSPECTOR_MIN_WIDTH = 280;
  const INSPECTOR_MAX_WIDTH = 760;
  let currentInspectorWidth = INSPECTOR_DEFAULT_WIDTH;
  let inspectorResizeRaf = null;

  function clampInspectorWidth(rawPx) {
    const num = Number(rawPx);
    if (!Number.isFinite(num)) return INSPECTOR_DEFAULT_WIDTH;
    const wsRect = workspaceEl?.getBoundingClientRect?.();
    const dynamicMax =
      wsRect && wsRect.width > 640
        ? Math.min(INSPECTOR_MAX_WIDTH, Math.max(360, Math.round(wsRect.width - 320)))
        : INSPECTOR_MAX_WIDTH;
    return Math.round(Math.max(INSPECTOR_MIN_WIDTH, Math.min(dynamicMax, num)));
  }

  function notifyLayoutResize() {
    const fire = () => {
      inspectorResizeRaf = null;
      onLayoutResize?.(currentInspectorWidth);
      try {
        if (typeof window !== 'undefined' && typeof Event !== 'undefined' && window.dispatchEvent) {
          window.dispatchEvent(new Event('resize'));
        }
      } catch {
        // Headless/mock test environment
      }
    };
    if (typeof requestAnimationFrame === 'function') {
      if (inspectorResizeRaf == null) {
        inspectorResizeRaf = requestAnimationFrame(fire);
      }
    } else {
      fire();
    }
  }

  function applyInspectorWidth(rawPx, { persist = true, notify = true } = {}) {
    currentInspectorWidth = clampInspectorWidth(rawPx);
    if (inspectorEl) {
      inspectorEl.style.width = `${currentInspectorWidth}px`;
    }
    if (workspaceEl?.style?.setProperty) {
      workspaceEl.style.setProperty('--kite-inspector-width', `${currentInspectorWidth}px`);
    }
    if (inspectorResizer) {
      inspectorResizer.setAttribute('aria-valuenow', String(currentInspectorWidth));
    }
    if (persist) {
      try {
        if (typeof localStorage !== 'undefined') {
          localStorage.setItem(INSPECTOR_WIDTH_STORAGE_KEY, String(currentInspectorWidth));
        }
      } catch {
        // Ignore storage errors
      }
    }
    if (notify) {
      notifyLayoutResize();
    }
    return currentInspectorWidth;
  }

  try {
    const storedW =
      typeof localStorage !== 'undefined' ? localStorage.getItem(INSPECTOR_WIDTH_STORAGE_KEY) : null;
    if (storedW) {
      applyInspectorWidth(Number(storedW), { persist: false, notify: false });
    } else {
      applyInspectorWidth(INSPECTOR_DEFAULT_WIDTH, { persist: false, notify: false });
    }
  } catch {
    applyInspectorWidth(INSPECTOR_DEFAULT_WIDTH, { persist: false, notify: false });
  }

  if (inspectorResizer) {
    let dragActive = false;
    let dragStartX = 0;
    let dragStartWidth = currentInspectorWidth;

    const handleDragMove = (ev) => {
      if (!dragActive) return;
      const clientX = Number(ev?.clientX);
      if (!Number.isFinite(clientX)) return;
      applyInspectorWidth(dragStartWidth + (clientX - dragStartX), {
        persist: false,
        notify: true,
      });
    };

    const handleDragEnd = () => {
      if (!dragActive) return;
      dragActive = false;
      inspectorResizer.classList.remove('dragging');
      if (typeof document !== 'undefined' && document.body?.classList) {
        document.body.classList.remove('kite-resizing-inspector');
      }
      if (typeof window !== 'undefined' && window.removeEventListener) {
        window.removeEventListener('pointermove', handleDragMove);
        window.removeEventListener('pointerup', handleDragEnd);
        window.removeEventListener('pointercancel', handleDragEnd);
        window.removeEventListener('mousemove', handleDragMove);
        window.removeEventListener('mouseup', handleDragEnd);
      }
      applyInspectorWidth(currentInspectorWidth, { persist: true, notify: true });
    };

    const handleDragStart = (ev) => {
      if (dragActive) return;
      if (typeof ev?.button === 'number' && ev.button !== 0) return;
      ev?.preventDefault?.();
      dragActive = true;
      dragStartX = Number(ev?.clientX) || 0;
      const rectW = inspectorEl?.getBoundingClientRect?.()?.width;
      dragStartWidth =
        Number.isFinite(rectW) && rectW >= INSPECTOR_MIN_WIDTH ? rectW : currentInspectorWidth;
      inspectorResizer.classList.add('dragging');
      if (typeof document !== 'undefined' && document.body?.classList) {
        document.body.classList.add('kite-resizing-inspector');
      }
      if (typeof window !== 'undefined' && window.addEventListener) {
        window.addEventListener('pointermove', handleDragMove);
        window.addEventListener('pointerup', handleDragEnd);
        window.addEventListener('pointercancel', handleDragEnd);
        window.addEventListener('mousemove', handleDragMove);
        window.addEventListener('mouseup', handleDragEnd);
      }
    };

    inspectorResizer.addEventListener('pointerdown', handleDragStart);
    inspectorResizer.addEventListener('mousedown', handleDragStart);
    inspectorResizer.addEventListener('dblclick', () => {
      applyInspectorWidth(INSPECTOR_DEFAULT_WIDTH, { persist: true, notify: true });
    });
    inspectorResizer.addEventListener('keydown', (ev) => {
      const key = ev?.key;
      if (key === 'ArrowLeft') {
        ev?.preventDefault?.();
        applyInspectorWidth(currentInspectorWidth - 24, { persist: true, notify: true });
      } else if (key === 'ArrowRight') {
        ev?.preventDefault?.();
        applyInspectorWidth(currentInspectorWidth + 24, { persist: true, notify: true });
      } else if (key === 'Home') {
        ev?.preventDefault?.();
        applyInspectorWidth(INSPECTOR_DEFAULT_WIDTH, { persist: true, notify: true });
      }
    });
  }

  campaignWizard = createCampaignWizardController({
    mount,
    escapeHtml,
    getComplexInventory: () => complexInventoryState,
    getVisibleMultiTargets,
    getSelectedTargetIds: () => multiSelectedTargetIds,
    setTargetChecked: (cid, checked) => {
      if (checked) multiSelectedTargetIds.add(cid);
      else multiSelectedTargetIds.delete(cid);
      renderMultiTargetsTable();
    },
    getTargetBoxMode: (cid) => multiTargetBoxModes.get(cid) || 'auto',
    setTargetBoxMode: (cid, mode) => {
      multiTargetBoxModes.set(cid, mode || 'auto');
      renderMultiTargetsTable();
    },
    getTargetBoxSummary: (cid) => multiTargetBoxSummaryMap.get(cid) || null,
    getActiveComplexId: () => activeReferenceComplexId,
    getLigandLibrary: () => ligandLibraryItems,
    getInspectorWidth: () => currentInspectorWidth,
    setInspectorWidth: (w) => applyInspectorWidth(w, { persist: false, notify: true }),
    getDockPipeline: () => dockPipeline,
    setDockPipeline: (pipe) => {
      dockUserTouchedPipeline = true;
      dockPipeline = pipe || 'dock';
      if (dockPipelineSelect) dockPipelineSelect.value = dockPipeline;
      syncDockProfileAndPipeline();
    },
    onMountEngineCardInStep4: (slotEl) => {
      if (!cardDockEngine) return;
      if (slotEl) {
        const alreadyMounted = cardDockEngine.classList.contains('in-wizard-step4') && cardDockEngine.parentNode === slotEl;
        cardDockEngine.classList.add('in-wizard-step4');
        if (typeof slotEl.appendChild === 'function' && cardDockEngine.parentNode !== slotEl) {
          slotEl.appendChild(cardDockEngine);
        }
        if (!alreadyMounted) {
          syncScorerChips();
          syncBatchEngineSummary();
        }
      } else {
        cardDockEngine.classList.remove('in-wizard-step4');
        if (
          cardDockEngineHome?.parentNode &&
          typeof cardDockEngineHome.parentNode.insertBefore === 'function' &&
          cardDockEngine.parentNode !== cardDockEngineHome.parentNode
        ) {
          cardDockEngineHome.parentNode.insertBefore(
            cardDockEngine,
            cardDockEngineHome.nextSibling || null
          );
        }
      }
    },
    getBatchEngineSummaryText: () => dockBatchEngineSummary?.textContent || '',
    onAddProteinsClick: () => inputReceptorFile?.click(),
    onAddLigandsClick: () => inputLigandFiles?.click(),
    onFocusProteinIn3D: (cid) => {
      if (cid) {
        onComplexChange?.(cid);
      }
    },
    onAutoBoxForProtein: (cid) => {
      if (cid && cid !== activeReferenceComplexId) onComplexChange?.(cid);
      onAutoGridBox?.(readNumericInput(padInput, 4.0));
    },
    onBlindBoxForProtein: (cid) => {
      if (cid && cid !== activeReferenceComplexId) onComplexChange?.(cid);
      onBlindGridBox?.(readNumericInput(padInput, 4.0));
    },
    onCustomBoxEdit: (cid, gb) => {
      if (cid) {
        multiTargetBoxSummaryMap.set(cid, {
          ...gb,
          box_mode: 'custom',
        });
        renderMultiTargetsTable();
      }
      onGridBoxChange?.({ ...gb, visible: true });
    },
    onResolveCampaign:
      typeof onResolveCampaign === 'function'
        ? (campSpec) =>
            onResolveCampaign({
              targets: getMultiProteinTargetsSelection(),
              campaign: campSpec,
            })
        : null,
    onSyncOverridesToWorkbench: (overrideMap, hasExplicit) => {
      multiTargetLigandOverrides.clear();
      if (hasExplicit && overrideMap instanceof Map) {
        for (const [cid, set] of overrideMap.entries()) {
          multiTargetLigandOverrides.set(cid, new Set(set));
        }
      }
      renderMultiTargetsTable();
      renderMultiTargetLigandPicker();
    },
    onLaunchCampaign: (campSpec) => {
      applyBatchScreeningMode('multi');
      return onRunMultiProteinBatch?.(getMultiProteinTargetsSelection(), { campaign: campSpec });
    },
    onExportCampaignFile: (payload) => onDownloadArtifact?.(payload),
    onPickOutputDir: () => onPickCampaignOutputDir?.(),
    onWizardToggle: (isOpen) => {
      panelDockingEl?.classList.toggle('wizard-active', Boolean(isOpen));
      if (!isOpen) {
        renderMultiTargetsTable();
        renderMultiTargetLigandPicker();
      }
    },
  });

  btnOpenBatchWizard?.addEventListener('click', () => {
    applyDockWorkflowMode('batch');
    applyBatchScreeningMode('multi');
    campaignWizard?.openWizard(1);
  });
  btnMultiOpenWizard?.addEventListener('click', () => {
    applyDockWorkflowMode('batch');
    applyBatchScreeningMode('multi');
    campaignWizard?.openWizard(1);
  });

  syncMultiTargetInventory();
  renderMultiTargetsTable();
  applyDockWorkflowMode('single');

  const diagram2dHost = mount.querySelector('#diagram-2d-host');
  const diagram2dDock = mount.querySelector('#diagram-2d-dock');
  const diagram2dDockResizer = mount.querySelector('#diagram-2d-dock-resizer');
  const diagram2dDockHead = mount.querySelector('.kite-d2-dock-head');
  const diagram2dDockHost = mount.querySelector('#diagram-2d-dock-host');
  const diagram2dBadge = mount.querySelector('#diagram-2d-badge');
  const diagram2dStatus = mount.querySelector('#diagram-2d-status');
  const diagram2dDockStatus = mount.querySelector('#diagram-2d-dock-status');
  const layerRibbonChk = mount.querySelector('#diagram-2d-layer-ribbon');
  const layerLinksChk = mount.querySelector('#diagram-2d-layer-links');
  const layerSolventChk = mount.querySelector('#diagram-2d-layer-solvent');
  const dockLayerRibbonChk = mount.querySelector('#diagram-2d-dock-layer-ribbon');
  const dockLayerLinksChk = mount.querySelector('#diagram-2d-dock-layer-links');
  const dockLayerSolventChk = mount.querySelector('#diagram-2d-dock-layer-solvent');
  const btnDiagram2dPrint85 = mount.querySelector('#btn-diagram-2d-print85');
  const btnDiagram2dDockPrint85 = mount.querySelector('#btn-diagram-2d-dock-print85');
  const btnDiagram2dExpand = mount.querySelector('#btn-diagram-2d-expand');

  function buildDiagram2dSvg(idPrefix = 'kd2-side', extra = {}) {
    return renderInteractionDiagram2dSvg(diagram2dReport, {
      themeId: extra.themeId || diagram2dThemeId,
      distanceMode: diagram2dDistanceMode,
      pinnedContactIds: diagram2dPinnedContacts,
      selectedContactId: diagram2dSelectedContactId,
      showBackboneRibbon: diagram2dShowBackbone,
      showPocketLinks: diagram2dShowPocketLinks,
      showSolventHalo: diagram2dShowSolventHalo,
      showWaterBridges: true,
      isExport: Boolean(extra.isExport),
      labelConfig: residueLabelConfig,
      activeFilter: diagram2dFilter,
      selectedResidueKey: selectedSeqKey,
      idPrefix,
    });
  }

  function bindDiagramHostEvents(hostEl) {
    if (!hostEl) return;
    bindInteractionDiagram2dEvents(hostEl, {
      getActiveFilter: () => diagram2dFilter,
      onFilterChange: (nextFilter) => {
        diagram2dFilter = nextFilter;
        renderDiagram2dViews();
      },
      onResidueHover: (payload) => {
        if (diagram2dStatus) {
          diagram2dStatus.textContent = payload
            ? payload.label
            : 'Click a residue or contact edge to focus in 3D and pin distances.';
        }
      },
      onContactHover: (c) => {
        if (diagram2dStatus) {
          diagram2dStatus.textContent = c
            ? `${c.resName}${c.resSeq}.${c.proteinAtom} ↔ ${c.ligandAtom} · ${c.dist} Å (click to focus & pin)`
            : 'Click a residue or contact edge to focus in 3D and pin distances.';
        }
      },
      onContactClick: (c) => {
        if (!c) return;
        diagram2dSelectedContactId = c.id;
        if (diagram2dPinnedContacts.has(c.id)) {
          diagram2dPinnedContacts.delete(c.id);
        } else {
          diagram2dPinnedContacts.add(c.id);
        }
        if (c.residueKey) {
          selectedSeqKey = c.residueKey;
          syncSequenceResidueClasses(true);
          updateSequenceStatusBadge();
        }
        if (diagram2dStatus) {
          const pinNote = diagram2dPinnedContacts.has(c.id) ? ' · Pinned' : '';
          diagram2dStatus.textContent = `${c.resName}${c.resSeq}.${c.proteinAtom} ↔ ${c.ligandAtom} (${c.dist} Å)${pinNote}`;
        }
        renderDiagram2dViews();
        onDiagram2dContactClick?.(c);
      },
      onWaterClick: (w) => {
        if (!w) return;
        if (diagram2dStatus) {
          diagram2dStatus.textContent = w.label || `HOH ${w.chain}:${w.resSeq}`;
        }
        onDiagram2dWaterClick?.(w);
      },
      onResidueClick: (payload) => {
        selectedSeqKey = payload.key;
        syncSequenceResidueClasses(true);
        updateSequenceStatusBadge();
        renderDiagram2dViews();
        if (onSelectSequenceResidue) {
          onSelectSequenceResidue({
            chain: payload.chain,
            res_seq: payload.resSeq,
            res_name: payload.resName,
          });
        } else {
          onFocusInteraction?.({
            chain: payload.chain,
            res_seq: payload.resSeq,
            res_name: payload.resName,
          });
        }
      },
    });
  }

  function setDiagram2dExportStatus(msg) {
    const text = String(msg || '');
    if (diagram2dStatus) diagram2dStatus.textContent = text;
    if (diagram2dDockStatus) diagram2dDockStatus.textContent = text;
  }

  function getDockStageHeight() {
    const stage = diagram2dDock?.parentElement;
    const measured = Number(stage?.clientHeight) || Number(stage?.getBoundingClientRect?.()?.height) || 0;
    if (measured > 0) return measured;
    return typeof globalThis.window?.innerHeight === 'number'
      ? Math.max(400, globalThis.window.innerHeight - 140)
      : 720;
  }

  function applyDiagram2dDockHeight(nextHeight) {
    const maxAllowed = Math.max(260, getDockStageHeight() - 20);
    const numeric = Number(nextHeight);
    const clamped = Math.max(
      MIN_D2_DOCK_HEIGHT,
      Math.min(maxAllowed, Number.isFinite(numeric) ? Math.round(numeric) : DEFAULT_D2_DOCK_HEIGHT)
    );
    diagram2dDockHeight = clamped;
    if (diagram2dDock) {
      diagram2dDock.style.height = `${clamped}px`;
    }
    return clamped;
  }

  function syncDiagram2dPrint85State() {
    for (const pBtn of [btnDiagram2dPrint85, btnDiagram2dDockPrint85]) {
      if (pBtn) {
        pBtn.classList.toggle('active', diagram2dPrint85mm);
        pBtn.setAttribute('aria-pressed', String(diagram2dPrint85mm));
      }
    }
    diagram2dHost?.classList?.toggle('is-print-85mm', diagram2dPrint85mm);
    diagram2dDockHost?.classList?.toggle('is-print-85mm', diagram2dPrint85mm);
  }

  function renderDiagram2dViews() {
    mount.querySelectorAll('.kite-d2-theme-btn[data-d2-theme]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.d2Theme === diagram2dThemeId);
    });
    mount.querySelectorAll('.kite-d2-dist-btn[data-d2-dist]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.d2Dist === diagram2dDistanceMode);
    });
    if (layerRibbonChk) layerRibbonChk.checked = diagram2dShowBackbone;
    if (dockLayerRibbonChk) dockLayerRibbonChk.checked = diagram2dShowBackbone;
    if (layerLinksChk) layerLinksChk.checked = diagram2dShowPocketLinks;
    if (dockLayerLinksChk) dockLayerLinksChk.checked = diagram2dShowPocketLinks;
    if (layerSolventChk) layerSolventChk.checked = diagram2dShowSolventHalo;
    if (dockLayerSolventChk) dockLayerSolventChk.checked = diagram2dShowSolventHalo;
    syncDiagram2dPrint85State();
    if (btnDiagram2dExpand) {
      btnDiagram2dExpand.textContent = diagram2dExpanded ? 'Collapse 2D' : 'Expand 2D';
      btnDiagram2dExpand.setAttribute('aria-expanded', String(diagram2dExpanded));
    }
    if (diagram2dDock) {
      diagram2dDock.style.display = diagram2dExpanded ? 'flex' : 'none';
      if (diagram2dExpanded) {
        applyDiagram2dDockHeight(diagram2dDockHeight);
      }
    }
    if (diagram2dBadge) {
      if (diagram2dReport && Array.isArray(diagram2dReport.residues)) {
        const hiddenN = Number(diagram2dReport.hidden_partner_count || 0);
        const extraTxt = hiddenN > 0 ? ` (+${hiddenN})` : '';
        const dg = Number(diagram2dReport.total_estimated_dg_kcal || 0);
        const scoreStr = Math.abs(dg).toFixed(1);
        diagram2dBadge.textContent = `${diagram2dReport.residues.length} res${extraTxt} · Contact Score ${scoreStr}`;
        diagram2dBadge.className = 'kite-badge ok';
      } else {
        diagram2dBadge.textContent = 'Standby';
        diagram2dBadge.className = 'kite-badge';
      }
    }
    if (diagram2dHost) {
      diagram2dHost.innerHTML = buildDiagram2dSvg('kd2-side');
      bindDiagramHostEvents(diagram2dHost);
    }
    if (diagram2dDockHost && diagram2dExpanded) {
      diagram2dDockHost.innerHTML = buildDiagram2dSvg('kd2-dock');
      bindDiagramHostEvents(diagram2dDockHost);
    } else if (diagram2dDockHost) {
      diagram2dDockHost.innerHTML = '';
    }
  }

  mount.querySelectorAll('.kite-d2-theme-btn[data-d2-theme]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const next = btn.dataset.d2Theme || DEFAULT_DIAGRAM_2D_THEME_ID;
      if (DIAGRAM_2D_THEMES[next]) {
        diagram2dThemeId = next;
        renderDiagram2dViews();
        onDiagram2dThemeChange?.(diagram2dThemeId);
      }
    });
  });
  mount.querySelectorAll('.kite-d2-dist-btn[data-d2-dist]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const next = btn.dataset.d2Dist;
      if (['off', 'polar', 'all'].includes(next)) {
        diagram2dDistanceMode = next;
        renderDiagram2dViews();
      }
    });
  });
  for (const [chk, setter] of [
    [layerRibbonChk, (v) => { diagram2dShowBackbone = v; }],
    [dockLayerRibbonChk, (v) => { diagram2dShowBackbone = v; }],
    [layerLinksChk, (v) => { diagram2dShowPocketLinks = v; }],
    [dockLayerLinksChk, (v) => { diagram2dShowPocketLinks = v; }],
    [layerSolventChk, (v) => { diagram2dShowSolventHalo = v; }],
    [dockLayerSolventChk, (v) => { diagram2dShowSolventHalo = v; }],
  ]) {
    chk?.addEventListener('change', () => {
      setter(Boolean(chk.checked));
      renderDiagram2dViews();
    });
  }
  const togglePrint85 = () => {
    diagram2dPrint85mm = !diagram2dPrint85mm;
    renderDiagram2dViews();
  };
  btnDiagram2dPrint85?.addEventListener('click', togglePrint85);
  btnDiagram2dDockPrint85?.addEventListener('click', togglePrint85);
  btnDiagram2dExpand?.addEventListener('click', () => {
    diagram2dExpanded = !diagram2dExpanded;
    renderDiagram2dViews();
  });
  mount.querySelector('#btn-diagram-2d-dock-close')?.addEventListener('click', () => {
    diagram2dExpanded = false;
    renderDiagram2dViews();
  });
  let activeDockDrag = false;
  const beginDockResize = (e) => {
    if (activeDockDrag) return;
    if (e?.button !== undefined && e.button !== 0) return;
    if (e?.target && typeof e.target.closest === 'function') {
      if (e.target !== diagram2dDockResizer && e.target.closest('.kite-d2-dock-actions, button, input, label, select, a')) {
        return;
      }
    }
    activeDockDrag = true;
    e?.preventDefault?.();
    const startY = Number(e?.clientY) || 0;
    const rectH = Number(diagram2dDock?.getBoundingClientRect?.()?.height);
    const startHeight = Number.isFinite(rectH) && rectH > 0 ? rectH : diagram2dDockHeight;
    diagram2dDock?.classList?.add('is-resizing');

    const moveEvtName = e?.type === 'mousedown' ? 'mousemove' : 'pointermove';
    const upEvtName = e?.type === 'mousedown' ? 'mouseup' : 'pointerup';
    const targetWin =
      typeof window !== 'undefined' && typeof window.addEventListener === 'function'
        ? window
        : mount;

    const onMove = (moveEvt) => {
      const clientY = Number(moveEvt?.clientY);
      if (!Number.isFinite(clientY)) return;
      const deltaUp = startY - clientY;
      applyDiagram2dDockHeight(startHeight + deltaUp);
      if (diagram2dPrint85mm && deltaUp > 16) {
        diagram2dPrint85mm = false;
        syncDiagram2dPrint85State();
      }
    };

    const finish = () => {
      if (!activeDockDrag) return;
      activeDockDrag = false;
      diagram2dDock?.classList?.remove('is-resizing');
      targetWin?.removeEventListener?.(moveEvtName, onMove);
      targetWin?.removeEventListener?.(upEvtName, finish);
      targetWin?.removeEventListener?.('pointercancel', finish);
      targetWin?.removeEventListener?.('blur', finish);
    };

    targetWin?.addEventListener?.(moveEvtName, onMove);
    targetWin?.addEventListener?.(upEvtName, finish);
    targetWin?.addEventListener?.('pointercancel', finish);
    targetWin?.addEventListener?.('blur', finish);
  };

  diagram2dDockResizer?.addEventListener('pointerdown', beginDockResize);
  diagram2dDockResizer?.addEventListener('mousedown', beginDockResize);
  diagram2dDockHead?.addEventListener('pointerdown', beginDockResize);
  diagram2dDockHead?.addEventListener('mousedown', beginDockResize);
  diagram2dDockResizer?.addEventListener('dblclick', () => {
    const expandedTarget = Math.max(460, Math.round(getDockStageHeight() * 0.8));
    if (diagram2dDockHeight < expandedTarget - 40) {
      if (diagram2dPrint85mm) {
        diagram2dPrint85mm = false;
        syncDiagram2dPrint85State();
      }
      applyDiagram2dDockHeight(expandedTarget);
    } else {
      applyDiagram2dDockHeight(DEFAULT_D2_DOCK_HEIGHT);
    }
  });
  diagram2dDockResizer?.addEventListener('keydown', (e) => {
    if (e?.key === 'ArrowUp') {
      e.preventDefault?.();
      if (diagram2dPrint85mm) {
        diagram2dPrint85mm = false;
        syncDiagram2dPrint85State();
      }
      applyDiagram2dDockHeight(diagram2dDockHeight + 32);
    } else if (e?.key === 'ArrowDown') {
      e.preventDefault?.();
      applyDiagram2dDockHeight(diagram2dDockHeight - 32);
    }
  });

  function formatExportResultStatus(res, fallbackFilename) {
    if (res && res.cancelled) return 'Export cancelled.';
    if (res && res.saved) {
      const leaf = String(res.path || fallbackFilename).split(/[/\\]/).pop() || fallbackFilename;
      return `Saved ${leaf}`;
    }
    return `Exported ${fallbackFilename}`;
  }

  const handleExport2dSvg = async () => {
    const cid = diagram2dReport?.complex_id || 'complex';
    const filename = `${cid}_${diagram2dThemeId}_2d.svg`;
    const svgMarkup = buildDiagram2dSvg('kd2-export', { isExport: true });
    errorBanner.style.display = 'none';
    try {
      if (typeof onDownloadArtifact === 'function') {
        setDiagram2dExportStatus('Saving SVG...');
        const res = await onDownloadArtifact({
          filename,
          mimeType: 'image/svg+xml;charset=utf-8',
          content: svgMarkup,
          bytes: diagramSvgToBytes(svgMarkup),
          filterName: 'SVG Vector Image',
          extensions: ['svg'],
        });
        setDiagram2dExportStatus(formatExportResultStatus(res, filename));
      } else {
        const ok = downloadDiagramSvg(svgMarkup, filename);
        setDiagram2dExportStatus(ok ? `Exported ${filename}` : 'SVG export unavailable.');
      }
    } catch (err) {
      const msg = err?.message || String(err);
      setDiagram2dExportStatus(`SVG export failed: ${msg}`);
      errorBanner.textContent = `2D SVG export failed: ${msg}`;
      errorBanner.style.display = 'block';
    }
  };
  const handleExport2dPng = async () => {
    const cid = diagram2dReport?.complex_id || 'complex';
    const filename = `${cid}_${diagram2dThemeId}_2d.png`;
    const svgMarkup = buildDiagram2dSvg('kd2-export', { isExport: true });
    errorBanner.style.display = 'none';
    try {
      if (typeof onDownloadArtifact === 'function') {
        setDiagram2dExportStatus('Rendering 3x PNG...');
        const bytes = await svgMarkupToPngBytes(svgMarkup, 3);
        const res = await onDownloadArtifact({
          filename,
          mimeType: 'image/png',
          bytes,
          filterName: 'PNG Image',
          extensions: ['png'],
        });
        setDiagram2dExportStatus(formatExportResultStatus(res, filename));
      } else {
        setDiagram2dExportStatus('Rendering 3x PNG...');
        const ok = await downloadDiagramPng(svgMarkup, filename, 3);
        setDiagram2dExportStatus(ok ? `Exported ${filename}` : 'PNG export unavailable.');
      }
    } catch (err) {
      const msg = err?.message || String(err);
      setDiagram2dExportStatus(`PNG export failed: ${msg}`);
      errorBanner.textContent = `2D PNG export failed: ${msg}`;
      errorBanner.style.display = 'block';
    }
  };
  mount.querySelector('#btn-diagram-2d-svg')?.addEventListener('click', handleExport2dSvg);
  mount.querySelector('#btn-diagram-2d-dock-svg')?.addEventListener('click', handleExport2dSvg);
  mount.querySelector('#btn-diagram-2d-png')?.addEventListener('click', handleExport2dPng);
  mount.querySelector('#btn-diagram-2d-dock-png')?.addEventListener('click', handleExport2dPng);

  applyTabVisuals(initialTab);
  syncGridBoxInputs(gridBoxState);
  syncFlexResiduesState();
  syncDockProfileAndPipeline();
  renderLigandLibrary();
  renderBatchResultsTable();
  syncMeasurementControls();
  renderMeasurementsTable();
  syncResidueLabelControls();
  syncAppearanceControls();
  renderDiagram2dViews();

  return {
    canvas,
    studioLabelLayer,
    molstarHost,
    getActiveTab() {
      return activeTab;
    },
    setActiveTab(tab) {
      applyTabVisuals(tab);
    },
    setComplexOptions(list, selectedId) {
      complexInventoryState = Array.isArray(list) ? [...list] : [];
      const placeholder =
        selectedId === ''
          ? '<option value="" selected>— Open or Select Structure —</option>'
          : '';
      complexSelect.innerHTML =
        placeholder +
        complexInventoryState
          .map(
            (c) =>
              `<option value="${escapeHtml(c.id)}" ${c.id === selectedId ? 'selected' : ''}>${escapeHtml(c.title || c.id)}</option>`
          )
          .join('');
      if (selectedId !== undefined && selectedId !== null) {
        complexSelect.value = selectedId;
        activeReferenceComplexId = selectedId || '—';
      } else if (complexSelect.value) {
        activeReferenceComplexId = complexSelect.value;
      }
      if (superposeRefLabel) superposeRefLabel.textContent = activeReferenceComplexId;

      const prevMobile = superposeMobileSelect?.value;
      const nextMobile =
        prevMobile && complexInventoryState.some((c) => c.id === prevMobile)
          ? prevMobile
          : complexInventoryState.find((c) => c.id !== activeReferenceComplexId)?.id ||
            activeReferenceComplexId;
      if (superposeMobileSelect) {
        superposeMobileSelect.innerHTML = complexInventoryState
          .map(
            (c) =>
              `<option value="${escapeHtml(c.id)}" ${c.id === nextMobile ? 'selected' : ''}>${escapeHtml(c.title || c.id)}</option>`
          )
          .join('');
        superposeMobileSelect.value = nextMobile;
      }
      syncMultiTargetInventory();
      renderMultiTargetsTable();
      campaignWizard?.refresh?.();
    },
    setSelectedComplex(id) {
      complexSelect.value = id;
      activeReferenceComplexId = id;
      if (superposeRefLabel) superposeRefLabel.textContent = id;
      renderMultiTargetsTable();
    },
    setSuperposeMobileSelection(id) {
      if (superposeMobileSelect && id) {
        superposeMobileSelect.value = id;
      }
    },
    setSuperposeBusy(busy, msg = '') {
      superposeBusy = Boolean(busy);
      btnSuperposeRun.disabled = superposeBusy;
      btnSuperposeRun.textContent = superposeBusy ? 'Aligning...' : 'Align & Overlay';
      if (superposeBusy) {
        superposeBadge.textContent = 'Aligning...';
        superposeBadge.className = 'kite-badge accent';
      }
      if (msg) {
        superposeStatusEl.textContent = msg;
      }
    },
    setSuperposeResult(result) {
      superposeBusy = false;
      btnSuperposeRun.disabled = false;
      btnSuperposeRun.textContent = 'Align & Overlay';
      superposeResultState = result || null;
      renderSuperposeResult();
    },
    clearSuperposeResult() {
      superposeBusy = false;
      btnSuperposeRun.disabled = false;
      btnSuperposeRun.textContent = 'Align & Overlay';
      superposeResultState = null;
      superposeStatusEl.textContent =
        'Select a mobile structure and click Align & Overlay to inspect 3D fit.';
      renderSuperposeResult();
    },
    setLigandLibrary(items) {
      ligandLibraryItems = Array.isArray(items) ? [...items] : [];
      const activeIds = new Set(ligandLibraryItems.map((it) => it.ligand_id));
      for (const id of Array.from(selectedLigandIds)) {
        if (!activeIds.has(id)) selectedLigandIds.delete(id);
      }
      for (const id of Array.from(knownLigandIds)) {
        if (!activeIds.has(id)) knownLigandIds.delete(id);
      }
      for (const id of activeIds) {
        if (!knownLigandIds.has(id)) {
          knownLigandIds.add(id);
          selectedLigandIds.add(id);
        }
      }
      renderLigandLibrary();
    },
    getSelectedLigandIds() {
      return ligandLibraryItems
        .filter((it) => selectedLigandIds.has(it.ligand_id))
        .map((it) => it.ligand_id);
    },
    getBatchParallelJobs() {
      const raw = String(batchJobsSelect?.value ?? '').trim();
      if (!raw) return null;
      const n = parseInt(raw, 10);
      return Number.isInteger(n) && n >= 1 ? n : null;
    },
    setBatchBusy(busy) {
      batchBusy = Boolean(busy);
      if (batchBusy) {
        batchStatusBadge.textContent = 'Screening...';
        batchStatusBadge.className = 'kite-badge warn';
      }
      updateBatchActionButtons();
    },
    setBatchProgress(evt) {
      if (!evt) return;
      const total = Math.max(1, Number(evt.total_ligands || 1));
      const completed = Math.max(0, Number(evt.completed_ligands || 0));
      const failed = Math.max(0, Number(evt.failed_ligands || 0));
      const pct = Math.min(100, Math.round(((completed + failed) / total) * 100));
      batchProgressFill.style.width = `${pct}%`;

      const status = String(evt.status || 'running');
      const curName = evt.current_ligand_name || evt.current_ligand_id || '';
      const elapsed = evt.elapsed_ms !== undefined ? `${evt.elapsed_ms} ms` : '';
      if (status === 'completed') {
        batchStatusBadge.textContent = 'Completed';
        batchStatusBadge.className = 'kite-badge ok';
      } else if (status === 'cancelled') {
        batchStatusBadge.textContent = 'Cancelled';
        batchStatusBadge.className = 'kite-badge warn';
      } else if (status === 'failed') {
        batchStatusBadge.textContent = 'Failed';
        batchStatusBadge.className = 'kite-badge err';
      } else {
        batchStatusBadge.textContent = `${completed}/${total}`;
        batchStatusBadge.className = 'kite-badge accent';
      }
      batchStatusText.textContent = `${status.toUpperCase()} · ${completed}/${total}${
        failed > 0 ? ` (${failed} failed)` : ''
      }${curName ? ` · ${curName}` : ''}${elapsed ? ` · ${elapsed}` : ''}`;

      if (tab5AffinityPanel.isBusy?.()) {
        const isStageB = String(evt.current_ligand_name || '').startsWith('Stage B Boltz-2 GPU');
        const rawRatio = (completed + failed) / total;
        const mappedPct = isStageB
          ? Math.round(66 + rawRatio * 32)
          : Math.round(2 + rawRatio * 62);
        const cleanCur = String(evt.current_ligand_name || evt.current_ligand_id || '').replace(
          /^Stage B Boltz-2 GPU\s*·?\s*/,
          ''
        );
        const stageStr = isStageB
          ? `Stage B · Boltz-2 GPU Affinity (${completed}/${total})${cleanCur ? ` · ${cleanCur}` : ''}`
          : `Stage A · Physical Docking (${completed}/${total})${cleanCur ? ` · ${cleanCur}` : ''}`;
        tab5AffinityPanel.setProgress({
          percent: status === 'completed' && isStageB ? 100 : mappedPct,
          stage: stageStr,
          elapsed_ms: evt.elapsed_ms,
        });
      }
    },
    setBatchReport(report, activeLigandId = null) {
      if (!report) {
        currentBatchReport = null;
        selectedBatchLigandId = null;
        batchProgressFill.style.width = '0%';
        batchStatusBadge.textContent = 'Idle';
        batchStatusBadge.className = 'kite-badge';
        batchStatusText.textContent = 'Select ligands above to run batch virtual screening.';
        renderBatchResultsTable();
        tab5AffinityPanel.setBatchReport(null);
        return;
      }
      currentBatchReport = report;
      const results = Array.isArray(report.results) ? report.results : [];
      selectedBatchLigandId =
        activeLigandId ??
        (results.find((r) => r.status === 'completed')?.ligand_id ?? results[0]?.ligand_id ?? null);

      const total = Math.max(1, Number(report.total_ligands || results.length || 1));
      const completed = Number(report.completed_ligands ?? results.length);
      const failed = Number(report.failed_ligands ?? 0);
      const pct = Math.min(100, Math.round(((completed + failed) / total) * 100));
      batchProgressFill.style.width = `${pct}%`;

      const status = String(report.status || 'completed');
      const hasBoltzWarn = Boolean(report.boltz2_error);
      batchStatusBadge.textContent =
        status === 'cancelled'
          ? 'Cancelled'
          : status === 'failed'
            ? 'Failed'
            : hasBoltzWarn
              ? `${completed} screened · Stage B warn`
              : `${completed} screened`;
      batchStatusBadge.className = `kite-badge ${
        status === 'cancelled' || hasBoltzWarn ? 'warn' : status === 'failed' ? 'err' : 'ok'
      }`;
      batchStatusText.textContent = `${report.engine_mode || 'kite-apex'} · ${completed}/${total}${
        failed > 0 ? ` (${failed} failed)` : ''
      } · ${report.elapsed_ms ?? 0} ms${
        hasBoltzWarn ? ` · Boltz-2 Stage B skipped: ${report.boltz2_error}` : ''
      }`;

      renderBatchResultsTable();
      tab5AffinityPanel.setBatchReport(report);
    },
    setSelectedBatchLigandId(ligandId) {
      selectedBatchLigandId = ligandId ?? null;
      renderBatchResultsTable();
    },
    setBatchScreeningMode(mode) {
      applyBatchScreeningMode(mode);
    },
    getBatchScreeningMode() {
      return batchScreeningMode;
    },
    setDockWorkflowMode(mode) {
      applyDockWorkflowMode(mode);
    },
    getDockWorkflowMode() {
      return dockWorkflowMode;
    },
    openGridBoxEditor() {
      if (gridboxCoordsDetails) {
        gridboxCoordsDetails.open = true;
      }
    },
    setMultiProteinTargetBoxes(boxMap, opts = {}) {
      const updatedId = opts?.updatedComplexId ?? null;
      const next = new Map();
      const entries =
        boxMap instanceof Map
          ? Array.from(boxMap.entries())
          : boxMap && typeof boxMap === 'object'
            ? Object.entries(boxMap)
            : [];
      for (const [k, v] of entries) {
        if (!k || !v) continue;
        next.set(k, v);
        if (v.box_mode && (updatedId === k || !multiTargetBoxModes.has(k))) {
          multiTargetBoxModes.set(k, v.box_mode);
        }
      }
      multiTargetBoxSummaryMap = next;
      renderMultiTargetsTable();
      campaignWizard?.onGridBoxUpdated?.(updatedId);
    },
    getMultiProteinSelection() {
      return getMultiProteinTargetsSelection();
    },
    addMultiProteinTarget(complexId) {
      const cid = String(complexId || '').trim();
      if (!cid || !complexInventoryState.some((c) => c.id === cid)) return;
      dismissedMultiTargetIds.delete(cid);
      knownComplexTargetIds.add(cid);
      multiPoolTargetIds.add(cid);
      multiSelectedTargetIds.add(cid);
      if (!multiTargetBoxModes.has(cid)) {
        const saved = multiTargetBoxSummaryMap.get(cid);
        multiTargetBoxModes.set(cid, saved?.box_mode || 'auto');
      }
      renderMultiTargetsTable();
      campaignWizard?.refresh?.();
    },
    clearMultiProteinTargets() {
      for (const id of multiPoolTargetIds) {
        dismissedMultiTargetIds.add(id);
      }
      multiPoolTargetIds.clear();
      multiSelectedTargetIds.clear();
      multiTargetLigandOverrides.clear();
      activeMultiLigandPickerComplexId = null;
      renderMultiTargetsTable();
      renderMultiTargetLigandPicker();
      campaignWizard?.refresh?.();
    },
    openBatchWizard(step = 1) {
      applyDockWorkflowMode('batch');
      applyBatchScreeningMode('multi');
      campaignWizard?.openWizard(step);
    },
    closeBatchWizard() {
      campaignWizard?.closeWizard();
    },
    isBatchWizardOpen() {
      return Boolean(campaignWizard?.isWizardOpen?.());
    },
    getCampaignSpec(opts) {
      return campaignWizard?.buildCampaignSpec?.(opts) ?? null;
    },
    loadCampaignSpec(spec) {
      campaignWizard?.loadCampaignSpec?.(spec);
    },
    notifyLigandsImported(info = {}) {
      campaignWizard?.handleLigandsImported?.({
        ...info,
        dockWorkflowMode,
      });
    },
    setInspectorWidth(widthPx) {
      return applyInspectorWidth(widthPx, { persist: true, notify: true });
    },
    getInspectorWidth() {
      return currentInspectorWidth;
    },
    setMultiProteinBusy(busy) {
      multiBatchBusy = Boolean(busy);
      if (multiBatchBusy) {
        batchStatusBadge.textContent = 'Matrix...';
        batchStatusBadge.className = 'kite-badge warn';
      }
      updateMultiBatchActionButtons();
    },
    setMultiProteinProgress(evt) {
      if (!evt) return;
      const totalPairs = Math.max(1, Number(evt.total_pairs || 1));
      const completedPairs = Number(evt.completed_pairs || 0);
      const failedPairs = Number(evt.failed_pairs || 0);
      const pct = Math.min(100, Math.round(((completedPairs + failedPairs) / totalPairs) * 100));
      if (multiProgressFill) multiProgressFill.style.width = `${pct}%`;

      const status = String(evt.status || 'running');
      const curTarget = evt.current_complex_id || '';
      const curLig = evt.current_ligand_name || evt.current_ligand_id || '';
      if (status === 'completed') {
        batchStatusBadge.textContent = `Matrix ${completedPairs}/${totalPairs}`;
        batchStatusBadge.className = 'kite-badge ok';
      } else if (status === 'cancelled') {
        batchStatusBadge.textContent = 'Cancelled';
        batchStatusBadge.className = 'kite-badge warn';
      } else if (status === 'failed') {
        batchStatusBadge.textContent = 'Failed';
        batchStatusBadge.className = 'kite-badge err';
      } else {
        batchStatusBadge.textContent = `${completedPairs}/${totalPairs} pairs`;
        batchStatusBadge.className = 'kite-badge accent';
      }
      if (multiStatusText) {
        const targetPos = `${Number(evt.completed_targets || 0)}/${Number(evt.total_targets || 0)} proteins`;
        multiStatusText.textContent = `${status.toUpperCase()} · ${targetPos} · ${completedPairs}/${totalPairs} pairs${
          failedPairs > 0 ? ` (${failedPairs} failed)` : ''
        }${curTarget ? ` · ${curTarget}` : ''}${curLig ? ` / ${curLig}` : ''}`;
      }
    },
    setCampaignBundleStatus({ text = '', bundleDir = '', busy = false, kind = '' } = {}) {
      if (btnExportMultiBundle) {
        btnExportMultiBundle.disabled = Boolean(busy) || !currentMultiProteinReport;
        btnExportMultiBundle.textContent = busy ? 'Exporting...' : 'Output Folder…';
      }
      if (!multiBundleStatusBar) return;
      if (!text && !bundleDir) {
        multiBundleStatusBar.style.display = 'none';
        lastCampaignBundleDir = '';
        return;
      }
      multiBundleStatusBar.style.display = 'flex';
      multiBundleStatusBar.className = `kite-bundle-status-bar${kind ? ` ${kind}` : ''}`;
      if (multiBundleStatusText) multiBundleStatusText.textContent = text;
      lastCampaignBundleDir = String(bundleDir || '');
      if (btnMultiOpenBundleDir) {
        btnMultiOpenBundleDir.style.display = lastCampaignBundleDir ? '' : 'none';
      }
    },
    getCampaignOutputConfig: () => campaignWizard?.getOutputConfig?.() || null,
    setMultiProteinReport(report, activeCellKey = null) {
      if (!report) {
        currentMultiProteinReport = null;
        selectedMultiCellKey = null;
        if (multiProgressFill) multiProgressFill.style.width = '0%';
        if (multiStatusText) {
          multiStatusText.textContent =
            'Select target proteins and ligands to screen each protein in its own pocket.';
        }
        renderMultiMatrixTable();
        return;
      }
      currentMultiProteinReport = report;
      selectedMultiCellKey = activeCellKey ?? selectedMultiCellKey;
      const totalPairs = Math.max(1, Number(report.total_pairs || 1));
      const completedPairs = Number(report.completed_pairs || 0);
      const failedPairs = Number(report.failed_pairs || 0);
      const pct = Math.min(100, Math.round(((completedPairs + failedPairs) / totalPairs) * 100));
      if (multiProgressFill) multiProgressFill.style.width = `${pct}%`;

      const status = String(report.status || 'completed');
      batchStatusBadge.textContent =
        status === 'cancelled'
          ? 'Cancelled'
          : status === 'failed'
            ? 'Failed'
            : `${report.completed_targets || 0}×${report.total_ligands || 0} matrix`;
      batchStatusBadge.className = `kite-badge ${
        status === 'cancelled' ? 'warn' : status === 'failed' ? 'err' : 'ok'
      }`;
      if (multiStatusText) {
        multiStatusText.textContent = `${report.engine_mode || 'kite-apex'} · ${
          report.completed_targets || 0
        }/${report.total_targets || 0} proteins · ${completedPairs}/${totalPairs} pairs${
          failedPairs > 0 ? ` (${failedPairs} failed)` : ''
        } · ${report.elapsed_ms ?? 0} ms`;
      }
      renderMultiMatrixTable();
    },
    setSelectedPreset(presetId) {
      syncPresetButtons(presetId);
    },
    setReceptorPrep(report) {
      if (!report) return;
      const statusBadge = mount.querySelector('#prep-status-badge');
      const callout = mount.querySelector('#prep-callout');
      const metals = Array.isArray(report.metal_cofactors) ? report.metal_cofactors : [];
      const warnings = Array.isArray(report.warnings) ? report.warnings : [];

      mount.querySelector('#prep-protein-atoms').textContent = Number(report.protein_atoms || 0).toLocaleString('en-US');
      mount.querySelector('#prep-ligand-atoms').textContent = Number(report.ligand_atoms || 0).toLocaleString('en-US');
      activeReceptorHasCrystalLigand = Number(report.ligand_atoms || 0) > 0;
      syncDockLigandSelector();
      mount.querySelector('#prep-water-count').textContent = `${Number(report.water_count || 0)} HOH`;
      mount.querySelector('#prep-metals').textContent = metals.length ? metals.join(', ') : 'None detected';

      const hasMetalOrWarning =
        metals.length > 0 ||
        warnings.some((w) => /metal|cofactor|warn|missing|preserve/i.test(String(w)));

      if (metals.length > 0) {
        statusBadge.textContent = `Cofactor (${metals.length})`;
        statusBadge.className = 'kite-badge warn';
        callout.className = 'kite-callout warn';
      } else if (hasMetalOrWarning) {
        statusBadge.textContent = 'Check Prep';
        statusBadge.className = 'kite-badge warn';
        callout.className = 'kite-callout warn';
      } else {
        statusBadge.textContent = 'Clean Receptor';
        statusBadge.className = 'kite-badge ok';
        callout.className = 'kite-callout ok';
      }

      if (warnings.length > 0) {
        callout.innerHTML = `<ul>${warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join('')}</ul>`;
      } else {
        callout.textContent = 'No metal cofactors detected; receptor ready for docking.';
      }

      if (prepSummaryMeta) {
        const retainedW =
          report.retained_waters !== undefined ? report.retained_waters : 0;
        const flexList = Array.isArray(report.flexible_residues) ? report.flexible_residues : [];
        const flexStr = flexList.length ? flexList.join(', ') : 'none';
        const rotBonds =
          report.ligand_rotatable_bonds !== undefined ? report.ligand_rotatable_bonds : 0;
        prepSummaryMeta.textContent = `Waters kept: ${retainedW} · Flex res: ${flexStr} · Rot. bonds: ${rotBonds}`;
      }
    },
    getPrepConfig() {
      return readPrepConfig();
    },
    setPrepConfig(prep) {
      applyPrepConfig(prep);
    },
    getDockingConfig() {
      return readDockingConfig();
    },
    setDockingConfig(cfg) {
      applyDockingConfig(cfg);
    },
    getDockingSpec() {
      return {
        complex_id: complexSelect.value,
        grid_box: {
          center: [...gridBoxState.center],
          size: [...gridBoxState.size],
          padding_angstrom: gridBoxState.padding_angstrom,
        },
        ...readDockingConfig(),
      };
    },
    setCapabilities(caps) {
      this.setDockingCapabilities(caps);
    },
    setDockingCapabilities(caps) {
      lastCapabilities = caps || null;
      if (dockDiscoveredBinSelect) {
        const prev = dockDiscoveredBinSelect.value || '';
        const bins = Array.isArray(caps?.discovered_binaries) ? caps.discovered_binaries : [];
        dockDiscoveredBinSelect.innerHTML = [
          `<option value="">${
            caps?.resolved_kite_bin_path
              ? `Auto (${escapeHtml(caps.resolved_kite_bin_path)})`
              : 'Auto-resolve default'
          }</option>`,
          ...bins.map(
            (b) =>
              `<option value="${escapeHtml(b.path)}" ${
                b.path === prev ? 'selected' : ''
              }>${escapeHtml(b.version || b.source || 'kite')} · ${escapeHtml(b.path)}</option>`
          ),
        ].join('');
      }
      if (
        !dockUserTouchedPipeline &&
        !caps?.resolved_kite_bin_path &&
        !getEffectiveBinPath() &&
        caps?.resolved_vina_bin_path
      ) {
        dockPipeline = 'vina';
      }
      if (dockCapInfo) {
        if (!caps) {
          dockCapInfo.textContent = 'Probing docking binaries...';
        } else {
          const cores = caps.detected_cpu_cores ?? '—';
          const ver = caps.binary_version || caps.builtin_engine_version || '';
          const calib = caps.calibration_available ? 'ready' : 'none';
          if (caps.resolved_kite_bin_path) {
            const pathText = `${ver ? `${ver} · ` : ''}${caps.resolved_kite_bin_path}`;
            const vinaNote = caps.vina_binary_version ? ` · Vina: ${caps.vina_binary_version}` : '';
            dockCapInfo.textContent = `${pathText} · ${cores} CPUs · Calib: ${calib}${vinaNote}`;
          } else if (caps.resolved_vina_bin_path) {
            const vinaLabel = caps.vina_binary_version || 'AutoDock Vina';
            dockCapInfo.textContent = `KITE CLI: not found (Browse or set KITE_BIN_PATH) · ${vinaLabel} · ${caps.resolved_vina_bin_path} · ${cores} CPUs`;
          } else {
            dockCapInfo.textContent = `No KITE CLI or Vina binary detected · ${cores} CPUs · Calib: ${calib}`;
          }
        }
      }
      affinityPanel.renderCapabilitiesTiers(lastCapabilities, lastDoctorReport);
      tab5AffinityPanel.setCapabilities(lastCapabilities, lastDoctorReport);
      syncDockProfileAndPipeline();
    },
    setDoctorReport(report) {
      lastDoctorReport = report || null;
      affinityPanel.renderCapabilitiesTiers(lastCapabilities, lastDoctorReport);
      tab5AffinityPanel.setCapabilities(lastCapabilities, lastDoctorReport);
    },
    setApexDiagnostic(title, text) {
      if (!apexDiagDetails || !apexDiagSummary || !apexDiagOutput) return;
      apexDiagDetails.style.display = 'block';
      apexDiagDetails.open = true;
      apexDiagSummary.textContent = title || 'CLI Diagnostics';
      apexDiagOutput.textContent = text || '';
    },
    setApexScoreResult(report) {
      if (!apexScoreResults || !apexScoreBadge) return;
      if (!report) {
        apexScoreBadge.textContent = 'Ready';
        apexScoreBadge.className = 'kite-badge';
        apexScoreResults.textContent = 'Run 3-CNN Score or 28-Ch Voxel Typing without re-docking.';
        return;
      }
      lastApexScoreRawJson = report.raw_json || '';
      if (diagActualJsonInput && lastApexScoreRawJson) {
        diagActualJsonInput.value = lastApexScoreRawJson;
      }
      apexScoreBadge.textContent = `${report.pose_count ?? report.poses?.length ?? 0} scored (${report.cnn_device || 'cpu'})`;
      apexScoreBadge.className = 'kite-badge ok';
      const rows = (report.poses || [])
        .map((p) => {
          const models = p.model_scores
            ? Object.entries(p.model_scores)
                .map(([k, v]) => `${k.replace('crossdock_default2018_', 'cd_')}:${Number(v).toFixed(3)}`)
                .join(' ')
            : '';
          return `Pose #${p.pose_index + 1}: CNN ${Number(p.cnn_score).toFixed(4)} | pK ${Number(p.cnn_affinity_pk).toFixed(3)}${models ? ` | ${models}` : ''}`;
        })
        .join('\n');
      const fallbackNote = report.cuda_fallback_reason ? `\nCUDA fallback: ${report.cuda_fallback_reason}` : '';
      apexScoreResults.innerHTML = `<pre class="kite-diag-box">${escapeHtml(
        `${report.operation} (${report.receptor_typing})${fallbackNote}\n${rows}`
      )}</pre>`;
    },
    setApexTypeRawResult(report) {
      if (!apexScoreResults || !apexScoreBadge) return;
      if (!report) return;
      apexScoreBadge.textContent = `${report.pose_count ?? 0} typed`;
      apexScoreBadge.className = 'kite-badge accent';
      const summary = (report.poses || [])
        .map(
          (p) =>
            `Pose #${p.pose_index + 1}: ${p.ligand_atom_count} typed atoms @ [${(p.center || [])
              .map((v) => Number(v).toFixed(2))
              .join(', ')}]`
        )
        .join('\n');
      apexScoreResults.innerHTML = `<pre class="kite-diag-box">${escapeHtml(
        `Receptor typed atoms: ${report.receptor_atom_count ?? 0}\n${summary}`
      )}</pre>`;
    },
    setApexVerifyResult(report) {
      if (!apexScoreResults || !apexScoreBadge) return;
      if (!report) return;
      apexScoreBadge.textContent = report.verified ? 'Parity Pass' : 'Parity Mismatch';
      apexScoreBadge.className = `kite-badge ${report.verified ? 'ok' : 'err'}`;
      apexScoreResults.innerHTML = `<pre class="kite-diag-box">${escapeHtml(
        `verified: ${report.verified}\npose_count: ${report.pose_count ?? '—'}\nmax_score_diff: ${report.max_score_diff ?? '—'}\nmax_affinity_diff: ${report.max_affinity_diff ?? '—'}\n${report.message || ''}`
      )}</pre>`;
    },
    setGridBox(box) {
      syncGridBoxInputs(box);
    },
    getGridBox() {
      return {
        center: [...gridBoxState.center],
        size: [...gridBoxState.size],
        padding_angstrom: gridBoxState.padding_angstrom,
        visible: gridBoxState.visible,
      };
    },
    setDockingBusy(busy) {
      dockingBusy = Boolean(busy);
      const initialStage = dockInitialStageLabel(dockPipeline);
      syncRunDockingButtonLabel();
      const badgeEl = mount.querySelector('#dock-engine-badge');
      if (dockElapsedTimer) {
        clearInterval(dockElapsedTimer);
        dockElapsedTimer = null;
      }
      if (busy) {
        badgeEl.textContent = '0% · Running';
        badgeEl.className = 'kite-badge warn';
        dockStartWallMs = Date.now();
        dockCurrentPercent = 0;
        dockProgressStepsList = [
          { stage: initialStage, elapsedSec: '0.0s', done: false },
        ];
        if (dockProgressPanel) dockProgressPanel.style.display = 'block';
        if (dockProgressStage) dockProgressStage.textContent = initialStage;
        if (dockProgressPct) dockProgressPct.textContent = '0%';
        if (dockProgressElapsed) dockProgressElapsed.textContent = '0.0s';
        if (dockProgressFill) dockProgressFill.style.width = '0%';
        if (dockProgressNote) {
          dockProgressNote.style.display = 'none';
          dockProgressNote.textContent = '';
        }
        renderDockProgressSteps();
        if (typeof setInterval === 'function') {
          dockElapsedTimer = setInterval(() => {
            if (dockProgressElapsed) {
              dockProgressElapsed.textContent = `${((Date.now() - dockStartWallMs) / 1000).toFixed(1)}s`;
            }
          }, 100);
          dockElapsedTimer?.unref?.();
        }
      } else if (dockStartWallMs > 0 && dockProgressElapsed) {
        dockProgressElapsed.textContent = `${((Date.now() - dockStartWallMs) / 1000).toFixed(1)}s`;
      }
    },
    setDockingProgress(evt) {
      if (!evt) {
        if (dockElapsedTimer) {
          clearInterval(dockElapsedTimer);
          dockElapsedTimer = null;
        }
        dockCurrentPercent = 0;
        dockProgressStepsList = [];
        if (dockProgressPanel) dockProgressPanel.style.display = 'none';
        if (dockProgressNote) {
          dockProgressNote.style.display = 'none';
          dockProgressNote.textContent = '';
        }
        if (dockProgressSteps) dockProgressSteps.innerHTML = '';
        return;
      }
      if (dockProgressPanel) dockProgressPanel.style.display = 'block';
      const rawPct = Math.round(Number(evt.percent ?? 0));
      const pct = Number.isFinite(rawPct) ? Math.max(dockCurrentPercent, Math.min(100, rawPct)) : dockCurrentPercent;
      dockCurrentPercent = pct;
      const elapsedMs = Number.isFinite(Number(evt.elapsed_ms))
        ? Math.max(0, Number(evt.elapsed_ms))
        : Math.max(0, Date.now() - (dockStartWallMs || Date.now()));
      const elapsedText = `${(elapsedMs / 1000).toFixed(1)}s`;
      if (dockProgressPct) dockProgressPct.textContent = `${pct}%`;
      if (dockProgressElapsed) dockProgressElapsed.textContent = elapsedText;
      if (dockProgressFill) dockProgressFill.style.width = `${pct}%`;

      const stage = String(evt.stage || '').trim();
      if (stage) {
        if (dockProgressStage) dockProgressStage.textContent = stage;
        const badgeEl = mount.querySelector('#dock-engine-badge');
        if (badgeEl && btnRunDocking.disabled) {
          badgeEl.textContent = `${pct}% · ${stage.length > 22 ? `${stage.slice(0, 21)}…` : stage}`;
          badgeEl.className = 'kite-badge warn';
        }
        if (
          dockProgressStepsList.length === 1 &&
          dockProgressStepsList[0].stage.startsWith('Starting ')
        ) {
          dockProgressStepsList = [];
        }
        const prev = dockProgressStepsList[dockProgressStepsList.length - 1];
        if (!prev || prev.stage !== stage) {
          for (const item of dockProgressStepsList) item.done = true;
          dockProgressStepsList.push({
            stage,
            elapsedSec: elapsedText,
            done: pct >= 100,
          });
        } else {
          prev.elapsedSec = elapsedText;
          if (pct >= 100) prev.done = true;
        }
        renderDockProgressSteps();
      }

      if (evt.detail && dockProgressNote) {
        dockProgressNote.style.display = 'block';
        dockProgressNote.textContent = String(evt.detail);
      }
      if (tab5AffinityPanel.isBusy?.()) {
        tab5AffinityPanel.setProgress(evt);
      }
    },
    setDockingResult(result, activePoseId = null) {
      lastDockingResult = result || null;
      const badgeEl = mount.querySelector('#dock-engine-badge');
      if (!result) {
        currentPoses = [];
        selectedPoseId = null;
        mount.querySelector('#analyze-pose-badge').textContent = 'Crystal Pose';
        if (dockRunMeta) {
          dockRunMeta.textContent = 'Ready · Select an engine and run docking to inspect poses.';
        }
        if (dockFallbackBanner) {
          dockFallbackBanner.style.display = 'none';
          dockFallbackBanner.textContent = '';
        }
        if (dockPoolCounts) dockPoolCounts.innerHTML = '';
        if (dockProgressPanel && !btnRunDocking.disabled) {
          dockProgressPanel.style.display = 'none';
        }
        syncDockProfileAndPipeline();
        affinityPanel.renderAffinityRunSummary(null, false);
        tab5AffinityPanel.setDockingResult(null);
        renderDockingArtifactsBar(null);
        renderDockingTable();
        return;
      }
      const engineMode = result.engine_mode || `kite-apex:${result.profile || 'apex'}`;
      badgeEl.textContent = engineMode;
      badgeEl.className = 'kite-badge ok';
      currentPoses = Array.isArray(result.poses) ? result.poses : [];
      selectedPoseId = activePoseId ?? (currentPoses[0]?.pose_id ?? null);
      if (dockRunMeta) {
        const backend = result.compute_backend || result.cnn_device || 'cpu';
        const verStr = result.binary_version ? `${result.binary_version} · ` : '';
        const timings = [];
        if (result.search_seconds != null) timings.push(`search ${Number(result.search_seconds).toFixed(2)}s`);
        if (result.cnn_seconds != null) timings.push(`cnn ${Number(result.cnn_seconds).toFixed(2)}s`);
        if (timings.length === 0 && result.elapsed_ms !== undefined) timings.push(`${result.elapsed_ms} ms`);
        const poolVal =
          result.candidate_pool_size !== undefined ? result.candidate_pool_size : currentPoses.length;
        dockRunMeta.textContent = `${verStr}${engineMode} · ${backend} · pool ${poolVal} · ${timings.join(' · ')}`;
      }
      if (dockFallbackBanner) {
        if (result.cuda_fallback_reason) {
          dockFallbackBanner.style.display = 'block';
          dockFallbackBanner.textContent = `CUDA fallback to CPU: ${result.cuda_fallback_reason}`;
        } else {
          dockFallbackBanner.style.display = 'none';
          dockFallbackBanner.textContent = '';
        }
      }
      if (dockPoolCounts) {
        const counts = result.pool_counts_by_engine;
        dockPoolCounts.innerHTML =
          counts && typeof counts === 'object'
            ? Object.entries(counts)
                .map(([k, v]) => `<span class="kite-breakdown-pill"><span>${escapeHtml(k)}</span>${v}</span>`)
                .join('')
            : '';
      }
      if (selectedPoseId != null) {
        const pose = currentPoses.find((p) => p.pose_id === selectedPoseId);
        const topMetric =
          pose?.cnn_score != null
            ? `CNN ${Number(pose.cnn_score).toFixed(3)}`
            : `${Number(pose?.affinity_kcal ?? 0).toFixed(2)} kcal/mol`;
        const rmsdSuffix =
          pose?.crystal_rmsd_angstrom != null && Number.isFinite(Number(pose.crystal_rmsd_angstrom))
            ? ` · RMSD ${Number(pose.crystal_rmsd_angstrom).toFixed(2)} Å`
            : '';
        mount.querySelector('#analyze-pose-badge').textContent = pose
          ? `Pose #${pose.pose_id} (${topMetric}${rmsdSuffix})`
          : `Pose #${selectedPoseId}`;
      }
      renderDockingArtifactsBar(result.artifacts);
      affinityPanel.renderAffinityRunSummary(result, currentPoses.length > 0);
      tab5AffinityPanel.setDockingResult(result);
      renderDockingTable();
    },
    setTab5Busy(busy, label = '', opts = {}) {
      tab5AffinityPanel.setBusy(busy, label, opts);
    },
    setTab5Progress(evt) {
      tab5AffinityPanel.setProgress(evt);
    },
    setTab5UniversalBatchReport(report) {
      tab5AffinityPanel.setUniversalBatchReport(report);
    },
    setTab5ApexSupportReport(report) {
      tab5AffinityPanel.setApexSupportReport(report);
    },
    setTab5ValidationReport(report) {
      tab5AffinityPanel.setValidationReport(report);
    },
    setTab5WorkflowMode(mode) {
      tab5AffinityPanel.setWorkflowMode(mode);
    },
    getTab5AffinityConfig() {
      return tab5AffinityPanel.getAffinityConfig();
    },
    getAffinityConfig() {
      return affinityPanel.getAffinityConfig();
    },
    setAffinityConfig(cfg) {
      affinityPanel.setAffinityConfig(cfg);
    },
    setRescoreBusy(busy) {
      affinityPanel.setRescoreBusy(busy);
    },
    setPoseComparisonReport(report) {
      poseComparisonPanel.setReport(report);
    },
    getPoseComparisonReport() {
      return poseComparisonPanel.getReport();
    },
    setPoseComparisonBusy(busy) {
      poseComparisonPanel.setBusy(busy);
    },
    setSelectedPoseId(poseId) {
      selectedPoseId = poseId;
      renderDockingTable();
    },
    setCrystalOverlayVisible(visible) {
      crystalOverlayVisible = Boolean(visible);
      sceneAppearanceState = normalizeSceneAppearance({
        ...sceneAppearanceState,
        components: {
          ...sceneAppearanceState.components,
          crystalLigand: {
            ...sceneAppearanceState.components.crystalLigand,
            visible: crystalOverlayVisible,
          },
        },
      });
      syncAppearanceControls();
      return crystalOverlayVisible;
    },
    getCrystalOverlayVisible() {
      return crystalOverlayVisible;
    },
    setAnalyzeLigandTarget(target) {
      analyzeLigandTarget = target === 'crystal' ? 'crystal' : 'pose';
      syncRedockingDisplay();
      return analyzeLigandTarget;
    },
    getAnalyzeLigandTarget() {
      return analyzeLigandTarget;
    },
    setInteractions(rows) {
      allInteractions = Array.isArray(rows) ? rows : [];
      selectedInteractionIdx = -1;
      renderInteractionsTable();
    },
    setSequenceReport(report) {
      sequenceReport = report || null;
      sequenceResidueMap = new Map();
      orderedSeqKeys = [];
      const seenOrd = new Set();
      const chains = Array.isArray(sequenceReport?.chains) ? sequenceReport.chains : [];
      for (const ch of chains) {
        for (const res of ch.residues || []) {
          const rawKey = `${res.chain}:${res.res_seq}`;
          const normKey = normalizeResidueKey(rawKey) || rawKey;
          sequenceResidueMap.set(rawKey, res);
          if (normKey !== rawKey) sequenceResidueMap.set(normKey, res);
          if (!seenOrd.has(normKey)) {
            seenOrd.add(normKey);
            orderedSeqKeys.push(normKey);
          }
        }
      }
      const chainIds = chains.map((c) => c.chain_id);
      if (seqChainFilter !== 'ALL' && !chainIds.includes(seqChainFilter)) {
        seqChainFilter = 'ALL';
      }
      seqChainSelect.innerHTML = [
        '<option value="ALL">All Chains</option>',
        ...chains.map(
          (c) =>
            `<option value="${escapeHtml(c.chain_id)}" ${
              c.chain_id === seqChainFilter ? 'selected' : ''
            }>Chain ${escapeHtml(c.chain_id)} (${c.residue_count ?? c.residues?.length ?? 0})</option>`
        ),
      ].join('');
      seqChainSelect.value = seqChainFilter;
      const filteredSel = selectedResiduesList.filter((k) => resolveSeqEntryByKey(k) !== null);
      if (filteredSel.length !== selectedResiduesList.length) {
        selectedResiduesList = filteredSel;
        selectedResiduesSet = new Set(filteredSel);
      }
      selectedSeqKey = filteredSel.length > 0 ? filteredSel[filteredSel.length - 1] : null;
      if (hoveredSeqKey && !resolveSeqEntryByKey(hoveredSeqKey)) {
        hoveredSeqKey = null;
      }
      populateSelectableAtoms(sequenceReport?.selectable_atoms || []);
      syncMeasurementControls();
      renderSequenceStrip();
      residueSelectionCtrl?.sync();
    },
    setActiveSequenceResidue(chain, resSeq, { hovered = false, modifiers = null, fromViewer = false } = {}) {
      const valid =
        chain !== null &&
        chain !== undefined &&
        String(chain).trim() !== '' &&
        resSeq !== null &&
        resSeq !== undefined &&
        Number.isFinite(Number(resSeq));
      const nextKey = valid ? `${String(chain).trim()}:${Number(resSeq)}` : null;
      if (hovered) {
        hoveredSeqKey = nextKey;
        syncSequenceResidueClasses(false);
        updateSequenceStatusBadge();
        return;
      }
      if (!nextKey) {
        applySelectedResiduesList([], { emit: false });
        renderDiagram2dViews();
        return;
      }
      if (fromViewer || modifiers) {
        toggleOrSelectResidueKey(nextKey, {
          shift: Boolean(modifiers?.shift),
          ctrl: Boolean(modifiers?.ctrl),
          allowToggleOff: true,
          emitSelectCallback: false,
        });
      } else {
        const nk = normalizeResidueKey(nextKey) || nextKey;
        applySelectedResiduesList([nk], { emit: false, scrollSelected: true });
      }
      renderDiagram2dViews();
    },
    setSelectedResidues(keys = [], { emit = false, scrollSelected = false } = {}) {
      return applySelectedResiduesList(keys, { emit, scrollSelected });
    },
    getSelectedResidues() {
      return [...selectedResiduesList];
    },
    setDiagram2dReport(report) {
      diagram2dReport = report || null;
      diagram2dFilter = null;
      diagram2dPinnedContacts.clear();
      diagram2dSelectedContactId = null;
      renderDiagram2dViews();
    },
    setDiagram2dTheme(themeId) {
      if (DIAGRAM_2D_THEMES[themeId]) {
        diagram2dThemeId = themeId;
        renderDiagram2dViews();
      }
      return diagram2dThemeId;
    },
    getDiagram2dTheme() {
      return diagram2dThemeId;
    },
    getDiagram2dSvg(idPrefix = 'kd2-side', exportOpts = {}) {
      return buildDiagram2dSvg(idPrefix, exportOpts);
    },
    setDiagram2dExpanded(expanded) {
      diagram2dExpanded = Boolean(expanded);
      renderDiagram2dViews();
      return diagram2dExpanded;
    },
    setDiagram2dDockHeight(heightPx) {
      return applyDiagram2dDockHeight(heightPx);
    },
    setMeasurementMode(mode) {
      const normalized = ['off', 'distance', 'angle'].includes(mode) ? mode : 'off';
      measurementMode = normalized;
      pendingMeasureAtoms = [];
      syncMeasurementControls();
    },
    setPendingMeasurementAtoms(atoms) {
      pendingMeasureAtoms = Array.isArray(atoms) ? [...atoms] : [];
      renderPendingMeasureBanner();
    },
    setMeasurements(list) {
      measurementsList = Array.isArray(list) ? [...list] : [];
      renderMeasurementsTable();
    },
    setRepresentations(reps) {
      sceneAppearanceState = mergeRepresentationsIntoAppearance(sceneAppearanceState, reps);
      syncAppearanceControls();
    },
    setSceneAppearance(appearance) {
      sceneAppearanceState = normalizeSceneAppearance(appearance);
      crystalOverlayVisible = Boolean(sceneAppearanceState.components?.crystalLigand?.visible ?? true);
      syncPresetButtons(sceneAppearanceState.presetId);
      syncAppearanceControls();
      syncSequenceResidueClasses(false);
      residueSelectionCtrl?.sync();
    },
    setViewOptics(viewOptics, { pane = 'all', profile = null } = {}) {
      sceneAppearanceState = normalizeSceneAppearance({
        ...sceneAppearanceState,
        viewOptics: normalizeViewOptics(viewOptics),
      });
      if (profile && (pane === 'molstar' || pane === 'all')) {
        sideViewProfileMolstar = profile;
      }
      if (profile && (pane === 'studio' || pane === 'all')) {
        sideViewProfileStudio = profile;
      }
      syncViewOpticsAll();
    },
    setSideViewProfile(profile, pane = 'molstar') {
      if (pane === 'studio') {
        sideViewProfileStudio = profile || null;
        studioSideViewHud.setState(sceneAppearanceState.viewOptics, sideViewProfileStudio);
      } else {
        sideViewProfileMolstar = profile || null;
        molstarSideViewHud.setState(sceneAppearanceState.viewOptics, sideViewProfileMolstar);
      }
    },
    setSideViewVisible(visible, pane = 'all') {
      setSideViewHudVisible(visible, pane);
    },
    getSideViewVisible(pane = 'molstar') {
      return pane === 'studio' ? sideViewVisibleStudio : sideViewVisibleMolstar;
    },
    getSceneAppearance() {
      return normalizeSceneAppearance(sceneAppearanceState);
    },
    setSurfaceMetrics(metrics) {
      surfaceMetricsState = metrics || null;
      renderSurfaceSasaReadout();
    },
    setMdPickedPath(kind, pathStr) {
      if (kind === 'topology') {
        mdPickedTopoUpload = null;
        if (mdTopoPathInput) mdTopoPathInput.value = String(pathStr || '');
      } else {
        mdPickedTrajUpload = null;
        if (mdTrajPathInput) mdTrajPathInput.value = String(pathStr || '');
      }
    },
    setMdSession(summary) {
      mdSessionState = summary || null;
      if (!summary) {
        mdReportState = null;
        mdPlaying = false;
        mdFrameState = { frameIndex: 0, totalFrames: 0, timePs: 0, rmsdAngstrom: null, rgAngstrom: null };
      } else {
        mdFrameState = {
          frameIndex: 0,
          totalFrames: Number(summary.frame_count ?? 0),
          timePs: Number(summary.start_time_ps ?? 0),
          rmsdAngstrom: 0,
          rgAngstrom: null,
        };
      }
      renderMdSessionInfo();
      renderMdFrameReadout();
      renderMdReportDetails();
      renderMdChartView();
      syncMdControlsState();
    },
    setMdFrameState(frameInfo = {}) {
      mdFrameState = {
        frameIndex: Number(frameInfo.frameIndex ?? mdFrameState.frameIndex ?? 0),
        totalFrames: Number(frameInfo.totalFrames ?? mdSessionState?.frame_count ?? mdFrameState.totalFrames ?? 0),
        timePs: Number(frameInfo.timePs ?? 0),
        rmsdAngstrom: frameInfo.rmsdAngstrom ?? null,
        rgAngstrom: frameInfo.rgAngstrom ?? null,
      };
      if (typeof frameInfo.playing === 'boolean') {
        mdPlaying = frameInfo.playing;
      }
      renderMdFrameReadout();
      syncMdControlsState();
      if (mdReportState && (mdChartTab === 'rmsd' || mdChartTab === 'rg_sasa')) {
        if (!updateMdChartCursor(mdChartHost, mdFrameState.frameIndex)) {
          renderMdChartView();
        }
      }
    },
    setMdAnalysisReport(report) {
      mdReportState = report || null;
      renderMdReportDetails();
      renderMdChartView();
      syncMdControlsState();
    },
    setMdBusy(isBusy, label = null) {
      mdBusy = Boolean(isBusy);
      if (mdAnalyzeBadge && label) {
        mdAnalyzeBadge.textContent = label;
        mdAnalyzeBadge.className = `kite-badge ${mdBusy ? 'accent' : 'ok'}`;
      }
      syncMdControlsState();
    },
    setMdChartTab(tab) {
      if (['rmsd', 'rmsf', 'rg_sasa', 'contacts'].includes(tab)) {
        mdChartTab = tab;
        renderMdChartView();
      }
      return mdChartTab;
    },
    getMdChartSvg(tab = mdChartTab) {
      return buildMdChartSvgString(tab);
    },
    getMdAnalyzeConfig() {
      return readMdAnalyzeConfigUi();
    },
    setResidueLabelConfig(cfg) {
      residueLabelConfig = normalizeResidueLabelConfig(cfg);
      syncResidueLabelControls();
      renderDiagram2dViews();
    },
    getResidueLabelConfig() {
      return { ...residueLabelConfig, pinnedKeys: [...residueLabelConfig.pinnedKeys] };
    },
    setResidueLabelCount(count, cfg = null) {
      residueLabelCount = Math.max(0, Number(count) || 0);
      if (cfg) residueLabelConfig = normalizeResidueLabelConfig(cfg);
      syncResidueLabelControls();
    },
    setMolstarPill(text) {
      const pill = mount.querySelector('#molstar-pill');
      if (pill) pill.textContent = text;
    },
    setStudioSyncStatus(text, cls = 'ok') {
      const el = mount.querySelector('#studio-sync-badge');
      if (el) {
        el.textContent = text;
        el.className = `kite-badge ${cls}`;
      }
    },
    setBrowserStudioLaunch(info) {
      if (!info || !info.url) return;
      if (studioBrowserHandoffBox) studioBrowserHandoffBox.style.display = 'block';
      if (studioBrowserUrlRow) studioBrowserUrlRow.style.display = 'block';
      if (studioBrowserUrlInput) studioBrowserUrlInput.value = info.url;
      if (studioBrowserStatus) {
        if (info.launched && info.launched_browser) {
          studioBrowserStatus.textContent = `Opened in ${info.launched_browser} · WebGPU + OIDN`;
          studioBrowserStatus.style.color = '#0f766e';
        } else {
          studioBrowserStatus.textContent =
            info.note || 'Local WS daemon ready — copy URL into Chromium or Edge.';
          studioBrowserStatus.style.color = '#b45309';
        }
      }
    },
    setBlenderCapabilities(caps) {
      if (!blenderStatusBadge || !blenderPathInfo) return;
      if (caps?.available && caps?.resolved_path) {
        detectedBlenderPath = caps.resolved_path;
        blenderStatusBadge.textContent = caps.version || 'Blender Ready';
        blenderStatusBadge.className = 'kite-badge ok';
        blenderPathInfo.textContent = caps.resolved_path;
        if (blenderBinInput && !blenderBinInput.value.trim()) {
          blenderBinInput.placeholder = caps.resolved_path;
        }
      } else {
        detectedBlenderPath = null;
        blenderStatusBadge.textContent = 'Not Found';
        blenderStatusBadge.className = 'kite-badge warn';
        blenderPathInfo.textContent =
          'No external Blender executable detected. Install Blender 4.2+/5.x or browse to blender.exe.';
      }
    },
    getBlenderConfig() {
      return readBlenderConfigFromUI();
    },
    setBlenderConfig(cfg = {}) {
      if (cfg.blender_bin_path !== undefined && blenderBinInput) {
        blenderBinInput.value = cfg.blender_bin_path ? String(cfg.blender_bin_path) : '';
      }
      return readBlenderConfigFromUI();
    },
    setBlenderRunning(running, _mode = null) {
      const busy = Boolean(running);
      for (const b of [
        btnOpenBlenderStudio,
        btnBlenderOpenViewport,
        btnDetectBlender,
      ]) {
        if (b) b.disabled = busy;
      }
      if (blenderProgressBox && busy) {
        blenderProgressBox.style.display = 'block';
      } else if (blenderProgressBox && !busy) {
        blenderProgressBox.style.display = 'none';
      }
    },
    setBlenderProgress(evt) {
      if (!blenderProgressBox) return;
      if (!evt) {
        blenderProgressBox.style.display = 'none';
        return;
      }
      blenderProgressBox.style.display = 'block';
      const pct = Math.max(0, Math.min(100, Math.round(Number(evt.percent ?? 0))));
      if (blenderProgressStage) {
        blenderProgressStage.textContent = String(evt.message || evt.stage || 'Staging...');
      }
      if (blenderProgressPct) {
        blenderProgressPct.textContent =
          evt.sample != null && evt.total_samples != null
            ? `${pct}% (${evt.sample}/${evt.total_samples})`
            : `${pct}%`;
      }
      if (blenderProgressFill) {
        blenderProgressFill.style.width = `${pct}%`;
      }
    },
    setBlenderResult() {},
    setAiBridgeBadge({ enabled = false, connected = false, activeTool = null, error = null } = {}) {
      aiBridgeEnabled = Boolean(enabled);
      if (!btnAiBridge) return;
      btnAiBridge.setAttribute('aria-pressed', String(aiBridgeEnabled));
      btnAiBridge.classList.toggle('active', aiBridgeEnabled);
      btnAiBridge.classList.toggle('connected', aiBridgeEnabled && Boolean(connected));
      btnAiBridge.classList.toggle('busy', aiBridgeEnabled && Boolean(activeTool));
      if (!aiBridgeEnabled) {
        btnAiBridge.textContent = 'AI Bridge: OFF';
        btnAiBridge.title =
          'Local AI Harness & MCP Co-Pilot Bridge is OFF (click to enable)';
      } else if (activeTool) {
        btnAiBridge.textContent = `AI: ${activeTool}`;
        btnAiBridge.title = `AI Bridge active — executing ${activeTool}`;
      } else if (connected) {
        btnAiBridge.textContent = 'AI Bridge: ON';
        btnAiBridge.title = 'AI Bridge enabled & connected to live workbench relay';
      } else {
        btnAiBridge.textContent = 'AI Bridge: Connecting';
        btnAiBridge.title = 'AI Bridge enabled — connecting to /api/agent/ui-ws';
      }
      if (error) {
        btnAiBridge.title = String(error);
      }
    },
    setPoseStreamState({ streaming, poseInfo, stats }) {
      poseBtn.textContent = streaming ? 'Stop Pose Stream' : 'Start Pose Stream';
      poseBtn.classList.toggle('active', streaming);
      const statusBadge = mount.querySelector('#pose-status-badge');
      statusBadge.textContent = streaming ? 'Streaming' : poseInfo ? 'Done' : 'Idle';
      statusBadge.className = `kite-badge ${streaming ? 'accent' : poseInfo ? 'ok' : ''}`;

      if (poseInfo) {
        mount.querySelector('#pose-id-val').textContent = `${poseInfo.runId} / #${poseInfo.poseId}`;
        mount.querySelector('#pose-score-val').textContent = `${poseInfo.scoreKcal.toFixed(2)} kcal/mol`;
        mount.querySelector('#pose-latency-val').textContent = `${poseInfo.poseUpdateMs} ms`;
      }
      if (stats) {
        const dropped = stats.coalescedDropped ?? Math.max(0, stats.receivedCount - stats.appliedCount);
        mount.querySelector('#pose-stats-val').textContent =
          `${stats.appliedCount} / ${stats.receivedCount} (drop ${dropped})`;
      }
    },
    setBenchResult(res, error) {
      const statusBadge = mount.querySelector('#bench-status-badge');
      if (error) {
        statusBadge.textContent = 'Error';
        statusBadge.className = 'kite-badge err';
        mount.querySelector('#bench-ms-val').textContent = String(error.message || error);
        return;
      }
      if (!res) return;
      const underTarget = res.roundTripMs < 10;
      statusBadge.textContent = res.checksumOk ? (underTarget ? 'OK <10ms' : 'OK') : 'CRC FAIL';
      statusBadge.className = `kite-badge ${res.checksumOk ? 'ok' : 'err'}`;
      mount.querySelector('#bench-ms-val').textContent = `${res.roundTripMs.toFixed(2)} ms`;
      mount.querySelector('#bench-rate-val').textContent = `${res.throughputMiBs.toFixed(0)} MiB/s`;
      mount.querySelector('#bench-crc-val').textContent = res.checksumOk
        ? `OK (${res.checksumHex})`
        : 'MISMATCH';
    },
    updateEngineState(state) {
      const diag = state.diagnostics;
      const isWebGL2 = state.renderBackend === 'webgl2' || diag?.renderBackend === 'webgl2';
      const gpu = diag?.gpu;
      if (gpu) {
        mount.querySelector('#diag-adapter').textContent = gpu.adapterName;
        mount.querySelector('#diag-adapter').title = gpu.adapterName;
        mount.querySelector('#diag-vendor').textContent = `${gpu.vendor} / ${gpu.architecture}`;
        mount.querySelector('#diag-storage').textContent = isWebGL2
          ? 'N/A (WebGL2)'
          : formatBytesMiB(gpu.limits.maxStorageBufferBindingSize);
        mount.querySelector('#diag-workgroup').textContent = isWebGL2
          ? 'N/A (WebGL2)'
          : formatBytesMiB(gpu.limits.maxComputeWorkgroupStorageSize);
        mount.querySelector('#diag-tex2d').textContent = `${gpu.limits.maxTextureDimension2D} px`;
        mount.querySelector('#diag-coi').textContent = `${gpu.crossOriginIsolated} (no COOP/COEP)`;

        const fRow = mount.querySelector('#webgpu-features-row');
        if (isWebGL2) {
          const reasonTitle = escapeHtml(
            state.fallbackReason || diag?.fallbackReason || 'WebGPU unavailable'
          );
          fRow.innerHTML = `
            <span class="kite-badge warn" title="${reasonTitle}">WebGL2 Fallback</span>
            <span class="kite-badge">PBR Raster</span>
            <span class="kite-badge">No WebGPU</span>
          `;
        } else {
          fRow.innerHTML = `
            <span class="kite-badge ${gpu.hasShaderF16 ? 'ok' : 'warn'}">shader-f16: ${gpu.hasShaderF16 ? 'yes' : 'no'}</span>
            <span class="kite-badge ${gpu.hasSubgroups ? 'ok' : 'warn'}">subgroups: ${gpu.hasSubgroups ? 'yes' : 'no'}</span>
            <span class="kite-badge ${gpu.hasTimestampQuery ? 'ok' : ''}">timestamp: ${gpu.hasTimestampQuery ? 'yes' : 'no'}</span>
          `;
        }
      }

      mount.querySelector('#diag-tris').textContent = state.triangles.toLocaleString('en-US');
      mount.querySelector('#diag-init-ms').textContent = `${state.buildMs} ms / ${state.bvhInitMs} ms`;

      const s = state.samples;
      const sppStr = isWebGL2
        ? 'WebGL2 PBR (1-pass)'
        : s
          ? `${s.avg.toFixed(1)}/${state.targetSamples} (${s.samplesPerSecond.toFixed(1)}/s)`
          : `0/${state.targetSamples}`;
      mount.querySelector('#diag-spp').textContent = sppStr;

      const elapsedSec = (state.renderElapsedMs / 1000).toFixed(2);
      mount.querySelector('#diag-elapsed').textContent = `${elapsedSec} s`;
      mount.querySelector('#diag-devlost').textContent = String(diag?.deviceLostCount ?? 0);

      const oidnBadge = mount.querySelector('#oidn-badge');
      if (isWebGL2) {
        oidnBadge.textContent = 'WebGL2 Fallback';
        oidnBadge.className = 'kite-badge warn';
        oidnBadge.title =
          'WebGPU unavailable; running real-time WebGL2 PBR renderer (OIDN requires WebGPU)';
      } else {
        oidnBadge.title = '';
        if (diag?.oidn?.error) {
          oidnBadge.textContent = 'OIDN Error';
          oidnBadge.className = 'kite-badge err';
        } else if (!diag?.oidn?.enabled) {
          oidnBadge.textContent = 'OIDN Off';
          oidnBadge.className = 'kite-badge warn';
        } else if (diag?.oidn?.complete) {
          oidnBadge.textContent = 'OIDN Complete';
          oidnBadge.className = 'kite-badge ok';
        } else if (diag?.oidn?.running) {
          oidnBadge.textContent = `OIDN ${(diag.oidn.progress * 100).toFixed(0)}%`;
          oidnBadge.className = 'kite-badge accent';
        } else {
          oidnBadge.textContent = 'OIDN Active';
          oidnBadge.className = 'kite-badge accent';
        }
      }

      const pill = mount.querySelector('#viewport-pill');
      if (state.stage === 'empty') {
        pill.textContent = 'No visible geometry · Enable an available layer';
      } else if (isWebGL2) {
        pill.textContent = `${state.complex} · ${state.preset} · WEBGL2 PBR (NO WEBGPU) · ${state.triangles.toLocaleString('en-US')} tris`;
      } else {
        const statusText = state.complete ? 'COMPLETE (OIDN)' : state.stage.toUpperCase();
        pill.textContent = `${state.complex} · ${state.preset} · ${statusText} · ${sppStr}`;
      }

      if (studioBrowserHandoffBox) {
        studioBrowserHandoffBox.style.display =
          isWebGL2 && transportKind === 'tauri-ipc' ? 'block' : 'none';
      }
    },
    showError(msg) {
      errorBanner.textContent = String(msg);
      errorBanner.style.display = 'block';
    },
    clearError() {
      errorBanner.style.display = 'none';
    },
    setProjectAuditSnapshot(snapshot) {
      projectPanel.setProjectAuditSnapshot(snapshot);
    },
    getProjectSaveOptions() {
      return projectPanel.getProjectSaveOptions();
    },
    setProjectBusy(busy) {
      projectPanel.setProjectBusy(busy);
    },
    openProjectModal() {
      projectPanel.openModal();
    },
    closeProjectModal() {
      projectPanel.closeModal();
    },
    setCopilotSupported(supported) {
      copilotPanel.setCopilotSupported(supported);
    },
    setCopilotState(state) {
      copilotPanel.setCopilotState(state);
    },
    getCopilotState() {
      return copilotPanel.getCopilotState();
    },
    handleCopilotStreamEvent(evt) {
      copilotPanel.handleCopilotStreamEvent(evt);
    },
    openCopilotSettings() {
      copilotPanel.openCopilotSettings();
    },
    closeCopilotSettings() {
      copilotPanel.closeCopilotSettings();
    },
    onPendingAgentApproval(appr) {
      copilotPanel.onPendingAgentApproval(appr);
    },
    onAgentApprovalResolved(resolved) {
      copilotPanel.onAgentApprovalResolved(resolved);
    },
    setWelcomeVisible(visible) {
      const show = Boolean(visible);
      if (welcomeOverlay) {
        welcomeOverlay.hidden = !show;
        welcomeOverlay.style.display = show ? 'flex' : 'none';
        welcomeOverlay.classList.remove('dragover');
        welcomeOverlay.classList.toggle('is-paused', !show);
      }
      if (show) {
        const pill = mount.querySelector('#molstar-pill');
        if (pill) pill.textContent = 'Ready · Open a structure to begin';
        const prepBadge = mount.querySelector('#prep-status-badge');
        const prepCallout = mount.querySelector('#prep-callout');
        if (prepBadge) {
          prepBadge.textContent = 'Standby';
          prepBadge.className = 'kite-badge';
        }
        if (prepCallout) {
          prepCallout.className = 'kite-callout';
          prepCallout.textContent = 'Open a .pdb / .cif structure or .kiteproj project to inspect receptor prep.';
        }
        if (seqStatusBadge) seqStatusBadge.textContent = '0 res · 0 pocket';
        if (sequenceResiduesEl) {
          sequenceResiduesEl.innerHTML = '<span class="kite-seq-empty">Open a structure to view sequence...</span>';
        }
      }
    },
    isWelcomeVisible() {
      return Boolean(welcomeOverlay && !welcomeOverlay.hidden && welcomeOverlay.style.display !== 'none');
    },
    setWelcomeScene(sceneId, options) {
      return setWelcomeScene(sceneId, options);
    },
    getWelcomeScene() {
      return activeWelcomeSceneId;
    },
    getWelcomeScenes() {
      return WELCOME_SCENES.map(({ id, model, title, trTitle, caption }) => ({
        id,
        model,
        title,
        trTitle,
        caption,
      }));
    },
  };
}
