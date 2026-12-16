import '@kite-studio/ui/theme.css';
import {
  BatchExportFormat,
  MdAlignMode,
  MdExportKind,
  MeasurementKind,
  createKiteBridge,
  normalizeBatchDockingSpec,
  normalizeCampaignOutputConfig,
  normalizeDockingSpec,
  normalizeMultiProteinBatchSpec,
} from '@kite-studio/bridge';
import {
  DEFAULT_RESIDUE_LABEL_CONFIG,
  VIEW_SHORTCUTS,
  applySssSurfacePresetToAppearance,
  applyStylePresetToAppearance,
  clampGridBox,
  createDefaultResidueOverrides,
  createDefaultSceneAppearance,
  createDefaultViewOptics,
  extractLigandAtomsFromPdb,
  extractRepresentationsFromAppearance,
  mergeRepresentationsIntoAppearance,
  normalizeBookmarkCameraSnapshot,
  normalizeResidueKey,
  normalizeResidueLabelConfig,
  normalizeResidueOverrides,
  normalizeSceneAppearance,
  normalizeViewOptics,
  resolveResidueLabels,
  resolveSceneAppearanceFromBookmark,
  resolveSurfaceQualitySpec,
} from '@kite-studio/scene';
import {
  COMPLEX_CONFIGS,
  PRESET_DEFINITIONS,
  StudioEngine,
  blurToFstop,
  compositePngBytesInBrowser,
  computeBasisFromSnapshot,
  computeStudioLightsFromRecipe,
} from '@kite-studio/studio-pathtracer';
import {
  createWorkbenchUI,
  renderInteractionDiagram2dSvg,
  svgMarkupToPngBytes,
} from '@kite-studio/ui';
import { MolstarViewer } from '@kite-studio/viewer-molstar';
import { resolveInitialTab } from './startup.js';
import { mountBlenderRenderWindow } from './blenderRenderWindow.js';
import { buildCampaignReportHtml } from './campaignReportHtml.js';
import { createRevisionGuard } from './controllers/revisionGuard.js';
import { createAffinityController } from './controllers/affinityController.js';

const params = new URLSearchParams(window.location.search);
const HAS_PRESET_PARAM = params.has('preset');
const HIDE_HUD = params.get('hud') === '0';
const INITIAL_COMPLEX = params.get('complex') || '2HYY';
const INITIAL_PRESET = params.get('preset') || (HIDE_HUD ? 'waxy-sss' : 'active-scene');
const TARGET_SAMPLES = parseInt(params.get('samples') || '96', 10);
const FIXED_WIDTH = parseInt(params.get('width') || '0', 10);
const FIXED_HEIGHT = parseInt(params.get('height') || '0', 10);
const USE_OIDN = params.get('oidn') !== '0';
const FORCE_WEBGL2 = params.get('studioBackend') === 'webgl2';
const HAS_HANDOFF_PARAM = params.get('handoff') === '1';
const PARAM_TAB = params.get('tab');
const VIEW_MODE = params.get('view') || '';
const PARAM_SURFACE_QUALITY = params.get('surfaceQuality');
const PARAM_SURFACE_SMOOTHNESS = params.get('surfaceSmoothness');

const defaultComplexList = Object.entries(COMPLEX_CONFIGS).map(([id, cfg]) => ({
  id,
  title: cfg.title,
  ligand_res: cfg.ligandRes,
}));

async function bootstrap() {
  const bridge = createKiteBridge();
  const mount = document.getElementById('app');
  if (VIEW_MODE === 'blender-render') {
    document.title = 'KITE Studio — Blender Render Output';
    await mountBlenderRenderWindow(mount, bridge);
    return;
  }
  const isWebEdition = bridge.transportKind === 'vite-static';
  if (isWebEdition) document.title = 'KITE Studio Web Edition · AssayHub';
  const engine = new StudioEngine();
  const molstar = new MolstarViewer();

  let tauriInvoke = null;
  let isWeek1SelfTest = false;
  const logStage = async (msg) => {
    if (tauriInvoke && isWeek1SelfTest) {
      await tauriInvoke('log_week1_stage', { msg: `[${new Date().toISOString()}] ${msg}` }).catch(() => {});
    }
  };
  if (bridge.transportKind === 'tauri-ipc') {
    const core = await import('@tauri-apps/api/core');
    tauriInvoke = core.invoke;
    isWeek1SelfTest = await tauriInvoke('get_week1_self_test_mode').catch(() => false);
    if (isWeek1SelfTest) {
      await logStage(`boot transport=${bridge.transportKind} origin=${window.location.origin} coi=${window.crossOriginIsolated}`);
      window.addEventListener('error', (ev) => {
        logStage(`window.error: ${ev.message} (${ev.filename}:${ev.lineno})`);
      });
      window.addEventListener('unhandledrejection', (ev) => {
        logStage(`unhandledrejection: ${ev.reason?.stack || ev.reason}`);
      });
    }
  }

  const initialTab = resolveInitialTab({
    requestedTab: PARAM_TAB,
    transportKind: bridge.transportKind,
    hideHud: HIDE_HUD,
    selfTest: isWeek1SelfTest,
  });

  let activeTab = initialTab;
  let activeComplex = INITIAL_COMPLEX;
  let activePreset = HAS_PRESET_PARAM
    ? INITIAL_PRESET
    : (isWeek1SelfTest || HIDE_HUD ? 'waxy-sss' : 'active-scene');
  let activeSceneAppearance = applyStylePresetToAppearance(
    createDefaultSceneAppearance(),
    activePreset,
    {
      applyVisibility: Boolean(isWeek1SelfTest || HIDE_HUD || HAS_PRESET_PARAM),
      preserveLighting: !Boolean(isWeek1SelfTest || HIDE_HUD || HAS_PRESET_PARAM),
    }
  );
  if (PARAM_SURFACE_QUALITY || (PARAM_SURFACE_SMOOTHNESS !== null && PARAM_SURFACE_SMOOTHNESS !== '') || HIDE_HUD) {
    const smoothParsed =
      PARAM_SURFACE_SMOOTHNESS !== null && PARAM_SURFACE_SMOOTHNESS !== ''
        ? Number(PARAM_SURFACE_SMOOTHNESS)
        : undefined;
    activeSceneAppearance = normalizeSceneAppearance({
      ...activeSceneAppearance,
      ...(PARAM_SURFACE_QUALITY ? { surfaceQuality: PARAM_SURFACE_QUALITY } : {}),
      ...(Number.isFinite(smoothParsed) ? { surfaceSmoothness: smoothParsed } : {}),
      ...(HIDE_HUD ? { includeLabels: false } : {}),
    });
  }
  let lastActiveSceneAppearance = normalizeSceneAppearance(activeSceneAppearance);
  let studioAppliedAppearanceJson = null;
  let activeResidueLabelConfig = normalizeResidueLabelConfig(DEFAULT_RESIDUE_LABEL_CONFIG);
  let activeResidueLabels = [];
  let activeStream = null;
  let lastBenchResult = null;
  let manifest = null;
  let complexInventory = [...defaultComplexList];

  let molstarInitialized = false;
  let studioInitialized = false;
  let studioInitPromise = null;
  let studioComplexId = null;
  let studioLoadedPoseKey = null;
  let hasSyncedCamera = false;

  let activeLoadedPayload = null;
  let activeLigandCentroid = [0, 0, 0];
  let activeReceptorPrep = null;
  let activeCapabilities = null;
  let activeGridBox = { center: [0, 0, 0], size: [20, 20, 20], padding_angstrom: 4.0, visible: true };
  let activeDockingResult = null;
  let activePose = null;
  let showCrystalOverlay = true;
  let activeInteractions = [];
  let activeSequenceReport = null;
  let activeMeasurementMode = 'off';
  let pendingMeasureAtoms = [];
  let activeMeasurements = [];
  let molstarPillTimer = null;

  let ligandLibrary = [];
  let molstarShowingMd = false;
  let mdSession = null;
  let mdTopologyPdb = null;
  let mdReport = null;
  const mdFrameCache = new Map();
  const mdInflightFrames = new Map();
  let mdFrameIndex = 0;
  let mdPlaying = false;
  let mdPlayTimer = null;
  let mdPlayRaf = null;
  let mdLastTickMs = 0;
  let mdPillTickCounter = 0;
  let mdPlaybackFps = 24;
  let mdPlaybackStep = 1;
  let mdSmoothWindow = 0;
  let mdPlaybackLoop = true;
  let mdLiveAlign = true;
  let mdSeekBusy = false;
  let mdPendingSeekIndex = null;
  let activeBatchReport = null;
  let activeBatchId = null;
  let activeBatchLigandId = null;
  let activeBatchLigandTopology = null;
  const receptorGridBoxes = new Map();
  let activeMultiProteinReport = null;
  let activeMultiProteinMatrixId = null;
  let activeDiagram2dReport = null;
  let activePoseComparisonReport = null;
  let activeDiagram2dTheme = 'nature-mineral';
  const interactionsGuard = createRevisionGuard();
  const sequenceGuard = createRevisionGuard();
  const diagram2dGuard = createRevisionGuard();
  const poseCompareGuard = createRevisionGuard();
  const rescoreGuard = createRevisionGuard();
  let uiRevision = 1;
  let activeSelectedResidue = null;
  let activeSelectedResidues = [];
  let aiBridgeRelaySuppress = false;
  const pendingApprovals = new Map();
  let aiCommandQueue = Promise.resolve();
  const inAppRelay = {
    active: false,
    epoch: 0,
    unlisten: null,
    syncQueue: Promise.resolve(),
  };
  const aiBridgeClient = {
    enabled: false,
    connected: false,
    wsUrl: null,
    uiToken: null,
    ws: null,
    reconnectTimer: null,
  };
  let activeSuperposeResult = null;
  let activeSuperposeStyle = { visible: true, opacity: 0.88, colorHex: '#d97706' };
  let latestSurfaceMetrics = null;
  let latestSurfaceMetricsKey = null;
  let surfaceMetricsReqSeq = 0;
  let ligandSurfaceReqSeq = 0;
  let cachedLigandMeshKey = null;
  let cachedLigandMeshChunk = null;
  let ligandStyleManuallyChosen = false;
  let ligandStyleAutoRedock = false;
  let ligandColorManuallyChosen = false;
  let ligandColorAutoRedock = false;
  let activeAnalyzeLigandTarget = 'pose';
  let activeBlenderCapabilities = null;
  let blenderStudioOpened = false;
  let blenderSceneRev = 0;
  let latestBlenderPngBytes = null;
  let latestBlenderPngFilename = 'kite_blender_render.png';
  let latestBlenderPreviewUrl = null;
  let latestBlenderRenderResult = null;
  let lastProjectAudit = null;

  function buildSurfaceMetricsKey() {
    const smooth = Number(activeSceneAppearance.surfaceSmoothness ?? 6);
    const hiddenKey = (activeSceneAppearance.residueOverrides?.hidden || []).join(',');
    return `${activeComplex}|${activeSceneAppearance.surfaceMode || 'ses'}|${activeSceneAppearance.surfaceQuality || 'high'}|s${smooth}|${Number(activeSceneAppearance.surfaceProbeRadius ?? 1.4).toFixed(2)}|${activeSceneAppearance.surfaceCarve || 'none'}|${activePose?.pose_id ?? 'crystal'}|${activeBatchLigandId ?? ''}|hide:${hiddenKey}`;
  }

  async function refreshSurfaceMetrics({ force = false } = {}) {
    if (isWebEdition || !activeComplex || !activeSceneAppearance?.components?.surface?.visible) {
      return null;
    }
    const key = buildSurfaceMetricsKey();
    if (!force && latestSurfaceMetrics && latestSurfaceMetricsKey === key) {
      return latestSurfaceMetrics;
    }
    const seq = ++surfaceMetricsReqSeq;
    try {
      const mode = activeSceneAppearance.surfaceMode || 'ses';
      const qual = resolveSurfaceQualitySpec(activeSceneAppearance.surfaceQuality);
      const smoothPasses = Number.isFinite(Number(activeSceneAppearance.surfaceSmoothness))
        ? Math.max(0, Math.min(10, Math.round(Number(activeSceneAppearance.surfaceSmoothness))))
        : qual.smoothPasses;
      const rawProbe = Number(activeSceneAppearance.surfaceProbeRadius ?? 1.4);
      const chunk = await bridge.computeMolecularSurface({
        complex_id: activeComplex,
        mode,
        probe_radius: mode === 'vdw' ? 0.0 : rawProbe,
        resolution: qual.resolution,
        carve_mode: activeSceneAppearance.surfaceCarve === 'preset' ? 'preset' : 'none',
        centered_ligand_coords: activePose?.coords_centered || activePose?.centered_coords || null,
        ligand_id: activeBatchLigandId || null,
        smooth_passes: smoothPasses,
        exclude_residues: activeSceneAppearance.residueOverrides?.hidden || [],
      });
      if (seq !== surfaceMetricsReqSeq) return null;
      if (chunk?.metrics) {
        latestSurfaceMetrics = chunk.metrics;
        latestSurfaceMetricsKey = key;
        ui.setSurfaceMetrics?.(latestSurfaceMetrics);
        return latestSurfaceMetrics;
      }
      return null;
    } catch (err) {
      console.warn('[KiteStudio] refreshSurfaceMetrics failed:', err);
      return null;
    }
  }

  const ui = createWorkbenchUI({
    mount,
    complexes: defaultComplexList,
    presets: PRESET_DEFINITIONS,
    initialComplex: activeComplex,
    initialPreset: activePreset,
    initialTab,
    transportKind: bridge.transportKind,
    hideHud: HIDE_HUD,
    onTabChange: (tab) => switchTab(tab),
    onComplexChange: (id) => selectComplex(id),
    onPresetChange: (presetId, opts) => selectPreset(presetId, opts),
    onPrepConfigChange: (prepConfig) => refreshReceptorPrep(prepConfig),
    onAutoGridBox: (padding) => runAutoBox(padding),
    onBlindGridBox: (padding) => runBlindBox(padding),
    onGridBoxChange: (box) => applyGridBox(box, { boxMode: 'custom', syncMode: true }),
    onExportPocketFile: ({ filename, mimeType, content }) =>
      downloadBinaryFile(filename, mimeType || 'text/plain;charset=utf-8', new TextEncoder().encode(content || '')),
    onRunDocking: (opts) => runDocking(opts),
    onSelectPose: (pose) => selectPose(pose.pose_id),
    onToggleCrystalOverlay: (visible) => setCrystalOverlayVisible(visible),
    onSelectAnalyzeLigandTarget: (target) => selectAnalyzeLigandTarget(target),
    onApexDoctor: (req) => runApexDoctor(req),
    onApexCalibrate: (req) => runApexCalibrate(req),
    onApexCite: (req) => getApexCitations(req),
    onApexLicenses: (req) => getApexLicenses(req),
    onApexScore: (req) => runApexScore(req),
    onApexTypeRaw: (req) => runApexTypeRaw(req),
    onApexVerifyScores: (req) => runApexVerifyScores(req),
    onPickBinaryFile: (kind) => bridge.pickBinaryFile?.(kind) ?? Promise.resolve(null),
    onBinaryPathChange: (kind, path) => {
      try {
        const storage = globalThis.localStorage;
        if (!storage) return;
        const key = kind === 'vina' ? 'kite_studio.vina_bin_path' : 'kite_studio.kite_bin_path';
        const val = typeof path === 'string' ? path.trim() : '';
        if (val) storage.setItem(key, val);
        else storage.removeItem(key);
      } catch (_) {}
    },
    onDownloadArtifact: ({ filename, mimeType, content, bytes, filterName, extensions }) =>
      downloadBinaryFile(
        filename,
        mimeType || 'text/plain;charset=utf-8',
        bytes instanceof Uint8Array ? bytes : new TextEncoder().encode(content || ''),
        { filterName, extensions }
      ),
    onUploadReceptor: (fileInfo) => uploadReceptorFile(fileInfo),
    onUploadLigands: (files) => uploadLigandFiles(files),
    onRemoveLigand: (ligandId) => removeLigandItem(ligandId),
    onClearLigands: () => clearLigandLibrary(),
    onRunBatchDocking: () => runBatchDocking(),
    onCancelBatchDocking: () => cancelBatchDocking(),
    onSelectBatchLigand: (row) => selectBatchLigand(row),
    onExportBatchCsv: () => exportBatchResults(BatchExportFormat.Csv),
    onExportBatchAffinityCsv: () => exportBatchResults(BatchExportFormat.AffinityCsv),
    onExportBatchXlsx: () => exportBatchResults(BatchExportFormat.Xlsx),
    onRunBatchRescoreTop: (opts) => runBatchRescoreTop(opts),
    onRunMultiProteinBatch: (targets, extraOpts = {}) =>
      runMultiProteinBatchDocking({ targets, ...extraOpts }),
    onCancelMultiProteinBatch: () => cancelMultiProteinBatchDocking(),
    onExportMultiProteinCsv: () => exportMultiProteinResults(BatchExportFormat.Csv),
    onExportMultiProteinXlsx: () => exportMultiProteinResults(BatchExportFormat.Xlsx),
    onExportCampaignBundle: (opts) => exportMultiProteinCampaignBundle(opts),
    onPickCampaignOutputDir: () => bridge.pickCampaignOutputDir(),
    onOpenOutputFolder: (dir) => bridge.openOutputFolder(dir),
    onEditMultiProteinTargetBox: (complexId) => editMultiProteinTargetBox(complexId),
    onSelectMultiProteinCell: (cell) => selectMultiProteinCell(cell),
    onResolveCampaign: (opts) => resolveCampaignDryRun(opts),
    onLayoutResize: () => {
      if (molstarInitialized) {
        molstar.resize();
      }
      if (studioInitialized && ui.canvas?.parentElement && !FIXED_WIDTH && !FIXED_HEIGHT) {
        const rect = ui.canvas.parentElement.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          engine.resize(rect.width, rect.height);
        }
      }
    },
    onRunApexRescore: (opts) => runApexRescore(opts),
    onTab5Doctor: (req) => runApexDoctor(req),
    onPickAffinityPath: (kind) => bridge.pickAffinityPath?.(kind) ?? Promise.resolve(null),
    onTab5RunApexPlus: (opts) => runTab5ApexPlus(opts),
    onTab5RunUniversalScoreBatch: (opts) => runTab5UniversalScoreBatch(opts),
    onTab5RescoreActiveRun: (opts) => runApexRescore({ ...opts, fromTab5: true }),
    onTab5RunKite2Diffusion: (opts) => runTab5Kite2Diffusion(opts),
    onTab5RunExternalDocker: (opts) => runTab5ExternalDocker(opts),
    onTab5EvaluateBenchmark: (opts) => evaluateTab5Benchmark(opts),
    onTab5SelectTelemetryTarget: (target) => focusTab5TelemetryTarget(target),
    onComparePoses: (opts) => comparePoses(opts),
    onSelectComparisonCandidate: (cand) => {
      if (cand?.pose_id != null) {
        return selectPose(cand.pose_id);
      }
      return null;
    },
    onRepresentationChange: (reps) => setRepresentations(reps),
    onViewShortcut: (shortcutId) => applyViewShortcut(shortcutId),
    onFocusLigand: () => focusLigand(),
    onFocusInteraction: (row) => {
      if (row) {
        activeSelectedResidue = {
          chain: String(row.chain || 'A'),
          res_seq: Number(row.res_seq),
          res_name: row.res_name || null,
          atom_name: row.protein_atom || null,
          source: 'interaction_table',
        };
        pushAiHumanEvent('focus_interaction', { ...activeSelectedResidue });
      }
      return focusResidue(row.chain, row.res_seq);
    },
    onHoverSequenceResidue: (res) => {
      if (!molstarInitialized) return;
      if (res) molstar.highlightResidue?.(res.chain, res.res_seq);
      else molstar.clearHighlight?.();
    },
    onSelectSequenceResidue: (res) => {
      if (res) {
        activeSelectedResidue = {
          chain: String(res.chain || 'A'),
          res_seq: Number(res.res_seq),
          res_name: res.res_name || null,
          atom_name: null,
          source: 'sequence_strip',
        };
        pushAiHumanEvent('select_residue', { ...activeSelectedResidue });
        focusResidue(res.chain, res.res_seq);
      }
    },
    onResidueSelectionChange: (keys) => {
      activeSelectedResidues = Array.isArray(keys) ? [...keys] : [];
      if (activeSelectedResidues.length === 0) {
        activeSelectedResidue = null;
      }
      if (molstarInitialized) {
        molstar.setSelectedResidues?.(activeSelectedResidues);
      }
      pushAiHumanEvent('select_residues', { selected_residues: [...activeSelectedResidues] });
    },
    onResidueOverridesChange: (overrides) => {
      pushAiHumanEvent('set_residue_overrides', {
        residue_overrides: normalizeResidueOverrides(overrides),
      });
    },
    onFocusResidues: (keys) => (molstarInitialized ? molstar.focusResidues?.(keys) : false),
    onResidueLabelConfigChange: (cfg) => setResidueLabelConfig(cfg),
    onDiagram2dThemeChange: (themeId) => {
      activeDiagram2dTheme = themeId;
    },
    onDiagram2dContactClick: (c) => {
      if (!c || !molstarInitialized) return;
      const ok = molstar.focusContactPair?.(c.chain, c.resSeq, c.proteinCoords3d, c.ligandCoords3d);
      if (!ok) focusResidue(c.chain, c.resSeq);
    },
    onDiagram2dWaterClick: (w) => {
      if (!w || !molstarInitialized) return;
      if (Array.isArray(w.coords3d)) molstar.focusAtoms?.([w.coords3d]);
      else focusResidue(w.chain, w.resSeq);
    },
    onMeasurementModeChange: (mode) => setMeasurementMode(mode),
    onAddManualMeasurement: (req) => measureGeometry(req),
    onFocusMeasurement: (m) => {
      if (m?.atoms?.length && molstarInitialized) {
        molstar.focusAtoms?.(m.atoms.map((a) => a.coords));
      }
    },
    onRemoveMeasurement: (id) => removeMeasurement(id),
    onClearMeasurements: () => clearMeasurements(),
    onRunSuperpose: (opts) => runSuperpose(opts),
    onClearSuperpose: () => clearSuperpose(),
    onSuperposeStyleChange: (style) => applySuperposeOverlayStyle(style),
    onExportAlignedPdb: () => exportAlignedPdb(),
    onFocusSuperposePair: (pair) => focusSuperposePair(pair),
    onUploadMobileReceptor: (fileInfo) => uploadMobileReceptorFile(fileInfo),
    onSendToStudio: () => sendToStudio(),
    onSyncFromMolstar: () => syncFromMolstar(),
    onLevelStudioCamera: () => levelStudioCamera(),
    onOpenStudioInBrowser: () => openStudioInBrowser(),
    onDetectBlender: (pathVal) => refreshBlenderCapabilities(pathVal || null),
    onBrowseBlenderBin: () => browseBlenderBinary(),
    onBlenderPathChange: (pathVal) => {
      saveBlenderPathPreference(pathVal);
      void refreshBlenderCapabilities(pathVal || null);
    },
    onOpenBlenderStudio: () => openBlenderStudio(),
    onRunBlenderRender: (mode) => runBlenderRender(mode),
    onCancelBlenderRender: () => cancelBlenderRender(),
    onSaveBlenderPng: () => saveBlenderPng(),
    onOpenBlenderResultWindow: () => openBlenderResultWindow(),
    onSceneAppearanceChange: (app) => updateSceneAppearance(app),
    onViewOpticsChange: (vo, opts) => void applyViewOptics(vo, opts),
    onAutoPocketSlab: () => void autoFitPocketSlab(),
    onToggleSideView: ({ pane }) => refreshSideViewProfiles(pane),
    onTogglePoseStream: (count) => togglePoseStream(count),
    onMdPickFile: (kind) => pickMdFile(kind),
    onMdOpenSession: (req) => openMdSession(req),
    onMdUploadSession: (req) => uploadMdSession(req),
    onMdCloseSession: () => closeMdSession(),
    onMdSeekFrame: (idx) => seekMdFrame(idx),
    onMdPlayToggle: (playing) => setMdPlaying(playing),
    onMdPlaybackSettingsChange: (opts) => updateMdPlaybackSettings(opts),
    onMdAnalyze: (req) => analyzeMdTrajectory(req),
    onMdExportCsv: (kind) => exportMdCsv(kind),
    onMdFocusResidue: (res) => {
      if (res?.chain && res?.res_seq != null) {
        return focusResidue(res.chain, res.res_seq);
      }
      return false;
    },
    onMdSnapshotToStudio: (idx) => snapshotMdFrameToComplex(idx, 'studio'),
    onMdSnapshotToAnalyze: (idx) => snapshotMdFrameToComplex(idx, 'analyze'),
    onToggleAiBridge: (nextEnabled) => void toggleAiBridge(nextEnabled),
    onToggleCopilot: async (nextEnabled, currentConfig) => {
      if (!bridge.isCopilotSupported()) return null;
      const targetCfg = currentConfig
        ? { ...currentConfig, enabled: Boolean(nextEnabled) }
        : { ...(await bridge.getCopilotConfig())?.config, enabled: Boolean(nextEnabled) };
      const view = await bridge.saveCopilotConfig(targetCfg);
      ui.setCopilotState?.({ configView: view });
      await syncInAppUiRelay(Boolean(view?.config?.enabled));
      return view;
    },
    onSaveCopilotConfig: async (nextConfig) => {
      const view = await bridge.saveCopilotConfig(nextConfig);
      ui.setCopilotState?.({ configView: view });
      await syncInAppUiRelay(Boolean(view?.config?.enabled));
      return view;
    },
    onSetCopilotApiKey: async ({ provider, apiKey, baseUrl }) => {
      const view = await bridge.setCopilotApiKey(provider, apiKey, baseUrl || null);
      ui.setCopilotState?.({ configView: view });
      return view;
    },
    onClearCopilotApiKey: async (provider) => {
      const view = await bridge.clearCopilotApiKey(provider);
      ui.setCopilotState?.({ configView: view });
      return view;
    },
    onTestCopilotProvider: (draftCfg) => bridge.testCopilotProvider(draftCfg || null),
    onListCopilotModels: (opts) => bridge.listCopilotModels(opts),
    onSendCopilotMessage: async (prompt) => {
      if (!inAppRelay.active) {
        await syncInAppUiRelay(true);
      }
      return bridge.sendCopilotMessage(prompt, (evt) => {
        ui.handleCopilotStreamEvent?.(evt);
        if (evt?.type === 'approval_required' && evt.approval?.approval_id) {
          pendingApprovals.set(evt.approval.approval_id, evt.approval);
        } else if (evt?.type === 'approval_resolved' && evt.approval_id) {
          pendingApprovals.delete(evt.approval_id);
        }
      });
    },
    onCancelCopilotTurn: () => bridge.cancelCopilotTurn(),
    onClearCopilotHistory: async () => {
      await bridge.clearCopilotHistory();
      ui.setCopilotState?.({ messages: [] });
      return true;
    },
    onPickCopilotPath: (mode = 'folder') => bridge.pickCopilotPath(mode).catch(() => null),
    onSelectCopilotResult: async (sel = {}) => {
      if (
        sel?.batchId &&
        activeMultiProteinReport?.matrix_id === sel.batchId &&
        sel?.ligandId
      ) {
        const mRow = (activeMultiProteinReport.matrix_rows || []).find(
          (r) => r.ligand_id === sel.ligandId
        );
        const bestCid = mRow?.best_complex_id || sel?.complexId;
        const targetReport = (activeMultiProteinReport.targets || []).find(
          (t) => t.complex_id === bestCid
        );
        const ligandResult = targetReport?.results?.find((r) => r.ligand_id === sel.ligandId);
        if (targetReport && ligandResult) {
          await switchTab('analyze');
          await selectMultiProteinCell({
            matrixId: activeMultiProteinReport.matrix_id,
            complexId: bestCid,
            ligandId: sel.ligandId,
            targetReport,
            ligandResult,
          });
          await focusLigand().catch(() => {});
          return true;
        }
      }
      if (sel?.batchId && activeBatchReport?.batch_id === sel.batchId && sel?.ligandId) {
        const row = (activeBatchReport.results || []).find((r) => r.ligand_id === sel.ligandId);
        if (row) {
          await switchTab('analyze');
          await selectBatchLigand(row);
          await focusLigand().catch(() => {});
          return true;
        }
      }
      if (sel?.poseId != null && activeDockingResult?.poses?.length) {
        await switchTab('analyze');
        await selectPose(Number(sel.poseId));
        await focusLigand().catch(() => {});
        return true;
      }
      return false;
    },
    onResolveAgentApproval: async (approvalId, approved) => {
      const res = await bridge.resolveAgentApproval(approvalId, approved);
      if (res?.approval_id) {
        pendingApprovals.delete(res.approval_id);
      }
      return res;
    },
    onSaveProject: (opts) => saveProject(opts),
    onOpenProject: (file) => openProject(file),
    onRequestProjectAudit: () => refreshProjectAudit(),
    onRunBench: () => runIpcBench(),
    onExportPng: async () => {
      try {
        await ensureStudioReady();
        const dataUrl = engine.exportPngDataUrl?.();
        if (dataUrl) {
          const commaIdx = dataUrl.indexOf(',');
          const bin = atob(commaIdx !== -1 ? dataUrl.slice(commaIdx + 1) : dataUrl);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
          await downloadBinaryFile(`kite_${engine.complexKey}_${engine.presetKey}.png`, 'image/png', bytes, {
            filterName: 'PNG Image',
            extensions: ['png'],
          });
        } else {
          engine.downloadPng();
        }
      } catch (err) {
        reportError(err);
      }
    },
    onExportGlb: async () => {
      try {
        await ensureStudioReady();
        if (typeof engine.exportGlbBlob === 'function') {
          const blob = await engine.exportGlbBlob();
          const bytes = new Uint8Array(await blob.arrayBuffer());
          await downloadBinaryFile(`kite_${engine.complexKey}_${engine.presetKey}.glb`, 'model/gltf-binary', bytes, {
            filterName: 'glTF Binary Model',
            extensions: ['glb'],
          });
        } else {
          await engine.downloadGlb();
        }
      } catch (err) {
        reportError(err);
      }
    },
  });

  function formatError(err) {
    if (err && typeof err === 'object' && typeof err.code === 'string') {
      const fieldPart = err.field ? ` (${err.field})` : '';
      const detailPart = err.detail ? ` — ${err.detail}` : '';
      return `[${err.code}] ${err.message || 'Backend request failed'}${fieldPart}${detailPart}`;
    }
    return err?.stack || err?.message || String(err);
  }

  function reportError(err) {
    const msg = formatError(err);
    console.error(msg);
    window.__KITE_ERROR__ = msg;
    ui.showError(msg);
  }

  function captureCurrentCameraSnapshot() {
    try {
      if (activeTab === 'studio' && studioInitialized && typeof engine.getCameraSnapshot === 'function') {
        return engine.getCameraSnapshot() || null;
      }
      if (molstarInitialized && typeof molstar.getCameraSnapshot === 'function') {
        return molstar.getCameraSnapshot(activeLigandCentroid) || null;
      }
      if (studioInitialized && typeof engine.getCameraSnapshot === 'function') {
        return engine.getCameraSnapshot() || null;
      }
    } catch (_) {}
    return null;
  }

  function collectWorkbenchUiState() {
    return {
      window_id: 'main',
      ui_revision: uiRevision,
      active_tab: activeTab,
      active_complex: activeComplex || null,
      active_run_id: activeDockingResult?.run_id ?? null,
      selected_pose_id: activePose?.pose_id ?? null,
      analyze_ligand_target: activeAnalyzeLigandTarget,
      crystal_overlay_visible: showCrystalOverlay,
      selected_residue: activeSelectedResidue,
      selected_residues: [...activeSelectedResidues],
      residue_overrides: normalizeResidueOverrides(activeSceneAppearance?.residueOverrides),
      grid_box: activeGridBox
        ? {
            center: [...activeGridBox.center],
            size: [...activeGridBox.size],
            padding_angstrom: Number(activeGridBox.padding_angstrom ?? 4.0),
          }
        : null,
      measurements_count: Array.isArray(activeMeasurements) ? activeMeasurements.length : 0,
      md_session_id: mdSession?.session_id ?? null,
      md_frame_index: mdSession ? Number(mdFrameIndex ?? 0) : null,
      studio_preset: activePreset || null,
      camera: captureCurrentCameraSnapshot(),
      view_optics: normalizeViewOptics(activeSceneAppearance?.viewOptics),
      scene_appearance: normalizeSceneAppearance(activeSceneAppearance),
      residue_label_config: normalizeResidueLabelConfig(activeResidueLabelConfig),
      updated_at_ms: Date.now(),
    };
  }

  function sendAiRelayMsg(payload, source = 'both') {
    let sent = false;
    if (
      (source === 'direct' || source === 'both') &&
      inAppRelay.active &&
      inAppRelay.epoch > 0 &&
      tauriInvoke
    ) {
      tauriInvoke('send_in_app_ui_relay_msg', {
        connectionEpoch: inAppRelay.epoch,
        msg: payload,
      }).catch(() => {});
      sent = true;
    }
    if (
      (source === 'ws' || source === 'both') &&
      aiBridgeClient.ws &&
      aiBridgeClient.ws.readyState === WebSocket.OPEN
    ) {
      try {
        aiBridgeClient.ws.send(JSON.stringify(payload));
        sent = true;
      } catch (_) {}
    }
    return sent;
  }

  function pushAiUiState() {
    const hasWs = aiBridgeClient.enabled && aiBridgeClient.connected;
    if ((!hasWs && !inAppRelay.active) || aiBridgeRelaySuppress) return;
    sendAiRelayMsg(
      {
        type: 'state',
        window_id: 'main',
        state: collectWorkbenchUiState(),
      },
      'both'
    );
  }

  function pushAiHumanEvent(action, eventParams = {}) {
    const hasWs = aiBridgeClient.enabled && aiBridgeClient.connected;
    if ((!hasWs && !inAppRelay.active) || aiBridgeRelaySuppress) return;
    uiRevision += 1;
    sendAiRelayMsg(
      {
        type: 'human_event',
        action: String(action),
        params: eventParams,
      },
      'both'
    );
    pushAiUiState();
  }

  function bumpUiRevision() {
    if (aiBridgeRelaySuppress) return;
    uiRevision += 1;
    pushAiUiState();
  }

  async function syncInAppUiRelay(shouldBeActive) {
    if (!tauriInvoke) return false;
    inAppRelay.syncQueue = inAppRelay.syncQueue.then(async () => {
      if (shouldBeActive) {
        if (!inAppRelay.unlisten) {
          const { listen } = await import('@tauri-apps/api/event');
          inAppRelay.unlisten = await listen('kite-in-app-ui-cmd', (evt) => {
            const msg = evt?.payload;
            if (msg && msg.type === 'command') {
              aiCommandQueue = aiCommandQueue
                .then(() => handleAiServerCommand(msg, 'direct'))
                .catch((err) => console.warn('[KiteStudio] Direct UI command error:', err));
            }
          });
        }
        if (!inAppRelay.active) {
          const epoch = await tauriInvoke('enroll_in_app_ui_relay', {
            initialState: collectWorkbenchUiState(),
          });
          inAppRelay.epoch = Number(epoch || 0);
          inAppRelay.active = inAppRelay.epoch > 0;
        }
        return inAppRelay.active;
      }
      if (inAppRelay.active) {
        const prevEpoch = inAppRelay.epoch;
        inAppRelay.active = false;
        inAppRelay.epoch = 0;
        await tauriInvoke('disconnect_in_app_ui_relay', {
          connectionEpoch: prevEpoch || null,
        }).catch(() => {});
      }
      return false;
    });
    return inAppRelay.syncQueue;
  }

  function disconnectAiBridgeWs() {
    if (aiBridgeClient.reconnectTimer) {
      clearTimeout(aiBridgeClient.reconnectTimer);
      aiBridgeClient.reconnectTimer = null;
    }
    const prev = aiBridgeClient.ws;
    aiBridgeClient.ws = null;
    aiBridgeClient.connected = false;
    if (prev) {
      try {
        prev.close();
      } catch (_) {}
    }
    ui.setAiBridgeBadge?.({ enabled: aiBridgeClient.enabled, connected: false });
  }

  async function handleAiServerCommand(msg, source = 'ws') {
    const reqId = String(msg.request_id || '');
    const action = String(msg.action || '');
    const payload = msg.payload && typeof msg.payload === 'object' ? msg.payload : {};
    const isNotify = reqId.startsWith('notify_');

    if (source === 'ws' || aiBridgeClient.enabled) {
      ui.setAiBridgeBadge?.({
        enabled: aiBridgeClient.enabled,
        connected: aiBridgeClient.connected,
        activeTool: isNotify ? null : action,
      });
    }

    const sendAck = (ok, data = null, error = null) => {
      if (isNotify || !reqId) return;
      sendAiRelayMsg(
        {
          type: 'ack',
          request_id: reqId,
          ok,
          ui_revision: uiRevision,
          state: collectWorkbenchUiState(),
          ...(data !== null ? { data } : {}),
          ...(error !== null ? { error } : {}),
        },
        source
      );
    };

    try {
      if (action === 'apply_view') {
        if (
          payload.expected_revision != null &&
          Number(payload.expected_revision) !== uiRevision
        ) {
          sendAck(false, null, {
            code: 'REVISION_CONFLICT',
            message: `UI revision mismatch (expected ${payload.expected_revision}, current ${uiRevision}).`,
            field: 'expected_revision',
          });
          return;
        }
        aiBridgeRelaySuppress = true;
        try {
          if (payload.docking_result && typeof payload.docking_result === 'object') {
            const runComplex = payload.docking_result.complex_id;
            if (runComplex && runComplex !== activeComplex) {
              await selectComplex(runComplex);
            }
            if (Number(payload.docking_result.run_id) !== Number(activeDockingResult?.run_id)) {
              await applyCompletedDockingResult(payload.docking_result);
            }
          } else if (payload.complex_id && payload.complex_id !== activeComplex) {
            await selectComplex(payload.complex_id);
          }
          if (payload.tab && payload.tab !== activeTab) {
            await switchTab(payload.tab);
          }
          if (payload.pose_id != null && activeDockingResult?.poses?.length) {
            await selectPose(Number(payload.pose_id));
          }
          if (payload.studio_preset) {
            await selectPreset(String(payload.studio_preset), { applyVisibility: false });
          }
          if (payload.view_shortcut) {
            await applyViewShortcut(String(payload.view_shortcut));
          }
          if (payload.representations && typeof payload.representations === 'object') {
            await setRepresentations(payload.representations);
          }
          if (typeof payload.crystal_overlay_visible === 'boolean') {
            await setRepresentations({ crystalOverlay: payload.crystal_overlay_visible });
          }
          if (payload.scene_appearance && typeof payload.scene_appearance === 'object') {
            await updateSceneAppearance({
              ...activeSceneAppearance,
              ...payload.scene_appearance,
            });
          }
          if (payload.residue_label_config && typeof payload.residue_label_config === 'object') {
            setResidueLabelConfig(payload.residue_label_config);
          }
          const reqTarget =
            payload.analyze_ligand_target ??
            payload.representations?.analyze_ligand_target ??
            payload.representations?.analyzeTarget;
          if (reqTarget) {
            await selectAnalyzeLigandTarget(String(reqTarget));
          }
          if (payload.focus_ligand) {
            focusLigand();
          }
          if (payload.focus_residue?.chain && payload.focus_residue?.res_seq != null) {
            activeSelectedResidue = {
              chain: String(payload.focus_residue.chain),
              res_seq: Number(payload.focus_residue.res_seq),
              res_name: payload.focus_residue.res_name || null,
              atom_name: null,
              source: 'agent_patch',
            };
            focusSequenceResidue(payload.focus_residue.chain, payload.focus_residue.res_seq);
          }
          if (payload.md_frame != null && mdSession) {
            await seekMdFrame(Number(payload.md_frame));
          }
          if (payload.auto_pocket_slab) {
            await autoFitPocketSlab();
          }
          if (payload.view_optics && typeof payload.view_optics === 'object') {
            await applyViewOptics(payload.view_optics);
          }
          if (typeof payload.side_view === 'boolean') {
            const targetPane = activeTab === 'studio' ? 'studio' : 'molstar';
            ui.setSideViewVisible?.(payload.side_view, targetPane);
            refreshSideViewProfiles(targetPane);
          }
          if (Array.isArray(payload.selected_residues)) {
            activeSelectedResidues =
              ui.setSelectedResidues?.(payload.selected_residues, {
                emit: false,
                scrollSelected: true,
              }) || [];
            if (activeSelectedResidues.length === 0) {
              activeSelectedResidue = null;
            }
            if (molstarInitialized) {
              molstar.setSelectedResidues?.(activeSelectedResidues);
            }
          }
          if (payload.residue_overrides && typeof payload.residue_overrides === 'object') {
            const prevRo = normalizeResidueOverrides(activeSceneAppearance?.residueOverrides);
            const patchRo = payload.residue_overrides;
            const nextRo = normalizeResidueOverrides({
              hidden: patchRo.hidden !== undefined ? patchRo.hidden : prevRo.hidden,
              sticks: patchRo.sticks !== undefined ? patchRo.sticks : prevRo.sticks,
              hiddenSticks:
                patchRo.hiddenSticks !== undefined
                  ? patchRo.hiddenSticks
                  : patchRo.hidden_sticks !== undefined
                    ? patchRo.hidden_sticks
                    : prevRo.hiddenSticks,
              colors: patchRo.colors !== undefined ? patchRo.colors : prevRo.colors,
            });
            await updateSceneAppearance({
              ...activeSceneAppearance,
              residueOverrides: nextRo,
            });
          }
          if (payload.sync_camera_from_molstar && activeTab === 'studio') {
            await syncFromMolstar();
          }
          uiRevision += 1;
        } finally {
          aiBridgeRelaySuppress = false;
        }
        const stateSnap = collectWorkbenchUiState();
        sendAck(true, stateSnap);
        pushAiUiState();
        return;
      }

      if (action === 'export_diagram_2d_svg') {
        if (payload.complex_id && payload.complex_id !== activeComplex) {
          await selectComplex(payload.complex_id);
        }
        if (payload.diagram_report && typeof payload.diagram_report === 'object') {
          activeDiagram2dReport = payload.diagram_report;
          ui.setDiagram2dReport?.(activeDiagram2dReport);
        } else if (!activeDiagram2dReport && activeComplex) {
          await refreshDiagram2d();
        }
        const svg = ui.getDiagram2dSvg('kd2-export', {
          isExport: true,
          themeId: payload.theme || undefined,
        });
        if (!svg || !String(svg).trim().startsWith('<svg')) {
          sendAck(false, null, {
            code: 'INVALID_DOCKING_CONFIG',
            message: '2D interaction diagram SVG is unavailable for the requested complex/pose.',
            field: 'complex_id',
          });
          return;
        }
        sendAck(true, { svg });
        return;
      }

      if (action === 'render_figure') {
        if (payload.complex_id && payload.complex_id !== activeComplex) {
          await selectComplex(payload.complex_id);
        }
        if (!activeComplex) {
          sendAck(false, null, {
            code: 'INVALID_DOCKING_CONFIG',
            message: 'No structure is currently open in the live window; load a structure first or pass complex_id.',
            field: 'complex_id',
          });
          return;
        }
        const backend = String(payload.backend || 'studio_webgpu');
        const width = Math.max(256, Math.min(3840, Number(payload.width) || 1440));
        const height = Math.max(256, Math.min(2160, Number(payload.height) || 1080));
        const samples = Math.max(1, Math.min(512, Number(payload.samples) || 32));

        if (backend === 'blender_cycles' || backend === 'blender_eevee') {
          await ensureStudioReady();
          const glbBlob = await engine.exportGlbBlob({ includeAllComponents: false });
          const glbBytes = new Uint8Array(await glbBlob.arrayBuffer());
          const sceneMeta = engine.getBlenderScenePayload();
          const staged = await bridge.stageBlenderScene(glbBytes);
          const res = await bridge.runBlenderRender(staged.stage_id, {
            ...sceneMeta,
            engine: backend === 'blender_eevee' ? 'eevee' : 'cycles',
            device: 'auto',
            mode: 'headless_png',
            width,
            height,
            samples,
            denoise: true,
            transparent_bg: false,
            blender_bin_path: activeBlenderCapabilities?.resolved_path || null,
          });
          const pngBytes = await bridge.getBlenderRenderPng(res.render_id);
          sendAck(true, {
            png_base64: uint8ArrayToBase64(pngBytes),
            width,
            height,
          });
          return;
        }

        let dataUrl = null;
        let outW = width;
        let outH = height;

        if (backend === 'workbench_capture' && activeTab !== 'studio' && molstarInitialized && molstar.canvasEl) {
          molstar._flushCanvasSync?.();
          dataUrl = molstar.canvasEl.toDataURL('image/png');
          outW = molstar.canvasEl.width || width;
          outH = molstar.canvasEl.height || height;
        } else {
          if (activeTab !== 'studio') {
            await switchTab('studio');
          }
          await ensureStudioReady();
          if (payload.preset) {
            await selectPreset(String(payload.preset));
          }
          const deadline = Date.now() + 16000;
          const targetSampleCount = Math.min(samples, 16);
          while (Date.now() < deadline) {
            const st = engine.getState?.();
            if (st?.complete || (st?.samples?.avg ?? 0) >= targetSampleCount) {
              break;
            }
            await new Promise((r) => setTimeout(r, 150));
          }
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          dataUrl = engine.exportPngDataUrl?.();
          outW = ui.canvas?.width || width;
          outH = ui.canvas?.height || height;
        }

        if (!dataUrl || !dataUrl.includes(',')) {
          sendAck(false, null, {
            code: 'INTERNAL_ERROR',
            message: 'Canvas PNG capture returned empty image.',
          });
          return;
        }
        const pngBase64 = dataUrl.slice(dataUrl.indexOf(',') + 1);
        sendAck(true, {
          png_base64: pngBase64,
          width: outW,
          height: outH,
        });
        return;
      }

      // Non-blocking sync notifications pushed by AgentBroker
      aiBridgeRelaySuppress = true;
      try {
        if (action === 'sync_complex' && payload.complex_id) {
          const complexes = await bridge.listComplexes().catch(() => null);
          if (Array.isArray(complexes) && complexes.length > 0) {
            complexInventory = complexes;
            ui.setComplexOptions(complexes, payload.select ? payload.complex_id : activeComplex);
            if (payload.complex_id !== '2HYY' && payload.complex_id !== '3HTB' && payload.complex_id !== '4DFR') {
              ui.addMultiProteinTarget?.(payload.complex_id);
            }
          }
          if (payload.select && payload.complex_id !== activeComplex) {
            await selectComplex(payload.complex_id);
          }
        } else if (action === 'sync_ligands') {
          await refreshLigandLibrary().catch(() => []);
        } else if (action === 'sync_grid_box' && payload.grid_box) {
          const boxCid = payload.complex_id || activeComplex;
          if (boxCid) {
            const clamped = clampGridBox(payload.grid_box, { minSize: 12.0, maxSize: 200.0 });
            receptorGridBoxes.set(boxCid, {
              center: [...clamped.center],
              size: [...clamped.size],
              padding_angstrom: Number(payload.grid_box.padding_angstrom ?? 4.0),
              box_mode: payload.mode === 'blind' ? 'blind' : payload.mode === 'auto' ? 'auto' : 'custom',
            });
            ui.setMultiProteinTargetBoxes?.(receptorGridBoxes, { updatedComplexId: boxCid });
          }
          if (!payload.complex_id || payload.complex_id === activeComplex) {
            await applyGridBox(
              { ...payload.grid_box, visible: true },
              {
                boxMode:
                  payload.mode === 'blind' ? 'blind' : payload.mode === 'auto' ? 'auto' : 'custom',
                syncMode: true,
              }
            );
          }
        } else if (action === 'sync_surface' && payload.request) {
          if (payload.request.complex_id === activeComplex) {
            if (payload.request.scope === 'ligand') {
              await setRepresentations({ ligand: true, ligandStyle: 'surface' });
            } else {
              await updateSceneAppearance({
                ...activeSceneAppearance,
                surfaceMode: payload.request.mode || activeSceneAppearance.surfaceMode,
                surfaceProbeRadius:
                  payload.request.probe_radius ?? activeSceneAppearance.surfaceProbeRadius,
                surfaceSmoothness:
                  payload.request.smooth_passes ?? activeSceneAppearance.surfaceSmoothness,
                components: {
                  ...activeSceneAppearance.components,
                  surface: {
                    ...activeSceneAppearance.components?.surface,
                    visible: true,
                  },
                },
              });
            }
          }
        } else if (action === 'sync_docking_result' && payload.result) {
          if (!payload.result.complex_id || payload.result.complex_id === activeComplex) {
            await applyCompletedDockingResult(payload.result);
          }
        } else if (action === 'sync_batch_progress' && payload.event) {
          if (payload.event.batch_id) activeBatchId = payload.event.batch_id;
          ui.setDockWorkflowMode?.('batch');
          ui.setBatchScreeningMode?.('single');
          ui.setBatchBusy?.(true);
          ui.setBatchProgress?.(payload.event);
        } else if (action === 'sync_batch_result' && payload.report) {
          activeBatchReport = payload.report;
          activeBatchId = payload.report.batch_id;
          ui.setDockWorkflowMode?.('batch');
          ui.setBatchScreeningMode?.('single');
          ui.setBatchBusy?.(false);
          ui.setBatchReport?.(payload.report);
          const topRes =
            payload.report.results?.find((r) => r.status === 'completed' && r.poses?.length > 0) ||
            payload.report.results?.[0] ||
            null;
          if (topRes) {
            await selectBatchLigand(topRes);
          }
        } else if (action === 'sync_multi_protein_progress' && payload.event) {
          if (payload.event.matrix_id) activeMultiProteinMatrixId = payload.event.matrix_id;
          ui.setDockWorkflowMode?.('batch');
          ui.setBatchScreeningMode?.('multi');
          ui.setMultiProteinBusy?.(true);
          ui.setMultiProteinProgress?.(payload.event);
        } else if (action === 'sync_multi_protein_result' && payload.report) {
          activeMultiProteinReport = payload.report;
          activeMultiProteinMatrixId = payload.report.matrix_id;
          ui.setDockWorkflowMode?.('batch');
          ui.setBatchScreeningMode?.('multi');
          ui.setMultiProteinBusy?.(false);
          ui.setMultiProteinReport?.(payload.report);
          const bestHit = findBestMultiProteinCell(payload.report);
          if (bestHit) {
            await selectMultiProteinCell(bestHit);
          }
        } else if (action === 'sync_md_session' && payload.summary) {
          await finishOpenMdSession(payload.summary);
        } else if (action === 'seek_md_frame' && payload.frame_index != null && mdSession) {
          await seekMdFrame(Number(payload.frame_index));
        } else if (action === 'sync_project_loaded' && payload.response) {
          await applyLoadedProjectResponse(payload.response);
        } else if (action === 'sync_affinity_validation' && payload.report) {
          ui.setTab5ValidationReport?.(payload.report);
        } else if (action === 'sync_universal_score_batch' && payload.report) {
          ui.setTab5UniversalBatchReport?.(payload.report);
        } else if (action === 'sync_measurement' && payload.measurement) {
          const m = payload.measurement;
          const exists = activeMeasurements.some(
            (item) => m.measurement_id && item.measurement_id === m.measurement_id
          );
          activeMeasurements = exists
            ? activeMeasurements.map((item) =>
                item.measurement_id === m.measurement_id ? m : item
              )
            : [...activeMeasurements, m];
          ui.setMeasurements?.(activeMeasurements);
          if (molstarInitialized) {
            molstar.setMeasurements?.(activeMeasurements);
          }
          syncResidueLabels();
        } else if (action === 'apply_superpose' && payload.result) {
          const res = payload.result;
          activeSuperposeResult = res;
          ui.setSuperposeResult?.(res);
          if (molstarInitialized && res?.aligned_pdb_text) {
            await molstar.setSuperposeOverlay?.(res.aligned_pdb_text, {
              ...activeSuperposeStyle,
              showLigand: true,
              label: `Aligned ${res.mobile_id}`,
            });
          }
        } else if (action === 'clear_superpose') {
          await clearSuperpose();
        } else if (action === 'clear_measurements') {
          clearMeasurements();
        } else if (action === 'pending_approval' && payload.approval) {
          const appr = payload.approval;
          if (appr?.approval_id) {
            pendingApprovals.set(appr.approval_id, appr);
            ui.onPendingAgentApproval?.(appr);
          }
        }
        uiRevision += 1;
      } finally {
        aiBridgeRelaySuppress = false;
      }
      sendAck(true, collectWorkbenchUiState());
      pushAiUiState();
    } catch (err) {
      sendAck(false, null, {
        code: 'INTERNAL_ERROR',
        message: formatError(err),
      });
    } finally {
      if (source === 'ws' || aiBridgeClient.enabled) {
        ui.setAiBridgeBadge?.({
          enabled: aiBridgeClient.enabled,
          connected: aiBridgeClient.connected,
          activeTool: null,
        });
      }
    }
  }

  function connectAiBridgeWs(wsUrl, token) {
    if (!wsUrl || !token) return;
    disconnectAiBridgeWs();
    aiBridgeClient.wsUrl = wsUrl;
    aiBridgeClient.uiToken = token;
    ui.setAiBridgeBadge?.({ enabled: true, connected: false });

    const ws = new WebSocket(wsUrl);
    aiBridgeClient.ws = ws;

    ws.addEventListener('open', () => {
      ws.send(
        JSON.stringify({
          type: 'hello',
          token,
          window_id: 'main',
          state: collectWorkbenchUiState(),
        })
      );
    });

    ws.addEventListener('message', (ev) => {
      let msg;
      try {
        msg = JSON.parse(String(ev.data || '{}'));
      } catch (_) {
        return;
      }
      if (msg.type === 'welcome') {
        aiBridgeClient.connected = true;
        ui.setAiBridgeBadge?.({ enabled: true, connected: true });
      } else if (msg.type === 'command') {
        aiCommandQueue = aiCommandQueue
          .then(() => handleAiServerCommand(msg, 'ws'))
          .catch((err) => console.warn('[KiteStudio] AI command queue error:', err));
      }
    });

    ws.addEventListener('close', () => {
      if (aiBridgeClient.ws !== ws) return;
      aiBridgeClient.ws = null;
      aiBridgeClient.connected = false;
      ui.setAiBridgeBadge?.({ enabled: aiBridgeClient.enabled, connected: false });
      if (aiBridgeClient.enabled) {
        aiBridgeClient.reconnectTimer = setTimeout(() => {
          if (aiBridgeClient.enabled) {
            connectAiBridgeWs(aiBridgeClient.wsUrl, aiBridgeClient.uiToken);
          }
        }, 1500);
      }
    });

    ws.addEventListener('error', () => {
      // Close listener handles reconnect cleanly
    });
  }

  async function toggleAiBridge(nextEnabled) {
    if (!tauriInvoke) return null;
    try {
      ui.clearError?.();
      const st = await tauriInvoke('set_ai_bridge_enabled', {
        enabled: Boolean(nextEnabled),
        extraRoots: null,
      });
      aiBridgeClient.enabled = Boolean(st?.enabled);
      if (aiBridgeClient.enabled && st?.ws_url && st?.ui_token) {
        connectAiBridgeWs(st.ws_url, st.ui_token);
      } else {
        disconnectAiBridgeWs();
      }
      return st;
    } catch (err) {
      reportError(err);
      ui.setAiBridgeBadge?.({
        enabled: aiBridgeClient.enabled,
        connected: aiBridgeClient.connected,
        error: formatError(err),
      });
      throw err;
    }
  }

  function isRedockingPose(pose, result = activeDockingResult) {
    if (!result || activeBatchLigandId) return false;
    return Boolean(result.is_redocking || pose?.crystal_rmsd_angstrom != null);
  }

  function getPoseOverlayOptions(pose, result = activeDockingResult) {
    const isRedock = isRedockingPose(pose, result);
    return {
      isRedock,
      showCrystalReference: isRedock && showCrystalOverlay,
      crystalRmsd: pose?.crystal_rmsd_angstrom ?? null,
    };
  }

  async function setCrystalOverlayVisible(nextVisible) {
    showCrystalOverlay = nextVisible === undefined ? !showCrystalOverlay : Boolean(nextVisible);
    activeSceneAppearance = normalizeSceneAppearance({
      ...activeSceneAppearance,
      components: {
        ...activeSceneAppearance.components,
        crystalLigand: {
          ...activeSceneAppearance.components?.crystalLigand,
          visible: showCrystalOverlay,
        },
      },
    });
    if (activeSceneAppearance.presetId === 'active-scene') {
      lastActiveSceneAppearance = normalizeSceneAppearance(activeSceneAppearance);
    }
    ui.setCrystalOverlayVisible?.(showCrystalOverlay);
    ui.setSceneAppearance?.(activeSceneAppearance);
    const overlayOpts = getPoseOverlayOptions(activePose, activeDockingResult);
    if (molstarInitialized && activePose) {
      await molstar.setShowCrystalReference?.(overlayOpts.showCrystalReference);
      if (activeSceneAppearance.ligandStyle === 'surface') {
        void refreshLigandSurfaceMesh();
      }
    }
    if (studioInitialized && activePose) {
      if (activeTab === 'studio') {
        await engine.setShowCrystalReference?.(overlayOpts.showCrystalReference);
        studioAppliedAppearanceJson = JSON.stringify(activeSceneAppearance);
        if (activeDockingResult) {
          studioLoadedPoseKey = `${activeDockingResult.run_id ?? 0}:${activeBatchLigandId ?? 'native'}:${activePose.pose_id}:${overlayOpts.isRedock ? 1 : 0}`;
        }
      } else {
        studioLoadedPoseKey = null;
      }
    }
    updateMolstarPill();
    notifyBlenderStudioStale();
    bumpUiRevision();
    return showCrystalOverlay;
  }

  function updateMolstarPill() {
    if (!molstarInitialized) return;
    const stats = molstar.getStats();
    const fps = stats?.fps ? `${Math.round(stats.fps)} FPS` : 'Live WebGL2';
    if (molstarShowingMd && mdSession) {
      const total = Number(mdSession.frame_count ?? 0);
      const idx = total > 0 ? Math.min(total, mdFrameIndex + 1) : 0;
      ui.setMolstarPill(`${mdSession.title || mdSession.session_id} · MD · ${fps} · Frame ${idx}/${total}`);
      return;
    }
    const rmsdStr =
      activePose?.crystal_rmsd_angstrom != null &&
      Number.isFinite(Number(activePose.crystal_rmsd_angstrom))
        ? ` · RMSD ${Number(activePose.crystal_rmsd_angstrom).toFixed(2)} Å`
        : '';
    const poseStr = activePose
      ? `Pose #${activePose.pose_id} (${Number(activePose.affinity_kcal).toFixed(2)} kcal/mol${rmsdStr})`
      : 'Crystal Pose';
    const boxStr =
      activeTab === 'docking'
        ? activeGridBox.visible
          ? ' · Grid Box ON'
          : ' · Grid Box OFF'
        : ` · ${activeInteractions.length} contacts`;
    ui.setMolstarPill(`${activeComplex} · Mol* · ${fps} · ${poseStr}${boxStr}`);
  }

  async function ensureMolstar() {
    if (molstarInitialized) return;
    await molstar.init(ui.molstarHost);
    molstarInitialized = true;
    molstar.setCallbacks?.({
      onHoverResidue: (info) => {
        if (!info || info.chain == null || info.resSeq == null) {
          ui.setActiveSequenceResidue(null, null, { hovered: true });
          return;
        }
        ui.setActiveSequenceResidue(info.chain, info.resSeq, { hovered: true });
      },
      onClickResidue: (info) => {
        if (!info || info.chain == null || info.resSeq == null) return;
        ui.setActiveSequenceResidue(info.chain, info.resSeq, {
          hovered: false,
          modifiers: info.modifiers || null,
          fromViewer: true,
        });
      },
      onPickAtom: (atomInfo) => handlePickAtomFrom3D(atomInfo),
      onCameraChanged: () => {
        if (ui.getSideViewVisible?.('molstar')) {
          refreshSideViewProfiles('molstar');
        }
      },
      onViewOpticsSync: (nextVo) => {
        void applyViewOptics(nextVo, { replace: true, fromEngine: 'molstar' });
      },
    });
    molstar.setMeasurementMode?.(activeMeasurementMode);
    if (activeMeasurements.length > 0) {
      molstar.setMeasurements?.(activeMeasurements);
    }
    molstar.setResidueLabels?.(activeResidueLabels, activeResidueLabelConfig);
    molstar.applySceneAppearance?.(activeSceneAppearance);
    if (activeSelectedResidues.length > 0) {
      molstar.setSelectedResidues?.(activeSelectedResidues);
    }
    if (ui.getSideViewVisible?.('molstar')) {
      refreshSideViewProfiles('molstar');
    }
    if (!molstarPillTimer) {
      molstarPillTimer = setInterval(() => {
        if (activeTab === 'docking' || activeTab === 'analyze') {
          updateMolstarPill();
        }
      }, 1000);
    }
  }

  async function ensureStudioEngine() {
    if (studioInitialized) return;
    if (studioInitPromise) return studioInitPromise;

    studioInitPromise = (async () => {
      await logStage('initializing StudioEngine...');
      if (!isWebEdition) {
        engine.setSurfaceProvider?.(async (req) => {
          const surfaceReq =
            req?.scope === 'ligand'
              ? req
              : {
                  ...(req || {}),
                  exclude_residues: Array.isArray(req?.exclude_residues)
                    ? req.exclude_residues
                    : activeSceneAppearance.residueOverrides?.hidden || [],
                };
          const chunk = await bridge.computeMolecularSurface(surfaceReq);
          if (chunk?.metrics && surfaceReq?.scope !== 'ligand') {
            latestSurfaceMetrics = chunk.metrics;
            latestSurfaceMetricsKey = buildSurfaceMetricsKey();
            ui.setSurfaceMetrics?.(latestSurfaceMetrics);
          }
          return chunk;
        });
      }
      await engine.init({
        canvas: ui.canvas,
        labelLayer: ui.studioLabelLayer,
        useOidn: USE_OIDN,
        maxSamples: TARGET_SAMPLES,
        width: FIXED_WIDTH,
        height: FIXED_HEIGHT,
        dynamicLowRes: !HIDE_HUD && !isWeek1SelfTest,
        adaptiveBudgetTargetMs: HIDE_HUD || isWeek1SelfTest ? 40 : 18,
        preferWebGL: FORCE_WEBGL2,
        onUpdate: (state) => {
          ui.updateEngineState(state);
          if (state?.surfaceMetrics && state.surfaceMetrics !== latestSurfaceMetrics) {
            latestSurfaceMetrics = state.surfaceMetrics;
            latestSurfaceMetricsKey = buildSurfaceMetricsKey();
            ui.setSurfaceMetrics?.(latestSurfaceMetrics);
          }
          if (ui.getSideViewVisible?.('studio')) {
            refreshSideViewProfiles('studio');
          }
        },
        onViewOpticsSync: (nextVo) => {
          void applyViewOptics(nextVo, { replace: true, fromEngine: 'studio' });
        },
        onError: (err) => reportError(err),
      });
      studioInitialized = true;
      ui.clearError();
      await logStage(
        `engine.init ok! backend=${engine.renderBackend} adapter=${engine.getDiagnostics()?.gpu?.adapterName}`
      );

      if (!FIXED_WIDTH && !FIXED_HEIGHT && ui.canvas.parentElement) {
        const ro = new ResizeObserver((entries) => {
          for (const entry of entries) {
            const { width, height } = entry.contentRect;
            if (width > 0 && height > 0) {
              engine.resize(width, height);
            }
          }
        });
        ro.observe(ui.canvas.parentElement);
      }
    })();

    try {
      await studioInitPromise;
    } catch (err) {
      studioInitPromise = null;
      throw err;
    }
  }

  async function ensureStudioReady(options = {}) {
    if (!activeComplex) return;
    let cameraSnapshot = options?.cameraSnapshot ?? null;
    if (!cameraSnapshot && !hasSyncedCamera && molstarInitialized && !molstarShowingMd) {
      cameraSnapshot = molstar.getCameraSnapshot(activeLigandCentroid);
    }
    await ensureStudioEngine();
    if (!activeLoadedPayload) {
      activeLoadedPayload = await bridge.loadComplexPdb(activeComplex);
    }
    const metalAtoms =
      activeSequenceReport?.selectable_atoms?.filter((a) => a.source === 'metal') || null;
    if (studioComplexId !== activeComplex) {
      await engine.setComplexFromPdb(activeComplex, activeLoadedPayload, {
        sceneAppearance: activeSceneAppearance,
        resetCamera: !cameraSnapshot && !hasSyncedCamera,
        cameraSnapshot,
        metalAtoms,
      });
      studioComplexId = activeComplex;
      studioAppliedAppearanceJson = JSON.stringify(activeSceneAppearance);
      studioLoadedPoseKey = null;
      if (cameraSnapshot) {
        hasSyncedCamera = true;
        ui.setStudioSyncStatus('Synced from Mol*', 'ok');
      }
      const c = engine.getLigandCentroid?.();
      if (Array.isArray(c) && c.length === 3) {
        activeLigandCentroid = c;
      }
    } else {
      const targetJson = JSON.stringify(activeSceneAppearance);
      if (studioAppliedAppearanceJson !== targetJson) {
        await engine.setSceneAppearance?.(activeSceneAppearance, { resetCamera: false });
        studioAppliedAppearanceJson = targetJson;
      }
    }
    const overlayOpts = getPoseOverlayOptions(activePose, activeDockingResult);
    const desiredPoseKey = activePose
      ? `${activeDockingResult?.run_id ?? 0}:${activeBatchLigandId ?? 'native'}:${activePose.pose_id}:${overlayOpts.isRedock ? 1 : 0}`
      : null;
    if (activePose && desiredPoseKey !== studioLoadedPoseKey) {
      await engine.setLigandPoseStatic(
        activePose.coords_centered,
        activePose.affinity_kcal,
        {
          runId: activeDockingResult?.run_id ?? 1,
          poseId: activePose.pose_id,
          ligandId: activeBatchLigandId,
          checksumOk: true,
          ligandTopology: activeBatchLigandTopology,
          isRedock: overlayOpts.isRedock,
          showCrystalReference: overlayOpts.showCrystalReference,
          crystalRmsd: overlayOpts.crystalRmsd,
        }
      );
      studioLoadedPoseKey = desiredPoseKey;
    }
    syncResidueLabels();
  }

  async function applyGridBox(box, opts = {}) {
    const clamped = clampGridBox(box, { minSize: 12.0, maxSize: 200.0 });
    activeGridBox = {
      center: clamped.center,
      size: clamped.size,
      padding_angstrom: Number(box.padding_angstrom ?? clamped.padding_angstrom ?? 4.0),
      visible: box.visible !== undefined ? Boolean(box.visible) : activeGridBox.visible,
    };
    if (activeComplex) {
      const prevSaved = receptorGridBoxes.get(activeComplex);
      const nextMode = opts.boxMode || prevSaved?.box_mode || 'custom';
      receptorGridBoxes.set(activeComplex, {
        center: [...activeGridBox.center],
        size: [...activeGridBox.size],
        padding_angstrom: activeGridBox.padding_angstrom,
        box_mode: nextMode,
      });
      ui.setMultiProteinTargetBoxes?.(receptorGridBoxes, {
        updatedComplexId: opts.syncMode ? activeComplex : null,
      });
    }
    ui.setGridBox(activeGridBox);
    if (molstarInitialized) {
      await molstar.setGridBox({
        center: activeGridBox.center,
        size: activeGridBox.size,
        visible: activeTab === 'docking' && activeGridBox.visible,
      });
      updateMolstarPill();
    }
    return activeGridBox;
  }

  async function runAutoBox(padding = 4.0) {
    if (!activeComplex) {
      reportError(new Error('Please open a receptor structure (.pdb / .cif) first.'));
      return null;
    }
    try {
      ui.clearError();
      const box = await bridge.autoGridBox(activeComplex, padding);
      return await applyGridBox({ ...box, visible: true }, { boxMode: 'auto', syncMode: true });
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function runBlindBox(padding = 4.0) {
    if (!activeComplex) {
      reportError(new Error('Please open a receptor structure (.pdb / .cif) first.'));
      return null;
    }
    try {
      ui.clearError();
      const box = await bridge.wholeReceptorGridBox(activeComplex, padding);
      return await applyGridBox({ ...box, visible: true }, { boxMode: 'blind', syncMode: true });
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function refreshInteractions(centeredCoords = null, ligandId = activeBatchLigandId) {
    if (!activeComplex) return [];
    const rev = interactionsGuard.next();
    const rows = await bridge.analyzeInteractions(activeComplex, centeredCoords, ligandId);
    if (!interactionsGuard.isCurrent(rev)) return activeInteractions;
    activeInteractions = Array.isArray(rows) ? rows : [];
    ui.setInteractions(activeInteractions);
    updateMolstarPill();
    return activeInteractions;
  }

  async function refreshSequence(centeredCoords = null, ligandId = activeBatchLigandId) {
    if (typeof bridge.getComplexSequence !== 'function') {
      return null;
    }
    const rev = sequenceGuard.next();
    const report = await bridge.getComplexSequence(activeComplex, {
      ligandId,
      centeredCoords,
    });
    if (!sequenceGuard.isCurrent(rev)) return activeSequenceReport;
    activeSequenceReport = report || null;
    ui.setSequenceReport(activeSequenceReport);
    syncResidueLabels();
    return activeSequenceReport;
  }

  async function selectAnalyzeLigandTarget(target) {
    const isRedock = isRedockingPose(activePose, activeDockingResult);
    const nextTarget = target === 'crystal' && isRedock ? 'crystal' : 'pose';
    activeAnalyzeLigandTarget = nextTarget;
    ui.setAnalyzeLigandTarget?.(nextTarget);
    const targetCoords =
      nextTarget === 'crystal' ? null : (activePose?.coords_centered ?? null);
    const targetLigId = nextTarget === 'crystal' ? null : activeBatchLigandId;
    await Promise.all([
      refreshInteractions(targetCoords, targetLigId),
      refreshSequence(targetCoords, targetLigId).catch(() => null),
      refreshDiagram2d(targetCoords, targetLigId).catch(() => null),
    ]);
    syncResidueLabels();
    updateMolstarPill();
    bumpUiRevision();
    return nextTarget;
  }

  async function refreshDiagram2d(centeredCoords = null, ligandId = activeBatchLigandId) {
    if (typeof bridge.getInteractionDiagram2d !== 'function') {
      return null;
    }
    const rev = diagram2dGuard.next();
    const report = await bridge.getInteractionDiagram2d(activeComplex, {
      ligandId,
      centeredCoords,
    });
    if (!diagram2dGuard.isCurrent(rev)) return activeDiagram2dReport;
    activeDiagram2dReport = report || null;
    ui.setDiagram2dReport(activeDiagram2dReport);
    return activeDiagram2dReport;
  }

  function syncResidueLabels() {
    activeResidueLabels = resolveResidueLabels(
      activeSequenceReport,
      activeInteractions,
      {
        ...activeResidueLabelConfig,
        hiddenResidues: activeSceneAppearance?.residueOverrides?.hidden || [],
      }
    );
    ui.setResidueLabelCount(activeResidueLabels.length, activeResidueLabelConfig);
    if (molstarInitialized) {
      molstar.setResidueLabels?.(activeResidueLabels, activeResidueLabelConfig);
    }
    if (studioInitialized) {
      const studioRes =
        activeResidueLabelConfig.showInStudio && activeSceneAppearance.includeLabels
          ? activeResidueLabels
          : [];
      const studioMeas = activeSceneAppearance.includeLabels ? activeMeasurements : [];
      engine.setOverlayLabels?.({
        residueLabels: studioRes,
        measurements: studioMeas,
        style: activeResidueLabelConfig.style,
        fontSize: activeResidueLabelConfig.fontSize,
        color: activeResidueLabelConfig.color,
        visible: activeSceneAppearance.includeLabels,
      });
    }
    return activeResidueLabels;
  }

  function setResidueLabelConfig(cfg = {}) {
    activeResidueLabelConfig = normalizeResidueLabelConfig({
      ...activeResidueLabelConfig,
      ...(cfg && typeof cfg === 'object' ? cfg : {}),
    });
    ui.setResidueLabelConfig(activeResidueLabelConfig);
    return syncResidueLabels();
  }

  function setMeasurementMode(mode = 'off') {
    const normalized = ['off', 'distance', 'angle'].includes(mode) ? mode : 'off';
    activeMeasurementMode = normalized;
    pendingMeasureAtoms = [];
    ui.setMeasurementMode(normalized);
    ui.setPendingMeasurementAtoms([]);
    if (molstarInitialized) {
      molstar.setMeasurementMode?.(normalized);
    }
    return activeMeasurementMode;
  }

  async function measureGeometry(req = {}) {
    try {
      ui.clearError();
      if (typeof bridge.measureGeometry !== 'function') {
        throw new Error('bridge.measureGeometry is unavailable');
      }
      const kind = String(
        req.kind || (activeMeasurementMode === MeasurementKind.Angle ? MeasurementKind.Angle : MeasurementKind.Distance)
      ).toLowerCase();
      let resolvedAtoms = Array.isArray(req.atoms) ? req.atoms : null;
      if ((!resolvedAtoms || resolvedAtoms.length === 0) && Array.isArray(req.atomKeys)) {
        const lookup = new Map(
          (activeSequenceReport?.selectable_atoms || []).map((a) => [a.atom_key, a])
        );
        resolvedAtoms = req.atomKeys
          .map((k) => lookup.get(k))
          .filter(Boolean)
          .map((a) => ({
            source: a.source,
            chain: a.chain,
            res_seq: a.res_seq,
            atom_name: a.atom_name,
            res_name: a.res_name,
            coords_override: a.coords,
          }));
      }
      const result = await bridge.measureGeometry({
        complex_id: req.complex_id ?? activeComplex,
        kind,
        atoms: resolvedAtoms || [],
        ligand_id: req.ligand_id ?? activeBatchLigandId,
        centered_ligand_coords:
          req.centered_ligand_coords ??
          (activePose?.coords_centered ? Array.from(activePose.coords_centered) : null),
      });
      activeMeasurements = [...activeMeasurements, result];
      ui.setMeasurements(activeMeasurements);
      if (molstarInitialized) {
        molstar.setMeasurements?.(activeMeasurements);
      }
      syncResidueLabels();
      return result;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function handlePickAtomFrom3D(atomInfo) {
    if (activeMeasurementMode === 'off' || !atomInfo) return null;
    const selector = {
      source: atomInfo.source || 'receptor',
      chain: atomInfo.chain ?? 'A',
      res_seq: Number(atomInfo.res_seq ?? atomInfo.resSeq ?? 0),
      atom_name: atomInfo.atom_name ?? atomInfo.atomName ?? '',
      res_name: atomInfo.res_name ?? atomInfo.resName ?? null,
      atom_index: atomInfo.atom_index ?? atomInfo.atomIndex ?? null,
      coords_override: Array.isArray(atomInfo.coords_override)
        ? atomInfo.coords_override
        : Array.isArray(atomInfo.coords)
          ? atomInfo.coords
          : null,
      label: atomInfo.label ?? null,
    };
    pendingMeasureAtoms = [...pendingMeasureAtoms, selector];
    ui.setPendingMeasurementAtoms(pendingMeasureAtoms);

    const needed = activeMeasurementMode === MeasurementKind.Angle ? 3 : 2;
    if (pendingMeasureAtoms.length < needed) {
      return null;
    }
    const picked = pendingMeasureAtoms.slice(0, needed);
    pendingMeasureAtoms = [];
    ui.setPendingMeasurementAtoms([]);
    return await measureGeometry({
      kind: activeMeasurementMode,
      atoms: picked,
    });
  }

  function removeMeasurement(measurementId) {
    activeMeasurements = activeMeasurements.filter((m) => m.measurement_id !== measurementId);
    ui.setMeasurements(activeMeasurements);
    if (molstarInitialized) {
      molstar.setMeasurements?.(activeMeasurements);
    }
    syncResidueLabels();
    return activeMeasurements;
  }

  function clearMeasurements() {
    activeMeasurements = [];
    pendingMeasureAtoms = [];
    ui.setPendingMeasurementAtoms([]);
    ui.setMeasurements([]);
    if (molstarInitialized) {
      molstar.setMeasurements?.([]);
    }
    syncResidueLabels();
    return [];
  }

  async function runSuperpose(opts = {}) {
    try {
      ui.clearError();
      if (typeof bridge.superposeComplexes !== 'function') {
        throw new Error('bridge.superposeComplexes is unavailable');
      }
      const mode = opts.mode || 'ca_sequence';
      const req = {
        reference_id: opts.reference_id ?? activeComplex,
        mobile_id: opts.mobile_id ?? activeComplex,
        reference_chain: opts.reference_chain ?? null,
        mobile_chain: opts.mobile_chain ?? null,
        mode,
        iterative_prune: opts.iterative_prune ?? true,
        prune_cutoff_angstrom: opts.prune_cutoff_angstrom ?? 2.0,
        reference_ligand_id:
          opts.reference_ligand_id !== undefined
            ? opts.reference_ligand_id
            : mode === 'pocket_5a'
              ? activeBatchLigandId
              : null,
        reference_centered_ligand_coords:
          opts.reference_centered_ligand_coords !== undefined
            ? opts.reference_centered_ligand_coords
            : mode === 'pocket_5a' && activePose?.coords_centered
              ? Array.from(activePose.coords_centered)
              : null,
      };
      ui.setSuperposeBusy?.(true, `Aligning ${req.mobile_id} onto ${req.reference_id}...`);
      const res = await bridge.superposeComplexes(req);
      activeSuperposeResult = res;
      if (molstarInitialized && res?.aligned_pdb_text) {
        await molstar.setSuperposeOverlay?.(res.aligned_pdb_text, {
          ...activeSuperposeStyle,
          showLigand: true,
          label: `Aligned ${res.mobile_id}`,
        });
      }
      ui.setSuperposeResult?.(res);
      return res;
    } catch (err) {
      ui.setSuperposeBusy?.(false, formatError(err));
      reportError(err);
      throw err;
    }
  }

  async function clearSuperpose() {
    activeSuperposeResult = null;
    ui.clearSuperposeResult?.();
    if (molstarInitialized) {
      await molstar.clearSuperposeOverlay?.();
    }
    return true;
  }

  async function applySuperposeOverlayStyle(style = {}) {
    activeSuperposeStyle = { ...activeSuperposeStyle, ...style };
    if (molstarInitialized && activeSuperposeResult) {
      await molstar.setSuperposeOverlayStyle?.(activeSuperposeStyle);
    }
    return { ...activeSuperposeStyle };
  }

  function exportAlignedPdb() {
    if (!activeSuperposeResult?.aligned_pdb_text) return false;
    const filename = `${activeSuperposeResult.mobile_id}_aligned_to_${activeSuperposeResult.reference_id}.pdb`;
    void downloadBinaryFile(
      filename,
      'chemical/x-pdb;charset=utf-8',
      new TextEncoder().encode(activeSuperposeResult.aligned_pdb_text),
      { filterName: 'PDB Structure', extensions: ['pdb'] }
    ).catch(reportError);
    return true;
  }

  function focusSuperposePair(pair) {
    if (!pair) return false;
    return focusResidue(pair.ref_chain, pair.ref_res_seq);
  }

  async function uploadMobileReceptorFile(fileInfo) {
    try {
      ui.clearError();
      const res = await bridge.uploadReceptor(fileInfo);
      const complexes = await bridge.listComplexes().catch(() => []);
      if (Array.isArray(complexes) && complexes.length > 0) {
        complexInventory = complexes.map((c) => ({
          ...c,
          title: COMPLEX_CONFIGS[c.id]?.title || c.title || c.id,
        }));
      }
      ui.setComplexOptions(complexInventory, activeComplex);
      ui.setSuperposeMobileSelection?.(res.summary.id);
      return res;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  function inferFileFilter(filename) {
    const extMatch = String(filename || '').toLowerCase().match(/\.([a-z0-9]+)$/);
    const ext = extMatch ? extMatch[1] : '';
    const map = {
      svg: { filterName: 'SVG Vector Image', extensions: ['svg'] },
      png: { filterName: 'PNG Image', extensions: ['png'] },
      csv: { filterName: 'CSV Spreadsheet', extensions: ['csv'] },
      xlsx: { filterName: 'Excel Workbook', extensions: ['xlsx'] },
      pdb: { filterName: 'PDB Structure', extensions: ['pdb'] },
      json: { filterName: 'JSON File', extensions: ['json'] },
      txt: { filterName: 'Text File', extensions: ['txt'] },
      glb: { filterName: 'glTF Binary Model', extensions: ['glb'] },
    };
    return map[ext] || (ext ? { filterName: `${ext.toUpperCase()} File`, extensions: [ext] } : {});
  }

  async function downloadBinaryFile(filename, mimeType, bytes, opts = {}) {
    const payload = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes || []);
    const inferred = inferFileFilter(filename);
    const filterName = opts.filterName ?? inferred.filterName ?? null;
    const extensions = opts.extensions ?? inferred.extensions ?? [];

    if (typeof bridge.saveExportedFile === 'function') {
      const nativeRes = await bridge.saveExportedFile({
        filename,
        bytes: payload,
        filterName,
        extensions,
      });
      if (nativeRes !== null && nativeRes !== undefined) {
        return nativeRes;
      }
    }

    if (typeof document === 'undefined' || typeof Blob === 'undefined' || typeof URL === 'undefined') {
      return { saved: false, cancelled: false, path: null, bytes_written: 0 };
    }
    if (typeof document.createElement !== 'function' || typeof URL.createObjectURL !== 'function') {
      return { saved: false, cancelled: false, path: null, bytes_written: 0 };
    }
    const blob = new Blob([payload], { type: mimeType });
    const href = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = href;
    a.download = filename;
    document.body?.appendChild?.(a);
    a.click();
    a.remove?.();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
    return { saved: true, cancelled: false, path: filename, bytes_written: payload.byteLength };
  }

  async function refreshLigandLibrary() {
    const items = await bridge.listLigands();
    ligandLibrary = Array.isArray(items) ? items : [];
    ui.setLigandLibrary(ligandLibrary);
    return ligandLibrary;
  }

  async function uploadReceptorFile(fileInfo) {
    try {
      ui.clearError();
      const res = await bridge.uploadReceptor(fileInfo);
      const complexes = await bridge.listComplexes().catch(() => []);
      if (Array.isArray(complexes) && complexes.length > 0) {
        complexInventory = complexes.map((c) => ({
          ...c,
          title: COMPLEX_CONFIGS[c.id]?.title || c.title || c.id,
        }));
      }
      ui.setComplexOptions(complexInventory, res.summary.id);
      ui.addMultiProteinTarget?.(res.summary.id);
      await selectComplex(res.summary.id);
      return res;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function uploadLigandFiles(files) {
    try {
      ui.clearError();
      const list = Array.isArray(files) ? files : [files];
      const added = [];
      const skipped = [];
      let totalCount = ligandLibrary.length;
      for (const f of list) {
        if (!f) continue;
        const res = await bridge.uploadLigands(f);
        if (Array.isArray(res?.added)) added.push(...res.added);
        if (Array.isArray(res?.skipped)) skipped.push(...res.skipped);
        if (res?.total_library_count !== undefined) totalCount = res.total_library_count;
      }
      await refreshLigandLibrary();
      if (added.length > 0) {
        ui.notifyLigandsImported?.({
          addedItems: added,
          sourceFiles: list.map((f) => f?.filename || '').filter(Boolean),
        });
      }
      if (skipped.length > 0) {
        ui.showError(`Skipped ligand records: ${skipped.join('; ')}`);
      }
      return { added, skipped, total_library_count: totalCount };
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function removeLigandItem(ligandId) {
    try {
      ui.clearError();
      const removed = await bridge.removeLigand(ligandId);
      if (activeBatchLigandId === ligandId) {
        activeBatchLigandId = null;
        activeBatchLigandTopology = null;
      }
      await refreshLigandLibrary();
      return removed;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function clearLigandLibrary() {
    try {
      ui.clearError();
      const cleared = await bridge.clearLigands();
      activeBatchLigandId = null;
      activeBatchLigandTopology = null;
      await refreshLigandLibrary();
      return cleared;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function refreshReceptorPrep(prepConfig = ui.getPrepConfig()) {
    if (!activeComplex) return null;
    try {
      ui.clearError();
      const prep = await bridge.getReceptorPrep(activeComplex, prepConfig);
      activeReceptorPrep = prep;
      ui.setReceptorPrep(prep);
      return prep;
    } catch (err) {
      reportError(err);
      return null;
    }
  }

  async function runApexDoctor(req = {}) {
    let failed = false;
    let errorMessage = '';
    try {
      ui.clearError();
      ui.setTab5Busy?.(true, 'Verifying GPU & weights...', { action: 'doctor' });
      const report = await bridge.runApexDoctor(req);
      const summaryLines = [
        `binary: ${report.binary_path}`,
        `version: ${report.version} (${report.os}/${report.arch})`,
        `device: requested=${report.requested_device}, selected=${report.cnn_device} (cuda_build=${report.cuda_build_enabled})`,
        report.onnx_runtime ? `onnx_runtime: ${report.onnx_runtime}` : null,
        `cpu_workers: ${report.default_cpu_workers} (${report.default_cpu_resource_percentage}%)`,
        `cnn_smoke_passed: ${report.cnn_smoke_passed} (${report.status})`,
        report.cuda_fallback_reason ? `cuda_fallback_reason: ${report.cuda_fallback_reason}` : null,
        report.error ? `error: ${report.error}` : null,
      ]
        .filter(Boolean)
        .join('\n');
      ui.setApexDiagnostic('Doctor (kite doctor)', summaryLines);
      ui.setDoctorReport?.(report);
      return report;
    } catch (err) {
      failed = true;
      errorMessage = err?.message || String(err);
      reportError(err);
      throw err;
    } finally {
      ui.setTab5Busy?.(false, '', failed ? { failed: true, errorMessage } : {});
    }
  }

  async function runApexCalibrate(req = {}) {
    try {
      ui.clearError();
      const merged = {
        complex_id: req.complex_id ?? activeComplex,
        ...req,
      };
      const report = await bridge.runApexCalibrate(merged);
      activeCapabilities = await bridge.getDockingCapabilities().catch(() => activeCapabilities);
      ui.setCapabilities(activeCapabilities);
      const summary = [
        `version: ${report.kite_version}`,
        `saved_path: ${report.saved_path}`,
        `cnn_device: ${report.cnn_device} · logical_cpus: ${report.logical_cpus}`,
        `recommended_resources: [${(report.recommended_resources || []).join(', ')}]%`,
        `cnn_smoke_seconds: ${Number(report.cnn_smoke_seconds || 0).toFixed(2)}s`,
        report.cuda_fallback_reason ? `cuda_fallback_reason: ${report.cuda_fallback_reason}` : null,
      ]
        .filter(Boolean)
        .join('\n');
      ui.setApexDiagnostic('Host Calibration (kite calibrate)', summary);
      return report;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function getApexCitations(req = {}) {
    try {
      ui.clearError();
      const resp = await bridge.getApexCitations(req);
      ui.setApexDiagnostic(`Citations${resp?.mode ? ` (${resp.mode})` : ''}`, resp?.text || '');
      return resp;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function getApexLicenses(req = {}) {
    try {
      ui.clearError();
      const resp = await bridge.getApexLicenses(req);
      ui.setApexDiagnostic('Third-Party Licenses (kite licenses)', resp?.text || '');
      return resp;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function runApexScore(req = {}) {
    try {
      ui.clearError();
      const report = await bridge.runApexScore({
        complex_id: req.complex_id ?? activeComplex,
        ...req,
      });
      ui.setApexScoreResult(report);
      return report;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function runApexTypeRaw(req = {}) {
    try {
      ui.clearError();
      const report = await bridge.runApexTypeRaw({
        complex_id: req.complex_id ?? activeComplex,
        ...req,
      });
      ui.setApexTypeRawResult(report);
      return report;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function runApexVerifyScores(req = {}) {
    try {
      ui.clearError();
      const report = await bridge.runApexVerifyScores(req);
      ui.setApexVerifyResult(report);
      return report;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function applyCompletedDockingResult(result, { dockedLigIdOverride = null } = {}) {
    const dockedLigId = result?.ligand_id || dockedLigIdOverride || null;
    if (dockedLigId) {
      activeBatchLigandId = dockedLigId;
      const libItem = ligandLibrary.find((l) => l.ligand_id === dockedLigId);
      activeBatchLigandTopology = libItem
        ? { atoms: libItem.atoms || [], bonds: libItem.bonds || [] }
        : null;
    } else {
      activeBatchLigandId = null;
      activeBatchLigandTopology = null;
    }

    activeDockingResult = result;
    rescoreGuard.invalidate();
    poseCompareGuard.invalidate();
    activePoseComparisonReport = null;
    ui.setPoseComparisonReport?.(null);
    if (Array.isArray(result?.ligand_centroid) && result.ligand_centroid.length === 3) {
      activeLigandCentroid = result.ligand_centroid;
    }
    const firstPose = result?.poses?.[0] ?? null;
    activePose = firstPose;
    studioLoadedPoseKey = null;
    activeAnalyzeLigandTarget = 'pose';
    ui.setAnalyzeLigandTarget?.('pose');
    if (isRedockingPose(firstPose, result)) {
      showCrystalOverlay = true;
      const patch = {
        ...activeSceneAppearance,
        components: {
          ...activeSceneAppearance.components,
          crystalLigand: {
            ...activeSceneAppearance.components?.crystalLigand,
            visible: true,
          },
          ligand: { ...activeSceneAppearance.components?.ligand },
        },
      };
      if (!ligandStyleManuallyChosen && activeSceneAppearance.ligandStyle === 'ball-and-stick') {
        ligandStyleAutoRedock = true;
        patch.ligandStyle = 'sticks';
      }
      if (
        !ligandColorManuallyChosen &&
        String(activeSceneAppearance.components?.ligand?.color || '').toLowerCase() === '#d97706'
      ) {
        ligandColorAutoRedock = true;
        patch.components.ligand.color = '#10b981';
      }
      await updateSceneAppearance(patch, { fromAutoRedock: true });
    }
    ui.setCrystalOverlayVisible?.(showCrystalOverlay);
    ui.setDockingResult(result, firstPose?.pose_id ?? null);

    if (firstPose) {
      const overlayOpts = getPoseOverlayOptions(firstPose, result);
      if (molstarInitialized) {
        await molstar.applyPoseCoords(
          firstPose.coords_centered,
          activeLigandCentroid,
          activeBatchLigandTopology,
          overlayOpts
        );
        if (activeSceneAppearance.ligandStyle === 'surface') {
          void refreshLigandSurfaceMesh();
        }
      }
      if (studioInitialized && activeTab === 'studio') {
        await engine.setLigandPoseStatic(firstPose.coords_centered, firstPose.affinity_kcal, {
          runId: result?.run_id ?? 1,
          poseId: firstPose.pose_id,
          ligandId: activeBatchLigandId,
          checksumOk: true,
          ligandTopology: activeBatchLigandTopology,
          isRedock: overlayOpts.isRedock,
          showCrystalReference: overlayOpts.showCrystalReference,
          crystalRmsd: overlayOpts.crystalRmsd,
        });
        studioLoadedPoseKey = `${result?.run_id ?? 0}:${activeBatchLigandId ?? 'native'}:${firstPose.pose_id}:${overlayOpts.isRedock ? 1 : 0}`;
      }
      await Promise.all([
        refreshInteractions(firstPose.coords_centered, activeBatchLigandId),
        refreshSequence(firstPose.coords_centered, activeBatchLigandId).catch(() => null),
        refreshDiagram2d(firstPose.coords_centered, activeBatchLigandId).catch(() => null),
      ]);
    }
    updateMolstarPill();
    notifyBlenderStudioStale();
    void refreshProjectAudit();
    return result;
  }

  async function runDocking(opts = {}) {
    const targetComplex = opts.complex_id ?? opts.complexId ?? activeComplex;
    if (!targetComplex) {
      reportError(new Error('Please open a receptor structure (.pdb / .cif) first.'));
      return null;
    }
    try {
      ui.clearError();
      ui.setDockingBusy(true);
      const baseSpec = ui.getDockingSpec();
      const rawGridBox = opts.grid_box || opts.gridBox || baseSpec.grid_box;
      const explicitLigand = opts.ligand_id !== undefined || opts.ligandId !== undefined;
      let effectiveLigandId =
        opts.ligand_id !== undefined
          ? opts.ligand_id
          : opts.ligandId !== undefined
            ? opts.ligandId
            : baseSpec.ligand_id;
      const receptorIsApo =
        activeReceptorPrep && Number(activeReceptorPrep.ligand_atoms || 0) === 0;
      if (!explicitLigand && !effectiveLigandId && receptorIsApo) {
        const selectedIds = ui.getSelectedLigandIds?.() || [];
        if (selectedIds.length > 1) {
          ui.setDockingBusy(false);
          return await runBatchDocking({ ...opts, ligand_ids: selectedIds });
        }
        if (selectedIds.length === 1) {
          effectiveLigandId = selectedIds[0];
        } else if (ligandLibrary.length > 0) {
          effectiveLigandId = ligandLibrary[0].ligand_id;
        }
      }
      const mergedInput = {
        ...baseSpec,
        ...opts,
        complex_id: opts.complex_id ?? opts.complexId ?? activeComplex,
        ligand_id: effectiveLigandId,
        pipeline: opts.pipeline ?? baseSpec.pipeline,
        grid_box: {
          center: rawGridBox.center,
          size: rawGridBox.size,
          padding_angstrom:
            rawGridBox.padding_angstrom ?? rawGridBox.paddingAngstrom ?? 4.0,
        },
        num_modes: opts.num_modes ?? opts.numModes ?? baseSpec.num_modes,
        export_all_poses: opts.export_all_poses ?? opts.exportAllPoses ?? baseSpec.export_all_poses,
        exhaustiveness: opts.exhaustiveness ?? baseSpec.exhaustiveness,
        seed: opts.seed ?? baseSpec.seed,
        search: opts.search ? { ...baseSpec.search, ...opts.search } : baseSpec.search,
        scoring: opts.scoring ? { ...baseSpec.scoring, ...opts.scoring } : baseSpec.scoring,
        runtime: opts.runtime ? { ...baseSpec.runtime, ...opts.runtime } : baseSpec.runtime,
        prep: opts.prep
          ? {
              ...baseSpec.prep,
              ...opts.prep,
              flexible_side_chains:
                opts.prep.flexible_side_chains || opts.prep.flexibleSideChains
                  ? {
                      ...baseSpec.prep.flexible_side_chains,
                      ...(opts.prep.flexible_side_chains || opts.prep.flexibleSideChains),
                    }
                  : baseSpec.prep.flexible_side_chains,
              ligand: opts.prep.ligand
                ? { ...baseSpec.prep.ligand, ...opts.prep.ligand }
                : baseSpec.prep.ligand,
            }
          : baseSpec.prep,
        prepared_inputs: opts.prepared_inputs
          ? { ...baseSpec.prepared_inputs, ...opts.prepared_inputs }
          : opts.preparedInputs
            ? { ...baseSpec.prepared_inputs, ...opts.preparedInputs }
            : baseSpec.prepared_inputs,
        execution: opts.execution
          ? { ...baseSpec.execution, ...opts.execution }
          : opts.kite_bin_path !== undefined ||
              opts.kiteBinPath !== undefined ||
              opts.vina_bin_path !== undefined ||
              opts.vinaBinPath !== undefined
            ? {
                ...baseSpec.execution,
                kite_bin_path: opts.kite_bin_path ?? opts.kiteBinPath ?? baseSpec.execution.kite_bin_path,
                vina_bin_path: opts.vina_bin_path ?? opts.vinaBinPath ?? baseSpec.execution.vina_bin_path,
              }
            : baseSpec.execution,
      };
      const spec = normalizeDockingSpec(mergedInput);
      rescoreGuard.invalidate();
      poseCompareGuard.invalidate();
      const result = await bridge.runDockingJob(spec, {
        onProgress: (evt) => ui.setDockingProgress?.(evt),
      });
      return await applyCompletedDockingResult(result, {
        dockedLigIdOverride: spec.ligand_id || null,
      });
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setDockingBusy(false);
    }
  }

  async function selectBatchLigand(row) {
    try {
      ui.clearError();
      if (!row) return null;
      activeBatchLigandId = row.ligand_id;
      const libItem = ligandLibrary.find((l) => l.ligand_id === row.ligand_id);
      activeBatchLigandTopology = libItem
        ? { atoms: libItem.atoms || [], bonds: libItem.bonds || [] }
        : null;

      const centroid =
        Array.isArray(activeBatchReport?.ligand_centroid) &&
        activeBatchReport.ligand_centroid.length === 3
          ? activeBatchReport.ligand_centroid
          : activeLigandCentroid;
      activeLigandCentroid = centroid;

      const synthResult = {
        run_id: null,
        batch_id: activeBatchReport?.batch_id ?? null,
        complex_id: activeComplex,
        ligand_id: row.ligand_id,
        engine_mode: activeBatchReport?.engine_mode || 'kite-apex-batch',
        grid_box: activeBatchReport?.grid_box || activeGridBox,
        ligand_centroid: centroid,
        poses: Array.isArray(row.poses) ? row.poses : [],
        profile: activeBatchReport?.profile,
        scoring_function: activeBatchReport?.scoring_function,
        seed: activeBatchReport?.seed,
        elapsed_ms: row.elapsed_ms,
      };
      activeDockingResult = synthResult;
      rescoreGuard.invalidate();
      poseCompareGuard.invalidate();
      activePoseComparisonReport = null;
      ui.setPoseComparisonReport?.(null);
      const firstPose = synthResult.poses[0] ?? null;
      activePose = firstPose;
      studioLoadedPoseKey = null;
      activeAnalyzeLigandTarget = 'pose';
      ui.setAnalyzeLigandTarget?.('pose');
      ui.setSelectedBatchLigandId(row.ligand_id);
      ui.setDockingResult(synthResult, firstPose?.pose_id ?? null);

      if (firstPose) {
        if (molstarInitialized) {
          await molstar.applyPoseCoords(
            firstPose.coords_centered,
            centroid,
            activeBatchLigandTopology,
            { isRedock: false, showCrystalReference: false, crystalRmsd: null }
          );
        }
        await Promise.all([
          refreshInteractions(firstPose.coords_centered, row.ligand_id),
          refreshSequence(firstPose.coords_centered, row.ligand_id).catch(() => null),
          refreshDiagram2d(firstPose.coords_centered, row.ligand_id).catch(() => null),
        ]);
        syncResidueLabels();
      }
      updateMolstarPill();
      return synthResult;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function runBatchDocking(opts = {}) {
    try {
      ui.clearError();
      ui.setBatchBusy(true);
      const baseSpec = ui.getDockingSpec();
      const rawGridBox = opts.grid_box || opts.gridBox || baseSpec.grid_box;
      const ligandIds = opts.ligand_ids ?? opts.ligandIds ?? ui.getSelectedLigandIds();
      const mergedBatch = normalizeBatchDockingSpec({
        ...baseSpec,
        ...opts,
        complex_id: opts.complex_id ?? opts.complexId ?? activeComplex,
        ligand_ids: ligandIds,
        parallel_jobs:
          opts.parallel_jobs !== undefined
            ? opts.parallel_jobs
            : opts.parallelJobs !== undefined
              ? opts.parallelJobs
              : ui.getBatchParallelJobs?.() ?? null,
        grid_box: {
          center: rawGridBox.center,
          size: rawGridBox.size,
          padding_angstrom:
            rawGridBox.padding_angstrom ?? rawGridBox.paddingAngstrom ?? 4.0,
        },
      });
      const report = await bridge.runBatchDocking(mergedBatch, {
        onProgress: (evt) => {
          if (evt?.batch_id) activeBatchId = evt.batch_id;
          ui.setBatchProgress(evt);
        },
      });
      activeBatchReport = report;
      activeBatchId = report.batch_id;
      ui.setBatchReport(report);
      const topResult =
        report.results?.find((r) => r.status === 'completed' && r.poses?.length > 0) ||
        report.results?.[0] ||
        null;
      if (topResult) {
        await selectBatchLigand(topResult);
      }
      return report;
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setBatchBusy(false);
    }
  }

  async function cancelBatchDocking(batchId = activeBatchId) {
    try {
      return await bridge.cancelBatchDocking(batchId);
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function exportBatchResults(format = BatchExportFormat.Csv) {
    try {
      ui.clearError();
      if (!activeBatchId) {
        throw new Error('No batch screening report available to export.');
      }
      const out = await bridge.exportBatchResults(activeBatchId, format);
      await downloadBinaryFile(out.filename, out.mimeType, out.bytes);
      return out;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  function findBestMultiProteinCell(report) {
    if (!report || !Array.isArray(report.matrix_rows) || !Array.isArray(report.targets)) {
      return null;
    }
    for (const row of report.matrix_rows) {
      const bestCid = row.best_complex_id;
      if (!bestCid) continue;
      const targetReport = report.targets.find((t) => t.complex_id === bestCid);
      const ligandResult = targetReport?.results?.find(
        (r) => r.ligand_id === row.ligand_id && r.status === 'completed' && r.poses?.length > 0
      );
      if (targetReport && ligandResult) {
        return {
          matrixId: report.matrix_id,
          complexId: bestCid,
          ligandId: row.ligand_id,
          targetReport,
          ligandResult,
        };
      }
    }
    return null;
  }

  async function editMultiProteinTargetBox(complexId) {
    if (!complexId) return null;
    try {
      ui.clearError();
      if (activeTab !== 'docking') {
        await switchTab('docking');
      }
      if (activeComplex !== complexId) {
        await selectComplex(complexId);
      }
      if (!activeGridBox.visible) {
        await applyGridBox({ ...activeGridBox, visible: true }, { syncMode: false });
      }
      ui.openGridBoxEditor?.();
      return activeGridBox;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function selectMultiProteinCell({ matrixId, complexId, ligandId, targetReport, ligandResult, report } = {}) {
    try {
      ui.clearError();
      if (!complexId || !ligandId) return null;
      const srcReport = report || activeMultiProteinReport;
      const resolvedTarget =
        targetReport ||
        (srcReport?.targets || []).find(
          (t) => String(t?.complex_id || '').toUpperCase() === String(complexId).toUpperCase()
        ) ||
        null;
      const resolvedLigand =
        ligandResult ||
        (resolvedTarget?.results || []).find((r) => r?.ligand_id === ligandId) ||
        null;
      if (!resolvedTarget || !resolvedLigand) return null;
      if (activeComplex !== complexId) {
        await selectComplex(complexId);
      }
      activeBatchReport = {
        batch_id: resolvedTarget.batch_id || matrixId || '',
        complex_id: complexId,
        status: resolvedTarget.status || 'completed',
        engine_mode: srcReport?.engine_mode || 'kite-apex-matrix',
        profile: srcReport?.profile,
        scoring_function: srcReport?.scoring_function,
        seed: srcReport?.seed,
        grid_box: resolvedTarget.grid_box || activeGridBox,
        ligand_centroid:
          Array.isArray(resolvedTarget.ligand_centroid) && resolvedTarget.ligand_centroid.length === 3
            ? resolvedTarget.ligand_centroid
            : activeLigandCentroid,
        total_ligands: resolvedTarget.total_ligands ?? (resolvedTarget.results?.length || 0),
        completed_ligands: resolvedTarget.completed_ligands ?? 0,
        failed_ligands: resolvedTarget.failed_ligands ?? 0,
        elapsed_ms: resolvedTarget.elapsed_ms ?? 0,
        results: Array.isArray(resolvedTarget.results) ? resolvedTarget.results : [],
      };
      activeBatchId = activeBatchReport.batch_id;
      if (resolvedTarget.grid_box) {
        await applyGridBox(
          { ...resolvedTarget.grid_box, visible: activeTab === 'docking' && activeGridBox.visible },
          { boxMode: resolvedTarget.box_source === 'blind' ? 'blind' : 'custom', syncMode: false }
        );
      }
      const res = await selectBatchLigand(resolvedLigand);
      if (srcReport) {
        ui.setMultiProteinReport?.(srcReport, `${complexId}::${ligandId}`);
      }
      return res;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function resolveCampaignDryRun(opts = {}) {
    try {
      const baseSpec = ui.getDockingSpec();
      const rawTargets = Array.isArray(opts.targets)
        ? opts.targets
        : ui.getMultiProteinSelection?.() || [];
      const resolvedTargets = rawTargets.map((t) => {
        const cid = typeof t === 'string' ? t : t.complex_id;
        const mode = typeof t === 'string' ? 'auto' : t.box_mode || 'auto';
        const saved = receptorGridBoxes.get(cid) || null;
        const explicitBox =
          typeof t === 'object' && t.grid_box
            ? t.grid_box
            : mode === 'custom' && saved
              ? {
                  center: [...saved.center],
                  size: [...saved.size],
                  padding_angstrom: saved.padding_angstrom ?? 4.0,
                }
              : null;
        const explicitTargetLigs =
          typeof t === 'object' && Array.isArray(t.ligand_ids) && t.ligand_ids.length > 0
            ? [...t.ligand_ids]
            : null;
        return {
          complex_id: cid,
          box_mode: explicitBox ? 'custom' : mode,
          grid_box: explicitBox,
          padding_angstrom: explicitBox?.padding_angstrom ?? saved?.padding_angstrom ?? 4.0,
          ...(explicitTargetLigs ? { ligand_ids: explicitTargetLigs } : {}),
        };
      });
      const ligandIds = opts.ligand_ids ?? opts.ligandIds ?? ui.getSelectedLigandIds();
      const merged = normalizeMultiProteinBatchSpec({
        ...baseSpec,
        targets: resolvedTargets,
        ligand_ids: ligandIds,
        campaign: opts.campaign ?? null,
      });
      return await bridge.resolveCampaign(merged);
    } catch {
      return null;
    }
  }

  async function runMultiProteinBatchDocking(opts = {}) {
    try {
      ui.clearError();
      ui.setMultiProteinBusy?.(true);
      const baseSpec = ui.getDockingSpec();
      const rawTargets = Array.isArray(opts.targets)
        ? opts.targets
        : ui.getMultiProteinSelection?.() || [];
      const resolvedTargets = rawTargets.map((t) => {
        const cid = typeof t === 'string' ? t : t.complex_id;
        const mode = typeof t === 'string' ? 'auto' : t.box_mode || 'auto';
        const saved = receptorGridBoxes.get(cid) || null;
        const explicitBox =
          typeof t === 'object' && t.grid_box
            ? t.grid_box
            : mode === 'custom' && saved
              ? {
                  center: [...saved.center],
                  size: [...saved.size],
                  padding_angstrom: saved.padding_angstrom ?? 4.0,
                }
              : null;
        const explicitTargetLigs =
          typeof t === 'object' && Array.isArray(t.ligand_ids) && t.ligand_ids.length > 0
            ? [...t.ligand_ids]
            : null;
        return {
          complex_id: cid,
          box_mode: explicitBox ? 'custom' : mode,
          grid_box: explicitBox,
          padding_angstrom: explicitBox?.padding_angstrom ?? saved?.padding_angstrom ?? 4.0,
          ...(explicitTargetLigs ? { ligand_ids: explicitTargetLigs } : {}),
        };
      });
      const ligandIds = opts.ligand_ids ?? opts.ligandIds ?? ui.getSelectedLigandIds();
      const merged = normalizeMultiProteinBatchSpec({
        ...baseSpec,
        ...opts,
        targets: resolvedTargets,
        ligand_ids: ligandIds,
        campaign: opts.campaign ?? null,
        parallel_jobs:
          opts.parallel_jobs !== undefined
            ? opts.parallel_jobs
            : opts.parallelJobs !== undefined
              ? opts.parallelJobs
              : ui.getBatchParallelJobs?.() ?? null,
      });
      const report = await bridge.runMultiProteinBatchDocking(merged, {
        onProgress: (evt) => {
          if (evt?.matrix_id) activeMultiProteinMatrixId = evt.matrix_id;
          ui.setMultiProteinProgress?.(evt);
        },
      });
      activeMultiProteinReport = report;
      activeMultiProteinMatrixId = report.matrix_id;
      for (const t of report.targets || []) {
        if (t?.complex_id && t?.grid_box) {
          receptorGridBoxes.set(t.complex_id, {
            center: [...t.grid_box.center],
            size: [...t.grid_box.size],
            padding_angstrom: Number(t.grid_box.padding_angstrom ?? 4.0),
            box_mode:
              t.box_source === 'blind' || t.box_source === 'blind_fallback'
                ? 'blind'
                : t.box_source === 'custom'
                  ? 'custom'
                  : 'auto',
          });
        }
      }
      ui.setMultiProteinTargetBoxes?.(receptorGridBoxes);
      const bestHit = findBestMultiProteinCell(report);
      ui.setMultiProteinReport?.(
        report,
        bestHit ? `${bestHit.complexId}::${bestHit.ligandId}` : null
      );
      if (bestHit) {
        await selectMultiProteinCell(bestHit);
      }
      const autoOutCfg = opts.campaign?.output || opts.output || null;
      if (autoOutCfg?.enabled && (report.completed_pairs || 0) > 0) {
        await exportMultiProteinCampaignBundle({
          matrixId: report.matrix_id,
          report,
          output: autoOutCfg,
          campaign: opts.campaign || report.campaign_snapshot || null,
          pickFolderIfEmpty: false,
        });
      }
      return report;
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setMultiProteinBusy?.(false);
    }
  }

  async function cancelMultiProteinBatchDocking(matrixId = activeMultiProteinMatrixId) {
    try {
      return await bridge.cancelBatchDocking(matrixId);
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function exportMultiProteinResults(format = BatchExportFormat.Csv) {
    try {
      ui.clearError();
      if (!activeMultiProteinMatrixId) {
        throw new Error('No multi-protein matrix report available to export.');
      }
      const out = await bridge.exportMultiProteinResults(activeMultiProteinMatrixId, format);
      await downloadBinaryFile(out.filename, out.mimeType, out.bytes, {
        filterName: format === BatchExportFormat.Xlsx ? 'Excel Workbook' : 'CSV Spreadsheet',
        extensions: [format === BatchExportFormat.Xlsx ? 'xlsx' : 'csv'],
      });
      return out;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function exportMultiProteinCampaignBundle(opts = {}) {
    const matrixId = opts.matrixId || activeMultiProteinMatrixId;
    const report = opts.report || activeMultiProteinReport;
    if (!matrixId || !report) {
      throw new Error('No completed multi-protein campaign report available to export.');
    }
    const output = normalizeCampaignOutputConfig(
      opts.output || ui.getCampaignOutputConfig?.() || { enabled: true }
    );
    output.enabled = true;

    try {
      ui.clearError();
      if (opts.pickFolderIfEmpty && !output.output_dir) {
        const picked = await bridge.pickCampaignOutputDir();
        if (!picked) return null;
        output.output_dir = picked;
      }

      ui.setCampaignBundleStatus?.({
        text: 'Writing Top-1 PDB complexes, single SDF ligands, tables & scripts...',
        busy: true,
      });

      const bundleReport = await bridge.exportCampaignBundle({
        matrix_id: matrixId,
        output,
        campaign: opts.campaign || report.campaign_snapshot || null,
      });

      let extraFilesWritten = 0;
      const generatedMedia = new Map();
      const visualTargets = Array.isArray(bundleReport?.visual_targets)
        ? bundleReport.visual_targets
        : [];
      const want2d = Boolean(output.diagrams_2d_svg || output.diagrams_2d_png);
      const want3dMolstar = Boolean(output.renders_3d_molstar_png);
      const want3dStudio = Boolean(output.renders_3d_studio_png);
      const wantGlb = Boolean(output.export_glb);

      // 1) 2D pocket interaction diagrams (SVG & optional PNG)
      if (want2d && visualTargets.length > 0 && typeof bridge.getInteractionDiagram2d === 'function') {
        for (let i = 0; i < visualTargets.length; i += 1) {
          const vt = visualTargets[i];
          ui.setCampaignBundleStatus?.({
            text: `Rendering 2D interaction diagrams (${i + 1}/${visualTargets.length})...`,
            bundleDir: bundleReport.bundle_dir,
            busy: true,
          });
          try {
            const d2 = await bridge.getInteractionDiagram2d(vt.complex_id, {
              ligandId: vt.ligand_id,
              centeredCoords: vt.pose_coords_centered,
            });
            if (!d2) continue;
            const svg = renderInteractionDiagram2dSvg(d2, {
              themeId: output.diagram_2d_theme || 'nature-mineral',
              isExport: true,
              prefix: `kd2_${i}`,
            });
            const entryMedia = generatedMedia.get(vt.safe_stem) || {};
            if (output.diagrams_2d_svg && svg) {
              const svgBytes = new TextEncoder().encode(svg);
              const rel = `04_diagrams_2d/${vt.safe_stem}_2d.svg`;
              await bridge.writeCampaignBundleArtifact({
                bundle_dir: bundleReport.bundle_dir,
                rel_path: rel,
                category: 'diagram_2d_svg',
                content_base64: uint8ArrayToBase64(svgBytes),
              });
              entryMedia.diagramSvg = rel;
              extraFilesWritten += 1;
            }
            if (output.diagrams_2d_png && svg && typeof svgMarkupToPngBytes === 'function') {
              const pngBytes = await svgMarkupToPngBytes(svg, { scale: 2 });
              if (pngBytes?.length) {
                const rel = `04_diagrams_2d/${vt.safe_stem}_2d.png`;
                await bridge.writeCampaignBundleArtifact({
                  bundle_dir: bundleReport.bundle_dir,
                  rel_path: rel,
                  category: 'diagram_2d_png',
                  content_base64: uint8ArrayToBase64(pngBytes),
                });
                entryMedia.diagramPng = rel;
                extraFilesWritten += 1;
              }
            }
            generatedMedia.set(vt.safe_stem, entryMedia);
          } catch {
            // Continue packaging remaining targets cleanly
          }
        }
      }

      // 2) 3D visual snapshots (Mol* PNG, Studio Path-Traced PNG, 3D .glb)
      // Always renders each unique (protein, ligand) pair cleanly with Matte Clay surface cutaway,
      // contacting pocket sticks, H-bonds, and crisp contacting residue labels (restored in finally).
      if ((want3dMolstar || want3dStudio || wantGlb) && visualTargets.length > 0) {
        const prevTab = activeTab;
        const prevComplex = activeComplex;
        const prevAppearance = normalizeSceneAppearance(activeSceneAppearance);
        const prevLabelCfg = normalizeResidueLabelConfig(activeResidueLabelConfig);
        const prevGridVisible = Boolean(activeGridBox.visible);
        const prevMaxSamples = Number(engine?.maxSamples) || TARGET_SAMPLES;
        const wantClaySurface = output.renders_3d_clay_surface !== false;
        const sssPresetId = output.renders_3d_sss_preset || 'warm-beeswax';
        const wantContactLabels = output.renders_3d_contact_labels !== false;

        const waitFrames = (n = 3) =>
          new Promise((resolve) => {
            const step = (rem) => {
              if (rem <= 0) resolve();
              else requestAnimationFrame(() => step(rem - 1));
            };
            step(n);
          });

        const baseExportApp = wantClaySurface
          ? applySssSurfacePresetToAppearance(prevAppearance, sssPresetId, {
              applyVisibility: true,
              preserveLighting: false,
            })
          : mergeRepresentationsIntoAppearance(prevAppearance, {
              cartoon: true,
              surface: false,
              pocket: true,
              ligand: true,
              crystalLigand: false,
              hbonds: true,
              metals: true,
            });
        const exportAppearance = normalizeSceneAppearance({
          ...baseExportApp,
          ligandStyle: 'sticks',
          includeLabels: wantContactLabels,
          components: {
            ...baseExportApp.components,
            crystalLigand: { ...baseExportApp.components.crystalLigand, visible: false },
            pocket: { ...baseExportApp.components.pocket, visible: true },
            ligand: { ...baseExportApp.components.ligand, visible: true },
            hbonds: { ...baseExportApp.components.hbonds, visible: true },
          },
          viewOptics: wantClaySurface
            ? {
                ...normalizeViewOptics(baseExportApp.viewOptics),
                sliceMode: 'view-plane',
                sliceOffset: 0.5,
                sliceAffectAtoms: false,
                fogEnabled: false,
              }
            : normalizeViewOptics(baseExportApp.viewOptics),
        });

        try {
          activeGridBox.visible = false;
          if (wantContactLabels) {
            setResidueLabelConfig({
              scope: 'interacting',
              format: prevLabelCfg.format || 'title3_num',
              style: 'pill',
              fontSize: 13,
              color: '#16202e',
              showInStudio: true,
            });
          } else {
            setResidueLabelConfig({ scope: 'off', showInStudio: false });
          }

          for (let i = 0; i < visualTargets.length; i += 1) {
            const vt = visualTargets[i];
            ui.setCampaignBundleStatus?.({
              text: `Capturing 3D figures (${i + 1}/${visualTargets.length}): ${vt.complex_id} × ${vt.ligand_name}...`,
              bundleDir: bundleReport.bundle_dir,
              busy: true,
            });
            const entryMedia = generatedMedia.get(vt.safe_stem) || {};
            try {
              const targetReport = (report.targets || []).find(
                (t) => String(t?.complex_id || '').toUpperCase() === String(vt.complex_id).toUpperCase()
              );
              const ligandResult = (targetReport?.results || []).find(
                (r) => r?.ligand_id === vt.ligand_id
              );
              if (!targetReport || !ligandResult) continue;

              // Always switch to Analyze tab first so Mol* canvas is visible and docking GridBox is hidden
              if (activeTab !== 'analyze') {
                await switchTab('analyze');
              }
              await selectMultiProteinCell({
                matrixId,
                complexId: vt.complex_id,
                ligandId: vt.ligand_id,
                targetReport,
                ligandResult,
                report,
              });
              await updateSceneAppearance(exportAppearance);
              if (exportAppearance.components?.surface?.visible) {
                await refreshSurfaceMetrics({ force: true }).catch(() => null);
              }
              syncResidueLabels();

              if (molstarInitialized) {
                await molstar.setGridBox({
                  center: activeGridBox.center,
                  size: activeGridBox.size,
                  visible: false,
                });
                molstar.focusLigand?.({ durationMs: 0, extraRadius: 7.5 });
                await molstar.flushViewOpticsClip?.();
                await waitFrames(3);
                molstar._renderResidueLabels?.();
              }
              const focusedMolstarSnap = molstarInitialized
                ? molstar.getCameraSnapshot(activeLigandCentroid)
                : null;

              if (want3dMolstar && molstarInitialized && molstar.canvasEl) {
                const dataUrl =
                  molstar.exportPngDataUrl?.({
                    includeLabels: wantContactLabels,
                    backgroundHex: exportAppearance.backgroundHex || '#ffffff',
                  }) || molstar.canvasEl.toDataURL('image/png');
                if (dataUrl && dataUrl.includes(',')) {
                  const rel = `05_renders_3d/${vt.safe_stem}_molstar.png`;
                  await bridge.writeCampaignBundleArtifact({
                    bundle_dir: bundleReport.bundle_dir,
                    rel_path: rel,
                    category: 'render_3d_molstar',
                    content_base64: dataUrl.slice(dataUrl.indexOf(',') + 1),
                  });
                  entryMedia.molstarPng = rel;
                  extraFilesWritten += 1;
                }
              }

              if (want3dStudio || wantGlb) {
                // Force Studio to load THIS exact complex + ligand pose + Beige SSS Clay + AO Shadows
                hasSyncedCamera = false;
                studioLoadedPoseKey = null;
                studioAppliedAppearanceJson = '';
                engine.setMaxSamples?.(48);
                await switchTab('studio', { cameraSnapshot: focusedMolstarSnap });
                await ensureStudioReady({ cameraSnapshot: focusedMolstarSnap });
                if (exportAppearance.components?.surface?.visible) {
                  await refreshSurfaceMetrics({ force: false }).catch(() => null);
                }
                if (focusedMolstarSnap) {
                  const engCentroid = engine.getLigandCentroid?.();
                  const exactSnap =
                    molstarInitialized && Array.isArray(engCentroid)
                      ? molstar.getCameraSnapshot(engCentroid)
                      : focusedMolstarSnap;
                  await engine.applyCameraSnapshot(exactSnap || focusedMolstarSnap);
                }
                await engine.setViewOptics?.(exportAppearance.viewOptics, { replace: true });
                syncResidueLabels();

                // Wait for full path-trace convergence + Intel OIDN denoising so SSS clay is silky smooth
                const deadline = Date.now() + 24000;
                while (Date.now() < deadline) {
                  const st = engine.getState?.();
                  if (st?.complete && (!st?.useOidn || st?.oidnComplete || st?.oidnError)) break;
                  await new Promise((r) => setTimeout(r, 140));
                }
                await waitFrames(3);

                if (want3dStudio) {
                  const dataUrl = engine.exportPngDataUrl?.();
                  if (dataUrl && dataUrl.includes(',')) {
                    const rel = `05_renders_3d/${vt.safe_stem}_studio.png`;
                    await bridge.writeCampaignBundleArtifact({
                      bundle_dir: bundleReport.bundle_dir,
                      rel_path: rel,
                      category: 'render_3d_studio',
                      content_base64: dataUrl.slice(dataUrl.indexOf(',') + 1),
                    });
                    entryMedia.studioPng = rel;
                    extraFilesWritten += 1;
                  }
                }
                if (wantGlb && typeof engine.exportGlbBlob === 'function') {
                  const glbBlob = await engine.exportGlbBlob({ includeAllComponents: false });
                  const glbBytes = new Uint8Array(await glbBlob.arrayBuffer());
                  if (glbBytes.length > 0) {
                    const rel = `05_renders_3d/${vt.safe_stem}.glb`;
                    await bridge.writeCampaignBundleArtifact({
                      bundle_dir: bundleReport.bundle_dir,
                      rel_path: rel,
                      category: 'model_3d_glb',
                      content_base64: uint8ArrayToBase64(glbBytes),
                    });
                    entryMedia.glb = rel;
                    extraFilesWritten += 1;
                  }
                }
              }
            } catch {
              // Continue packaging remaining 3D targets
            }
            generatedMedia.set(vt.safe_stem, entryMedia);
          }
        } finally {
          engine.setMaxSamples?.(prevMaxSamples);
          activeGridBox.visible = prevGridVisible;
          setResidueLabelConfig(prevLabelCfg);
          await updateSceneAppearance(prevAppearance).catch(() => {});
          if (activeTab !== prevTab) {
            await switchTab(prevTab).catch(() => {});
          }
          const bestHit = findBestMultiProteinCell(report);
          if (bestHit && (activeComplex !== bestHit.complexId || activeBatchLigandId !== bestHit.ligandId)) {
            await selectMultiProteinCell({ ...bestHit, report }).catch(() => {});
          } else if (prevComplex && activeComplex !== prevComplex) {
            await selectComplex(prevComplex).catch(() => {});
          }
        }
      }

      // 3) Self-contained offline HTML report with selectivity table & 2D/3D gallery
      if (output.html_report) {
        const html = buildCampaignReportHtml({ report, bundleReport, generatedMedia });
        const htmlBytes = new TextEncoder().encode(html);
        await bridge.writeCampaignBundleArtifact({
          bundle_dir: bundleReport.bundle_dir,
          rel_path: '00_summary/REPORT.html',
          category: 'html_report',
          content_base64: uint8ArrayToBase64(htmlBytes),
        });
        extraFilesWritten += 1;
      }

      const totalCount = (bundleReport.total_files || 0) + extraFilesWritten;
      ui.setCampaignBundleStatus?.({
        text: `✓ Output folder saved (${totalCount} files)`,
        bundleDir: bundleReport.bundle_dir,
        busy: false,
        kind: 'ok',
      });
      return { ...bundleReport, total_files: totalCount };
    } catch (err) {
      ui.setCampaignBundleStatus?.({
        text: `Output export failed: ${err?.message || String(err)}`,
        busy: false,
        kind: 'err',
      });
      reportError(err);
      throw err;
    }
  }

  const affinityController = createAffinityController({
    bridge,
    getComplexId: () => activeComplex,
    getDockingConfig: () => ui.getDockingConfig(),
    getDockingResult: () => activeDockingResult,
    getBatchId: () => activeBatchId,
    getActiveLigandId: () => activeBatchLigandId,
  });

  async function runApexRescore(opts = {}) {
    const rev = rescoreGuard.next();
    const capturedRunId = activeDockingResult?.run_id ?? null;
    const capturedLigId = activeBatchLigandId;
    const fromTab5 = Boolean(opts?.fromTab5);
    let failed = false;
    let errorMessage = '';
    try {
      ui.clearError();
      ui.setRescoreBusy?.(true);
      if (fromTab5) {
        ui.setTab5Busy?.(true, 'Starting Boltz-2 GPU Rescore...', { action: 'rescore_active' });
      }
      const report = await affinityController.runApexRescore(opts, {
        onProgress: (evt) => {
          if (fromTab5 && rescoreGuard.isCurrent(rev)) {
            ui.setTab5Progress?.(evt);
          }
        },
      });
      if (
        report?.updated_run &&
        rescoreGuard.isCurrent(rev) &&
        activeDockingResult?.run_id === capturedRunId
      ) {
        await applyCompletedDockingResult(report.updated_run, {
          dockedLigIdOverride: capturedLigId,
        });
      }
      return report;
    } catch (err) {
      failed = true;
      errorMessage = err?.message || String(err);
      if (rescoreGuard.isCurrent(rev)) reportError(err);
      throw err;
    } finally {
      if (rescoreGuard.isCurrent(rev)) {
        ui.setRescoreBusy?.(false);
        if (fromTab5) {
          ui.setTab5Busy?.(false, '', failed ? { failed: true, errorMessage } : {});
        }
      }
    }
  }

  async function runBatchRescoreTop(opts = {}) {
    try {
      ui.clearError();
      ui.setBatchBusy(true);
      const report = await affinityController.runBatchRescoreTop(opts, {
        onProgress: (evt) => {
          if (evt?.batch_id) activeBatchId = evt.batch_id;
          ui.setBatchProgress(evt);
        },
      });
      if (report) {
        activeBatchReport = report;
        activeBatchId = report.batch_id;
        ui.setBatchReport(report);
        const topResult =
          report.results?.find((r) => r.status === 'completed' && r.poses?.length > 0) ||
          report.results?.[0] ||
          null;
        if (topResult) {
          await selectBatchLigand(topResult);
        }
      }
      return report;
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setBatchBusy(false);
    }
  }

  async function comparePoses(opts = {}) {
    try {
      ui.clearError();
      const rev = poseCompareGuard.next();
      ui.setPoseComparisonBusy?.(true);
      const report = await affinityController.comparePoses(opts);
      if (!poseCompareGuard.isCurrent(rev)) return activePoseComparisonReport;
      activePoseComparisonReport = report || null;
      ui.setPoseComparisonReport?.(activePoseComparisonReport);
      return activePoseComparisonReport;
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setPoseComparisonBusy?.(false);
    }
  }

  async function runTab5ApexPlus(opts = {}) {
    let failed = false;
    let errorMessage = '';
    try {
      ui.clearError();
      const pipeline = opts.pipeline === 'dock_native' ? 'dock_native' : 'dock';
      const profile = pipeline === 'dock_native' ? 'apex' : opts.profile || 'apex_plus';
      const startLabel =
        pipeline === 'dock_native'
          ? 'Starting KITE3 Native + Affinity...'
          : `Starting ${profile} + Affinity...`;
      ui.setTab5Busy?.(true, startLabel, { action: 'apex' });
      const aff = opts.affinity || ui.getTab5AffinityConfig?.() || { enabled: true };
      if (opts.scope === 'batch') {
        return await runBatchDocking({
          pipeline,
          profile,
          affinity: { ...aff, enabled: true },
        });
      }
      return await runDocking({
        pipeline,
        profile,
        affinity: { ...aff, enabled: true },
      });
    } catch (err) {
      failed = true;
      errorMessage = err?.message || String(err);
      reportError(err);
      throw err;
    } finally {
      ui.setTab5Busy?.(false, '', failed ? { failed: true, errorMessage } : {});
    }
  }

  async function runTab5UniversalScoreBatch(opts = {}) {
    let failed = false;
    let errorMessage = '';
    try {
      ui.clearError();
      ui.setTab5Busy?.(true, 'Starting Score Batch...', { action: 'universal' });
      const report = await affinityController.runUniversalScoreBatch(opts, {
        onProgress: (evt) => ui.setTab5Progress?.(evt),
      });
      ui.setTab5UniversalBatchReport?.(report);
      return report;
    } catch (err) {
      failed = true;
      errorMessage = err?.message || String(err);
      reportError(err);
      throw err;
    } finally {
      ui.setTab5Busy?.(false, '', failed ? { failed: true, errorMessage } : {});
    }
  }

  async function runTab5Kite2Diffusion(opts = {}) {
    let failed = false;
    let errorMessage = '';
    try {
      ui.clearError();
      ui.setTab5Busy?.(true, 'Starting kite2 Diffusion...', { action: 'kite2' });
      const baseSpec = ui.getDockingSpec();
      const report = await affinityController.runApexSupport(
        {
          ...opts,
          grid_box: opts.grid_box || baseSpec.grid_box || activeGridBox,
          prep: baseSpec.prep,
        },
        {
          onProgress: (evt) => ui.setTab5Progress?.(evt),
        }
      );
      if (report?.updated_run) {
        await applyCompletedDockingResult(report.updated_run);
      }
      ui.setTab5ApexSupportReport?.(report);
      return report;
    } catch (err) {
      failed = true;
      errorMessage = err?.message || String(err);
      reportError(err);
      throw err;
    } finally {
      ui.setTab5Busy?.(false, '', failed ? { failed: true, errorMessage } : {});
    }
  }

  async function runTab5ExternalDocker(opts = {}) {
    let failed = false;
    let errorMessage = '';
    try {
      ui.clearError();
      ui.setTab5Busy?.(true, 'Starting External Docker...', { action: 'docker' });
      const baseSpec = ui.getDockingSpec();
      const report = await affinityController.runExternalDockerAffinity(
        {
          ...opts,
          grid_box: opts.grid_box || baseSpec.grid_box || activeGridBox,
          prep: baseSpec.prep,
        },
        {
          onProgress: (evt) => ui.setTab5Progress?.(evt),
        }
      );
      if (report?.updated_run) {
        await applyCompletedDockingResult(report.updated_run);
      }
      return report;
    } catch (err) {
      failed = true;
      errorMessage = err?.message || String(err);
      reportError(err);
      throw err;
    } finally {
      ui.setTab5Busy?.(false, '', failed ? { failed: true, errorMessage } : {});
    }
  }

  async function evaluateTab5Benchmark(opts = {}) {
    let failed = false;
    let errorMessage = '';
    try {
      ui.clearError();
      ui.setTab5Busy?.(true, 'Evaluating benchmark stats...', { action: 'validate' });
      const report = await affinityController.evaluateAffinityBenchmark(opts);
      ui.setTab5ValidationReport?.(report);
      return report;
    } catch (err) {
      failed = true;
      errorMessage = err?.message || String(err);
      reportError(err);
      throw err;
    } finally {
      ui.setTab5Busy?.(false, '', failed ? { failed: true, errorMessage } : {});
    }
  }

  async function focusTab5TelemetryTarget(target) {
    if (!target) return null;
    try {
      if (target.ligand_id && activeBatchReport?.results?.length) {
        const row = activeBatchReport.results.find(
          (r) =>
            r.ligand_id === target.ligand_id ||
            (target.compound_id &&
              String(r.ligand_name || '').toLowerCase() ===
                String(target.compound_id).toLowerCase())
        );
        if (row) {
          await selectBatchLigand(row);
          if (target.pose_id != null && Number(target.pose_id) !== Number(activePose?.pose_id)) {
            await selectPose(Number(target.pose_id)).catch(() => null);
          }
          focusLigand();
          return row;
        }
      }
      if (
        target.pose_id != null &&
        activeDockingResult?.poses?.some((p) => Number(p.pose_id) === Number(target.pose_id))
      ) {
        await selectPose(Number(target.pose_id));
        focusLigand();
      }
      return null;
    } catch (err) {
      reportError(err);
      return null;
    }
  }

  async function selectPose(poseId) {
    try {
      ui.clearError();
      if (!activeDockingResult?.poses?.length) {
        throw new Error('No docking poses available; run docking first.');
      }
      const pose = activeDockingResult.poses.find((p) => p.pose_id === Number(poseId));
      if (!pose) {
        throw new Error(`Pose #${poseId} not found`);
      }
      activePose = pose;
      ui.setSelectedPoseId(pose.pose_id);

      const overlayOpts = getPoseOverlayOptions(pose, activeDockingResult);
      if (molstarInitialized) {
        await molstar.applyPoseCoords(
          pose.coords_centered,
          activeLigandCentroid,
          activeBatchLigandTopology,
          overlayOpts
        );
        if (activeSceneAppearance.ligandStyle === 'surface') {
          void refreshLigandSurfaceMesh();
        }
      }
      const analyzeCrystal =
        activeAnalyzeLigandTarget === 'crystal' && isRedockingPose(pose, activeDockingResult);
      const analyzeCoords = analyzeCrystal ? null : pose.coords_centered;
      const analyzeLigId = analyzeCrystal ? null : activeBatchLigandId;
      const [interactions] = await Promise.all([
        refreshInteractions(analyzeCoords, analyzeLigId),
        refreshSequence(analyzeCoords, analyzeLigId).catch(() => null),
        refreshDiagram2d(analyzeCoords, analyzeLigId).catch(() => null),
      ]);

      if (studioInitialized && activeTab === 'studio') {
        await engine.setLigandPoseStatic(pose.coords_centered, pose.affinity_kcal, {
          runId: activeDockingResult.run_id,
          poseId: pose.pose_id,
          ligandId: activeBatchLigandId,
          checksumOk: true,
          ligandTopology: activeBatchLigandTopology,
          isRedock: overlayOpts.isRedock,
          showCrystalReference: overlayOpts.showCrystalReference,
          crystalRmsd: overlayOpts.crystalRmsd,
        });
        studioLoadedPoseKey = `${activeDockingResult.run_id}:${activeBatchLigandId ?? 'native'}:${pose.pose_id}:${overlayOpts.isRedock ? 1 : 0}`;
      } else {
        studioLoadedPoseKey = null;
      }

      syncResidueLabels();
      updateMolstarPill();
      notifyBlenderStudioStale();
      bumpUiRevision();
      return { pose, interactions };
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  function resolveEffectiveLigandColor(appearance = activeSceneAppearance) {
    return String(appearance?.components?.ligand?.color || '#d97706').trim().toLowerCase();
  }

  async function refreshLigandSurfaceMesh() {
    if (!molstarInitialized || !activeComplex) return false;
    const wantsSurface =
      activeSceneAppearance?.ligandStyle === 'surface' &&
      activeSceneAppearance?.components?.ligand?.visible !== false;
    if (!wantsSurface) {
      ligandSurfaceReqSeq += 1;
      await molstar.clearLigandSurfaceMesh?.();
      return false;
    }
    const ligSurfMode = activeSceneAppearance.ligandSurfaceMode === 'vdw' ? 'vdw' : 'ses';
    const colorMode =
      activeSceneAppearance.components?.ligand?.colorMode === 'uniform'
        ? 'uniform'
        : (activeSceneAppearance.ligandSurfaceColorMode || 'polarity');
    const uniformColor = resolveEffectiveLigandColor(activeSceneAppearance);
    const opacity = Math.min(
      Number(activeSceneAppearance.components?.ligand?.opacity ?? 1.0),
      Number(activeSceneAppearance.ligandSurfaceOpacity ?? 1.0)
    );
    const vo = normalizeViewOptics(activeSceneAppearance?.viewOptics);
    let ligSliceNormal = [0, 0, 1];
    if (vo.sliceMode === 'plane-x') ligSliceNormal = [1, 0, 0];
    else if (vo.sliceMode === 'plane-y') ligSliceNormal = [0, 1, 0];
    else if (vo.sliceMode === 'view-plane' || vo.sliceMode === 'view-slab' || vo.sliceMode === 'pocket-sphere') {
      const snap = molstar.getCameraSnapshot?.(activeLigandCentroid);
      if (snap?.position && snap?.target) {
        const fx = snap.target[0] - snap.position[0];
        const fy = snap.target[1] - snap.position[1];
        const fz = snap.target[2] - snap.position[2];
        const len = Math.hypot(fx, fy, fz) || 1;
        ligSliceNormal = [-fx / len, -fy / len, -fz / len];
      }
    }
    const ligRustSliceMode = vo.sliceMode === 'none'
      ? null
      : vo.sliceMode === 'view-slab'
        ? 'slab'
        : vo.sliceMode === 'pocket-sphere'
          ? 'sphere'
          : 'plane';
    const poseKey = activePose
      ? `${activeDockingResult?.run_id ?? 0}:${activePose.pose_id}:${activePose.coords_centered?.length || 0}`
      : 'crystal';
    const sliceKey = vo.sliceMode !== 'none'
      ? `|sl:${vo.sliceMode}:${vo.sliceOffset}:${vo.sliceThickness}:${vo.sliceInvert ? 1 : 0}`
      : '';
    const key = `${activeComplex}|${ligSurfMode}|${activeBatchLigandId || 'native'}|${poseKey}${sliceKey}`;

    if (cachedLigandMeshChunk && cachedLigandMeshKey === key) {
      return await molstar.setLigandSurfaceMesh?.(cachedLigandMeshChunk, {
        centroid: activeLigandCentroid,
        colorMode,
        uniformColor,
        opacity,
      });
    }
    if (typeof bridge.computeMolecularSurface !== 'function') {
      return false;
    }
    const seq = ++ligandSurfaceReqSeq;
    try {
      const chunk = await bridge.computeMolecularSurface({
        complex_id: activeComplex,
        scope: 'ligand',
        mode: ligSurfMode,
        probe_radius: ligSurfMode === 'vdw' ? 0.0 : 1.4,
        resolution: 0.22,
        carve_mode: 'none',
        centered_ligand_coords: activePose?.coords_centered || activePose?.centered_coords || null,
        ligand_id: activeBatchLigandId || null,
        smooth_passes: 6,
        slice_mode: ligRustSliceMode,
        slice_normal: ligRustSliceMode ? ligSliceNormal : null,
        slice_center: [0, 0, 0],
        slice_offset: vo.sliceOffset,
        slice_thickness: vo.sliceThickness,
        slice_invert: Boolean(vo.sliceInvert),
      });
      if (seq !== ligandSurfaceReqSeq || !chunk?.positions?.length || !chunk?.indices?.length) {
        return false;
      }
      cachedLigandMeshKey = key;
      cachedLigandMeshChunk = chunk;
      return await molstar.setLigandSurfaceMesh?.(chunk, {
        centroid: activeLigandCentroid,
        colorMode,
        uniformColor,
        opacity,
      });
    } catch (err) {
      console.warn('[KiteStudio] refreshLigandSurfaceMesh failed:', err);
      return false;
    }
  }

  async function updateSceneAppearance(
    nextAppearance,
    { syncMolstar = true, syncStudio = true, fromAutoRedock = false } = {}
  ) {
    try {
      ui.clearError?.();
      const normalized = normalizeSceneAppearance(nextAppearance);
      if (!fromAutoRedock && normalized.ligandStyle !== activeSceneAppearance.ligandStyle) {
        ligandStyleManuallyChosen = true;
        ligandStyleAutoRedock = false;
      }
      if (
        !fromAutoRedock &&
        String(normalized.components?.ligand?.color || '').toLowerCase() !==
          String(activeSceneAppearance.components?.ligand?.color || '').toLowerCase()
      ) {
        ligandColorManuallyChosen = true;
        ligandColorAutoRedock = false;
      }
      const prevOverlay = showCrystalOverlay;
      showCrystalOverlay = Boolean(normalized.components?.crystalLigand?.visible ?? true);
      activeSceneAppearance = normalized;
      activePreset = activeSceneAppearance.presetId;
      if (activeSceneAppearance.presetId === 'active-scene') {
        lastActiveSceneAppearance = normalizeSceneAppearance(activeSceneAppearance);
      }
      ui.setCrystalOverlayVisible?.(showCrystalOverlay);
      ui.setSceneAppearance(activeSceneAppearance);
      if (syncMolstar && molstarInitialized) {
        if (typeof molstar.applySceneAppearance === 'function') {
          await molstar.applySceneAppearance(activeSceneAppearance);
        } else {
          await molstar.setRepresentations?.(extractRepresentationsFromAppearance(activeSceneAppearance));
        }
        if (prevOverlay !== showCrystalOverlay && activePose) {
          const overlayOpts = getPoseOverlayOptions(activePose, activeDockingResult);
          await molstar.setShowCrystalReference?.(overlayOpts.showCrystalReference);
        }
        void refreshLigandSurfaceMesh();
      }
      if (syncStudio && studioInitialized) {
        const targetJson = JSON.stringify(activeSceneAppearance);
        if (studioAppliedAppearanceJson !== targetJson) {
          await engine.setSceneAppearance?.(activeSceneAppearance, { resetCamera: false });
          studioAppliedAppearanceJson = targetJson;
        }
      }
      syncResidueLabels();
      if (activeSceneAppearance.components?.surface?.visible) {
        void refreshSurfaceMetrics();
      }
      notifyBlenderStudioStale();
      refreshSideViewProfiles();
    } catch (err) {
      reportError(err);
    }
    return activeSceneAppearance;
  }

  function refreshSideViewProfiles(pane = 'all') {
    if ((pane === 'molstar' || pane === 'all') && molstarInitialized && typeof molstar.getSideViewDepthProfile === 'function') {
      ui.setSideViewProfile?.(molstar.getSideViewDepthProfile(), 'molstar');
    }
    if ((pane === 'studio' || pane === 'all') && studioInitialized && typeof engine.getSideViewDepthProfile === 'function') {
      ui.setSideViewProfile?.(engine.getSideViewDepthProfile(), 'studio');
    }
  }

  async function applyViewOptics(patchOrFull, { replace = false, fromEngine = null } = {}) {
    try {
      const prevVo = normalizeViewOptics(activeSceneAppearance?.viewOptics);
      const nextVo = normalizeViewOptics(
        replace ? patchOrFull : { ...prevVo, ...(patchOrFull || {}) }
      );
      activeSceneAppearance = normalizeSceneAppearance({
        ...activeSceneAppearance,
        viewOptics: nextVo,
      });
      if (activeSceneAppearance.presetId === 'active-scene') {
        lastActiveSceneAppearance = normalizeSceneAppearance(activeSceneAppearance);
      }
      ui.setViewOptics?.(nextVo);

      const sliceChanged =
        prevVo.sliceMode !== nextVo.sliceMode ||
        Math.abs(prevVo.sliceOffset - nextVo.sliceOffset) > 1e-4 ||
        Math.abs(prevVo.sliceThickness - nextVo.sliceThickness) > 1e-4 ||
        prevVo.sliceInvert !== nextVo.sliceInvert ||
        prevVo.sliceAffectAtoms !== nextVo.sliceAffectAtoms;

      if (fromEngine !== 'molstar' && molstarInitialized && typeof molstar.setViewOptics === 'function') {
        await molstar.setViewOptics(nextVo, { replace: true });
      }
      if (molstarInitialized && sliceChanged && activeSceneAppearance?.ligandStyle === 'surface') {
        void refreshLigandSurfaceMesh();
      }
      if (fromEngine !== 'studio' && studioInitialized && typeof engine.setViewOptics === 'function') {
        await engine.setViewOptics(nextVo, { replace: true });
        studioAppliedAppearanceJson = JSON.stringify(activeSceneAppearance);
      }

      refreshSideViewProfiles();

      if (blenderStudioOpened && !isWebEdition) {
        if (sliceChanged) {
          notifyBlenderStudioStale();
        } else {
          void bridge
            .updateBlenderRenderWindow({
              type: 'view_optics_sync',
              view_optics: nextVo,
              appearance: normalizeSceneAppearance(activeSceneAppearance),
            })
            .catch(() => {});
        }
      }

      if (!aiBridgeRelaySuppress) {
        uiRevision += 1;
        pushAiUiState();
      }
      return nextVo;
    } catch (err) {
      reportError(err);
      return normalizeViewOptics(activeSceneAppearance?.viewOptics);
    }
  }

  async function autoFitPocketSlab() {
    let patch = null;
    if (activeTab === 'studio' && studioInitialized && typeof engine.computeAutoPocketSlab === 'function') {
      patch = engine.computeAutoPocketSlab();
    } else if (molstarInitialized && typeof molstar.computeAutoPocketSlab === 'function') {
      patch = molstar.computeAutoPocketSlab();
    } else if (studioInitialized && typeof engine.computeAutoPocketSlab === 'function') {
      patch = engine.computeAutoPocketSlab();
    }
    if (!patch) {
      patch = {
        slabEnabled: true,
        slabNearOffset: -10.0,
        slabFarOffset: 10.0,
        focusOffset: 0.0,
        fogClearHalfWidth: 7.0,
      };
    }
    return applyViewOptics(patch);
  }

  async function applyViewShortcut(shortcutId) {
    const reps = VIEW_SHORTCUTS[shortcutId];
    if (!reps) return activeSceneAppearance;
    activeSceneAppearance = mergeRepresentationsIntoAppearance(activeSceneAppearance, reps);
    if (activeSceneAppearance.presetId === 'active-scene') {
      lastActiveSceneAppearance = normalizeSceneAppearance(activeSceneAppearance);
    }
    ui.setSceneAppearance(activeSceneAppearance);
    if (molstarInitialized) {
      molstar.setRepresentations?.(reps);
      void refreshLigandSurfaceMesh();
    }
    if (studioInitialized) {
      await engine.setSceneAppearance?.(activeSceneAppearance, { resetCamera: false });
      studioAppliedAppearanceJson = JSON.stringify(activeSceneAppearance);
    }
    syncResidueLabels();
    if (activeSceneAppearance.components?.surface?.visible) {
      void refreshSurfaceMetrics();
    }
    return activeSceneAppearance;
  }

  async function setRepresentations(reps) {
    const merged = mergeRepresentationsIntoAppearance(activeSceneAppearance, reps);
    await updateSceneAppearance(merged);
    return extractRepresentationsFromAppearance(activeSceneAppearance);
  }

  function focusLigand() {
    if (molstarInitialized) {
      return molstar.focusLigand();
    }
    return false;
  }

  function focusResidue(chain, resSeq) {
    if (molstarInitialized) {
      return molstar.focusResidue(chain, Number(resSeq));
    }
    return false;
  }

  function focusSequenceResidue(chain, resSeq) {
    const seqNum = Number(resSeq);
    ui.setActiveSequenceResidue(chain, seqNum, { hovered: false });
    activeSelectedResidues = ui.getSelectedResidues?.() || [];
    if (molstarInitialized) {
      molstar.setSelectedResidues?.(activeSelectedResidues);
    }
    return focusResidue(chain, seqNum);
  }

  async function syncFromMolstar() {
    try {
      ui.clearError();
      await ensureStudioReady();
      if (!molstarInitialized) {
        ui.setStudioSyncStatus('Mol* not loaded', 'warn');
        return null;
      }
      const centroid = engine.getLigandCentroid?.() || activeLigandCentroid;
      const snap = molstar.getCameraSnapshot(centroid);
      if (!snap) {
        ui.setStudioSyncStatus('Camera unavailable', 'warn');
        return null;
      }
      const applied = await engine.applyCameraSnapshot(snap);
      await engine.setViewOptics?.(activeSceneAppearance.viewOptics, { replace: true });
      hasSyncedCamera = true;
      syncResidueLabels();
      refreshSideViewProfiles('studio');
      ui.setStudioSyncStatus('Synced from Mol*', 'ok');
      return applied;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function levelStudioCamera() {
    try {
      ui.clearError();
      await ensureStudioReady();
      const snapped = engine.levelCamera?.({ durationMs: 250 }) || null;
      syncResidueLabels();
      return snapped;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function sendToStudio() {
    try {
      ui.clearError();
      let snap = null;
      if (molstarInitialized) {
        snap = molstar.getCameraSnapshot(activeLigandCentroid);
      }
      activeTab = 'studio';
      ui.setActiveTab('studio');
      await ensureStudioReady({ cameraSnapshot: snap });

      if (snap) {
        // Re-derive with engine's exact centroid if available for 0.0000 alignment
        const engCentroid = engine.getLigandCentroid?.();
        const syncedSnap =
          molstarInitialized && Array.isArray(engCentroid)
            ? molstar.getCameraSnapshot(engCentroid)
            : snap;
        await engine.applyCameraSnapshot(syncedSnap || snap);
        await engine.setViewOptics?.(activeSceneAppearance.viewOptics, { replace: true });
        hasSyncedCamera = true;
        syncResidueLabels();
        refreshSideViewProfiles('studio');
        ui.setStudioSyncStatus('Synced from Mol*', 'ok');
        return { camera: syncedSnap || snap, poseId: activePose?.pose_id ?? null };
      }
      syncResidueLabels();
      return { camera: engine.getCameraSnapshot(), poseId: activePose?.pose_id ?? null };
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function openStudioInBrowser() {
    try {
      ui.clearError();
      let cameraSnapshot = null;
      if (studioInitialized && typeof engine.getCameraSnapshot === 'function') {
        cameraSnapshot = engine.getCameraSnapshot();
      } else if (molstarInitialized) {
        cameraSnapshot = molstar.getCameraSnapshot(activeLigandCentroid);
      }
      const handoff = {
        complexId: activeComplex,
        presetId: activePreset,
        sceneAppearance: normalizeSceneAppearance(activeSceneAppearance),
        cameraSnapshot,
        residueLabelConfig: {
          ...activeResidueLabelConfig,
          pinnedKeys: [...activeResidueLabelConfig.pinnedKeys],
        },
        measurements: [...activeMeasurements],
        pose: activePose
          ? {
              coords_centered: activePose.coords_centered,
              affinity_kcal: activePose.affinity_kcal,
              run_id: activeDockingResult?.run_id ?? 0,
              pose_id: activePose.pose_id,
              ligand_id: activeBatchLigandId ?? null,
            }
          : null,
      };
      const info = await bridge.openStudioInBrowser(handoff);
      if (info) {
        ui.setBrowserStudioLaunch?.(info);
      }
      return info;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  function saveBlenderPathPreference(pathStr) {
    try {
      const storage = globalThis.localStorage;
      if (!storage) return;
      const trimmed = typeof pathStr === 'string' ? pathStr.trim() : '';
      if (trimmed) storage.setItem('kite_studio.blender_bin_path', trimmed);
      else storage.removeItem('kite_studio.blender_bin_path');
    } catch (_) {}
  }

  async function refreshBlenderCapabilities(overridePath = null) {
    if (isWebEdition) return null;
    try {
      const targetPath =
        overridePath !== null && overridePath !== undefined
          ? overridePath
          : ui.getBlenderConfig?.().blender_bin_path || null;
      const caps = await bridge.getBlenderCapabilities(targetPath || null);
      activeBlenderCapabilities = caps;
      ui.setBlenderCapabilities?.(caps);
      return caps;
    } catch (_) {
      return null;
    }
  }

  async function browseBlenderBinary() {
    try {
      ui.clearError();
      const picked = await bridge.pickBinaryFile('blender');
      if (typeof picked === 'string' && picked.trim().length > 0) {
        const clean = picked.trim();
        saveBlenderPathPreference(clean);
        ui.setBlenderConfig?.({ blender_bin_path: clean });
        await refreshBlenderCapabilities(clean);
        return clean;
      }
      return null;
    } catch (err) {
      reportError(err);
      return null;
    }
  }

  async function openBlenderResultWindow() {
    return openBlenderStudio();
  }

  function currentPoseLabel() {
    return activePose ? `Pose #${activePose.pose_id}` : 'Crystal Pose';
  }

  function buildBlenderGeometryKey() {
    return [
      activeComplex || '',
      activeDockingResult?.run_id ?? 0,
      activeBatchLigandId ?? 'native',
      activePose?.pose_id ?? 0,
      activeSceneAppearance?.ligandStyle || 'ball-and-stick',
      activeSceneAppearance?.crystalLigandStyle || 'sticks',
      activeSceneAppearance?.ligandSurfaceMode || 'ses',
      activeSceneAppearance?.surfaceMode || 'ses',
      activeSceneAppearance?.surfaceQuality || 'high',
      activeSceneAppearance?.surfaceSmoothness ?? 6,
      activeSceneAppearance?.surfaceProbeRadius ?? 1.4,
      activeSceneAppearance?.viewOptics?.sliceMode || 'none',
      activeSceneAppearance?.viewOptics?.sliceOffset ?? 0,
      activeSceneAppearance?.viewOptics?.sliceThickness ?? 14,
      activeSceneAppearance?.viewOptics?.sliceInvert ? 1 : 0,
      activeSceneAppearance?.viewOptics?.sliceAffectAtoms ? 1 : 0,
    ].join('|');
  }

  function notifyBlenderStudioStale() {
    if (!blenderStudioOpened || isWebEdition) return;
    blenderSceneRev += 1;
    void bridge
      .updateBlenderRenderWindow({
        type: 'scene_stale',
        complex_id: activeComplex,
        pose_label: currentPoseLabel(),
        scene_rev: blenderSceneRev,
        geometry_key: buildBlenderGeometryKey(),
        appearance: normalizeSceneAppearance(activeSceneAppearance),
        view_optics: normalizeViewOptics(activeSceneAppearance?.viewOptics),
      })
      .catch(() => {});
  }

  async function stageCurrentSceneForMiniStudio() {
    await ensureStudioReady();
    if (typeof engine.exportGlbBlob !== 'function') {
      throw new Error('StudioEngine is not initialized for Blender export.');
    }
    const glbBlob = await engine.exportGlbBlob({ includeAllComponents: true });
    const glbBytes = new Uint8Array(await glbBlob.arrayBuffer());
    const staged = await bridge.stageBlenderScene(glbBytes);
    blenderSceneRev += 1;
    const centroid = studioInitialized
      ? (engine.getLigandCentroid?.() || activeLigandCentroid)
      : activeLigandCentroid;
    const camSnap =
      (studioInitialized && typeof engine.getCameraSnapshot === 'function'
        ? engine.getCameraSnapshot()
        : null) ||
      (molstarInitialized ? molstar.getCameraSnapshot(centroid) : null);
    const cfg = ui.getBlenderConfig ? ui.getBlenderConfig() : {};
    return {
      stage_id: staged.stage_id,
      scene_rev: blenderSceneRev,
      geometry_key: buildBlenderGeometryKey(),
      complex_id: activeComplex,
      pose_label: currentPoseLabel(),
      camera: camSnap,
      appearance: normalizeSceneAppearance(activeSceneAppearance),
      view_optics: normalizeViewOptics(activeSceneAppearance?.viewOptics),
      blender_bin_path: cfg.blender_bin_path || activeBlenderCapabilities?.resolved_path || null,
      capabilities: activeBlenderCapabilities,
    };
  }

  function uint8ArrayToBase64(bytes) {
    let bin = '';
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
    }
    return btoa(bin);
  }

  async function renderBlenderGalleryShot(stageId, spec = {}) {
    if (!stageId) throw new Error('renderBlenderGalleryShot requires stageId');
    const lookRecipe = spec.lookRecipe || {};
    const world = lookRecipe.world || {};
    const lighting = lookRecipe.lighting || {};
    const bgSpec = spec.bgSpec || {
      mode: world.bg_mode || 'white',
      colorHex: world.bg_color_hex || '#ffffff',
      gradientTopHex: world.bg_top_hex || '#1d283a',
      gradientBottomHex: world.bg_bottom_hex || '#0c111b',
    };
    const baseCamSnap =
      spec.cameraSnapshot ||
      (studioInitialized && typeof engine.getCameraSnapshot === 'function'
        ? engine.getCameraSnapshot()
        : null) ||
      { position: [0, 0, 56], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 36 };
    const projection = String(spec.projection || 'perspective').toLowerCase();
    const isOrtho = projection === 'orthographic';
    const baseFov = Number(baseCamSnap.fovDeg ?? baseCamSnap.fov_deg ?? 36);
    const targetFov = Number(spec.fovDeg ?? lookRecipe.camera?.fov_deg ?? baseFov);
    let camPos = [...(baseCamSnap.position || [0, 0, 56])];
    const camTarget = [...(baseCamSnap.target || [0, 0, 0])];
    if (!isOrtho && Math.abs(targetFov - baseFov) > 0.25 && targetFov >= 5 && targetFov <= 120) {
      const scaleDist = Math.tan((baseFov * Math.PI) / 360) / Math.tan((targetFov * Math.PI) / 360);
      camPos = [
        camTarget[0] + (camPos[0] - camTarget[0]) * scaleDist,
        camTarget[1] + (camPos[1] - camTarget[1]) * scaleDist,
        camTarget[2] + (camPos[2] - camTarget[2]) * scaleDist,
      ];
    }
    const camSnap = {
      ...baseCamSnap,
      position: camPos,
      target: camTarget,
      fovDeg: targetFov,
    };
    const camBasis = computeBasisFromSnapshot({
      position: camSnap.position,
      target: camSnap.target,
      up: camSnap.up,
    });
    const lightBasis = lighting.pinned_to_world
      ? { right: [1, 0, 0], up: [0, 1, 0], forward: [0, 0, 1], target: camSnap.target }
      : {
          right: [camBasis.right.x, camBasis.right.y, camBasis.right.z],
          up: [camBasis.up.x, camBasis.up.y, camBasis.up.z],
          forward: [camBasis.forward.x, camBasis.forward.y, camBasis.forward.z],
          target: camSnap.target,
        };
    const sceneRadius = Number(spec.sceneRadius || 28);
    const lights = computeStudioLightsFromRecipe(lighting, lightBasis, sceneRadius);
    const bgHex =
      bgSpec.mode === 'radial'
        ? bgSpec.centerHex || bgSpec.gradientTopHex || '#161b26'
        : bgSpec.mode === 'gradient'
          ? bgSpec.gradientTopHex || '#1d283a'
          : bgSpec.mode === 'solid'
            ? bgSpec.colorHex || '#faf7f2'
            : '#ffffff';
    const dofBlur = Number(spec.dofBlur || 0);
    const explicitFstop = spec.dofFstop ?? lookRecipe.camera?.dof_fstop ?? null;
    const dofFocusPoint = spec.dofFocusPoint ?? lookRecipe.camera?.dof_focus_point ?? [0, 0, 0];
    const width = Math.max(128, Math.round(Number(spec.width || 1440)));
    const height = Math.max(128, Math.round(Number(spec.height || 1080)));
    const samples = Math.max(1, Math.round(Number(spec.samples || 192)));
    const dpi = Math.max(72, Math.round(Number(spec.dpi || 300)));

    const hdriPreset = String(lighting.hdri_preset || 'none').toLowerCase().trim();
    const showHdriBg =
      Boolean(world.hdri_show_background || lighting.hdri_show_background) &&
      hdriPreset !== '' &&
      hdriPreset !== 'none' &&
      hdriPreset !== 'procedural_dome';
    const useBlenderBackdrop = showHdriBg || Boolean(world.use_blender_backdrop);
    const effectiveBgSpec = useBlenderBackdrop ? { mode: 'transparent' } : bgSpec;

    const manifestPayload = {
      complex_id: String(spec.complexId || activeComplex || '2HYY'),
      preset_id: String(spec.presetId || lookRecipe.preset_id || 'blender_gallery'),
      engine: 'cycles',
      device: 'auto',
      mode: 'headless_png',
      width,
      height,
      samples,
      denoise: true,
      denoiser: 'OPENIMAGEDENOISE',
      always_transparent_film: !useBlenderBackdrop,
      transparent_bg: false,
      background_hex: bgHex,
      lighting_preset: String(lighting.rig_id || 'soft_studio'),
      env_intensity: Number(lighting.env_strength ?? 1.0),
      exposure: Number(world.exposure ?? 1.0),
      view_transform: String(world.view_transform || 'AgX'),
      agx_look: String(world.agx_look || 'AgX - Punchy'),
      output_format: 'png',
      render_job_tag: 'gallery',
      look_recipe: lookRecipe,
      cycles_max_bounces: 16,
      cycles_transmission_bounces: 16,
      cycles_transparent_bounces: 20,
      cycles_adaptive_sampling: true,
      cycles_adaptive_threshold: 0.008,
      png_fast: false,
      camera: {
        position: camSnap.position,
        target: camSnap.target,
        up: camSnap.up,
        fov_deg: targetFov,
        projection: isOrtho ? 'orthographic' : 'perspective',
        ortho_scale: isOrtho ? Number(camSnap.ortho_scale ?? 32) : null,
        dof_enabled:
          Boolean(spec.dofEnabled ?? lookRecipe.camera?.dof_enabled) &&
          !isOrtho &&
          (explicitFstop != null || dofBlur > 0.5),
        dof_fstop: explicitFstop != null ? Number(explicitFstop) : blurToFstop(dofBlur, sceneRadius),
        dof_focus_point: dofFocusPoint,
        aperture_blades: Number(spec.apertureBlades || 7),
      },
      lights,
      blender_bin_path: activeBlenderCapabilities?.resolved_path || null,
    };

    const res = await bridge.runBlenderRender(stageId, manifestPayload);
    const rawBytes = await bridge.getBlenderRenderOutput(res.render_id);
    const comp = await compositePngBytesInBrowser(rawBytes, effectiveBgSpec, { dpi });
    return {
      result: res,
      width: comp.width,
      height: comp.height,
      pngBase64: uint8ArrayToBase64(comp.pngBytes),
    };
  }

  async function openBlenderStudio() {
    try {
      ui.clearError();
      ui.setBlenderRunning?.(true, 'mini_studio');
      ui.setBlenderProgress?.({
        stage: 'exporting',
        percent: 25,
        message: 'Exporting 3D scene (.glb)...',
      });
      const payload = await stageCurrentSceneForMiniStudio();
      ui.setBlenderProgress?.({
        stage: 'opening',
        percent: 90,
        message: 'Opening Render with Blender window...',
      });
      blenderStudioOpened = true;
      await bridge.openBlenderRenderWindow({
        type: 'ready',
        status: 'ready',
        ...payload,
      });
      ui.setBlenderProgress?.({
        stage: 'ready',
        percent: 100,
        message: 'Render with Blender window open',
      });
      return payload;
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setBlenderRunning?.(false);
    }
  }

  async function runBlenderRender(mode = 'open_render_window') {
    const cleanMode = ['open_render_window', 'open_viewport', 'headless_png'].includes(mode)
      ? mode
      : 'open_render_window';
    const initialCfg = ui.getBlenderConfig ? ui.getBlenderConfig() : {};
    const initialViewerState = {
      status: 'rendering',
      complex_id: activeComplex,
      preset_id: activePreset,
      config: initialCfg,
      progress: {
        stage: 'exporting',
        percent: 5,
        message: 'Exporting 3D scene (.glb)...',
      },
      result: null,
      error: null,
    };
    let lastWindowPushMs = 0;

    try {
      ui.clearError();
      ui.setBlenderRunning?.(true, cleanMode);
      ui.setBlenderProgress?.(initialViewerState.progress);

      if (cleanMode === 'headless_png') {
        await bridge.openBlenderRenderWindow(initialViewerState).catch(() => false);
      }

      await ensureStudioReady();
      if (typeof engine.exportGlbBlob !== 'function' || typeof engine.getBlenderScenePayload !== 'function') {
        throw new Error('StudioEngine is not initialized for Blender export.');
      }
      const glbBlob = await engine.exportGlbBlob({ includeAllComponents: false });
      const glbBytes = new Uint8Array(await glbBlob.arrayBuffer());
      const sceneMeta = engine.getBlenderScenePayload();
      const cfg = ui.getBlenderConfig ? ui.getBlenderConfig() : {};

      const stagingProgress = {
        stage: 'staging',
        percent: 15,
        message: 'Staging binary .glb for external Blender...',
      };
      ui.setBlenderProgress?.(stagingProgress);
      if (cleanMode === 'headless_png') {
        void bridge
          .updateBlenderRenderWindow({
            ...initialViewerState,
            complex_id: sceneMeta.complex_id,
            preset_id: sceneMeta.preset_id,
            config: cfg,
            progress: stagingProgress,
          })
          .catch(() => {});
      }

      const staged = await bridge.stageBlenderScene(glbBytes);

      const renderManifest = {
        ...sceneMeta,
        engine: cfg.engine || 'cycles',
        device: cfg.device || 'auto',
        mode: cleanMode,
        width: cfg.width || 1920,
        height: cfg.height || 1080,
        samples: cfg.samples || 64,
        denoise: Boolean(cfg.denoise ?? true),
        transparent_bg: Boolean(cfg.transparent_bg ?? false),
        blender_bin_path: cfg.blender_bin_path || activeBlenderCapabilities?.resolved_path || null,
      };

      const res = await bridge.runBlenderRender(staged.stage_id, renderManifest, {
        onProgress: (evt) => {
          ui.setBlenderProgress?.(evt);
          if (cleanMode === 'headless_png') {
            const now = Date.now();
            if (evt?.percent === 100 || now - lastWindowPushMs >= 80) {
              lastWindowPushMs = now;
              void bridge
                .updateBlenderRenderWindow({
                  status: 'rendering',
                  complex_id: renderManifest.complex_id,
                  preset_id: renderManifest.preset_id,
                  config: cfg,
                  progress: evt,
                  result: null,
                  error: null,
                })
                .catch(() => {});
            }
          }
        },
      });

      if (cleanMode === 'headless_png' && res?.render_id) {
        latestBlenderRenderResult = res;
        latestBlenderPngFilename = `kite_${renderManifest.complex_id}_${renderManifest.preset_id}_${renderManifest.engine}.png`;
        await bridge
          .updateBlenderRenderWindow({
            status: 'complete',
            complex_id: renderManifest.complex_id,
            preset_id: renderManifest.preset_id,
            config: cfg,
            filename: latestBlenderPngFilename,
            result: res,
            progress: { stage: 'complete', percent: 100, message: 'Render complete' },
            error: null,
          })
          .catch(() => {});

        const pngBytes = await bridge.getBlenderRenderPng(res.render_id);
        latestBlenderPngBytes = pngBytes;
        if (latestBlenderPreviewUrl && typeof URL?.revokeObjectURL === 'function') {
          URL.revokeObjectURL(latestBlenderPreviewUrl);
          latestBlenderPreviewUrl = null;
        }
        if (typeof Blob !== 'undefined' && typeof URL?.createObjectURL === 'function') {
          latestBlenderPreviewUrl = URL.createObjectURL(
            new Blob([pngBytes], { type: 'image/png' })
          );
        }
        ui.setBlenderResult?.(res, latestBlenderPreviewUrl);
      } else {
        ui.setBlenderResult?.(res, null);
      }
      return res;
    } catch (err) {
      if (err?.code === 'BATCH_CANCELLED') {
        const cancelProg = {
          stage: 'cancelled',
          percent: 0,
          message: 'Blender render cancelled.',
        };
        ui.setBlenderProgress?.(cancelProg);
        if (cleanMode === 'headless_png') {
          void bridge
            .updateBlenderRenderWindow({
              status: 'cancelled',
              complex_id: activeComplex,
              preset_id: activePreset,
              config: initialCfg,
              progress: cancelProg,
              result: null,
              error: 'Render cancelled by user.',
            })
            .catch(() => {});
        }
        return null;
      }
      if (cleanMode === 'headless_png') {
        void bridge
          .updateBlenderRenderWindow({
            status: 'error',
            complex_id: activeComplex,
            preset_id: activePreset,
            config: initialCfg,
            progress: { stage: 'error', percent: 0, message: 'Blender render failed' },
            result: null,
            error: formatError(err),
          })
          .catch(() => {});
      }
      reportError(err);
      throw err;
    } finally {
      ui.setBlenderRunning?.(false);
    }
  }

  async function cancelBlenderRender() {
    try {
      return await bridge.cancelBlenderRender();
    } catch (_) {
      return false;
    }
  }

  async function saveBlenderPng() {
    if (!latestBlenderPngBytes || latestBlenderPngBytes.byteLength === 0) return null;
    try {
      ui.clearError();
      return await downloadBinaryFile(
        latestBlenderPngFilename,
        'image/png',
        latestBlenderPngBytes,
        {
          filterName: 'PNG Image',
          extensions: ['png'],
        }
      );
    } catch (err) {
      reportError(err);
      return null;
    }
  }

  async function pickMdFile(kind = 'topology') {
    try {
      ui.clearError();
      const picked = await bridge.pickMdFile(kind);
      if (picked) {
        ui.setMdPickedPath?.(kind, picked);
      }
      return picked;
    } catch (err) {
      reportError(err);
      return null;
    }
  }

  function mdCacheKey(sessionId, alignMode, smoothWindow, idx) {
    return `${sessionId}:${alignMode}:${smoothWindow}:${idx}`;
  }

  function cacheMdFrame(key, frame) {
    if (mdFrameCache.has(key)) mdFrameCache.delete(key);
    mdFrameCache.set(key, frame);
    while (mdFrameCache.size > 256) {
      const oldestKey = mdFrameCache.keys().next().value;
      mdFrameCache.delete(oldestKey);
    }
  }

  function currentMdAlignMode() {
    return mdLiveAlign ? MdAlignMode.Backbone : MdAlignMode.None;
  }

  async function fetchMdFrameCached(idx) {
    if (!mdSession) return null;
    const sessionId = mdSession.session_id;
    const alignMode = currentMdAlignMode();
    const smoothWindow = mdSmoothWindow;
    const key = mdCacheKey(sessionId, alignMode, smoothWindow, idx);
    const cached = mdFrameCache.get(key);
    if (cached) {
      cacheMdFrame(key, cached);
      return cached;
    }
    let pending = mdInflightFrames.get(key);
    if (!pending) {
      pending = bridge
        .getMdFrame(sessionId, idx, alignMode, smoothWindow)
        .then((frame) => {
          if (mdSession?.session_id === sessionId && frame) {
            cacheMdFrame(key, frame);
          }
          return frame;
        })
        .finally(() => {
          mdInflightFrames.delete(key);
        });
      mdInflightFrames.set(key, pending);
    }
    return pending;
  }

  function prefetchMdFrames(centerIdx, lookahead = 8) {
    if (!mdSession) return;
    const total = Number(mdSession.frame_count ?? 0);
    if (total <= 1) return;
    const alignMode = currentMdAlignMode();
    const smoothWindow = mdSmoothWindow;
    const step = Math.max(1, mdPlaybackStep);
    for (let k = 1; k <= lookahead; k++) {
      let nextIdx = centerIdx + k * step;
      if (nextIdx >= total) {
        if (!mdPlaybackLoop) break;
        nextIdx %= total;
      }
      const key = mdCacheKey(mdSession.session_id, alignMode, smoothWindow, nextIdx);
      if (!mdFrameCache.has(key) && !mdInflightFrames.has(key)) {
        void fetchMdFrameCached(nextIdx).catch(() => {});
      }
    }
  }

  async function ensureMdIntoMolstar() {
    if (!mdSession || !mdTopologyPdb) return false;
    await ensureMolstar();
    await molstar.loadMdTopologyPdb(mdTopologyPdb, {
      complexId: mdSession.title || mdSession.session_id,
      ligandRes: mdSession.ligand_res || undefined,
      atomCount: mdSession.solute_atoms,
    });
    molstarShowingMd = true;
    await molstar.setGridBox({
      center: activeGridBox.center,
      size: activeGridBox.size,
      visible: false,
    });
    molstar.resize();
    return true;
  }

  function stopMdPlayback() {
    mdPlaying = false;
    mdLastTickMs = 0;
    if (mdPlayRaf) {
      if (typeof globalThis.cancelAnimationFrame === 'function') {
        globalThis.cancelAnimationFrame(mdPlayRaf);
      }
      mdPlayRaf = null;
    }
    if (mdPlayTimer) {
      clearTimeout(mdPlayTimer);
      mdPlayTimer = null;
    }
    ui.setMdFrameState?.({
      frameIndex: mdFrameIndex,
      totalFrames: Number(mdSession?.frame_count ?? 0),
      playing: false,
    });
    updateMolstarPill();
  }

  function scheduleNextMdTick() {
    if (!mdPlaying || !mdSession) return;
    const total = Number(mdSession.frame_count ?? 0);
    if (total <= 1) {
      stopMdPlayback();
      return;
    }
    const advanceFrame = async (nowMs) => {
      mdPlayRaf = null;
      mdPlayTimer = null;
      if (!mdPlaying || !mdSession) return;
      const curTotal = Number(mdSession.frame_count ?? 0);
      if (curTotal <= 1) {
        stopMdPlayback();
        return;
      }
      const intervalMs = 1000 / Math.max(1, mdPlaybackFps);
      if (mdLastTickMs && nowMs - mdLastTickMs < intervalMs * 0.92) {
        scheduleNextMdTick();
        return;
      }
      mdLastTickMs =
        !mdLastTickMs || nowMs - mdLastTickMs > intervalMs * 2 ? nowMs : mdLastTickMs + intervalMs;

      if (!mdSeekBusy) {
        let nextIdx = mdFrameIndex + Math.max(1, mdPlaybackStep);
        if (nextIdx >= curTotal) {
          if (!mdPlaybackLoop) {
            stopMdPlayback();
            return;
          }
          nextIdx %= curTotal;
        }
        await seekMdFrame(nextIdx, { isPlaybackTick: true }).catch(() => {});
      }
      if (mdPlaying && mdSession) {
        scheduleNextMdTick();
      }
    };

    if (typeof globalThis.requestAnimationFrame === 'function') {
      mdPlayRaf = globalThis.requestAnimationFrame((ts) => {
        void advanceFrame(Number.isFinite(ts) ? ts : performance.now());
      });
    } else {
      const delayMs = Math.max(16, Math.round(1000 / Math.max(1, mdPlaybackFps)));
      mdPlayTimer = setTimeout(() => {
        void advanceFrame(performance.now());
      }, delayMs);
    }
  }

  function setMdPlaying(shouldPlay) {
    if (!shouldPlay) {
      stopMdPlayback();
      return false;
    }
    if (!mdSession || Number(mdSession.frame_count ?? 0) <= 1) {
      stopMdPlayback();
      return false;
    }
    if (mdPlaying) return true;
    mdPlaying = true;
    mdLastTickMs = 0;
    prefetchMdFrames(mdFrameIndex, 8);
    ui.setMdFrameState?.({
      frameIndex: mdFrameIndex,
      totalFrames: Number(mdSession.frame_count ?? 0),
      playing: true,
    });
    scheduleNextMdTick();
    return true;
  }

  function updateMdPlaybackSettings(opts = {}) {
    let invalidateCache = false;
    if (opts.fps != null && Number.isFinite(Number(opts.fps))) {
      mdPlaybackFps = Math.max(1, Math.min(60, Number(opts.fps)));
    }
    if (opts.step != null && Number.isFinite(Number(opts.step))) {
      mdPlaybackStep = Math.max(1, Math.min(20, Math.round(Number(opts.step))));
    }
    if (opts.smoothWindow != null && Number.isFinite(Number(opts.smoothWindow))) {
      const nextSmooth = Math.max(0, Math.min(15, Math.round(Number(opts.smoothWindow))));
      if (nextSmooth !== mdSmoothWindow) {
        mdSmoothWindow = nextSmooth;
        invalidateCache = true;
      }
    }
    if (typeof opts.loop === 'boolean') mdPlaybackLoop = opts.loop;
    if (typeof opts.liveAlign === 'boolean' && opts.liveAlign !== mdLiveAlign) {
      mdLiveAlign = opts.liveAlign;
      invalidateCache = true;
    }
    if (invalidateCache) {
      mdFrameCache.clear();
      mdInflightFrames.clear();
      if (mdSession) {
        void seekMdFrame(mdFrameIndex).catch(() => {});
      }
    }
  }

  async function seekMdFrame(targetIdx, { isPlaybackTick = false } = {}) {
    if (!mdSession) return null;
    const total = Number(mdSession.frame_count ?? 0);
    if (total <= 0) return null;
    const clamped = Math.max(0, Math.min(total - 1, Math.round(Number(targetIdx) || 0)));
    mdPendingSeekIndex = clamped;
    if (mdSeekBusy) return null;

    mdSeekBusy = true;
    let lastDecoded = null;
    try {
      while (mdPendingSeekIndex !== null && mdSession) {
        const idx = mdPendingSeekIndex;
        mdPendingSeekIndex = null;
        const frame = await fetchMdFrameCached(idx);
        if (!frame || !mdSession) break;
        mdFrameIndex = idx;
        lastDecoded = frame;
        prefetchMdFrames(idx, mdPlaying ? 8 : 3);
        ui.setMdFrameState?.({
          frameIndex: idx,
          totalFrames: total,
          timePs: frame.timePs,
          rmsdAngstrom: frame.rmsdAngstrom,
          rgAngstrom: frame.rgAngstrom,
          playing: mdPlaying,
        });
        if (molstarInitialized && molstarShowingMd) {
          await molstar.applyMdFrame({
            frameIndex: idx,
            timePs: frame.timePs,
            coords: frame.coords,
          });
          if (!isPlaybackTick || mdPillTickCounter++ % 12 === 0) {
            updateMolstarPill();
          }
        }
      }
      if (!isPlaybackTick) {
        bumpUiRevision();
      }
      return lastDecoded;
    } catch (err) {
      stopMdPlayback();
      reportError(err);
      throw err;
    } finally {
      mdSeekBusy = false;
    }
  }

  async function finishOpenMdSession(summary) {
    ui.setWelcomeVisible?.(false);
    mdSession = summary;
    mdFrameIndex = 0;
    mdReport = null;
    mdFrameCache.clear();
    mdInflightFrames.clear();
    mdLastTickMs = 0;
    mdTopologyPdb = await bridge.getMdTopologyPdb(summary.session_id);
    ui.setMdSession?.(summary);
    if (activeTab === 'md' || molstarInitialized) {
      await ensureMdIntoMolstar();
    }
    await seekMdFrame(0);
    updateMolstarPill();
    return summary;
  }

  async function openMdSession(req) {
    try {
      ui.clearError();
      stopMdPlayback();
      const prevId = mdSession?.session_id;
      ui.setMdBusy?.(true, 'Opening...');
      const summary = await bridge.openMdSession(req);
      if (prevId && prevId !== summary.session_id) {
        await bridge.closeMdSession(prevId).catch(() => false);
      }
      return await finishOpenMdSession(summary);
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setMdBusy?.(false);
    }
  }

  async function uploadMdSession(req) {
    try {
      ui.clearError();
      stopMdPlayback();
      const prevId = mdSession?.session_id;
      ui.setMdBusy?.(true, 'Uploading...');
      const summary = await bridge.uploadMdSession(req);
      if (prevId && prevId !== summary.session_id) {
        await bridge.closeMdSession(prevId).catch(() => false);
      }
      return await finishOpenMdSession(summary);
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setMdBusy?.(false);
    }
  }

  async function closeMdSession() {
    try {
      ui.clearError();
      stopMdPlayback();
      const prevId = mdSession?.session_id;
      mdSession = null;
      mdTopologyPdb = null;
      mdReport = null;
      mdFrameCache.clear();
      mdInflightFrames.clear();
      mdLastTickMs = 0;
      mdFrameIndex = 0;
      ui.setMdSession?.(null);
      if (prevId) {
        await bridge.closeMdSession(prevId).catch(() => false);
      }
      if (molstarInitialized && molstarShowingMd) {
        molstarShowingMd = false;
        await loadComplexIntoMolstar(activeComplex);
      }
      updateMolstarPill();
      return true;
    } catch (err) {
      reportError(err);
      return false;
    }
  }

  async function analyzeMdTrajectory(req = {}) {
    try {
      if (!mdSession?.session_id) return null;
      ui.clearError();
      ui.setMdBusy?.(true, 'Analyzing...');
      const baseCfg = ui.getMdAnalyzeConfig ? ui.getMdAnalyzeConfig() : {};
      const report = await bridge.analyzeMdTrajectory({
        ...baseCfg,
        ...req,
        session_id: mdSession.session_id,
      });
      mdReport = report;
      ui.setMdAnalysisReport?.(report);
      return report;
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setMdBusy?.(false);
    }
  }

  async function exportMdCsv(kind = MdExportKind.TimeSeries) {
    try {
      if (!mdSession?.session_id) return null;
      ui.clearError();
      const out = await bridge.exportMdCsv(mdSession.session_id, kind);
      return await downloadBinaryFile(out.filename, out.mimeType || 'text/csv; charset=utf-8', out.bytes, {
        filterName: 'CSV Spreadsheet',
        extensions: ['csv'],
      });
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function snapshotMdFrameToComplex(frameIdx = mdFrameIndex, targetTab = 'studio') {
    try {
      if (!mdSession?.session_id) return null;
      ui.clearError();
      stopMdPlayback();
      const summary = await bridge.snapshotMdFrameToComplex(
        mdSession.session_id,
        Number(frameIdx ?? mdFrameIndex) || 0,
        currentMdAlignMode()
      );
      const complexes = await bridge.listComplexes().catch(() => []);
      if (Array.isArray(complexes) && complexes.length > 0) {
        complexInventory = complexes.map((c) => ({
          ...c,
          title: COMPLEX_CONFIGS[c.id]?.title || c.title || c.id,
        }));
      }
      ui.setComplexOptions(complexInventory, summary.id);
      molstarShowingMd = false;
      await selectComplex(summary.id);
      if (targetTab === 'studio') {
        await sendToStudio();
      } else {
        await switchTab(targetTab);
      }
      return summary;
    } catch (err) {
      reportError(err);
      throw err;
    }
  }

  async function refreshProjectAudit() {
    if (isWebEdition || typeof bridge.getProjectAudit !== 'function') {
      return null;
    }
    try {
      const audit = await bridge.getProjectAudit();
      lastProjectAudit = audit || null;
      ui.setProjectAuditSnapshot?.(lastProjectAudit);
      return lastProjectAudit;
    } catch (err) {
      console.warn('[KiteStudio] refreshProjectAudit failed:', err);
      return null;
    }
  }

  function collectProjectBookmark() {
    return {
      active_tab: activeTab,
      active_complex: activeComplex,
      active_run_id: activeDockingResult?.run_id ?? null,
      selected_pose_id: activePose?.pose_id ?? null,
      active_batch_id: activeBatchId ?? null,
      active_md_session_id: mdSession?.session_id ?? null,
      studio_preset: activePreset || null,
      camera: captureCurrentCameraSnapshot(),
      view_optics: normalizeViewOptics(activeSceneAppearance?.viewOptics),
      residue_overrides: normalizeResidueOverrides(activeSceneAppearance?.residueOverrides),
      scene_appearance: normalizeSceneAppearance(activeSceneAppearance),
      residue_label_config: normalizeResidueLabelConfig(activeResidueLabelConfig),
    };
  }

  async function applyLoadedProjectResponse(resp) {
    if (!resp) return null;
    ui.setWelcomeVisible?.(false);
    rescoreGuard.invalidate();
    poseCompareGuard.invalidate();
    stopPoseStream();
    stopMdPlayback();
    bridge._rawPdbCache?.clear?.();

    const fallbackComplexes = Array.isArray(resp.restored_complexes) ? resp.restored_complexes : [];
    const complexes = await bridge.listComplexes().catch(() => fallbackComplexes);
    if (Array.isArray(complexes) && complexes.length > 0) {
      complexInventory = complexes.map((c) => ({
        ...c,
        title: COMPLEX_CONFIGS[c.id]?.title || c.title || c.id,
      }));
    } else if (fallbackComplexes.length > 0) {
      complexInventory = fallbackComplexes.map((c) => ({
        ...c,
        title: COMPLEX_CONFIGS[c.id]?.title || c.title || c.id,
      }));
    }

    await refreshLigandLibrary().catch(() => []);

    const bookmark = resp.manifest?.bookmark || null;
    const targetComplex =
      bookmark?.active_complex ||
      resp.active_docking_result?.complex_id ||
      complexInventory[0]?.id ||
      activeComplex;

    molstarShowingMd = false;
    ui.setComplexOptions(complexInventory, targetComplex);
    await selectComplex(targetComplex);

    if (resp.active_grid_box) {
      await applyGridBox({ ...resp.active_grid_box, visible: true });
    }

    if (resp.active_batch_report) {
      activeBatchReport = resp.active_batch_report;
      activeBatchId = resp.active_batch_report.batch_id;
      ui.setBatchReport(resp.active_batch_report);
    } else {
      activeBatchReport = null;
      activeBatchId = null;
      ui.setBatchReport?.(null);
    }

    if (resp.active_docking_result) {
      await applyCompletedDockingResult(resp.active_docking_result);
      const bmPose = bookmark?.selected_pose_id;
      if (
        bmPose != null &&
        Number(bmPose) !== Number(activePose?.pose_id) &&
        resp.active_docking_result.poses?.some((p) => Number(p.pose_id) === Number(bmPose))
      ) {
        await selectPose(Number(bmPose));
      }
    }

    if (Array.isArray(resp.restored_md_sessions) && resp.restored_md_sessions.length > 0) {
      const mdTarget =
        resp.restored_md_sessions.find((s) => s.session_id === bookmark?.active_md_session_id) ||
        resp.restored_md_sessions[0];
      if (mdTarget) {
        await finishOpenMdSession(mdTarget);
        if (resp.active_md_report) {
          mdReport = resp.active_md_report;
          ui.setMdAnalysisReport?.(resp.active_md_report);
        }
      }
    } else if (mdSession) {
      mdSession = null;
      mdTopologyPdb = null;
      mdReport = null;
      mdFrameCache.clear();
      mdInflightFrames.clear();
      ui.setMdSession?.(null);
    }

    if (bookmark?.residue_label_config && typeof bookmark.residue_label_config === 'object') {
      setResidueLabelConfig(bookmark.residue_label_config);
    }

    const restoredCamera = normalizeBookmarkCameraSnapshot(bookmark?.camera);
    if (restoredCamera && molstarInitialized && !molstarShowingMd) {
      molstar.setCameraSnapshot?.(restoredCamera, activeLigandCentroid);
      hasSyncedCamera = true;
    }

    const targetTab =
      bookmark?.active_tab &&
      ['docking', 'analyze', 'studio', 'md', 'affinity'].includes(bookmark.active_tab)
        ? bookmark.active_tab
        : activeTab;

    const nextAppearance = resolveSceneAppearanceFromBookmark(activeSceneAppearance, bookmark, {
      activeSceneSnapshot: lastActiveSceneAppearance,
    });
    await updateSceneAppearance(nextAppearance, {
      syncMolstar: true,
      syncStudio: targetTab !== 'studio',
    });
    ui.setViewOptics?.(activeSceneAppearance.viewOptics);

    if (targetTab === 'studio') {
      await switchTab('studio', { cameraSnapshot: restoredCamera });
    } else {
      if (targetTab !== activeTab) {
        await switchTab(targetTab);
      }
      if (restoredCamera && molstarInitialized && !molstarShowingMd) {
        molstar.setCameraSnapshot?.(restoredCamera, activeLigandCentroid);
        const vo = normalizeViewOptics(activeSceneAppearance?.viewOptics);
        const viewDependentSlice =
          vo.sliceMode === 'view-plane' ||
          vo.sliceMode === 'view-slab' ||
          (vo.sliceMode === 'pocket-sphere' && Math.abs(vo.sliceOffset) > 1e-4);
        if (viewDependentSlice && typeof molstar.setViewOptics === 'function') {
          await molstar.setViewOptics(vo, { replace: true });
        }
      }
    }

    if (resp.manifest?.campaign) {
      ui.loadCampaignSpec?.(resp.manifest.campaign);
    }
    await refreshProjectAudit();
    const integ = resp.integrity;
    const hasWarnings =
      integ &&
      (!integ.verified ||
        (integ.binary_drift_warnings?.length || 0) > 0 ||
        (integ.fixture_drift_warnings?.length || 0) > 0 ||
        (integ.missing_external_trajectories?.length || 0) > 0);
    if (hasWarnings) {
      ui.openProjectModal?.();
    }
    return resp;
  }

  async function saveProject(opts = {}) {
    try {
      ui.clearError();
      ui.setProjectBusy?.(true);
      const uiOpts = ui.getProjectSaveOptions?.() || {};
      const req = {
        title: opts.title ?? uiOpts.title ?? 'KITE Studio Session',
        notes: opts.notes !== undefined ? opts.notes : uiOpts.notes ?? null,
        md_trajectory_policy:
          opts.md_trajectory_policy ?? opts.mdPolicy ?? uiOpts.md_trajectory_policy ?? 'auto_threshold',
        auto_embed_max_bytes: opts.auto_embed_max_bytes ?? null,
        bookmark: opts.bookmark !== undefined ? opts.bookmark : collectProjectBookmark(),
        campaign: opts.campaign !== undefined ? opts.campaign : ui.getCampaignSpec?.() ?? null,
      };
      const res = await bridge.saveProject(req);
      if (!res?.cancelled) {
        if (resp.manifest?.campaign) {
      ui.loadCampaignSpec?.(resp.manifest.campaign);
    }
    await refreshProjectAudit();
      }
      return res;
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setProjectBusy?.(false);
    }
  }

  async function openProject(fileOrNull = null) {
    try {
      ui.clearError();
      ui.setProjectBusy?.(true);
      const res = await bridge.loadProject(fileOrNull);
      if (!res || res.cancelled || !res.response) {
        return res;
      }
      await applyLoadedProjectResponse(res.response);
      return res;
    } catch (err) {
      reportError(err);
      throw err;
    } finally {
      ui.setProjectBusy?.(false);
    }
  }

  async function switchTab(tab, options = {}) {
    if (!['docking', 'analyze', 'studio', 'md', 'affinity'].includes(tab)) {
      throw new Error(`Invalid tab: ${tab}`);
    }
    if (tab !== 'md' && mdPlaying) {
      stopMdPlayback();
    }
    const explicitCameraSnap = normalizeBookmarkCameraSnapshot(options?.cameraSnapshot);
    let preSwitchMolstarSnap = explicitCameraSnap;
    if (!preSwitchMolstarSnap && tab === 'studio' && activeComplex && molstarInitialized && !molstarShowingMd) {
      const voNow = normalizeViewOptics(activeSceneAppearance?.viewOptics);
      const viewDependentSlice =
        voNow.sliceMode === 'view-plane' ||
        voNow.sliceMode === 'view-slab' ||
        (voNow.sliceMode === 'pocket-sphere' && Math.abs(voNow.sliceOffset) > 1e-4);
      if (!hasSyncedCamera || viewDependentSlice) {
        preSwitchMolstarSnap = molstar.getCameraSnapshot(activeLigandCentroid);
      }
    }
    activeTab = tab;
    ui.setActiveTab(tab);

    if (tab === 'docking' || tab === 'analyze' || tab === 'affinity') {
      if (!activeComplex) {
        ui.setWelcomeVisible?.(true);
      } else {
        ui.setWelcomeVisible?.(false);
        if (!molstarInitialized || molstarShowingMd) {
          molstarShowingMd = false;
          await loadComplexIntoMolstar(activeComplex);
        } else {
          await molstar.setGridBox({
            center: activeGridBox.center,
            size: activeGridBox.size,
            visible: tab === 'docking' && activeGridBox.visible,
          });
        }
        requestAnimationFrame(() => molstar.resize());
        updateMolstarPill();
      }
    } else if (tab === 'md' && !isWebEdition) {
      if (mdSession && mdTopologyPdb) {
        ui.setWelcomeVisible?.(false);
      } else if (!activeComplex) {
        ui.setWelcomeVisible?.(true);
      }
      if (activeComplex || mdSession) {
        await ensureMolstar();
        if (mdSession && mdTopologyPdb && !molstarShowingMd) {
          await ensureMdIntoMolstar();
          await seekMdFrame(mdFrameIndex).catch(() => {});
        } else {
          await molstar.setGridBox({
            center: activeGridBox.center,
            size: activeGridBox.size,
            visible: false,
          });
        }
        requestAnimationFrame(() => molstar.resize());
        updateMolstarPill();
      }
    } else if (tab === 'studio') {
      if (!activeComplex) {
        ui.setWelcomeVisible?.(true);
      } else {
        ui.setWelcomeVisible?.(false);
        const prevStudioComplex = studioComplexId;
        await ensureStudioReady({ cameraSnapshot: preSwitchMolstarSnap });
        if (ui.canvas.parentElement) {
          const rect = ui.canvas.parentElement.getBoundingClientRect();
          if (rect.width > 0 && rect.height > 0 && !FIXED_WIDTH && !FIXED_HEIGHT) {
            engine.resize(rect.width, rect.height);
          }
        }
        if (explicitCameraSnap) {
          await engine.applyCameraSnapshot(explicitCameraSnap);
          hasSyncedCamera = true;
          syncResidueLabels();
          refreshSideViewProfiles('studio');
          ui.setStudioSyncStatus('Restored from Project', 'ok');
        } else if (preSwitchMolstarSnap && prevStudioComplex === activeComplex) {
          const engCentroid = engine.getLigandCentroid?.();
          const syncedSnap =
            molstarInitialized && Array.isArray(engCentroid)
              ? molstar.getCameraSnapshot(engCentroid)
              : preSwitchMolstarSnap;
          await engine.applyCameraSnapshot(syncedSnap || preSwitchMolstarSnap);
          hasSyncedCamera = true;
          syncResidueLabels();
          refreshSideViewProfiles('studio');
          ui.setStudioSyncStatus('Synced from Mol*', 'ok');
        } else if (preSwitchMolstarSnap) {
          refreshSideViewProfiles('studio');
        }
      }
    }
    bumpUiRevision();
    return activeTab;
  }

  async function loadComplexIntoMolstar(id) {
    await ensureMolstar();
    molstarShowingMd = false;
    const meta =
      complexInventory.find((c) => c.id.toUpperCase() === id.toUpperCase()) ||
      COMPLEX_CONFIGS[id] ||
      {};
    const ligandRes = meta.ligand_res || meta.ligandRes || undefined;
    const title = meta.title || id;

    let rawPdb = activeLoadedPayload?.pdbText || null;
    if (!rawPdb && !activeLoadedPayload?.parsedComplex) {
      rawPdb = await bridge.loadRawPdbText(id).catch(() => null);
    }

    const molRes = await molstar.loadPdbText(rawPdb || activeLoadedPayload, {
      complexId: id,
      ligandRes,
      title,
    });
    if (Array.isArray(molRes?.ligandCentroid) && molRes.ligandCentroid.length === 3) {
      activeLigandCentroid = molRes.ligandCentroid;
    }
    molstar.resize();
  }

  async function selectComplex(id) {
    if (!id) return;
    ui.setWelcomeVisible?.(false);
    try {
      stopPoseStream();
      ui.clearError();
      activeComplex = id;
      ui.setSelectedComplex(id);

      activeDockingResult = null;
      rescoreGuard.invalidate();
      poseCompareGuard.invalidate();
      activePoseComparisonReport = null;
      ui.setPoseComparisonReport?.(null);
      activePose = null;
      showCrystalOverlay = true;
      activeBatchLigandId = null;
      activeBatchLigandTopology = null;
      studioLoadedPoseKey = null;
      hasSyncedCamera = false;
      activeMeasurements = [];
      pendingMeasureAtoms = [];
      activeSuperposeResult = null;
      latestSurfaceMetrics = null;
      latestSurfaceMetricsKey = null;
      surfaceMetricsReqSeq += 1;
      ligandSurfaceReqSeq += 1;
      cachedLigandMeshKey = null;
      cachedLigandMeshChunk = null;
      ligandStyleManuallyChosen = false;
      ligandColorManuallyChosen = false;
      activeAnalyzeLigandTarget = 'pose';
      ui.setAnalyzeLigandTarget?.('pose');
      if (ligandStyleAutoRedock || ligandColorAutoRedock) {
        const nextStyle = ligandStyleAutoRedock ? 'ball-and-stick' : activeSceneAppearance.ligandStyle;
        const nextLigColor = ligandColorAutoRedock
          ? '#d97706'
          : activeSceneAppearance.components?.ligand?.color;
        ligandStyleAutoRedock = false;
        ligandColorAutoRedock = false;
        activeSceneAppearance = normalizeSceneAppearance({
          ...activeSceneAppearance,
          ligandStyle: nextStyle,
          components: {
            ...activeSceneAppearance.components,
            ligand: {
              ...activeSceneAppearance.components?.ligand,
              color: nextLigColor,
            },
          },
        });
        if (activeSceneAppearance.presetId === 'active-scene') {
          lastActiveSceneAppearance = normalizeSceneAppearance(activeSceneAppearance);
        }
        ui.setSceneAppearance(activeSceneAppearance);
        if (molstarInitialized) {
          molstar.setRepresentations?.({
            ligandStyle: nextStyle,
            ligandColor: nextLigColor,
          });
        }
      }
      ui.setCrystalOverlayVisible?.(true);
      ui.setDockingResult(null);
      ui.setDockingProgress?.(null);
      ui.setPendingMeasurementAtoms([]);
      ui.setMeasurements([]);
      ui.clearSuperposeResult?.();
      ui.setSurfaceMetrics?.(null);
      if (molstarInitialized) {
        molstar.setMeasurements?.([]);
      }
      ui.setStudioSyncStatus('Default View', '');

      activeLoadedPayload = await bridge.loadComplexPdb(id);
      if (Array.isArray(activeLoadedPayload?.parsedComplex?.centroid)) {
        activeLigandCentroid = activeLoadedPayload.parsedComplex.centroid;
      }

      activeSelectedResidue = null;
      activeSelectedResidues = [];
      ui.setSelectedResidues?.([], { emit: false });
      activeSceneAppearance = normalizeSceneAppearance({
        ...activeSceneAppearance,
        residueOverrides: createDefaultResidueOverrides(),
      });
      if (activeSceneAppearance.presetId === 'active-scene') {
        lastActiveSceneAppearance = normalizeSceneAppearance(activeSceneAppearance);
      }
      ui.setSceneAppearance(activeSceneAppearance);
      if (molstarInitialized) {
        molstar.setSelectedResidues?.([]);
      }

      if (activeTab === 'docking' || activeTab === 'analyze' || molstarInitialized) {
        await loadComplexIntoMolstar(id);
        await molstar.applySceneAppearance?.(activeSceneAppearance);
        if (activeSceneAppearance.ligandStyle === 'surface') {
          void refreshLigandSurfaceMesh();
        }
      }

      // Fetch deterministic Rust prep, auto grid box, interactions, sequence, and 2D diagram in parallel
      const [prep, autoBox, interactions, seqReport, diagramReport] = await Promise.all([
        bridge.getReceptorPrep(id, ui.getPrepConfig()).catch((err) => {
          reportError(err);
          return null;
        }),
        bridge.autoGridBox(id, 4.0).catch(() => null),
        bridge.analyzeInteractions(id, null).catch(() => []),
        typeof bridge.getComplexSequence === 'function'
          ? bridge.getComplexSequence(id, { ligandId: null, centeredCoords: null }).catch(() => null)
          : Promise.resolve(null),
        typeof bridge.getInteractionDiagram2d === 'function'
          ? bridge.getInteractionDiagram2d(id, { ligandId: null, centeredCoords: null }).catch(() => null)
          : Promise.resolve(null),
      ]);

      if (prep) {
        activeReceptorPrep = prep;
        ui.setReceptorPrep(prep);
      }
      const savedBox = receptorGridBoxes.get(id);
      if (savedBox) {
        await applyGridBox(
          { ...savedBox, visible: true },
          { boxMode: savedBox.box_mode || 'custom', syncMode: false }
        );
      } else if (autoBox) {
        await applyGridBox({ ...autoBox, visible: true }, { boxMode: 'auto', syncMode: false });
      } else if (prep && Number(prep.ligand_atoms || 0) === 0) {
        const blindBox = await bridge.wholeReceptorGridBox(id, 4.0).catch(() => null);
        if (blindBox) {
          await applyGridBox({ ...blindBox, visible: true }, { boxMode: 'blind', syncMode: false });
        }
      }
      activeInteractions = Array.isArray(interactions) ? interactions : [];
      ui.setInteractions(activeInteractions);
      activeSequenceReport = seqReport || null;
      ui.setSequenceReport(activeSequenceReport);
      activeDiagram2dReport = diagramReport || null;
      ui.setDiagram2dReport(activeDiagram2dReport);
      syncResidueLabels();
      updateMolstarPill();

      if (activeTab === 'studio' || studioInitialized) {
        await ensureStudioEngine();
        const metalAtoms =
          activeSequenceReport?.selectable_atoms?.filter((a) => a.source === 'metal') || null;
        await engine.setComplexFromPdb(id, activeLoadedPayload, {
          sceneAppearance: activeSceneAppearance,
          resetCamera: true,
          metalAtoms,
          forceRebuild: true,
        });
        studioComplexId = id;
        studioAppliedAppearanceJson = JSON.stringify(activeSceneAppearance);
        const c = engine.getLigandCentroid?.();
        if (Array.isArray(c) && c.length === 3) {
          activeLigandCentroid = c;
        }
        syncResidueLabels();
      }
      notifyBlenderStudioStale();
      bumpUiRevision();
    } catch (err) {
      reportError(err);
    }
  }

  async function selectPreset(presetId, opts = {}) {
    try {
      ui.clearError();
      const applyVisibility = Boolean(opts?.applyVisibility);
      const preserveLighting = opts?.preserveLighting !== false;
      activePreset = presetId;
      activeSceneAppearance = applyStylePresetToAppearance(activeSceneAppearance, presetId, {
        applyVisibility,
        activeSceneSnapshot: lastActiveSceneAppearance,
        preserveLighting,
      });
      if (activeSceneAppearance.presetId === 'active-scene') {
        lastActiveSceneAppearance = normalizeSceneAppearance(activeSceneAppearance);
      }
      ui.setSceneAppearance(activeSceneAppearance);
      if (molstarInitialized) {
        await molstar.applySceneAppearance?.(activeSceneAppearance);
      }
      await ensureStudioReady();
      await engine.setSceneAppearance(activeSceneAppearance, {
        resetCamera: !hasSyncedCamera,
      });
      studioAppliedAppearanceJson = JSON.stringify(activeSceneAppearance);
      syncResidueLabels();
      bumpUiRevision();
    } catch (err) {
      reportError(err);
    }
  }

  async function runIpcBench(sizeBytes = 4194304) {
    try {
      ui.clearError();
      const res = await bridge.benchBinaryRoundTrip(sizeBytes);
      lastBenchResult = res;
      ui.setBenchResult(res);
      return res;
    } catch (err) {
      ui.setBenchResult(null, err);
      reportError(err);
      throw err;
    }
  }

  function stopPoseStream() {
    if (activeStream) {
      activeStream.stop();
      ui.setPoseStreamState({
        streaming: false,
        poseInfo: engine.poseInfo,
        stats: activeStream.getStats(),
      });
      activeStream = null;
    }
  }

  async function startPoseStream(count = 60) {
    stopPoseStream();
    ui.clearError();
    await ensureStudioReady();
    const handle = await bridge.startPoseStream(
      activeComplex,
      count,
      async (pose) => {
        await engine.updateLigandPose(pose.coords, pose.scoreKcal, {
          runId: pose.runId,
          poseId: pose.poseId,
          checksumOk: pose.checksumOk,
        });
        ui.setPoseStreamState({
          streaming: Boolean(activeStream),
          poseInfo: engine.poseInfo,
          stats: handle.getStats(),
        });
      },
      {
        onComplete: (stats) => {
          if (activeStream === handle) activeStream = null;
          ui.setPoseStreamState({
            streaming: false,
            poseInfo: engine.poseInfo,
            stats,
          });
        },
        onError: (err) => reportError(err),
      }
    );
    activeStream = handle;
    ui.setPoseStreamState({
      streaming: true,
      poseInfo: engine.poseInfo,
      stats: handle.getStats(),
    });
    return handle;
  }

  async function togglePoseStream(count = 60) {
    if (activeStream) {
      stopPoseStream();
    } else {
      try {
        await startPoseStream(count);
      } catch (err) {
        reportError(err);
      }
    }
  }

  try {
    await logStage('calling getManifest + listComplexes + getDockingCapabilities');
    manifest = await bridge.getManifest().catch(() => null);
    try {
      const storage = globalThis.localStorage;
      const savedKite = storage?.getItem?.('kite_studio.kite_bin_path')?.trim() || '';
      const savedVina = storage?.getItem?.('kite_studio.vina_bin_path')?.trim() || '';
      const savedBlender = storage?.getItem?.('kite_studio.blender_bin_path')?.trim() || '';
      if (savedKite || savedVina) {
        const execPatch = {};
        if (savedKite) execPatch.kite_bin_path = savedKite;
        if (savedVina) execPatch.vina_bin_path = savedVina;
        ui.setDockingConfig({ execution: execPatch });
      }
      if (savedBlender) {
        ui.setBlenderConfig?.({ blender_bin_path: savedBlender });
      }
    } catch (_) {}
    activeCapabilities = await bridge.getDockingCapabilities().catch(() => null);
    ui.setCapabilities(activeCapabilities);
    let externalOpenQueue = Promise.resolve();
    const applyExternalOpenFilesPayload = async (openPayload) => {
      if (!openPayload || typeof openPayload !== 'object') return null;
      ui.clearError?.();
      try {
        if (openPayload.loaded_project) {
          ui.setWelcomeVisible?.(false);
          await applyLoadedProjectResponse(openPayload.loaded_project);
        } else if (openPayload.selected_complex_id) {
          const nextId = String(openPayload.selected_complex_id);
          const complexes = await bridge.listComplexes().catch(() => null);
          if (Array.isArray(complexes) && complexes.length > 0) {
            complexInventory = complexes;
            ui.setComplexOptions(complexes, nextId);
          }
          ui.setWelcomeVisible?.(false);
          await selectComplex(nextId);
          if (activeTab === 'studio') {
            await ensureStudioReady();
          }
        }
        if (Number(openPayload.added_ligands_count || 0) > 0) {
          await refreshLigandLibrary().catch(() => []);
          ui.setWelcomeVisible?.(false);
          if (activeTab !== 'docking') {
            await switchTab('docking');
          }
        }
        void refreshProjectAudit();
        if (Array.isArray(openPayload.errors) && openPayload.errors.length > 0) {
          reportError(new Error(openPayload.errors.join(' | ')));
        }
      } catch (err) {
        reportError(err);
      }
      return openPayload;
    };

    if (!isWebEdition) {
      void refreshBlenderCapabilities(ui.getBlenderConfig?.().blender_bin_path || null);
      if (typeof window !== 'undefined' && window.__TAURI_INTERNALS__) {
        await import('@tauri-apps/api/event')
          .then(async ({ listen }) => {
            await listen('blender-studio-request', async (evt) => {
              const req = evt?.payload;
              if (!req || typeof req !== 'object') return;
              if (req.action === 'sync_camera') {
                const centroid = studioInitialized
                  ? (engine.getLigandCentroid?.() || activeLigandCentroid)
                  : activeLigandCentroid;
                const cam = molstarInitialized
                  ? molstar.getCameraSnapshot(centroid)
                  : engine.getCameraSnapshot?.();
                if (cam) {
                  await bridge.updateBlenderRenderWindow({
                    type: 'camera_sync',
                    camera: cam,
                  });
                }
              } else if (req.action === 'update_scene') {
                try {
                  const stagedPayload = await stageCurrentSceneForMiniStudio();
                  await bridge.updateBlenderRenderWindow({
                    type: 'scene_updated',
                    status: 'ready',
                    ...stagedPayload,
                  });
                } catch (err) {
                  reportError(err);
                }
              }
            });
            await listen('kite-open-files', (evt) => {
              externalOpenQueue = externalOpenQueue.then(() =>
                applyExternalOpenFilesPayload(evt?.payload)
              );
            });
            await listen('kite-agent-approval-resolved', (evt) => {
              const resolved = evt?.payload;
              if (resolved?.approval_id && resolved.status !== 'pending') {
                pendingApprovals.delete(resolved.approval_id);
                ui.onAgentApprovalResolved?.(resolved);
              }
            });
          })
          .catch(() => {});
      }
    }
    let startupOpen =
      tauriInvoke && !isWeek1SelfTest && !HAS_HANDOFF_PARAM
        ? await tauriInvoke('consume_startup_files').catch((err) => ({
            opened: false,
            errors: [formatError(err)],
          }))
        : null;
    const hasExplicitComplexParam = params.has('complex');
    const hasStartupStructureOrProject = Boolean(
      startupOpen?.selected_complex_id || startupOpen?.loaded_project
    );
    const shouldStartAtWelcome =
      bridge.transportKind === 'tauri-ipc' &&
      !isWeek1SelfTest &&
      !HAS_HANDOFF_PARAM &&
      !hasExplicitComplexParam &&
      !hasStartupStructureOrProject;
    if (startupOpen?.selected_complex_id && !startupOpen?.loaded_project) {
      activeComplex = String(startupOpen.selected_complex_id);
    } else if (shouldStartAtWelcome) {
      activeComplex = '';
    }

    const complexes = await bridge.listComplexes().catch(() => defaultComplexList);
    if (Array.isArray(complexes) && complexes.length > 0) {
      complexInventory = complexes;
      ui.setComplexOptions(complexes, activeComplex);
    }
    await logStage(`manifest ok: ${manifest?.version}, complexes=${complexes?.length}, tab=${activeTab}`);

    let pendingHandoff = null;
    if (HAS_HANDOFF_PARAM && bridge.transportKind === 'ws-daemon') {
      pendingHandoff = await bridge.getStudioHandoff().catch(() => null);
      if (pendingHandoff && typeof pendingHandoff === 'object') {
        if (pendingHandoff.complexId) {
          activeComplex = String(pendingHandoff.complexId);
        }
        if (pendingHandoff.sceneAppearance) {
          activeSceneAppearance = normalizeSceneAppearance(pendingHandoff.sceneAppearance);
          activePreset = activeSceneAppearance.presetId;
          if (activeSceneAppearance.presetId === 'active-scene') {
            lastActiveSceneAppearance = normalizeSceneAppearance(activeSceneAppearance);
          }
        }
        if (pendingHandoff.residueLabelConfig) {
          activeResidueLabelConfig = normalizeResidueLabelConfig(pendingHandoff.residueLabelConfig);
        }
        if (Array.isArray(complexInventory) && complexInventory.length > 0) {
          ui.setComplexOptions(complexInventory, activeComplex);
        }
      }
    }

    if (activeTab === 'studio') {
      await ensureStudioEngine();
    }

    await logStage(`loading complex ${activeComplex || 'welcome'}...`);
    ui.setSceneAppearance(activeSceneAppearance);
    ui.setResidueLabelConfig(activeResidueLabelConfig);
    if (startupOpen?.loaded_project) {
      ui.setWelcomeVisible?.(false);
      await applyLoadedProjectResponse(startupOpen.loaded_project);
    } else if (shouldStartAtWelcome) {
      ui.setWelcomeVisible?.(true);
    } else {
      ui.setWelcomeVisible?.(false);
      await selectComplex(activeComplex);
    }

    if (pendingHandoff) {
      if (Array.isArray(pendingHandoff.measurements) && pendingHandoff.measurements.length > 0) {
        activeMeasurements = [...pendingHandoff.measurements];
        ui.setMeasurements(activeMeasurements);
      }
      if (pendingHandoff.pose?.coords_centered?.length) {
        const hp = pendingHandoff.pose;
        activePose = {
          pose_id: hp.pose_id ?? 1,
          affinity_kcal: hp.affinity_kcal ?? null,
          coords_centered: hp.coords_centered,
        };
        activeBatchLigandId = hp.ligand_id ?? null;
        await ensureStudioReady();
        await engine.setLigandPoseStatic(hp.coords_centered, hp.affinity_kcal ?? null, {
          runId: hp.run_id ?? 0,
          poseId: hp.pose_id ?? 0,
          ligandId: hp.ligand_id ?? null,
        });
      }
      if (pendingHandoff.cameraSnapshot) {
        await ensureStudioReady();
        await engine.applyCameraSnapshot(pendingHandoff.cameraSnapshot);
        hasSyncedCamera = true;
        ui.setStudioSyncStatus('Synced from Desktop', 'ok');
      }
      syncResidueLabels();
    }

    await refreshLigandLibrary().catch(() => []);
    void refreshProjectAudit();
    if (Array.isArray(startupOpen?.errors) && startupOpen.errors.length > 0) {
      reportError(new Error(startupOpen.errors.join(' | ')));
    }
    await logStage(`complex ${activeComplex} loaded`);

    window.__KITE_STUDIO__ = {
      // Workbench Phase-2 automation hooks
      switchTab: (tab) => switchTab(tab),
      getActiveTab: () => activeTab,
      uploadReceptor: (fileInfo) => uploadReceptorFile(fileInfo),
      uploadLigands: (files) => uploadLigandFiles(files),
      listLigands: () => refreshLigandLibrary(),
      runBatchDocking: (opts = {}) => runBatchDocking(opts),
      runBatchRescoreTop: (opts = {}) => runBatchRescoreTop(opts),
      cancelBatchDocking: (batchId = activeBatchId) => cancelBatchDocking(batchId),
      exportBatchResults: (format = BatchExportFormat.Csv) => exportBatchResults(format),
      runAutoBox: (padding = 4.0) => runAutoBox(padding),
      runBlindBox: (padding = 4.0) => runBlindBox(padding),
      setGridBox: (box) => applyGridBox(box),
      getGridBox: () => ({ ...activeGridBox }),
      getReceptorPrep: () => activeReceptorPrep,
      getDockingSpec: () => ui.getDockingSpec(),
      getDockingConfig: () => ui.getDockingConfig(),
      setDockingConfig: (cfg) => ui.setDockingConfig(cfg),
      getPrepConfig: () => ui.getPrepConfig(),
      setPrepConfig: (prep) => ui.setPrepConfig(prep),
      getDockingCapabilities: () => activeCapabilities,
      runApexDoctor: (req = {}) => runApexDoctor(req),
      runApexCalibrate: (req = {}) => runApexCalibrate(req),
      runApexScore: (req = {}) => runApexScore(req),
      runApexRescore: (opts = {}) => runApexRescore(opts),
      runApexTypeRaw: (req = {}) => runApexTypeRaw(req),
      runApexVerifyScores: (req = {}) => runApexVerifyScores(req),
      getApexCitations: (req = {}) => getApexCitations(req),
      getApexLicenses: (req = {}) => getApexLicenses(req),
      runDocking: (opts = {}) => runDocking(opts),
      getDockingResult: () => activeDockingResult,
      selectPose: (poseId) => selectPose(poseId),
      comparePoses: (opts = {}) => comparePoses(opts),
      getPoseComparisonReport: () => activePoseComparisonReport,
      setCrystalOverlayVisible: (visible) => setCrystalOverlayVisible(visible),
      getCrystalOverlayVisible: () => showCrystalOverlay,
      setAnalyzeLigandTarget: (target) => selectAnalyzeLigandTarget(target),
      getAnalyzeLigandTarget: () => activeAnalyzeLigandTarget,
      getInteractions: () => activeInteractions,
      getSequence: () => activeSequenceReport,
      getDiagram2d: () => activeDiagram2dReport,
      setDiagram2dTheme: (themeId) => {
        activeDiagram2dTheme = ui.setDiagram2dTheme(themeId);
        return activeDiagram2dTheme;
      },
      exportDiagram2dSvg: () => ui.getDiagram2dSvg('kd2-export', { isExport: true }),
      setMeasurementMode: (mode) => setMeasurementMode(mode),
      measureGeometry: (req) => measureGeometry(req),
      clearMeasurements: () => clearMeasurements(),
      getMeasurements: () => [...activeMeasurements],
      superposeComplexes: (opts = {}) => runSuperpose(opts),
      clearSuperposeOverlay: () => clearSuperpose(),
      getSuperposeResult: () => activeSuperposeResult,
      focusSequenceResidue: (chain, resSeq) => focusSequenceResidue(chain, resSeq),
      getSelectedResidues: () => [...activeSelectedResidues],
      setSelectedResidues: (keys = [], opts = {}) => {
        activeSelectedResidues = ui.setSelectedResidues?.(keys, opts) || [];
        if (activeSelectedResidues.length === 0) activeSelectedResidue = null;
        if (molstarInitialized) molstar.setSelectedResidues?.(activeSelectedResidues);
        return [...activeSelectedResidues];
      },
      focusResidues: (keys = []) => (molstarInitialized ? molstar.focusResidues?.(keys) : false),
      getResidueOverrides: () => normalizeResidueOverrides(activeSceneAppearance?.residueOverrides),
      setResidueOverrides: (overrides = {}) =>
        updateSceneAppearance({
          ...activeSceneAppearance,
          residueOverrides: normalizeResidueOverrides(overrides),
        }),
      setRepresentations: (reps) => setRepresentations(reps),
      applyViewShortcut: (shortcutId) => applyViewShortcut(shortcutId),
      setResidueLabelConfig: (cfg) => setResidueLabelConfig(cfg),
      getResidueLabelConfig: () => ({ ...activeResidueLabelConfig, pinnedKeys: [...activeResidueLabelConfig.pinnedKeys] }),
      getResidueLabels: () => [...activeResidueLabels],
      setSceneAppearance: (app) => updateSceneAppearance(app),
      getSceneAppearance: () => normalizeSceneAppearance(activeSceneAppearance),
      setViewOptics: (vo, opts = {}) => applyViewOptics(vo, opts),
      getViewOptics: () => normalizeViewOptics(activeSceneAppearance?.viewOptics),
      autoFitPocketSlab: () => autoFitPocketSlab(),
      setSideViewVisible: (visible, pane = 'all') => {
        ui.setSideViewVisible?.(visible, pane);
        if (visible) refreshSideViewProfiles(pane);
      },
      getSideViewDepthProfile: (pane = activeTab === 'studio' ? 'studio' : 'molstar') =>
        pane === 'studio'
          ? (studioInitialized ? engine.getSideViewDepthProfile?.() : null)
          : (molstarInitialized ? molstar.getSideViewDepthProfile?.() : null),
      computeMolecularSurface: (req) => bridge.computeMolecularSurface(req),
      getSurfaceMetrics: () => latestSurfaceMetrics,
      focusResidue: (chain, resSeq) => focusResidue(chain, resSeq),
      focusLigand: () => focusLigand(),
      sendToStudio: () => sendToStudio(),
      syncFromMolstar: () => syncFromMolstar(),
      levelStudioCamera: () => levelStudioCamera(),
      openStudioInBrowser: () => openStudioInBrowser(),
      openBlenderStudio: () => openBlenderStudio(),
      stageCurrentBlenderScene: () => stageCurrentSceneForMiniStudio(),
      renderBlenderGalleryShot: (stageId, spec) => renderBlenderGalleryShot(stageId, spec),
      getBlenderCapabilities: () => activeBlenderCapabilities,
      refreshBlenderCapabilities: (p = null) => refreshBlenderCapabilities(p),
      getBlenderConfig: () => ui.getBlenderConfig?.() ?? null,
      getMolstarStats: () => (molstarInitialized ? molstar.getStats() : null),
      getCameraSnapshot: () => captureCurrentCameraSnapshot(),

      // Phase 3 Tab 4 MD Analysis automation hooks
      openMdSession: (req) => openMdSession(req),
      uploadMdSession: (req) => uploadMdSession(req),
      closeMdSession: () => closeMdSession(),
      getMdSession: () => mdSession,
      seekMdFrame: (frameIndex) => seekMdFrame(frameIndex),
      setMdPlaying: (playing) => setMdPlaying(playing),
      analyzeMdTrajectory: (req = {}) => analyzeMdTrajectory(req),
      getMdReport: () => mdReport,
      exportMdCsv: (kind = MdExportKind.TimeSeries) => exportMdCsv(kind),
      sendMdFrameToStudio: (frameIndex = mdFrameIndex) => snapshotMdFrameToComplex(frameIndex, 'studio'),
      saveProject: (opts = {}) => saveProject(opts),
      openProject: (fileOrNull = null) => openProject(fileOrNull),
      getProjectAudit: () => refreshProjectAudit(),
      getProjectAuditState: () => lastProjectAudit,

      // Week-1 verified automation hooks (100% preserved)
      getState: () => ({
        ...(studioInitialized ? engine.getState() : { stage: 'standby', complete: false, complex: activeComplex, preset: activePreset }),
        activeTab,
        studioReady: studioInitialized,
        molstarReady: molstarInitialized,
        transport: bridge.transportKind,
        manifest,
        lastBenchResult,
        activePoseId: activePose?.pose_id ?? null,
        interactionsCount: activeInteractions.length,
        error: window.__KITE_ERROR__ || null,
      }),
      getDiagnostics: () => ({
        ...(studioInitialized ? engine.getDiagnostics() : { gpu: null, oidn: null, deviceLostCount: 0 }),
        activeTab,
        studioReady: studioInitialized,
        molstarReady: molstarInitialized,
        transport: bridge.transportKind,
        manifest,
        lastBenchResult,
      }),
      getTransportKind: () => bridge.transportKind,
      getManifest: () => manifest,
      runIpcBench: (sizeBytes = 4194304) => runIpcBench(sizeBytes),
      runPoseStreamTest: async (count = 30) => {
        const handle = await startPoseStream(count);
        const stats = await handle.donePromise;
        return {
          runId: handle.runId,
          stats,
          poseInfo: engine.poseInfo,
        };
      },
      setPreset: (presetId, opts = {}) => selectPreset(presetId, opts),
      setComplex: (complexId) => selectComplex(complexId),
      exportStudioPngDataUrl: () => engine.exportPngDataUrl(),
      toggleAiBridge: (next) => toggleAiBridge(next),
      getAiBridgeState: () => ({
        enabled: aiBridgeClient.enabled,
        connected: aiBridgeClient.connected,
        uiRevision,
      }),
      getPendingApprovals: () => Array.from(pendingApprovals.values()),
      resolveAgentApproval: (approvalId, approved) =>
        tauriInvoke
          ? tauriInvoke('resolve_agent_approval', {
              approvalId: String(approvalId || ''),
              approved: Boolean(approved),
            })
          : Promise.reject(new Error('Tauri IPC required for trusted UI approval resolution')),
    };

    if (tauriInvoke) {
      const initAiSt = await tauriInvoke('get_ai_bridge_status').catch(() => null);
      aiBridgeClient.enabled = Boolean(initAiSt?.enabled);
      ui.setAiBridgeBadge?.({ enabled: aiBridgeClient.enabled, connected: false });
      if (aiBridgeClient.enabled && initAiSt?.ws_url && initAiSt?.ui_token) {
        connectAiBridgeWs(initAiSt.ws_url, initAiSt.ui_token);
      }
      if (bridge.isCopilotSupported() && !HIDE_HUD && !isWeek1SelfTest) {
        ui.setCopilotSupported?.(true);
        const [cfgView, history] = await Promise.all([
          bridge.getCopilotConfig().catch(() => null),
          bridge.getCopilotHistory().catch(() => []),
        ]);
        ui.setCopilotState?.({
          configView: cfgView,
          messages: Array.isArray(history) ? history : [],
        });
        if (cfgView?.config?.enabled) {
          await syncInAppUiRelay(true).catch(() => {});
        }
      }
    } else if (
      bridge.transportKind === 'ws-daemon' &&
      params.get('ai_bridge') === '1' &&
      params.get('token')
    ) {
      const daemonParam = params.get('daemon') || window.location.origin;
      const wsBase = daemonParam.replace(/^http:/i, 'ws:');
      aiBridgeClient.enabled = true;
      connectAiBridgeWs(`${wsBase.replace(/\/$/, '')}/api/agent/ui-ws`, params.get('token'));
    }

    // Optional Week-1 automated WebView2 verification when KITE_WEEK1_REPORT_PATH is set
    if (isWeek1SelfTest && tauriInvoke) {
      const invoke = tauriInvoke;
      const waitRenderComplete = async (label, timeoutMs = 120000) => {
        const deadline = performance.now() + timeoutMs;
        let lastLog = 0;
        while (performance.now() < deadline) {
          if (window.__KITE_ERROR__) throw new Error(window.__KITE_ERROR__);
          const st = engine.getState();
          if (performance.now() - lastLog > 3000) {
            lastLog = performance.now();
            await logStage(`${label} stage=${st.stage} samples=${st.samples?.avg?.toFixed(1) ?? 0}/${st.targetSamples}`);
          }
          if (st.complete) return st;
          await new Promise((r) => setTimeout(r, 250));
        }
        throw new Error(`Timeout waiting for WebView2 WebGPU render completion (${label})`);
      };

      try {
        const primaryState = await waitRenderComplete('2HYY', 90000);
        await logStage(`2HYY complete in ${primaryState.renderElapsedMs} ms!`);
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const pngBuf = await new Promise((resolve, reject) => {
          ui.canvas.toBlob((blob) => {
            if (!blob) reject(new Error('canvas.toBlob returned null'));
            else blob.arrayBuffer().then(resolve, reject);
          }, 'image/png');
        });
        const savedPngBytes = await invoke('save_week1_png', new Uint8Array(pngBuf));
        await logStage(`saved WebView2 PNG (${savedPngBytes} bytes)`);

        const ipcRuns = [];
        for (let i = 0; i < 3; i++) {
          ipcRuns.push(await runIpcBench(4194304));
        }
        await logStage(`IPC 4MiB runs: ${ipcRuns.map((r) => r.roundTripMs.toFixed(2)).join(', ')} ms`);

        const poseStreamRes = await window.__KITE_STUDIO__.runPoseStreamTest(24);
        await logStage(`Pose stream done: ${JSON.stringify(poseStreamRes.stats)}`);

        await selectComplex('3HTB');
        const htbState = await waitRenderComplete('3HTB', 90000);
        await logStage(`3HTB complete in ${htbState.renderElapsedMs} ms!`);

        const report = {
          status: 'PASS',
          timestamp: new Date().toISOString(),
          userAgent: navigator.userAgent,
          transport: bridge.transportKind,
          manifest,
          savedPngBytes,
          render2HYY: {
            preset: primaryState.preset,
            triangles: primaryState.triangles,
            geomBuildMs: primaryState.buildMs,
            renderElapsedMs: primaryState.renderElapsedMs,
            samples: primaryState.samples,
          },
          render3HTB: {
            preset: htbState.preset,
            triangles: htbState.triangles,
            geomBuildMs: htbState.buildMs,
            renderElapsedMs: htbState.renderElapsedMs,
            samples: htbState.samples,
          },
          ipc4MiBRuns: ipcRuns,
          poseStreamTest: poseStreamRes,
          diagnostics: window.__KITE_STUDIO__.getDiagnostics(),
        };
        const safeJson = (obj) =>
          JSON.stringify(obj, (_k, v) => (typeof v === 'bigint' ? v.toString() : v), 2);
        await invoke('finish_week1_self_test', { reportJson: safeJson(report) });
      } catch (err) {
        await logStage(`self-test inner FAIL: ${err?.stack || err}`);
        const failReport = {
          status: 'FAIL',
          error: err?.stack || err?.message || String(err),
          diagnostics: engine.getDiagnostics(),
        };
        await invoke('finish_week1_self_test', {
          reportJson: JSON.stringify(failReport, (_k, v) => (typeof v === 'bigint' ? v.toString() : v), 2),
        });
      }
    }
  } catch (err) {
    reportError(err);
    await logStage(`bootstrap outer FAIL: ${err?.stack || err}`);
    if (isWeek1SelfTest && tauriInvoke) {
      const failReport = {
        status: 'FAIL',
        stage: 'bootstrap',
        error: err?.stack || err?.message || String(err),
        diagnostics: engine.getDiagnostics(),
      };
      await tauriInvoke('finish_week1_self_test', {
        reportJson: JSON.stringify(failReport, (_k, v) => (typeof v === 'bigint' ? v.toString() : v), 2),
      }).catch(() => {});
    }
  }
}

bootstrap();
