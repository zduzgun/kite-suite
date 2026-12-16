import {
  BatchExportFormat,
  KiteErrorCode,
  KiteStudioError,
  MdAlignMode,
  MdExportKind,
} from './dockingConfig.js';
import {
  isAllowedExternalUrl,
  normalizeMolecularSurfaceRequest,
} from './bridgeUtils.js';
import { TauriTransport } from './transports/tauriTransport.js';
import { WsTransport } from './transports/wsTransport.js';
import { StaticFallbackTransport } from './transports/staticFallbackTransport.js';

export { normalizeMolecularSurfaceRequest, TauriTransport, WsTransport, StaticFallbackTransport };

export class KiteBridge {
  constructor(options = {}) {
    const search = typeof window !== 'undefined' ? window.location.search : '';
    const params = new URLSearchParams(search);
    const daemonParam = options.daemonUrl || params.get('daemon');
    const tokenParam = options.token || params.get('token');
    this._rawPdbCache = new Map();

    if (typeof window !== 'undefined' && window.__TAURI_INTERNALS__) {
      this.transport = new TauriTransport();
    } else if (daemonParam) {
      this.transport = new WsTransport(daemonParam, tokenParam);
    } else {
      this.transport = new StaticFallbackTransport();
    }
  }

  get transportKind() {
    return this.transport.kind;
  }

  getManifest() {
    return this.transport.getManifest();
  }

  listComplexes() {
    return this.transport.listComplexes();
  }

  loadComplexPdb(id) {
    return this.transport.loadComplexPdb(id);
  }

  async loadRawPdbText(id) {
    const key = String(id).toUpperCase();
    if (this._rawPdbCache.has(key)) {
      return this._rawPdbCache.get(key);
    }
    if (typeof this.transport.getRawPdbText === 'function') {
      const local = await this.transport.getRawPdbText(id);
      if (local) {
        this._rawPdbCache.set(key, local);
        return local;
      }
    }
    const file = `./data/${encodeURIComponent(key)}.pdb`;
    const resp = await fetch(file);
    if (!resp.ok) {
      throw new Error(`Failed to fetch raw PDB asset ${file} (${resp.status})`);
    }
    const text = await resp.text();
    this._rawPdbCache.set(key, text);
    return text;
  }

  uploadReceptor(req) {
    return this.transport.uploadReceptor(req);
  }

  uploadLigands(req) {
    return this.transport.uploadLigands(req);
  }

  listLigands() {
    return this.transport.listLigands();
  }

  removeLigand(ligandId) {
    return this.transport.removeLigand(ligandId);
  }

  clearLigands() {
    return this.transport.clearLigands();
  }

  getReceptorPrep(id, prepConfig = null) {
    return this.transport.getReceptorPrep(id, prepConfig);
  }

  autoGridBox(id, padding = 4.0) {
    return this.transport.autoGridBox(id, padding);
  }

  wholeReceptorGridBox(id, padding = 4.0) {
    return this.transport.wholeReceptorGridBox(id, padding);
  }

  analyzeInteractions(id, centeredCoords = null, ligandId = null) {
    return this.transport.analyzeInteractions(id, centeredCoords, ligandId);
  }

  getComplexSequence(id, options = {}) {
    return this.transport.getComplexSequence(id, options);
  }

  getInteractionDiagram2d(id, options = {}) {
    return this.transport.getInteractionDiagram2d(id, options);
  }

  measureGeometry(req) {
    return this.transport.measureGeometry(req);
  }

  superposeComplexes(req) {
    return this.transport.superposeComplexes(req);
  }

  computeMolecularSurface(req) {
    return this.transport.computeMolecularSurface?.(req) ?? Promise.resolve(null);
  }

  pickBinaryFile(kind = 'kite') {
    return this.transport.pickBinaryFile?.(kind) ?? Promise.resolve(null);
  }

  pickMdFile(kind = 'topology') {
    return this.transport.pickMdFile?.(kind) ?? Promise.resolve(null);
  }

  openStudioInBrowser(handoff = null, options = {}) {
    return this.transport.openStudioInBrowser?.(handoff, options) ?? Promise.resolve(null);
  }

  getStudioHandoff() {
    return this.transport.getStudioHandoff?.() ?? Promise.resolve(null);
  }

  getBlenderCapabilities(blenderBinPath = null) {
    return (
      this.transport.getBlenderCapabilities?.(blenderBinPath) ??
      Promise.resolve({
        available: false,
        resolved_path: null,
        version: null,
        candidates: [],
        env_override_set: false,
        bridge_probe: null,
      })
    );
  }

  probeBlenderBridge(blenderBinPath = null) {
    return (
      this.transport.probeBlenderBridge?.(blenderBinPath) ??
      this.getBlenderCapabilities(blenderBinPath)
    );
  }

  stageBlenderScene(glbBytes) {
    if (typeof this.transport.stageBlenderScene === 'function') {
      return this.transport.stageBlenderScene(glbBytes);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.ExternalBinaryFailed,
        message: 'External Blender transport is unavailable.',
        field: 'blender_bin_path',
      })
    );
  }

  getStagedBlenderGlb(stageId) {
    if (typeof this.transport.getStagedBlenderGlb === 'function') {
      return this.transport.getStagedBlenderGlb(stageId);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.ExternalBinaryFailed,
        message: 'External Blender GLB stage transport is unavailable.',
        field: 'stage_id',
      })
    );
  }

  runBlenderRender(stageId, manifest, options = {}) {
    if (typeof this.transport.runBlenderRender === 'function') {
      return this.transport.runBlenderRender(stageId, manifest, options);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.ExternalBinaryFailed,
        message: 'External Blender transport is unavailable.',
        field: 'blender_bin_path',
      })
    );
  }

  getBlenderRenderPng(renderId) {
    if (typeof this.transport.getBlenderRenderPng === 'function') {
      return this.transport.getBlenderRenderPng(renderId);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.ExternalBinaryFailed,
        message: 'External Blender transport is unavailable.',
        field: 'blender_bin_path',
      })
    );
  }

  getBlenderRenderOutput(renderId) {
    if (typeof this.transport.getBlenderRenderOutput === 'function') {
      return this.transport.getBlenderRenderOutput(renderId);
    }
    return this.getBlenderRenderPng(renderId);
  }

  cancelBlenderRender() {
    return this.transport.cancelBlenderRender?.() ?? Promise.resolve(false);
  }

  renderLiveBlenderFrame(stageId, manifest) {
    if (typeof this.transport.renderLiveBlenderFrame === 'function') {
      return this.transport.renderLiveBlenderFrame(stageId, manifest);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.ExternalBinaryFailed,
        message: 'Live Blender worker transport is unavailable.',
        field: 'blender_bin_path',
      })
    );
  }

  stopLiveBlenderWorker() {
    return this.transport.stopLiveBlenderWorker?.() ?? Promise.resolve(false);
  }

  acknowledgeBlenderIntro(version = 1) {
    return this.transport.acknowledgeBlenderIntro?.(version) ?? Promise.resolve(0);
  }

  getBlenderBridgeScript() {
    return this.transport.getBlenderBridgeScript?.() ?? Promise.resolve(null);
  }

  openExternalUrl(url) {
    const href = String(url || '').trim();
    if (!isAllowedExternalUrl(href)) {
      return Promise.resolve(false);
    }
    if (typeof this.transport.openExternalUrl === 'function') {
      return this.transport.openExternalUrl(href);
    }
    globalThis.open?.(href, '_blank', 'noopener,noreferrer');
    return Promise.resolve(true);
  }

  openBlenderRenderWindow(initialState = null) {
    return this.transport.openBlenderRenderWindow?.(initialState) ?? Promise.resolve(false);
  }

  updateBlenderRenderWindow(payload) {
    return this.transport.updateBlenderRenderWindow?.(payload) ?? Promise.resolve();
  }

  getBlenderViewerState() {
    return this.transport.getBlenderViewerState?.() ?? Promise.resolve({ status: 'idle' });
  }

  requestBlenderStudioAction(payload) {
    return this.transport.requestBlenderStudioAction?.(payload) ?? Promise.resolve(false);
  }

  openBlenderBlendFile(blendPath, blenderBinPath = null) {
    if (typeof this.transport.openBlenderBlendFile === 'function') {
      return this.transport.openBlenderBlendFile(blendPath, blenderBinPath);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.ExternalBinaryFailed,
        message: 'Opening .blend scenes requires the KITE Studio desktop shell.',
        field: 'blender_bin_path',
      })
    );
  }

  openMdSession(req) {
    return this.transport.openMdSession(req);
  }

  uploadMdSession(req) {
    return this.transport.uploadMdSession(req);
  }

  listMdSessions() {
    return this.transport.listMdSessions?.() ?? Promise.resolve([]);
  }

  closeMdSession(sessionId) {
    return this.transport.closeMdSession?.(sessionId) ?? Promise.resolve(false);
  }

  getMdTopologyPdb(sessionId) {
    return this.transport.getMdTopologyPdb(sessionId);
  }

  getMdFrame(sessionId, frameIndex = 0, alignMode = MdAlignMode.Ca, smoothWindow = 0) {
    return this.transport.getMdFrame(sessionId, frameIndex, alignMode, smoothWindow);
  }

  analyzeMdTrajectory(req) {
    return this.transport.analyzeMdTrajectory(req);
  }

  exportMdCsv(sessionId, kind = MdExportKind.TimeSeries) {
    return this.transport.exportMdCsv(sessionId, kind);
  }

  snapshotMdFrameToComplex(sessionId, frameIndex = 0, alignMode = MdAlignMode.Ca) {
    return this.transport.snapshotMdFrameToComplex(sessionId, frameIndex, alignMode);
  }

  runDockingJob(spec, options = {}) {
    return this.transport.runDockingJob(spec, options);
  }

  runBatchDocking(spec, options = {}) {
    return this.transport.runBatchDocking(spec, options);
  }

  runBatchRescoreTop(req, options = {}) {
    return this.transport.runBatchRescoreTop(req, options);
  }

  cancelBatchDocking(batchId = null) {
    return this.transport.cancelBatchDocking(batchId);
  }

  getBatchReport(batchId) {
    return this.transport.getBatchReport(batchId);
  }

  exportBatchResults(batchId, format = BatchExportFormat.Csv) {
    return this.transport.exportBatchResults(batchId, format);
  }

  resolveCampaign(spec) {
    return this.transport.resolveCampaign(spec);
  }

  pickCampaignOutputDir() {
    if (typeof this.transport.pickCampaignOutputDir === 'function') {
      return this.transport.pickCampaignOutputDir();
    }
    return Promise.resolve(null);
  }

  openOutputFolder(path) {
    if (typeof this.transport.openOutputFolder === 'function') {
      return this.transport.openOutputFolder(path);
    }
    return Promise.resolve(false);
  }

  exportCampaignBundle(req) {
    return this.transport.exportCampaignBundle(req);
  }

  writeCampaignBundleArtifact(req) {
    return this.transport.writeCampaignBundleArtifact(req);
  }

  runMultiProteinBatchDocking(spec, options = {}) {
    return this.transport.runMultiProteinBatchDocking(spec, options);
  }

  getMultiProteinReport(matrixId) {
    return this.transport.getMultiProteinReport(matrixId);
  }

  exportMultiProteinResults(matrixId, format = BatchExportFormat.Csv) {
    return this.transport.exportMultiProteinResults(matrixId, format);
  }

  saveExportedFile(payload) {
    return this.transport.saveExportedFile?.(payload) ?? Promise.resolve(null);
  }

  getDockingCapabilities() {
    return this.transport.getDockingCapabilities();
  }

  runApexDoctor(req = {}) {
    return this.transport.runApexDoctor(req);
  }

  runApexCalibrate(req = {}) {
    return this.transport.runApexCalibrate(req);
  }

  runApexScore(req) {
    return this.transport.runApexScore(req);
  }

  runApexRescore(req, options = {}) {
    return this.transport.runApexRescore(req, options);
  }

  runUniversalScoreBatch(req, options = {}) {
    return this.transport.runUniversalScoreBatch(req, options);
  }

  runExternalDockerAffinity(req, options = {}) {
    return this.transport.runExternalDockerAffinity(req, options);
  }

  runApexSupport(req, options = {}) {
    return this.transport.runApexSupport(req, options);
  }

  evaluateAffinityBenchmark(req) {
    return this.transport.evaluateAffinityBenchmark(req);
  }

  pickAffinityPath(kind = 'kaff_weights') {
    return this.transport.pickAffinityPath?.(kind) ?? Promise.resolve(null);
  }

  comparePoses(req) {
    return this.transport.comparePoses(req);
  }

  runApexTypeRaw(req) {
    return this.transport.runApexTypeRaw(req);
  }

  runApexVerifyScores(req) {
    return this.transport.runApexVerifyScores(req);
  }

  getApexCitations(req = {}) {
    return this.transport.getApexCitations(req);
  }

  getApexLicenses(req = {}) {
    return this.transport.getApexLicenses(req);
  }

  getProjectAudit() {
    return (
      this.transport.getProjectAudit?.() ??
      Promise.resolve({
        active_project: null,
        integrity: null,
        run_manifests: [],
        uploaded_receptors: 0,
        ligands: 0,
        batch_reports: 0,
        md_sessions: 0,
        provenance_entries: 0,
      })
    );
  }

  saveProject(req = {}) {
    return this.transport.saveProject(req);
  }

  loadProject(fileOrBytes = null) {
    return this.transport.loadProject(fileOrBytes);
  }

  inspectProject(fileOrBytes) {
    return this.transport.inspectProject(fileOrBytes);
  }

  benchBinaryRoundTrip(sizeBytes = 4194304) {
    return this.transport.benchBinaryRoundTrip(sizeBytes);
  }

  startPoseStream(id, count = 60, onPose, options = {}) {
    return this.transport.startPoseStream(id, count, onPose, options);
  }

  isCopilotSupported() {
    return this.transportKind === 'tauri-ipc' || this.transportKind === 'tauri';
  }

  listPendingAgentApprovals() {
    return this.transport.listPendingAgentApprovals?.() ?? Promise.resolve([]);
  }

  resolveAgentApproval(approvalId, approved) {
    if (typeof this.transport.resolveAgentApproval === 'function') {
      return this.transport.resolveAgentApproval(approvalId, approved);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.RequiresLiveWindow,
        message: 'Agent approvals are only available in the desktop Tauri application.',
      })
    );
  }

  getCopilotConfig() {
    return this.transport.getCopilotConfig?.() ?? Promise.resolve(null);
  }

  saveCopilotConfig(config) {
    if (typeof this.transport.saveCopilotConfig === 'function') {
      return this.transport.saveCopilotConfig(config);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.RequiresLiveWindow,
        message: 'AI Co-Pilot configuration requires the desktop Tauri application.',
      })
    );
  }

  setCopilotApiKey(provider, apiKey, baseUrl = null) {
    if (typeof this.transport.setCopilotApiKey === 'function') {
      return this.transport.setCopilotApiKey(provider, apiKey, baseUrl);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.RequiresLiveWindow,
        message: 'AI Co-Pilot credential storage requires the desktop Tauri application.',
      })
    );
  }

  clearCopilotApiKey(provider) {
    if (typeof this.transport.clearCopilotApiKey === 'function') {
      return this.transport.clearCopilotApiKey(provider);
    }
    return Promise.resolve(null);
  }

  testCopilotProvider(config = null) {
    if (typeof this.transport.testCopilotProvider === 'function') {
      return this.transport.testCopilotProvider(config);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.RequiresLiveWindow,
        message: 'AI Co-Pilot provider check requires the desktop Tauri application.',
      })
    );
  }

  listCopilotModels(opts = {}) {
    if (typeof this.transport.listCopilotModels === 'function') {
      return this.transport.listCopilotModels(opts);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.RequiresLiveWindow,
        message: 'AI Co-Pilot model discovery requires the desktop Tauri application.',
      })
    );
  }

  getCopilotHistory() {
    return this.transport.getCopilotHistory?.() ?? Promise.resolve([]);
  }

  clearCopilotHistory() {
    return this.transport.clearCopilotHistory?.() ?? Promise.resolve(false);
  }

  sendCopilotMessage(prompt, onEvent = null) {
    if (typeof this.transport.sendCopilotMessage === 'function') {
      return this.transport.sendCopilotMessage(prompt, onEvent);
    }
    return Promise.reject(
      new KiteStudioError({
        code: KiteErrorCode.RequiresLiveWindow,
        message: 'AI Co-Pilot requires the desktop Tauri application.',
      })
    );
  }

  cancelCopilotTurn() {
    return this.transport.cancelCopilotTurn?.() ?? Promise.resolve(false);
  }

  pickCopilotPath(mode = 'folder') {
    if (typeof this.transport.pickCopilotPath === 'function') {
      return this.transport.pickCopilotPath(mode);
    }
    return Promise.resolve(null);
  }
}

export function createKiteBridge(options) {
  return new KiteBridge(options);
}
