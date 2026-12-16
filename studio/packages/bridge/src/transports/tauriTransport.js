import {
  FrameKind,
  decodeKiteFrame,
  decodeMeshChunkFrame,
  decodePosePayload,
  decodeTrajectoryFrame,
} from '../proto.js';
import {
  BatchExportFormat,
  KiteErrorCode,
  KiteStudioError,
  MdAlignMode,
  MdExportKind,
  normalizeBatchDockingSpec,
  normalizeBridgeError,
  normalizeDockingSpec,
  normalizeMdAnalyzeRequest,
  normalizeMeasureGeometryRequest,
  normalizeMultiProteinBatchSpec,
  normalizeSuperposeRequest,
  validateBatchDockingSpecClient,
  validateDockingSpecClient,
  validateMeasureGeometryRequestClient,
  validateMultiProteinBatchSpecClient,
  validateSuperposeRequestClient,
} from '../dockingConfig.js';
import {
  isAllowedExternalUrl,
  normalizeExportFormat,
  exportMimeType,
  exportFilename,
  exportMultiProteinFilename,
  normalizeMolecularSurfaceRequest,
  toUint8Array,
  normalizeCoordsArg,
  decodeTopologyPayload,
  createLatestWinsDispatcher,
  nextRequestId,
} from '../bridgeUtils.js';

export class TauriTransport {
  constructor() {
    this.kind = 'tauri-ipc';
    this._corePromise = null;
    this._activeStreamStop = null;
  }

  async _core() {
    if (!this._corePromise) {
      this._corePromise = import('@tauri-apps/api/core');
    }
    return this._corePromise;
  }

  async _invoke(cmd, args) {
    try {
      const { invoke } = await this._core();
      return await invoke(cmd, args);
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async listPendingAgentApprovals() {
    return this._invoke('list_pending_agent_approvals');
  }

  async resolveAgentApproval(approvalId, approved) {
    return this._invoke('resolve_agent_approval', {
      approvalId: String(approvalId || ''),
      approved: Boolean(approved),
    });
  }

  async getCopilotConfig() {
    return this._invoke('get_copilot_config');
  }

  async saveCopilotConfig(config) {
    return this._invoke('save_copilot_config', { config });
  }

  async setCopilotApiKey(provider, apiKey, baseUrl = null) {
    return this._invoke('set_copilot_api_key', {
      provider,
      apiKey: String(apiKey || ''),
      baseUrl: baseUrl ? String(baseUrl) : null,
    });
  }

  async clearCopilotApiKey(provider) {
    return this._invoke('clear_copilot_api_key', { provider });
  }

  async testCopilotProvider(config = null) {
    return this._invoke('test_copilot_provider', { config: config ?? null });
  }

  async listCopilotModels({ provider, baseUrl = null, cliFlavor = null } = {}) {
    return this._invoke('list_copilot_models', {
      provider,
      baseUrl: baseUrl ? String(baseUrl) : null,
      cliFlavor: cliFlavor ? String(cliFlavor) : null,
    });
  }

  async getCopilotHistory() {
    return this._invoke('get_copilot_history');
  }

  async clearCopilotHistory() {
    return this._invoke('clear_copilot_history');
  }

  async sendCopilotMessage(prompt, onEvent = null) {
    const { invoke, Channel } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    const onEventChannel = new Channel();
    onEventChannel.onmessage = (evt) => {
      if (evt) onEvent?.(evt);
    };
    try {
      return await invoke('send_copilot_message', {
        prompt: String(prompt || ''),
        onEvent: onEventChannel,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async cancelCopilotTurn() {
    return this._invoke('cancel_copilot_turn');
  }

  async pickCopilotPath(mode = 'folder') {
    return this._invoke('pick_copilot_path', { mode: String(mode || 'folder') });
  }

  async getManifest() {
    return this._invoke('get_runtime_manifest');
  }

  async listComplexes() {
    return this._invoke('list_complexes');
  }

  async loadComplexPdb(id) {
    const requestId = nextRequestId();
    const t0 = performance.now();
    const buf = await this._invoke('load_complex_frame', { id, requestId: Number(requestId) });
    const roundTripMs = performance.now() - t0;
    return decodeTopologyPayload(id, buf, roundTripMs);
  }

  async getReceptorPrep(id, prepConfig = null) {
    if (prepConfig !== null && prepConfig !== undefined) {
      return this._invoke('inspect_receptor_prep_with_config', { id, prep: prepConfig });
    }
    return this._invoke('inspect_receptor_prep', { id });
  }

  async autoGridBox(id, padding = 4.0) {
    return this._invoke('auto_grid_box', { id, paddingAngstrom: padding });
  }

  async wholeReceptorGridBox(id, padding = 4.0) {
    return this._invoke('whole_receptor_grid_box', { id, paddingAngstrom: padding });
  }

  async analyzeInteractions(id, centeredCoords = null, ligandId = null) {
    return this._invoke('analyze_interactions', {
      id,
      centeredLigandCoords: normalizeCoordsArg(centeredCoords),
      ligandId: ligandId ?? null,
    });
  }

  async getComplexSequence(id, options = {}) {
    const ligandId = options?.ligandId ?? options?.ligand_id ?? null;
    const centeredCoords = options?.centeredCoords ?? options?.centeredLigandCoords ?? null;
    return this._invoke('get_complex_sequence', {
      id,
      ligandId: ligandId ?? null,
      centeredLigandCoords: normalizeCoordsArg(centeredCoords),
    });
  }

  async getInteractionDiagram2d(id, options = {}) {
    const ligandId = options?.ligandId ?? options?.ligand_id ?? null;
    const centeredCoords = options?.centeredCoords ?? options?.centeredLigandCoords ?? null;
    return this._invoke('get_interaction_diagram_2d', {
      id,
      ligandId: ligandId ?? null,
      centeredLigandCoords: normalizeCoordsArg(centeredCoords),
    });
  }

  async measureGeometry(req) {
    const normalized = normalizeMeasureGeometryRequest(req);
    validateMeasureGeometryRequestClient(normalized);
    return this._invoke('measure_geometry', { req: normalized });
  }

  async superposeComplexes(req) {
    const normalized = normalizeSuperposeRequest(req);
    validateSuperposeRequestClient(normalized);
    return this._invoke('superpose_complexes', { request: normalized });
  }

  async computeMolecularSurface(req) {
    const normalized = normalizeMolecularSurfaceRequest(req);
    const requestId = nextRequestId();
    const buf = await this._invoke('compute_molecular_surface', {
      req: normalized,
      requestId: Number(requestId),
    });
    return decodeMeshChunkFrame(buf, { verifyChecksum: true });
  }

  async pickBinaryFile(kind = 'kite') {
    return this._invoke('pick_binary_file', { kind: String(kind || 'kite') });
  }

  async pickAffinityPath(kind = 'kaff_weights') {
    return this._invoke('pick_affinity_path', { kind: String(kind || 'kaff_weights') });
  }

  async pickMdFile(kind = 'topology') {
    return this._invoke('pick_md_file', { kind: String(kind || 'topology') });
  }

  async openStudioInBrowser(handoff = null, options = {}) {
    return this._invoke('open_studio_in_browser', {
      handoff: handoff ?? null,
      openBrowser: options?.openBrowser ?? true,
    });
  }

  async getBlenderCapabilities(blenderBinPath = null) {
    const trimmed =
      typeof blenderBinPath === 'string' && blenderBinPath.trim() ? blenderBinPath.trim() : null;
    return this._invoke('get_blender_capabilities', { blenderBinPath: trimmed });
  }

  async probeBlenderBridge(blenderBinPath = null) {
    const trimmed =
      typeof blenderBinPath === 'string' && blenderBinPath.trim() ? blenderBinPath.trim() : null;
    return this._invoke('probe_blender_bridge', { blenderBinPath: trimmed });
  }

  async stageBlenderScene(glbBytes) {
    const payloadBytes = toUint8Array(glbBytes);
    const { invoke } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    try {
      return await invoke('stage_blender_scene', payloadBytes);
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async getStagedBlenderGlb(stageId) {
    const raw = await this._invoke('get_staged_blender_glb', {
      stageId: String(stageId || ''),
    });
    return toUint8Array(raw);
  }

  async runBlenderRender(stageId, manifest, { onProgress } = {}) {
    const { invoke, Channel } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    const progressChannel = new Channel();
    progressChannel.onmessage = (evt) => {
      if (evt) onProgress?.(evt);
    };
    try {
      return await invoke('run_blender_render', {
        stageId: String(stageId || ''),
        manifest,
        onProgress: progressChannel,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async getBlenderRenderPng(renderId) {
    const raw = await this._invoke('get_blender_render_png', {
      renderId: String(renderId || ''),
    });
    return toUint8Array(raw);
  }

  async getBlenderRenderOutput(renderId) {
    const raw = await this._invoke('get_blender_render_output', {
      renderId: String(renderId || ''),
    });
    return toUint8Array(raw);
  }

  async cancelBlenderRender() {
    return this._invoke('cancel_blender_render');
  }

  async renderLiveBlenderFrame(stageId, manifest) {
    return this._invoke('render_live_blender_frame', {
      stageId: String(stageId || ''),
      manifest,
    });
  }

  async stopLiveBlenderWorker() {
    return this._invoke('stop_live_blender_worker');
  }

  async acknowledgeBlenderIntro(version = 1) {
    return this._invoke('acknowledge_blender_intro', { version: Number(version) || 1 });
  }

  async getBlenderBridgeScript() {
    return this._invoke('get_blender_bridge_script');
  }

  async openExternalUrl(url) {
    const href = String(url || '').trim();
    if (!isAllowedExternalUrl(href)) return false;
    return this._invoke('open_external_url', { url: href });
  }

  async openBlenderRenderWindow(initialState = null) {
    return this._invoke('open_blender_render_window', { initialState: initialState ?? null });
  }

  async updateBlenderRenderWindow(payload) {
    return this._invoke('update_blender_render_window', { payload });
  }

  async getBlenderViewerState() {
    return this._invoke('get_blender_viewer_state');
  }

  async requestBlenderStudioAction(payload) {
    return this._invoke('request_blender_studio_action', { payload });
  }

  async openBlenderBlendFile(blendPath, blenderBinPath = null) {
    return this._invoke('open_blender_blend_file', {
      blendPath: String(blendPath || ''),
      blenderBinPath: blenderBinPath ? String(blenderBinPath) : null,
    });
  }

  async openMdSession(req) {
    return this._invoke('md_open_session', {
      req: {
        topology_path: String(req?.topology_path ?? req?.topologyPath ?? '').trim(),
        trajectory_path: req?.trajectory_path ?? req?.trajectoryPath ?? null,
        strip_solvent: req?.strip_solvent ?? req?.stripSolvent ?? true,
        ligand_res: req?.ligand_res ?? req?.ligandRes ?? null,
      },
    });
  }

  async uploadMdSession(req) {
    return this._invoke('md_upload_session', {
      req: {
        topology_filename: String(req?.topology_filename ?? req?.topologyFilename ?? 'topology.pdb'),
        topology_content: String(req?.topology_content ?? req?.topologyContent ?? ''),
        trajectory_filename: req?.trajectory_filename ?? req?.trajectoryFilename ?? null,
        trajectory_base64: req?.trajectory_base64 ?? req?.trajectoryBase64 ?? null,
        strip_solvent: req?.strip_solvent ?? req?.stripSolvent ?? true,
        ligand_res: req?.ligand_res ?? req?.ligandRes ?? null,
      },
    });
  }

  async listMdSessions() {
    return this._invoke('md_list_sessions');
  }

  async closeMdSession(sessionId) {
    return this._invoke('md_close_session', { sessionId: String(sessionId || '') });
  }

  async getMdTopologyPdb(sessionId) {
    return this._invoke('md_get_topology_pdb', { sessionId: String(sessionId || '') });
  }

  async getMdFrame(sessionId, frameIndex = 0, alignMode = MdAlignMode.Ca, smoothWindow = 0) {
    const requestId = nextRequestId();
    const smooth = Math.max(0, Math.min(15, Math.trunc(Number(smoothWindow) || 0)));
    const buf = await this._invoke('md_get_frame', {
      sessionId: String(sessionId || ''),
      frameIndex: Number(frameIndex) || 0,
      alignMode: String(alignMode || MdAlignMode.Ca),
      smoothWindow: smooth,
      requestId: Number(requestId),
    });
    return decodeTrajectoryFrame(buf, { verifyChecksum: true });
  }

  async analyzeMdTrajectory(req) {
    const normalized = normalizeMdAnalyzeRequest(req);
    return this._invoke('md_analyze_trajectory', { req: normalized });
  }

  async exportMdCsv(sessionId, kind = MdExportKind.TimeSeries) {
    const k = Object.values(MdExportKind).includes(kind) ? kind : MdExportKind.TimeSeries;
    const raw = await this._invoke('md_export_csv', {
      sessionId: String(sessionId || ''),
      kind: k,
    });
    return {
      filename: `${sessionId}_${k}.csv`,
      mimeType: 'text/csv; charset=utf-8',
      bytes: toUint8Array(raw),
    };
  }

  async snapshotMdFrameToComplex(sessionId, frameIndex = 0, alignMode = MdAlignMode.Ca) {
    return this._invoke('md_snapshot_to_complex', {
      sessionId: String(sessionId || ''),
      frameIndex: Number(frameIndex) || 0,
      alignMode: String(alignMode || MdAlignMode.Ca),
    });
  }

  async uploadReceptor({ filename, content, id = null, format = null }) {
    return this._invoke('upload_receptor', {
      req: {
        filename,
        content,
        id: id ?? null,
        format: format ?? null,
      },
    });
  }

  async uploadLigands({ filename, content, format = null }) {
    return this._invoke('upload_ligands', {
      req: {
        filename,
        content,
        format: format ?? null,
      },
    });
  }

  async listLigands() {
    return this._invoke('list_ligands');
  }

  async removeLigand(ligandId) {
    return this._invoke('remove_ligand', { ligandId });
  }

  async clearLigands() {
    return this._invoke('clear_ligands');
  }

  async runDockingJob(spec, { onProgress } = {}) {
    const normalized = normalizeDockingSpec(spec);
    validateDockingSpecClient(normalized);
    const { invoke, Channel } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    const progressChannel = new Channel();
    progressChannel.onmessage = (evt) => {
      if (evt) onProgress?.(evt);
    };
    try {
      return await invoke('run_docking_job', {
        spec: normalized,
        onProgress: progressChannel,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async runBatchDocking(spec, { onProgress } = {}) {
    const normalized = normalizeBatchDockingSpec(spec);
    validateBatchDockingSpecClient(normalized);
    const { invoke, Channel } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    const progressChannel = new Channel();
    progressChannel.onmessage = (evt) => {
      if (evt) onProgress?.(evt);
    };
    try {
      return await invoke('run_batch_docking', {
        spec: normalized,
        onProgress: progressChannel,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async cancelBatchDocking(batchId = null) {
    return this._invoke('cancel_batch_docking', { batchId: batchId ?? null });
  }

  async getBatchReport(batchId) {
    return this._invoke('get_batch_report', { batchId });
  }

  async exportBatchResults(batchId, format = BatchExportFormat.Csv) {
    const fmt = normalizeExportFormat(format);
    const raw = await this._invoke('export_batch_results', { batchId, format: fmt });
    return {
      filename: exportFilename(batchId, fmt),
      mimeType: exportMimeType(fmt),
      bytes: toUint8Array(raw),
    };
  }

  async resolveCampaign(spec) {
    const normalized = normalizeMultiProteinBatchSpec(spec);
    return this._invoke('resolve_campaign', { spec: normalized });
  }

  async pickCampaignOutputDir() {
    return this._invoke('pick_campaign_output_dir', {});
  }

  async openOutputFolder(path) {
    return this._invoke('open_output_folder', { path: String(path || '') });
  }

  async exportCampaignBundle(req) {
    return this._invoke('export_campaign_bundle', { req });
  }

  async writeCampaignBundleArtifact(req) {
    return this._invoke('write_campaign_bundle_artifact', { req });
  }

  async runMultiProteinBatchDocking(spec, { onProgress } = {}) {
    const normalized = normalizeMultiProteinBatchSpec(spec);
    validateMultiProteinBatchSpecClient(normalized);
    const { invoke, Channel } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    const progressChannel = new Channel();
    progressChannel.onmessage = (evt) => {
      if (evt) onProgress?.(evt);
    };
    try {
      return await invoke('run_multi_protein_batch_docking', {
        spec: normalized,
        onProgress: progressChannel,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async getMultiProteinReport(matrixId) {
    return this._invoke('get_multi_protein_report', { matrixId });
  }

  async exportMultiProteinResults(matrixId, format = BatchExportFormat.Csv) {
    const fmt = normalizeExportFormat(format) === BatchExportFormat.Xlsx
      ? BatchExportFormat.Xlsx
      : BatchExportFormat.Csv;
    const raw = await this._invoke('export_multi_protein_results', { matrixId, format: fmt });
    return {
      filename: exportMultiProteinFilename(matrixId, fmt),
      mimeType: exportMimeType(fmt),
      bytes: toUint8Array(raw),
    };
  }

  async saveExportedFile({ filename, bytes, filterName = null, extensions = [] } = {}) {
    let payloadBytes;
    if (bytes instanceof Uint8Array) {
      payloadBytes = bytes;
    } else if (bytes instanceof ArrayBuffer) {
      payloadBytes = new Uint8Array(bytes);
    } else if (ArrayBuffer.isView(bytes)) {
      payloadBytes = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    } else {
      payloadBytes = new TextEncoder().encode(String(bytes ?? ''));
    }
    const headers = {
      'x-kite-filename': encodeURIComponent(String(filename || 'kite_export.bin')),
    };
    if (filterName && String(filterName).trim()) {
      headers['x-kite-filter-name'] = encodeURIComponent(String(filterName).trim());
    }
    const cleanExts = Array.isArray(extensions)
      ? extensions
          .map((e) => String(e || '').trim().replace(/^\.+/, '').toLowerCase())
          .filter((e) => /^[a-z0-9]+$/.test(e))
      : [];
    if (cleanExts.length > 0) {
      headers['x-kite-extensions'] = cleanExts.join(',');
    }
    const { invoke } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    try {
      return await invoke('save_exported_file', payloadBytes, { headers });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async getDockingCapabilities() {
    return this._invoke('get_docking_capabilities');
  }

  async runApexDoctor(req = {}) {
    return this._invoke('run_apex_doctor', { req: req || {} });
  }

  async runApexCalibrate(req = {}) {
    return this._invoke('run_apex_calibrate', { req: req || {} });
  }

  async runApexScore(req) {
    return this._invoke('run_apex_score', { req });
  }

  async runApexTypeRaw(req) {
    return this._invoke('run_apex_type_raw', { req });
  }

  async runApexVerifyScores(req) {
    return this._invoke('run_apex_verify_scores', { req });
  }

  async _invokeWithProgress(command, req, onProgress) {
    const { invoke, Channel } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    const progressChannel = new Channel();
    progressChannel.onmessage = (evt) => {
      if (evt) onProgress?.(evt);
    };
    try {
      return await invoke(command, {
        req,
        onProgress: progressChannel,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async runApexRescore(req, { onProgress } = {}) {
    return this._invokeWithProgress('run_apex_rescore', req, onProgress);
  }

  async runUniversalScoreBatch(req, { onProgress } = {}) {
    return this._invokeWithProgress('run_universal_score_batch', req, onProgress);
  }

  async runExternalDockerAffinity(req, { onProgress } = {}) {
    return this._invokeWithProgress('run_external_docker_affinity', req, onProgress);
  }

  async runApexSupport(req, { onProgress } = {}) {
    return this._invokeWithProgress('run_apex_support', req, onProgress);
  }

  async evaluateAffinityBenchmark(req) {
    return this._invoke('evaluate_affinity_benchmark', { req });
  }

  async runBatchRescoreTop(req, { onProgress } = {}) {
    return this._invokeWithProgress('run_batch_rescore_top', req, onProgress);
  }

  async comparePoses(req) {
    return this._invoke('compare_poses', { req });
  }

  async getApexCitations(req = {}) {
    return this._invoke('get_apex_citations', { req: req || {} });
  }

  async getApexLicenses(req = {}) {
    return this._invoke('get_apex_licenses', { req: req || {} });
  }

  async _toProjectBytes(fileOrBytes) {
    if (fileOrBytes && typeof fileOrBytes.arrayBuffer === 'function') {
      return new Uint8Array(await fileOrBytes.arrayBuffer());
    }
    return toUint8Array(fileOrBytes);
  }

  async getProjectAudit() {
    return this._invoke('get_project_audit');
  }

  async saveProject(req = {}) {
    return this._invoke('save_kite_project', { req: req || {} });
  }

  async loadProject(fileOrBytes = null) {
    if (!fileOrBytes) {
      return this._invoke('open_kite_project');
    }
    const payloadBytes = await this._toProjectBytes(fileOrBytes);
    const { invoke } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    const filename = encodeURIComponent(String(fileOrBytes?.name || 'project.kiteproj'));
    try {
      return await invoke('load_kite_project_bytes', payloadBytes, {
        headers: { 'x-kite-filename': filename },
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async inspectProject(fileOrBytes) {
    const payloadBytes = await this._toProjectBytes(fileOrBytes);
    const { invoke } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    try {
      return await invoke('inspect_kite_project', payloadBytes);
    } catch (err) {
      throw normalizeBridgeError(err);
    }
  }

  async benchBinaryRoundTrip(sizeBytes = 4194304) {
    const requestId = nextRequestId();
    const t0 = performance.now();
    const buf = await this._invoke('bench_binary_roundtrip', {
      sizeBytes,
      requestId: Number(requestId),
    });
    const roundTripMs = performance.now() - t0;

    const decoded = decodeKiteFrame(buf, { verifyChecksum: true });
    if (decoded.header.kind !== FrameKind.BenchBlob) {
      throw new KiteStudioError({
        code: KiteErrorCode.ParseError,
        message: `Expected BenchBlob (4), got kind ${decoded.header.kind}`,
      });
    }

    const mib = buf.byteLength / (1024 * 1024);
    const throughputMiBs = roundTripMs > 0 ? mib / (roundTripMs / 1000) : 0;

    return {
      transport: this.kind,
      sizeBytes,
      transferBytes: buf.byteLength,
      payloadBytes: decoded.header.payloadLen,
      elementCount: decoded.header.elementCount,
      roundTripMs,
      throughputMiBs,
      checksumOk: decoded.header.checksumOk,
      checksumHex: `0x${decoded.header.checksum.toString(16).padStart(8, '0')}`,
      requestId: decoded.header.requestId,
    };
  }

  async startPoseStream(id, count = 60, onPose, options = {}) {
    if (this._activeStreamStop) {
      this._activeStreamStop();
      this._activeStreamStop = null;
    }

    const { invoke, Channel } = await this._core().catch((err) => {
      throw normalizeBridgeError(err);
    });
    const runId = options.runId ?? ((Date.now() & 0xffff) || 1);
    let resolveDone;
    const donePromise = new Promise((res) => {
      resolveDone = res;
    });

    const dispatcher = createLatestWinsDispatcher(
      onPose,
      (stats) => {
        options.onComplete?.(stats);
        resolveDone(stats);
      },
      (err) => {
        options.onError?.(err);
      }
    );
    dispatcher.setTargetCount(count);

    const onFrame = new Channel();
    let stopped = false;

    onFrame.onmessage = (buf) => {
      if (stopped) return;
      try {
        const decoded = decodeKiteFrame(buf, { verifyChecksum: true });
        if (decoded.header.kind !== FrameKind.PoseFrame) return;
        const pose = decodePosePayload(decoded.payloadBytes);
        dispatcher.push({
          ...pose,
          checksumOk: decoded.header.checksumOk,
          transferBytes: buf.byteLength,
          receivedAt: performance.now(),
        });
      } catch (err) {
        options.onError?.(err);
      }
    };

    const stop = () => {
      if (stopped) return;
      stopped = true;
      dispatcher.stop();
      invoke('stop_pose_stream', { runId }).catch(() => {});
      resolveDone(dispatcher.getStats());
    };
    this._activeStreamStop = stop;

    let startedRunId;
    try {
      startedRunId = await invoke('start_pose_stream', {
        id,
        runId,
        count,
        onFrame,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }

    return {
      runId: startedRunId,
      stop,
      donePromise,
      getStats: () => dispatcher.getStats(),
    };
  }
}
