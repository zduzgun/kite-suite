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
} from '../bridgeUtils.js';

export class WsTransport {
  constructor(daemonUrl, explicitToken = null) {
    this.kind = 'ws-daemon';
    const url = new URL(daemonUrl);
    this.token = explicitToken || url.searchParams.get('token') || '';
    this.httpBase = `${url.protocol === 'wss:' ? 'https:' : url.protocol === 'ws:' ? 'http:' : url.protocol}//${url.host}`;
    this.wsBase = `${url.protocol === 'https:' || url.protocol === 'wss:' ? 'wss:' : 'ws:'}//${url.host}`;
    this._activeWs = null;
  }

  _withToken(path) {
    if (!this.token) return `${this.httpBase}${path}`;
    const sep = path.includes('?') ? '&' : '?';
    return `${this.httpBase}${path}${sep}token=${encodeURIComponent(this.token)}`;
  }

  async _throwHttpError(resp, path) {
    const errText = await resp.text().catch(() => '');
    if (errText) {
      try {
        const parsed = JSON.parse(errText);
        throw normalizeBridgeError(parsed, resp.status);
      } catch (e) {
        if (e instanceof KiteStudioError) throw e;
      }
    }
    throw normalizeBridgeError(
      errText || `Daemon request ${path} failed (${resp.status})`,
      resp.status
    );
  }

  async _getJson(path) {
    let resp;
    try {
      resp = await fetch(this._withToken(path));
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, path);
    }
    return resp.json();
  }

  async _getBuffer(path) {
    let resp;
    try {
      resp = await fetch(this._withToken(path));
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, path);
    }
    return resp.arrayBuffer();
  }

  async _getText(path) {
    let resp;
    try {
      resp = await fetch(this._withToken(path));
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, path);
    }
    return resp.text();
  }

  async _deleteJson(path) {
    let resp;
    try {
      resp = await fetch(this._withToken(path), { method: 'DELETE' });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, path);
    }
    return resp.json();
  }

  async _postJson(path, body) {
    let resp;
    try {
      resp = await fetch(this._withToken(path), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, path);
    }
    return resp.json();
  }

  async _postBuffer(path, body) {
    let resp;
    try {
      resp = await fetch(this._withToken(path), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, path);
    }
    return resp.arrayBuffer();
  }

  async getManifest() {
    return this._getJson('/api/manifest');
  }

  async listComplexes() {
    return this._getJson('/api/complexes');
  }

  async loadComplexPdb(id) {
    const t0 = performance.now();
    const buf = await this._getBuffer(`/api/complex/${encodeURIComponent(id)}`);
    const roundTripMs = performance.now() - t0;
    return decodeTopologyPayload(id, buf, roundTripMs);
  }

  async getReceptorPrep(id, prepConfig = null) {
    if (prepConfig !== null && prepConfig !== undefined) {
      return this._postJson('/api/prep/inspect', { id, prep: prepConfig });
    }
    return this._getJson(`/api/prep/${encodeURIComponent(id)}`);
  }

  async autoGridBox(id, padding = 4.0) {
    return this._postJson('/api/grid-box/auto', {
      id,
      padding_angstrom: padding,
    });
  }

  async wholeReceptorGridBox(id, padding = 4.0) {
    return this._postJson('/api/grid-box/blind', {
      id,
      padding_angstrom: padding,
    });
  }

  async analyzeInteractions(id, centeredCoords = null, ligandId = null) {
    return this._postJson('/api/interactions', {
      id,
      centered_ligand_coords: normalizeCoordsArg(centeredCoords),
      ligand_id: ligandId ?? null,
    });
  }

  async getComplexSequence(id, options = {}) {
    const ligandId = options?.ligandId ?? options?.ligand_id ?? null;
    const centeredCoords = options?.centeredCoords ?? options?.centeredLigandCoords ?? null;
    return this._postJson('/api/sequence', {
      id,
      ligand_id: ligandId ?? null,
      centered_ligand_coords: normalizeCoordsArg(centeredCoords),
    });
  }

  async getInteractionDiagram2d(id, options = {}) {
    const ligandId = options?.ligandId ?? options?.ligand_id ?? null;
    const centeredCoords = options?.centeredCoords ?? options?.centeredLigandCoords ?? null;
    return this._postJson('/api/diagram-2d', {
      id,
      ligand_id: ligandId ?? null,
      centered_ligand_coords: normalizeCoordsArg(centeredCoords),
    });
  }

  async measureGeometry(req) {
    const normalized = normalizeMeasureGeometryRequest(req);
    validateMeasureGeometryRequestClient(normalized);
    return this._postJson('/api/measure', normalized);
  }

  async superposeComplexes(req) {
    const normalized = normalizeSuperposeRequest(req);
    validateSuperposeRequestClient(normalized);
    return this._postJson('/api/analyze/superpose', normalized);
  }

  async computeMolecularSurface(req) {
    const normalized = normalizeMolecularSurfaceRequest(req);
    const buf = await this._postBuffer('/api/surface/mesh', normalized);
    return decodeMeshChunkFrame(buf, { verifyChecksum: true });
  }

  async uploadReceptor({ filename, content, id = null, format = null }) {
    return this._postJson('/api/receptors/upload', {
      filename,
      content,
      id: id ?? null,
      format: format ?? null,
    });
  }

  async uploadLigands({ filename, content, format = null }) {
    return this._postJson('/api/ligands/upload', {
      filename,
      content,
      format: format ?? null,
    });
  }

  async listLigands() {
    return this._getJson('/api/ligands');
  }

  async removeLigand(ligandId) {
    const res = await this._postJson('/api/ligands/remove', { ligand_id: ligandId });
    return Boolean(res?.removed ?? res);
  }

  async clearLigands() {
    const res = await this._postJson('/api/ligands/clear', {});
    return Number(res?.cleared ?? res ?? 0);
  }

  async runDockingJob(spec, { onProgress } = {}) {
    const normalized = normalizeDockingSpec(spec);
    validateDockingSpecClient(normalized);
    if (typeof WebSocket === 'function' && typeof onProgress === 'function') {
      try {
        const requestId = `dock_${Date.now()}_${Math.floor(Math.random() * 1e6)}`;
        return await new Promise((resolve, reject) => {
          const wsUrl = this.token
            ? `${this.wsBase}/ws?token=${encodeURIComponent(this.token)}`
            : `${this.wsBase}/ws`;
          const ws = new WebSocket(wsUrl);
          let settled = false;
          let opened = false;

          ws.onopen = () => {
            opened = true;
            ws.send(JSON.stringify({ cmd: 'dock', spec: normalized, request_id: requestId }));
          };
          ws.onmessage = (ev) => {
            if (typeof ev.data !== 'string') return;
            try {
              const msg = JSON.parse(ev.data);
              if (msg?.request_id && msg.request_id !== requestId) return;
              if (msg?.type === 'docking:progress' && msg.event) {
                onProgress?.(msg.event);
              } else if (msg?.type === 'docking:complete' && msg.result) {
                settled = true;
                ws.close();
                resolve(msg.result);
              } else if (msg?.type === 'docking:error' || msg?.error) {
                settled = true;
                ws.close();
                const err = normalizeBridgeError(msg.error);
                err._fromBackend = true;
                reject(err);
              }
            } catch {
              // ignore non-JSON text
            }
          };
          ws.onerror = () => {
            if (!settled) {
              settled = true;
              const err = new Error(opened ? 'WS dock stream failed' : 'WS connect failed');
              err._wsTransportFailure = true;
              reject(err);
            }
          };
          ws.onclose = () => {
            if (!settled) {
              settled = true;
              const err = new Error('WS dock stream closed before completion');
              err._wsTransportFailure = true;
              reject(err);
            }
          };
        });
      } catch (err) {
        if (err?._fromBackend) throw err;
        // Fallback to HTTP POST when WebSocket fails
      }
    }

    onProgress?.({
      percent: 0,
      stage: 'Running KITE Apex CLI...',
      elapsed_ms: 0,
      detail: null,
    });
    const res = await this._postJson('/api/dock/run', normalized);
    onProgress?.({
      percent: 100,
      stage: 'Complete',
      elapsed_ms: res?.elapsed_ms ?? 0,
      detail: null,
    });
    return res;
  }

  async runBatchDocking(spec, { onProgress } = {}) {
    const normalized = normalizeBatchDockingSpec(spec);
    validateBatchDockingSpecClient(normalized);

    if (typeof WebSocket === 'function') {
      try {
        return await new Promise((resolve, reject) => {
          const wsUrl = this.token
            ? `${this.wsBase}/ws?token=${encodeURIComponent(this.token)}`
            : `${this.wsBase}/ws`;
          const ws = new WebSocket(wsUrl);
          let settled = false;
          let opened = false;

          ws.onopen = () => {
            opened = true;
            ws.send(JSON.stringify({ cmd: 'batch_dock', spec: normalized }));
          };
          ws.onmessage = (ev) => {
            if (typeof ev.data !== 'string') return;
            try {
              const msg = JSON.parse(ev.data);
              if (msg?.type === 'batch_progress' && msg.event) {
                onProgress?.(msg.event);
              } else if (msg?.type === 'batch_complete' && msg.report) {
                settled = true;
                ws.close();
                resolve(msg.report);
              } else if (msg?.error) {
                settled = true;
                ws.close();
                const err = normalizeBridgeError(msg.error);
                err._fromBackend = true;
                reject(err);
              }
            } catch {
              // ignore non-JSON text
            }
          };
          ws.onerror = () => {
            if (!settled) {
              settled = true;
              const err = new Error(opened ? 'WS batch stream failed' : 'WS connect failed');
              err._wsTransportFailure = true;
              reject(err);
            }
          };
          ws.onclose = () => {
            if (!settled) {
              settled = true;
              const err = new Error('WS batch stream closed before completion');
              err._wsTransportFailure = true;
              reject(err);
            }
          };
        });
      } catch (err) {
        if (err?._fromBackend) throw err;
        // Fallback to HTTP POST when WebSocket fails
      }
    }

    return this._postJson('/api/dock/batch/run', normalized);
  }

  async cancelBatchDocking(batchId = null) {
    const res = await this._postJson('/api/dock/batch/cancel', { batch_id: batchId ?? null });
    return Boolean(res?.cancelled ?? res);
  }

  async getBatchReport(batchId) {
    return this._getJson(`/api/dock/batch/${encodeURIComponent(batchId)}`);
  }

  async exportBatchResults(batchId, format = BatchExportFormat.Csv) {
    const fmt = normalizeExportFormat(format);
    const buf = await this._getBuffer(
      `/api/dock/batch/${encodeURIComponent(batchId)}/export/${encodeURIComponent(fmt)}`
    );
    return {
      filename: exportFilename(batchId, fmt),
      mimeType: exportMimeType(fmt),
      bytes: new Uint8Array(buf),
    };
  }

  async resolveCampaign(spec) {
    const normalized = normalizeMultiProteinBatchSpec(spec);
    return this._postJson('/api/dock/multi-batch/resolve', normalized);
  }

  async pickCampaignOutputDir() {
    return null;
  }

  async openOutputFolder() {
    return false;
  }

  async exportCampaignBundle(req) {
    return this._postJson('/api/dock/multi-batch/bundle', req);
  }

  async writeCampaignBundleArtifact(req) {
    return this._postJson('/api/dock/multi-batch/bundle/artifact', req);
  }

  async runMultiProteinBatchDocking(spec, { onProgress } = {}) {
    const normalized = normalizeMultiProteinBatchSpec(spec);
    validateMultiProteinBatchSpecClient(normalized);

    if (typeof WebSocket === 'function') {
      try {
        return await new Promise((resolve, reject) => {
          const wsUrl = this.token
            ? `${this.wsBase}/ws?token=${encodeURIComponent(this.token)}`
            : `${this.wsBase}/ws`;
          const ws = new WebSocket(wsUrl);
          let settled = false;
          let opened = false;

          ws.onopen = () => {
            opened = true;
            ws.send(JSON.stringify({ cmd: 'multi_protein_batch_dock', spec: normalized }));
          };
          ws.onmessage = (ev) => {
            if (typeof ev.data !== 'string') return;
            try {
              const msg = JSON.parse(ev.data);
              if (msg?.type === 'multi_batch_progress' && msg.event) {
                onProgress?.(msg.event);
              } else if (msg?.type === 'multi_batch_complete' && msg.report) {
                settled = true;
                ws.close();
                resolve(msg.report);
              } else if (msg?.error) {
                settled = true;
                ws.close();
                const err = normalizeBridgeError(msg.error);
                err._fromBackend = true;
                reject(err);
              }
            } catch {
              // ignore non-JSON text
            }
          };
          ws.onerror = () => {
            if (!settled) {
              settled = true;
              const err = new Error(opened ? 'WS multi-batch stream failed' : 'WS connect failed');
              err._wsTransportFailure = true;
              reject(err);
            }
          };
          ws.onclose = () => {
            if (!settled) {
              settled = true;
              const err = new Error('WS multi-batch stream closed before completion');
              err._wsTransportFailure = true;
              reject(err);
            }
          };
        });
      } catch (err) {
        if (err?._fromBackend) throw err;
        // Fallback to HTTP POST when WebSocket fails
      }
    }

    return this._postJson('/api/dock/multi-batch/run', normalized);
  }

  async getMultiProteinReport(matrixId) {
    return this._getJson(`/api/dock/multi-batch/${encodeURIComponent(matrixId)}`);
  }

  async exportMultiProteinResults(matrixId, format = BatchExportFormat.Csv) {
    const fmt = normalizeExportFormat(format) === BatchExportFormat.Xlsx
      ? BatchExportFormat.Xlsx
      : BatchExportFormat.Csv;
    const buf = await this._getBuffer(
      `/api/dock/multi-batch/${encodeURIComponent(matrixId)}/export/${encodeURIComponent(fmt)}`
    );
    return {
      filename: exportMultiProteinFilename(matrixId, fmt),
      mimeType: exportMimeType(fmt),
      bytes: new Uint8Array(buf),
    };
  }

  async saveExportedFile() {
    return null;
  }

  async pickBinaryFile() {
    return null;
  }

  async pickMdFile() {
    return null;
  }

  async openStudioInBrowser() {
    return null;
  }

  async getStudioHandoff() {
    return this._getJson('/api/studio/handoff');
  }

  async setStudioHandoff(handoff = null) {
    return this._postJson('/api/studio/handoff', handoff ?? null);
  }

  async getBlenderCapabilities(blenderBinPath = null) {
    const trimmed =
      typeof blenderBinPath === 'string' && blenderBinPath.trim() ? blenderBinPath.trim() : null;
    const qs = trimmed ? `?bin=${encodeURIComponent(trimmed)}` : '';
    return this._getJson(`/api/blender/capabilities${qs}`);
  }

  async probeBlenderBridge(blenderBinPath = null) {
    const trimmed =
      typeof blenderBinPath === 'string' && blenderBinPath.trim() ? blenderBinPath.trim() : null;
    const qs = trimmed ? `?bin=${encodeURIComponent(trimmed)}` : '';
    return this._getJson(`/api/blender/probe${qs}`);
  }

  async stageBlenderScene(glbBytes) {
    const payloadBytes = toUint8Array(glbBytes);
    const path = '/api/blender/stage';
    let resp;
    try {
      resp = await fetch(this._withToken(path), {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: payloadBytes,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, path);
    }
    return resp.json();
  }

  async getStagedBlenderGlb(stageId) {
    const buf = await this._getBuffer(
      `/api/blender/stage/${encodeURIComponent(String(stageId || ''))}/glb`
    );
    return new Uint8Array(buf);
  }

  async runBlenderRender(stageId, manifest, { onProgress } = {}) {
    onProgress?.({
      stage: 'rendering',
      percent: 10,
      sample: null,
      total_samples: manifest?.samples ?? null,
      elapsed_ms: 0,
      message: 'Running external Blender via daemon...',
    });
    const res = await this._postJson('/api/blender/render', {
      stage_id: String(stageId || ''),
      manifest,
    });
    onProgress?.({
      stage: 'complete',
      percent: 100,
      sample: manifest?.samples ?? null,
      total_samples: manifest?.samples ?? null,
      elapsed_ms: res?.elapsed_ms ?? 0,
      message: `Blender complete (${res?.engine_used || 'done'})`,
    });
    return res;
  }

  async getBlenderRenderPng(renderId) {
    const buf = await this._getBuffer(
      `/api/blender/render/${encodeURIComponent(String(renderId || ''))}/png`
    );
    return new Uint8Array(buf);
  }

  async getBlenderRenderOutput(renderId) {
    const buf = await this._getBuffer(
      `/api/blender/render/${encodeURIComponent(String(renderId || ''))}/output`
    );
    return new Uint8Array(buf);
  }

  async cancelBlenderRender() {
    const res = await this._postJson('/api/blender/cancel', {});
    return Boolean(res?.cancelled);
  }

  async renderLiveBlenderFrame(stageId, manifest) {
    return this._postJson(
      `/api/blender/stage/${encodeURIComponent(String(stageId || ''))}/live`,
      manifest
    );
  }

  async stopLiveBlenderWorker() {
    const res = await this._postJson('/api/blender/live/stop', {});
    return Boolean(res?.stopped);
  }

  async acknowledgeBlenderIntro(version = 1) {
    const res = await this._postJson('/api/blender/intro/ack', {
      version: Number(version) || 1,
    });
    return Number(res?.intro_ack_version || 1);
  }

  async getBlenderBridgeScript() {
    return this._getJson('/api/blender/bridge-script');
  }

  async openExternalUrl(url) {
    const href = String(url || '').trim();
    if (!isAllowedExternalUrl(href)) return false;
    globalThis.open?.(href, '_blank', 'noopener,noreferrer');
    return true;
  }

  async openBlenderRenderWindow(initialState = null) {
    if (initialState) {
      this._blenderViewerState = initialState;
    }
    return false;
  }

  async updateBlenderRenderWindow(payload) {
    this._blenderViewerState = payload ?? null;
  }

  async getBlenderViewerState() {
    return this._blenderViewerState ?? { status: 'idle' };
  }

  async requestBlenderStudioAction() {
    return false;
  }

  async openBlenderBlendFile() {
    throw new KiteStudioError({
      code: KiteErrorCode.ExternalBinaryFailed,
      message: 'Opening .blend scenes directly in Blender requires the KITE Studio desktop shell.',
      field: 'blender_bin_path',
    });
  }

  async openMdSession(req) {
    return this._postJson('/api/md/open', {
      topology_path: String(req?.topology_path ?? req?.topologyPath ?? '').trim(),
      trajectory_path: req?.trajectory_path ?? req?.trajectoryPath ?? null,
      strip_solvent: req?.strip_solvent ?? req?.stripSolvent ?? true,
      ligand_res: req?.ligand_res ?? req?.ligandRes ?? null,
    });
  }

  async uploadMdSession(req) {
    return this._postJson('/api/md/upload', {
      topology_filename: String(req?.topology_filename ?? req?.topologyFilename ?? 'topology.pdb'),
      topology_content: String(req?.topology_content ?? req?.topologyContent ?? ''),
      trajectory_filename: req?.trajectory_filename ?? req?.trajectoryFilename ?? null,
      trajectory_base64: req?.trajectory_base64 ?? req?.trajectoryBase64 ?? null,
      strip_solvent: req?.strip_solvent ?? req?.stripSolvent ?? true,
      ligand_res: req?.ligand_res ?? req?.ligandRes ?? null,
    });
  }

  async listMdSessions() {
    return this._getJson('/api/md/sessions');
  }

  async closeMdSession(sessionId) {
    const res = await this._deleteJson(`/api/md/sessions/${encodeURIComponent(sessionId)}`);
    return Boolean(res?.closed ?? res);
  }

  async getMdTopologyPdb(sessionId) {
    return this._getText(`/api/md/sessions/${encodeURIComponent(sessionId)}/topology`);
  }

  async getMdFrame(sessionId, frameIndex = 0, alignMode = MdAlignMode.Ca, smoothWindow = 0) {
    const smooth = Math.max(0, Math.min(15, Math.trunc(Number(smoothWindow) || 0)));
    const qs = `align=${encodeURIComponent(String(alignMode || MdAlignMode.Ca))}&smooth=${smooth}`;
    const buf = await this._getBuffer(
      `/api/md/sessions/${encodeURIComponent(sessionId)}/frame/${Number(frameIndex) || 0}?${qs}`
    );
    return decodeTrajectoryFrame(buf, { verifyChecksum: true });
  }

  async analyzeMdTrajectory(req) {
    return this._postJson('/api/md/analyze', normalizeMdAnalyzeRequest(req));
  }

  async exportMdCsv(sessionId, kind = MdExportKind.TimeSeries) {
    const k = Object.values(MdExportKind).includes(kind) ? kind : MdExportKind.TimeSeries;
    const buf = await this._getBuffer(
      `/api/md/sessions/${encodeURIComponent(sessionId)}/export/${encodeURIComponent(k)}`
    );
    return {
      filename: `${sessionId}_${k}.csv`,
      mimeType: 'text/csv; charset=utf-8',
      bytes: new Uint8Array(buf),
    };
  }

  async snapshotMdFrameToComplex(sessionId, frameIndex = 0, alignMode = MdAlignMode.Ca) {
    return this._postJson(
      `/api/md/sessions/${encodeURIComponent(sessionId)}/snapshot/${Number(frameIndex) || 0}?align=${encodeURIComponent(String(alignMode || MdAlignMode.Ca))}`,
      {}
    );
  }

  async getDockingCapabilities() {
    return this._getJson('/api/dock/capabilities');
  }

  async runApexDoctor(req = {}) {
    return this._postJson('/api/apex/doctor', req || {});
  }

  async runApexCalibrate(req = {}) {
    return this._postJson('/api/apex/calibrate', req || {});
  }

  async runApexScore(req) {
    return this._postJson('/api/apex/score', req || {});
  }

  async runApexTypeRaw(req) {
    return this._postJson('/api/apex/type-raw', req || {});
  }

  async runApexVerifyScores(req) {
    return this._postJson('/api/apex/verify-scores', req || {});
  }

  async _postWithProgress(path, req, stageLabel, onProgress) {
    const t0 = Date.now();
    onProgress?.({ percent: 15, stage: stageLabel, elapsed_ms: 0 });
    const res = await this._postJson(path, req || {});
    onProgress?.({ percent: 100, stage: 'Complete', elapsed_ms: Date.now() - t0 });
    return res;
  }

  async runApexRescore(req, { onProgress } = {}) {
    return this._postWithProgress('/api/apex/rescore', req, 'Running Boltz-2 GPU Affinity on kite-studiod...', onProgress);
  }

  async runUniversalScoreBatch(req, { onProgress } = {}) {
    return this._postWithProgress('/api/apex/score-batch', req, 'Running score-batch on kite-studiod...', onProgress);
  }

  async runExternalDockerAffinity(req, { onProgress } = {}) {
    return this._postWithProgress('/api/apex/run-docker', req, 'Running external docker + Affinity on kite-studiod...', onProgress);
  }

  async runApexSupport(req, { onProgress } = {}) {
    return this._postWithProgress('/api/apex/support', req, 'Running kite2 diffusion on kite-studiod...', onProgress);
  }

  async evaluateAffinityBenchmark(req) {
    return this._postJson('/api/affinity/validate', req || {});
  }

  async pickAffinityPath() {
    return null;
  }

  async runBatchRescoreTop(req, { onProgress } = {}) {
    onProgress?.({
      batch_id: req?.batch_id || '',
      completed_ligands: 0,
      total_ligands: Math.max(1, Number(req?.top_n_ligands || 1)),
      failed_ligands: 0,
      current_ligand_id: null,
      current_ligand_name: 'Boltz-2 GPU Affinity Stage B',
      status: 'running',
      latest_result: null,
      elapsed_ms: 0,
    });
    const report = await this._postJson('/api/dock/batch/rescore', req || {});
    onProgress?.({
      batch_id: report?.batch_id || req?.batch_id || '',
      completed_ligands: Number(report?.completed_ligands ?? 0),
      total_ligands: Math.max(1, Number(report?.total_ligands ?? 1)),
      failed_ligands: Number(report?.failed_ligands ?? 0),
      current_ligand_id: null,
      current_ligand_name: 'Boltz-2 GPU Affinity complete',
      status: 'completed',
      latest_result: null,
      elapsed_ms: Number(report?.elapsed_ms ?? 0),
    });
    return report;
  }

  async comparePoses(req) {
    return this._postJson('/api/analyze/compare-poses', req || {});
  }

  async getApexCitations(req = {}) {
    return this._postJson('/api/apex/cite', req || {});
  }

  async getApexLicenses(req = {}) {
    return this._postJson('/api/apex/licenses', req || {});
  }

  async _toProjectBytes(fileOrBytes) {
    if (fileOrBytes && typeof fileOrBytes.arrayBuffer === 'function') {
      return new Uint8Array(await fileOrBytes.arrayBuffer());
    }
    return toUint8Array(fileOrBytes);
  }

  async getProjectAudit() {
    return this._getJson('/api/project/audit');
  }

  async saveProject(req = {}) {
    let resp;
    try {
      resp = await fetch(this._withToken('/api/project/save'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req || {}),
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, '/api/project/save');
    }

    const rawFilename = resp.headers?.get?.('x-kite-filename') || 'kite_project.kiteproj';
    let filename = rawFilename;
    try {
      filename = decodeURIComponent(rawFilename);
    } catch (_) {}

    let summary = null;
    const rawSummary = resp.headers?.get?.('x-kite-summary-json');
    if (rawSummary) {
      try {
        summary = JSON.parse(decodeURIComponent(rawSummary));
      } catch (_) {
        try {
          summary = JSON.parse(rawSummary);
        } catch (_) {}
      }
    }

    const buf = await resp.arrayBuffer();
    const bytes = new Uint8Array(buf);
    if (
      typeof document !== 'undefined' &&
      typeof document.createElement === 'function' &&
      typeof Blob !== 'undefined' &&
      typeof URL !== 'undefined' &&
      typeof URL.createObjectURL === 'function'
    ) {
      const blob = new Blob([bytes], { type: 'application/vnd.kite-studio.project+zip' });
      const href = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = href;
      a.download = filename;
      document.body?.appendChild?.(a);
      a.click();
      a.remove?.();
      setTimeout(() => URL.revokeObjectURL(href), 1000);
    }

    return {
      saved: true,
      cancelled: false,
      path: filename,
      summary,
      bytes,
    };
  }

  async loadProject(fileOrBytes = null) {
    const payloadBytes = await this._toProjectBytes(fileOrBytes);
    if (!payloadBytes.byteLength) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidProjectArchive,
        message: 'Select a signed .kiteproj archive file to open.',
      });
    }
    let resp;
    try {
      resp = await fetch(this._withToken('/api/project/load'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: payloadBytes,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, '/api/project/load');
    }
    const response = await resp.json();
    return {
      loaded: true,
      cancelled: false,
      path: fileOrBytes?.name || 'project.kiteproj',
      response,
    };
  }

  async inspectProject(fileOrBytes) {
    const payloadBytes = await this._toProjectBytes(fileOrBytes);
    let resp;
    try {
      resp = await fetch(this._withToken('/api/project/inspect'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: payloadBytes,
      });
    } catch (err) {
      throw normalizeBridgeError(err);
    }
    if (!resp.ok) {
      await this._throwHttpError(resp, '/api/project/inspect');
    }
    return resp.json();
  }

  async benchBinaryRoundTrip(sizeBytes = 4194304) {
    const t0 = performance.now();
    const buf = await this._getBuffer(`/api/bench/${sizeBytes}`);
    const roundTripMs = performance.now() - t0;

    const decoded = decodeKiteFrame(buf, { verifyChecksum: true });
    const mib = buf.byteLength / (1024 * 1024);
    return {
      transport: this.kind,
      sizeBytes,
      transferBytes: buf.byteLength,
      payloadBytes: decoded.header.payloadLen,
      elementCount: decoded.header.elementCount,
      roundTripMs,
      throughputMiBs: roundTripMs > 0 ? mib / (roundTripMs / 1000) : 0,
      checksumOk: decoded.header.checksumOk,
      checksumHex: `0x${decoded.header.checksum.toString(16).padStart(8, '0')}`,
      requestId: decoded.header.requestId,
    };
  }

  async startPoseStream(id, count = 60, onPose, options = {}) {
    if (this._activeWs) {
      this._activeWs.close();
      this._activeWs = null;
    }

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
      (err) => options.onError?.(err)
    );
    dispatcher.setTargetCount(count);

    const wsUrl = this.token
      ? `${this.wsBase}/ws?token=${encodeURIComponent(this.token)}`
      : `${this.wsBase}/ws`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';
    this._activeWs = ws;

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          cmd: 'stream_poses',
          id,
          run_id: runId,
          count,
          interval_ms: 33,
        })
      );
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data === 'string') {
        try {
          const msg = JSON.parse(ev.data);
          if (msg?.error) options.onError?.(new Error(msg.error));
        } catch {
          // ignore non-JSON text
        }
        return;
      }
      try {
        const decoded = decodeKiteFrame(ev.data, { verifyChecksum: true });
        if (decoded.header.kind !== FrameKind.PoseFrame) return;
        const pose = decodePosePayload(decoded.payloadBytes);
        dispatcher.push({
          ...pose,
          checksumOk: decoded.header.checksumOk,
          transferBytes: ev.data.byteLength,
          receivedAt: performance.now(),
        });
      } catch (err) {
        options.onError?.(err);
      }
    };
    ws.onerror = () => options.onError?.(new Error('WebSocket pose stream error'));
    ws.onclose = () => resolveDone(dispatcher.getStats());

    return {
      runId,
      stop: () => {
        dispatcher.stop();
        ws.close();
        resolveDone(dispatcher.getStats());
      },
      donePromise,
      getStats: () => dispatcher.getStats(),
    };
  }
}
